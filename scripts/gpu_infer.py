#!/usr/bin/env python3
"""GPU runner for baidu/Unlimited-OCR-2 on the SGLang build that Baidu ships with it.

A PDF is parsed as one document: every page goes into one streaming request.
The server splits the request into page windows and carries each window's KV
tail into the next, so tables and paragraphs that cross a page break stay
together. After the document, each page that came back empty or looping is
parsed again on its own.

Outputs in --output_dir, for an input file named <stem>:

  <stem>.v2.md           model output for the whole document, with <PAGE> markers
  <stem>_page_NNNN.md    the same output split per page (the v1 file layout)
  <stem>.metrics.json    timings, token counts, retried pages, peak GPU memory

--image_dir parses each image as a one-page document and writes <prefix>.md.

The defaults fit one 12 GB RTX 3060 (measured 2026-11-14 on 98- and 86-page
editais): gundam mode, 3-page windows, a 5,000-token page cap, a 0.72 static
memory fraction, and decode CUDA graphs on.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

import requests

from pdf_raster import configured_max_page_pixels, pdf_to_images

MODEL_ID = "baidu/Unlimited-OCR-2"
MODEL_REVISION = "0480966938291445591f69f08a13b041c073a96a"
SERVED_MODEL_NAME = "Unlimited-OCR-2"
PAGE_MARKER = "<PAGE>"
PAGE_TOKEN_ID = 128827  # config.json: sparse_attention_config.page_token_id
EOS_TOKEN_ID = 1
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
MIN_SHM_BYTES = 2 * 1024**3

BLOCK_RE = re.compile(r"<BLOCK>\s*([a-z_]+)(?:<LEVEL\d+>)?\s*\[[\d,\s]+\]\s*<FORK>")
WORD_RE = re.compile(r"\w+", re.U)
CHROME_LABELS = {"header", "footer", "page_number"}
LOOP_NGRAM = 8
LOOP_MIN_REPEATS = 6
# Degenerate output compresses far better than text. On a 98-page edital the
# two looping pages compressed to 0.030 and 0.066 and normal pages to 0.359 or
# more. This also catches loops that the word check misses: runs of one CJK
# character, runs of empty <td></td> cells.
LOOP_MAX_ZLIB_RATIO = 0.15
LOOP_MIN_BYTES = 1500


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdf", help="PDF to parse as one document")
    src.add_argument("--image_dir", help="Directory of images; each image is a one-page document")
    p.add_argument("--output_dir", default="/workspace/outputs")
    p.add_argument("--image_mode", choices=["gundam", "base"], default="gundam")
    p.add_argument("--model_dir", default=MODEL_ID, help="Hugging Face repo id or a local snapshot directory")
    p.add_argument("--model_revision", default=MODEL_REVISION, help="Revision used when --model_dir is a repo id")
    p.add_argument("--gpu", default="0", help="GPU index for the SGLang server (CUDA_VISIBLE_DEVICES)")
    p.add_argument("--concurrency", type=int, default=1,
                   help="Accepted for compatibility with v1 callers; v2 parses one document per request")
    p.add_argument("--server_log", default="/workspace/log/sglang_server.log")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--jpeg_quality", type=int, default=92)
    # Change the two together: 2 pages of 12000 tokens fit the KV pool of an RTX 3060 (31264 tokens).
    p.add_argument("--page_window", type=int, default=2, help="Pages per server window")
    p.add_argument("--max_page_tokens", type=int, default=12000, help="Per-page output cap")
    p.add_argument("--mem_fraction", type=float, default=0.72, help="SGLang --mem-fraction-static")
    p.add_argument("--prefetch_mb", type=int, default=256, help="GPU MB for early-encoded next-window pages")
    p.add_argument("--max_running_requests", type=int, default=4)
    p.add_argument("--no_decode_cuda_graph", action="store_true", help="Run decode eagerly (about 7x slower)")
    p.add_argument("--retry_mode", choices=["off", "base", "gundam"], default="gundam",
                   help="Parse empty or looping pages again, one by one, in this mode")
    p.add_argument("--port", type=int, default=10000)
    p.add_argument("--server_timeout", type=int, default=900)
    p.add_argument("--request_timeout", type=int, default=14400)
    return p.parse_args(argv)


# --- page checks -------------------------------------------------------------

def split_pages(text: str) -> list[str]:
    """Page bodies of a v2 response; the text opens with the first <PAGE>."""
    head, *bodies = text.split(PAGE_MARKER)
    return bodies if not head.strip() else [head, *bodies]


def page_problem(body: str) -> str | None:
    """Return "empty" or "loop" for a page that needs a retry, else None."""
    pieces = BLOCK_RE.split(body)
    # split() yields [pre, label1, content1, label2, content2, ...]
    content = pieces[0]
    for label, block in zip(pieces[1::2], pieces[2::2]):
        if label not in CHROME_LABELS:
            content += " " + block
    words = WORD_RE.findall(re.sub(r"<[^>]+>", " ", content).lower())
    if not words:
        return "empty"
    raw = body.encode("utf-8")
    if len(raw) >= LOOP_MIN_BYTES and len(zlib.compress(raw, 9)) / len(raw) < LOOP_MAX_ZLIB_RATIO:
        return "loop"
    counts: dict[tuple, int] = {}
    for i in range(len(words) - LOOP_NGRAM + 1):
        key = tuple(words[i : i + LOOP_NGRAM])
        counts[key] = counts.get(key, 0) + 1
        if counts[key] >= LOOP_MIN_REPEATS:
            return "loop"
    return None


# --- GPU memory telemetry ----------------------------------------------------

class GpuPeak(threading.Thread):
    """Track peak used memory of the server's GPU; never fails the run."""

    def __init__(self, interval: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_event = threading.Event()
        self.peak_mib = 0
        self.error: str | None = None

    def run(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
            handle = pynvml.nvmlDeviceGetHandleByIndex(int(visible) if visible.isdigit() else 0)
            while not self.stop_event.is_set():
                used = pynvml.nvmlDeviceGetMemoryInfo(handle).used // 2**20
                self.peak_mib = max(self.peak_mib, used)
                self.stop_event.wait(self.interval)
        except Exception as exc:
            self.error = repr(exc)


# --- SGLang server -----------------------------------------------------------

def resolve_model(model_dir: str, revision: str) -> str:
    if os.path.isdir(model_dir):
        return model_dir
    from huggingface_hub import snapshot_download

    # Works offline (HF_HUB_OFFLINE=1) when the pinned snapshot is in the cache.
    return snapshot_download(
        model_dir, revision=revision, ignore_patterns=["assets/*", "wheel/*", "*.pdf", "*.gif"]
    )


def server_env(args: argparse.Namespace) -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env.update(
        {
            "SGLANG_UOCR_EANABLE_DOC_LIMIT": "1",
            "SGLANG_UOCR_DOC_GUNDAM_PAGE_WINDOW": str(args.page_window),
            "SGLANG_UOCR_DOC_BASE_PAGE_WINDOW": str(args.page_window),
            "SGLANG_UOCR_MAX_PAGE_TOKENS": str(args.max_page_tokens),
            # The default 1024 MB sits outside the static pool; too much for 12 GB.
            "SGLANG_UOCR_DOC_PREFETCH_MAX_MB": str(args.prefetch_mb),
            # Baidu: the default 512 allows one ~462 MiB allocation and can OOM.
            "SGLANG_OPT_UOCR_SAM_REL_POS_BIAS_MB": "64",
            "SGLANG_UOCR_SHM_WRAP_MODEL_DATA": "1",
            "SGLANG_UOCR_SHM_WRAP_MIN_MB": "1",
            "SGLANG_VLM_CACHE_SIZE_MB": "0",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    try:
        shm_total = shutil.disk_usage("/dev/shm").total
    except OSError:
        shm_total = 0
    if shm_total < MIN_SHM_BYTES:
        # Docker and Kubernetes default to 64 MB. Pass tensors in the message instead.
        env["SGLANG_UOCR_SHM_WRAP_MODEL_DATA"] = "0"
        print(f"note: /dev/shm is {shm_total // 2**20} MB; shared-memory tensor transfer is off", flush=True)
    return env


def server_command(args: argparse.Namespace, model_path: str) -> list[str]:
    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", model_path,
        "--served-model-name", SERVED_MODEL_NAME,
        "--chat-template", "unlimited-ocr",
        "--tokenizer-backend", "fastokens",
        "--tokenizer-worker-num", "2",
        "--mem-fraction-static", str(args.mem_fraction),
        "--max-running-requests", str(args.max_running_requests),
        "--max-prefill-tokens", "2048",
        "--enable-custom-logit-processor",
        "--enable-streaming-session",
        "--allow-auto-truncate",
        "--disable-radix-cache",
        "--mm-preprocess-cache-size-mb", "0",
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    if not args.no_decode_cuda_graph:
        # v2 ships with decode graphs off; eager decode is about 7x slower on a 3060.
        cmd += ["--cuda-graph-backend-decode", "full", "--cuda-graph-max-bs-decode", str(args.max_running_requests)]
    return cmd


def wait_for_server(proc: subprocess.Popen, base_url: str, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"SGLang server exited early with code {proc.returncode}")
        try:
            if requests.get(f"{base_url}/v1/models", timeout=5).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    raise TimeoutError(f"Timed out waiting for SGLang server after {timeout} s")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


# --- requests ----------------------------------------------------------------

def image_part(path: str, quality: int) -> dict:
    from PIL import Image

    with Image.open(path) as image:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=quality)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def pdf_parts(pdf: str, dpi: int, quality: int) -> list[dict]:
    paths = pdf_to_images(pdf, dpi=dpi, max_page_pixels=configured_max_page_pixels())
    try:
        return [image_part(path, quality) for path in paths]
    finally:
        shutil.rmtree(os.path.dirname(paths[0]), ignore_errors=True)


def build_payload(args: argparse.Namespace, parts: list[dict], ngram_processor: str, mode: str) -> dict:
    n_pages = len(parts)
    return {
        "model": SERVED_MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": parts + [{"type": "text", "text": (PAGE_MARKER + "<image>") * n_pages + "Multi page parsing."}],
            }
        ],
        # Global output budget for the whole document; must be positive.
        "max_tokens": args.max_page_tokens * n_pages,
        "temperature": 0,
        "skip_special_tokens": False,
        "images_config": {"crop_mode": mode == "gundam"},
        "custom_logit_processor": ngram_processor,
        "custom_params": {
            "ngram_size": 35,
            "window_size": 1024 if n_pages > 1 else 128,
            "page_token_id": PAGE_TOKEN_ID,
            "eos_token_id": EOS_TOKEN_ID,
            "max_page_tokens": args.max_page_tokens,
        },
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def stream_request(base_url: str, payload: dict, timeout: int, progress: bool = False) -> dict:
    session = requests.Session()
    session.trust_env = False
    t0 = time.monotonic()
    chunks: list[str] = []
    markers = 0
    usage = None
    with session.post(
        f"{base_url}/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload),
        timeout=timeout,
        stream=True,
    ) as response:
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:2000]}")
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                delta = (choice.get("delta") or {}).get("content") or ""
                if not delta:
                    continue
                chunks.append(delta)
                if progress and PAGE_MARKER in delta:
                    markers += delta.count(PAGE_MARKER)
                    if markers % 10 == 0:
                        print(f"progress: {markers} pages at {time.monotonic() - t0:.0f} s", flush=True)
    return {"text": "".join(chunks), "elapsed_s": round(time.monotonic() - t0, 1), "usage": usage}


def retry_pages(args, base_url, parts, bodies, ngram_processor) -> list[dict]:
    """Parse each failed page alone and keep the result when it is better."""
    log = []
    for index, body in enumerate(bodies):
        reason = page_problem(body)
        if reason is None:
            continue
        entry = {"page": index + 1, "reason": reason, "mode": args.retry_mode}
        try:
            payload = build_payload(args, [parts[index]], ngram_processor, args.retry_mode)
            result = stream_request(base_url, payload, args.request_timeout)
            retried = split_pages(result["text"])
            new_body = retried[0] if retried else ""
            new_problem = page_problem(new_body)
            entry.update({"elapsed_s": result["elapsed_s"], "retry_problem": new_problem})
            # Keep the retry unless it is as bad as the first pass.
            entry["accepted"] = new_problem is None or (reason == "empty" and new_problem == "loop")
            if entry["accepted"]:
                bodies[index] = new_body
        except Exception as exc:
            entry.update({"error": repr(exc), "accepted": False})
        print(f"retry: {entry}", flush=True)
        log.append(entry)
    return log


# --- documents ---------------------------------------------------------------

def parse_pdf(args, base_url, ngram_processor, out_dir: Path) -> dict:
    stem = Path(args.pdf).stem
    t0 = time.monotonic()
    parts = pdf_parts(args.pdf, args.dpi, args.jpeg_quality)
    metrics: dict = {"input": args.pdf, "pages_sent": len(parts), "raster_s": round(time.monotonic() - t0, 1)}
    print(f"rasterized {len(parts)} pages", flush=True)

    payload = build_payload(args, parts, ngram_processor, args.image_mode)
    result = stream_request(base_url, payload, args.request_timeout, progress=True)
    del payload
    bodies = split_pages(result["text"])
    metrics.update({"first_pass_s": result["elapsed_s"], "usage": result["usage"], "pages_out": len(bodies)})
    metrics["first_pass_problems"] = {i + 1: p for i, b in enumerate(bodies) if (p := page_problem(b))}
    print(f"first pass: {len(bodies)}/{len(parts)} pages in {result['elapsed_s']} s, "
          f"problems {metrics['first_pass_problems']}", flush=True)

    t_retry = time.monotonic()
    if args.retry_mode != "off" and len(bodies) == len(parts):
        metrics["retries"] = retry_pages(args, base_url, parts, bodies, ngram_processor)
    metrics["retry_s"] = round(time.monotonic() - t_retry, 1)
    metrics["final_problems"] = {i + 1: p for i, b in enumerate(bodies) if (p := page_problem(b))}

    (out_dir / f"{stem}.v2.md").write_text("".join(PAGE_MARKER + b for b in bodies), encoding="utf-8")
    for i, body in enumerate(bodies, 1):
        (out_dir / f"{stem}_page_{i:04d}.md").write_text(body, encoding="utf-8")
    metrics["ok"] = len(bodies) == len(parts)
    return metrics


def parse_image_dir(args, base_url, ngram_processor, out_dir: Path) -> dict:
    root = Path(args.image_dir)
    images = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"No images found in {root}")
    metrics: dict = {"input": args.image_dir, "images": len(images), "pages": {}}
    for path in images:
        prefix = "__".join(path.relative_to(root).with_suffix("").parts)
        payload = build_payload(args, [image_part(str(path), args.jpeg_quality)], ngram_processor, args.image_mode)
        result = stream_request(base_url, payload, args.request_timeout)
        body = split_pages(result["text"])
        text = body[0] if body else ""
        (out_dir / f"{prefix}.md").write_text(text, encoding="utf-8")
        metrics["pages"][prefix] = {"elapsed_s": result["elapsed_s"], "problem": page_problem(text)}
        print(f"{path}: {result['elapsed_s']} s", flush=True)
    metrics["ok"] = True
    return metrics


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.server_log).parent.mkdir(parents=True, exist_ok=True)
    if args.concurrency != 1:
        print(f"note: --concurrency {args.concurrency} is ignored; v2 parses one document per request", flush=True)
    stem = Path(args.pdf).stem if args.pdf else Path(args.image_dir).name
    metrics_path = out_dir / f"{stem}.metrics.json"
    base_url = f"http://127.0.0.1:{args.port}"

    model_path = resolve_model(args.model_dir, args.model_revision)
    env = server_env(args)
    os.environ["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"]
    gpu = GpuPeak()
    gpu.start()
    t0 = time.monotonic()
    metrics: dict = {"model": model_path, "args": vars(args), "ok": False}
    with open(args.server_log, "w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            server_command(args, model_path), env=env, stdout=log_fh, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            wait_for_server(proc, base_url, args.server_timeout)
            metrics["server_ready_s"] = round(time.monotonic() - t0, 1)
            print(f"server ready in {metrics['server_ready_s']} s", flush=True)
            from sglang.srt.sampling.custom_logit_processor import DeepseekOCRNoRepeatNGramLogitProcessor

            ngram_processor = DeepseekOCRNoRepeatNGramLogitProcessor.to_str()
            if args.pdf:
                metrics.update(parse_pdf(args, base_url, ngram_processor, out_dir))
            else:
                metrics.update(parse_image_dir(args, base_url, ngram_processor, out_dir))
        except Exception as exc:
            metrics["error"] = repr(exc)
            print(f"ERROR: {exc!r} (server log: {args.server_log})", flush=True)
        finally:
            stop_server(proc)
            gpu.stop_event.set()
            gpu.join(timeout=5)
            metrics["total_s"] = round(time.monotonic() - t0, 1)
            metrics["gpu_peak_mib"] = gpu.peak_mib
            metrics["gpu_telemetry_error"] = gpu.error
            metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"done: ok={metrics['ok']} total {metrics['total_s']} s, final problems "
          f"{metrics.get('final_problems', {})}", flush=True)
    return 0 if metrics["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
