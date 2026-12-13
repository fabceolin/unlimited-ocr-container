"""Thin HTTP front-end for the unlimited-ocr batch Job.

POST a PDF to /v1/ocr; this creates a Kubernetes Job identical in shape to the
one templated by charts/unlimited-ocr/templates/job.yaml, waits for it to
finish, converts the grounding output to clean Markdown (reusing the same
converter the local `ocrpdf` wrapper uses), and returns it.

The converter reads both output formats: Unlimited-OCR-2 (one <stem>.v2.md per
document, with tables and paragraphs merged across page breaks) and v1 (one file
per page).
"""
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse, PlainTextResponse
from kubernetes import client, config

from grounding_to_markdown import read_output

NAMESPACE = os.environ.get("OCR_NAMESPACE", "default")
IMAGE = os.environ["OCR_IMAGE"]
RUNTIME_CLASS = os.environ.get("OCR_RUNTIME_CLASS", "")
GPU_COUNT = os.environ.get("OCR_GPU_COUNT", "")
GPU_RESOURCE_NAME = os.environ.get("OCR_GPU_RESOURCE_NAME", "nvidia.com/gpu")
# PriorityClass for Jobs that request GPUs (OCR-SVC-1); empty = cluster default.
PRIORITY_CLASS = os.environ.get("OCR_PRIORITY_CLASS", "")
HOST_DATA_DIR = os.environ["OCR_HOST_DATA_DIR"]
HOST_OUTPUTS_DIR = os.environ["OCR_HOST_OUTPUTS_DIR"]
HOST_LOG_DIR = os.environ["OCR_HOST_LOG_DIR"]
HOST_MODELS_DIR = os.environ["OCR_HOST_MODELS_DIR"]
DEFAULT_CONCURRENCY = os.environ.get("OCR_CONCURRENCY", "8")
DEFAULT_IMAGE_MODE = os.environ.get("OCR_IMAGE_MODE", "gundam")
MAX_PAGE_PIXELS = os.environ.get("OCR_MAX_PAGE_PIXELS", "25000000")
# Per-page output cap and pages per server window, passed to every GPU Job. A dense gazette page needs
# about 9300 tokens; the old cap of 5000 cut it in the middle of a word (2026-12-12). Change the two
# together: 2 pages of 12000 tokens fit the KV pool of an RTX 3060 (31264 tokens), 3 pages do not.
MAX_PAGE_TOKENS = os.environ.get("OCR_MAX_PAGE_TOKENS", "12000")
PAGE_WINDOW = os.environ.get("OCR_PAGE_WINDOW", "2")
# Keep the job on the model snapshot already in the /models cache. Without this, every job asks the
# Hugging Face hub for baidu/Unlimited-OCR "main"; on 2026-10-14 upstream commit 8249d20b renamed
# model_type to "unlimited_ocr", which the SGLang build pinned in the image does not know, so every job
# failed asking for trust_remote_code. Offline, the job resolves "main" through refs/main in the cache.
HF_HUB_OFFLINE = os.environ.get("OCR_HF_HUB_OFFLINE", "1")
JOB_TTL_SECONDS = int(os.environ.get("OCR_JOB_TTL_SECONDS", "600"))
JOB_ACTIVE_DEADLINE = int(os.environ.get("OCR_JOB_ACTIVE_DEADLINE", "1800"))
# The Job deadline grows with the page count: base + per_page * pages, never below
# OCR_JOB_ACTIVE_DEADLINE and never above the max. Measured on one RTX 3060: a plain page
# takes ~8 s (2026-11-14), but 47 dense gazette pages with every loop retry took 2825 s, ~60 s per
# page (2026-12-12). A shorter deadline makes the runner skip retries, and loop pages stay cut.
JOB_DEADLINE_BASE_S = int(os.environ.get("OCR_JOB_DEADLINE_BASE_S", "600"))
JOB_DEADLINE_PER_PAGE_S = int(os.environ.get("OCR_JOB_DEADLINE_PER_PAGE_S", "60"))
JOB_DEADLINE_MAX_S = int(os.environ.get("OCR_JOB_DEADLINE_MAX_S", "14400"))
# SGLang passes image tensors through /dev/shm; the pod default is 64 MB.
SHM_SIZE = os.environ.get("OCR_SHM_SIZE", "8Gi")
POLL_TIMEOUT_SECONDS = int(os.environ.get("OCR_POLL_TIMEOUT_SECONDS", "900"))
API_KEY = os.environ.get("OCR_API_KEY", "")
# OCR-SVC-2 (docs/spec-ocr-failure-reason-v1.md). /v1/health lists these, so a caller can refuse an
# image that does not name why a Job failed.
CAPABILITIES = ["ocr-failure-reason/v1"]
# The host log dir, mounted read-only into the API pod. gpu_infer.py opens the SGLang server log as soon
# as the worker container starts, so the file is proof that the Job ran even after its pod is gone.
LOG_DIR = Path(os.environ.get("OCR_API_LOG_DIR", "/log"))

DATA_DIR = Path("/data")
OUTPUTS_DIR = Path("/outputs")

config.load_incluster_config()
batch_v1 = client.BatchV1Api()
core_v1 = client.CoreV1Api()

app = FastAPI(title="unlimited-ocr-api")


class JobFailed(Exception):
    pass


class JobTimeout(Exception):
    pass


def check_api_key(x_api_key: Optional[str]):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


def count_pdf_pages(path: Path) -> Optional[int]:
    """Page count of an uploaded PDF, or None when pypdf cannot read it."""
    try:
        from pypdf import PdfReader

        return len(PdfReader(str(path)).pages)
    except Exception:
        return None


def job_deadline(pages: Optional[int]) -> int:
    if not pages:
        return JOB_ACTIVE_DEADLINE
    scaled = JOB_DEADLINE_BASE_S + JOB_DEADLINE_PER_PAGE_S * pages
    return min(max(JOB_ACTIVE_DEADLINE, scaled), max(JOB_ACTIVE_DEADLINE, JOB_DEADLINE_MAX_S))


def build_job(request_id: str, image_mode: str, concurrency: int, pages: Optional[int] = None):
    args = [
        "--pdf", f"/data/api-{request_id}/input.pdf",
        "--output_dir", f"/workspace/outputs/api-{request_id}",
        "--image_mode", image_mode,
    ]
    if RUNTIME_CLASS:
        args += [
            "--concurrency", str(concurrency),
            "--gpu", "0",
            "--server_log", f"/workspace/log/sglang-api-{request_id}.log",
            "--max_page_tokens", MAX_PAGE_TOKENS,
            "--page_window", PAGE_WINDOW,
            # The runner starts no retry that would pass the deadline: a killed Job loses the document.
            "--deadline_s", str(job_deadline(pages)),
        ]

    container = client.V1Container(
        name="unlimited-ocr",
        image=IMAGE,
        image_pull_policy="IfNotPresent",
        args=args,
        env=[
            client.V1EnvVar(name="OCR_MAX_PAGE_PIXELS", value=MAX_PAGE_PIXELS),
            client.V1EnvVar(name="HF_HUB_OFFLINE", value=HF_HUB_OFFLINE),
        ],
        volume_mounts=[
            client.V1VolumeMount(name="data", mount_path="/data", read_only=True),
            client.V1VolumeMount(name="outputs", mount_path="/workspace/outputs"),
            client.V1VolumeMount(name="log", mount_path="/workspace/log"),
            client.V1VolumeMount(name="models", mount_path="/models"),
            client.V1VolumeMount(name="dshm", mount_path="/dev/shm"),
        ],
    )
    if RUNTIME_CLASS and GPU_COUNT:
        container.resources = client.V1ResourceRequirements(
            limits={GPU_RESOURCE_NAME: GPU_COUNT}
        )

    requests_gpu = bool(RUNTIME_CLASS and GPU_COUNT)
    pod_spec = client.V1PodSpec(
        restart_policy="Never",
        runtime_class_name=RUNTIME_CLASS or None,
        # Only GPU Jobs carry the opportunistic class; a CPU-only Job needs none.
        priority_class_name=(PRIORITY_CLASS or None) if requests_gpu else None,
        # OCR-SVC-1: a cancelled or preempted OCR pod must free its GPU at once.
        termination_grace_period_seconds=0,
        containers=[container],
        volumes=[
            client.V1Volume(
                name="data",
                host_path=client.V1HostPathVolumeSource(path=HOST_DATA_DIR, type="Directory"),
            ),
            client.V1Volume(
                name="outputs",
                host_path=client.V1HostPathVolumeSource(path=HOST_OUTPUTS_DIR, type="DirectoryOrCreate"),
            ),
            client.V1Volume(
                name="log",
                host_path=client.V1HostPathVolumeSource(path=HOST_LOG_DIR, type="DirectoryOrCreate"),
            ),
            client.V1Volume(
                name="models",
                host_path=client.V1HostPathVolumeSource(path=HOST_MODELS_DIR, type="DirectoryOrCreate"),
            ),
            client.V1Volume(
                name="dshm",
                empty_dir=client.V1EmptyDirVolumeSource(medium="Memory", size_limit=SHM_SIZE),
            ),
        ],
    )
    job_name = f"ocr-api-{request_id}"
    job = client.V1Job(
        metadata=client.V1ObjectMeta(
            name=job_name,
            labels={"app.kubernetes.io/name": "unlimited-ocr-api-job"},
        ),
        spec=client.V1JobSpec(
            backoff_limit=0,
            # OCR-SVC-2: a preempted or evicted pod fails the Job with reason PodFailurePolicy, not
            # BackoffLimitExceeded, so the poll can tell a preemption from a broken PDF.
            pod_failure_policy=client.V1PodFailurePolicy(
                rules=[
                    client.V1PodFailurePolicyRule(
                        action="FailJob",
                        on_pod_conditions=[
                            client.V1PodFailurePolicyOnPodConditionsPattern(
                                type="DisruptionTarget", status="True"
                            )
                        ],
                    )
                ]
            ),
            ttl_seconds_after_finished=JOB_TTL_SECONDS,
            active_deadline_seconds=job_deadline(pages),
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(
                    labels={"app.kubernetes.io/name": "unlimited-ocr-api-job"}
                ),
                spec=pod_spec,
            ),
        ),
    )
    return job, job_name


def wait_for_job(job_name: str, timeout: int = POLL_TIMEOUT_SECONDS, interval: float = 2.0):
    start = time.time()
    while time.time() - start < timeout:
        status = batch_v1.read_namespaced_job_status(name=job_name, namespace=NAMESPACE).status
        if status.succeeded:
            return
        if status.failed:
            raise JobFailed(f"job {job_name} failed")
        time.sleep(interval)
    raise JobTimeout(f"job {job_name} timed out after {timeout}s")


def cleanup_job(job_name: str):
    try:
        batch_v1.delete_namespaced_job(
            name=job_name,
            namespace=NAMESPACE,
            body=client.V1DeleteOptions(propagation_policy="Background"),
        )
    except client.exceptions.ApiException:
        pass


def job_paths(request_id: str):
    return DATA_DIR / f"api-{request_id}", OUTPUTS_DIR / f"api-{request_id}"


def job_phase(job_name: str) -> str:
    """"queued" until the Job's Pod is actually Running -- distinguishes
    waiting on a free GPU (Pending) from doing real work (Running), since
    Job status alone (.status.active) doesn't tell them apart."""
    pods = core_v1.list_namespaced_pod(namespace=NAMESPACE, label_selector=f"job-name={job_name}").items
    return "running" if any(p.status.phase == "Running" for p in pods) else "queued"


def _pod_started(pod) -> bool:
    if pod.status.phase in ("Running", "Succeeded"):
        return True
    for cs in pod.status.container_statuses or []:
        state = cs.state
        if state is None:
            continue
        if state.running is not None:
            return True
        if state.terminated is not None and state.terminated.started_at is not None:
            return True
    return False


def _pod_disrupted(pod) -> bool:
    return any(
        c.type == "DisruptionTarget" and c.status == "True" for c in (pod.status.conditions or [])
    )


def job_failure(job_name: str, status) -> dict:
    """Why a failed Job failed (OCR-SVC-2): a closed `reason` and whether the OCR container ran.

    reason: "preempted" (the pod had condition DisruptionTarget: scheduler preemption or eviction),
    "deadline_exceeded" (activeDeadlineSeconds), or "error" (any other failure).
    ran: True when the worker container started, read from the pods or, when the pods are gone,
    from the SGLang server log that the worker opens at start."""
    failed = next(
        (c for c in (status.conditions or []) if c.type == "Failed" and c.status == "True"), None
    )
    why = failed.reason if failed is not None else ""
    pods = core_v1.list_namespaced_pod(namespace=NAMESPACE, label_selector=f"job-name={job_name}").items
    if why == "PodFailurePolicy" or any(_pod_disrupted(p) for p in pods):
        reason = "preempted"
    elif why == "DeadlineExceeded":
        reason = "deadline_exceeded"
    else:
        reason = "error"
    request_id = job_name.removeprefix("ocr-api-")
    ran = any(_pod_started(p) for p in pods) or (LOG_DIR / f"sglang-api-{request_id}.log").exists()
    return {"reason": reason, "ran": ran}


def failed_response(request_id: str, job_name: str, status) -> JSONResponse:
    body = {
        "request_id": request_id,
        "status": "failed",
        "detail": f"OCR job failed: {job_name} (inspect: kubectl logs -n {NAMESPACE} job/{job_name})",
        **job_failure(job_name, status),
    }
    return JSONResponse(body, status_code=502, headers={"X-Request-Id": request_id})


def submit_job(file: UploadFile, image_mode: str, concurrency: int):
    """Validate + persist the upload and create the K8s Job. Returns (request_id, job_name, in_dir, out_dir)."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "only .pdf uploads are supported")

    request_id = uuid.uuid4().hex[:12]
    in_dir, out_dir = job_paths(request_id)
    in_dir.mkdir(parents=True, exist_ok=True)

    try:
        with (in_dir / "input.pdf").open("wb") as f:
            shutil.copyfileobj(file.file, f)

        pages = count_pdf_pages(in_dir / "input.pdf")
        job_manifest, job_name = build_job(request_id, image_mode, concurrency, pages)
        batch_v1.create_namespaced_job(namespace=NAMESPACE, body=job_manifest)
    except Exception:
        shutil.rmtree(in_dir, ignore_errors=True)
        raise

    return request_id, job_name, in_dir, out_dir


def read_result(out_dir: Path, raw: bool) -> str:
    try:
        return read_output(out_dir, raw=raw, gfm=True)
    except FileNotFoundError:
        raise HTTPException(500, "job completed but produced no output")


@app.get("/v1/health")
def health():
    return {"status": "ok", "capabilities": CAPABILITIES}


@app.post("/v1/ocr")
def ocr(
    file: UploadFile = File(...),
    image_mode: str = Query(DEFAULT_IMAGE_MODE, pattern="^(gundam|base)$"),
    concurrency: int = Query(int(DEFAULT_CONCURRENCY), ge=1, le=32),
    raw: bool = Query(False, description="return raw grounding output instead of cleaned GFM markdown"),
    x_api_key: Optional[str] = Header(default=None),
):
    """Synchronous: blocks until the OCR job finishes and returns the Markdown.
    Simple, but a large PDF can outlast intermediary timeouts (e.g. Cloudflare's
    fixed ~100s edge timeout) even though the job keeps running server-side.
    Prefer /v1/ocr/async for anything that might take more than a minute or two.
    On failure -- job failure, timeout, or success with no output -- the Job and
    its data are left in place (until OCR_JOB_TTL_SECONDS) instead of being wiped,
    so `kubectl logs job/<name>` stays inspectable."""
    check_api_key(x_api_key)
    request_id, job_name, in_dir, out_dir = submit_job(file, image_mode, concurrency)

    try:
        wait_for_job(job_name)
    except JobFailed:
        status = batch_v1.read_namespaced_job_status(name=job_name, namespace=NAMESPACE).status
        return failed_response(request_id, job_name, status)
    except JobTimeout as e:
        raise HTTPException(504, str(e))

    text = read_result(out_dir, raw)  # raises 500 without touching the Job/dirs if empty
    cleanup_job(job_name)
    shutil.rmtree(in_dir, ignore_errors=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    return PlainTextResponse(
        text, media_type="text/markdown", headers={"X-Request-Id": request_id}
    )


@app.post("/v1/ocr/async", status_code=202)
def ocr_async_submit(
    file: UploadFile = File(...),
    image_mode: str = Query(DEFAULT_IMAGE_MODE, pattern="^(gundam|base)$"),
    concurrency: int = Query(int(DEFAULT_CONCURRENCY), ge=1, le=32),
    x_api_key: Optional[str] = Header(default=None),
):
    """Asynchronous: creates the Job and returns immediately with a request_id.
    Poll GET /v1/ocr/async/{request_id} for the result -- avoids any client- or
    proxy-side timeout on the upload connection since it never waits on the job."""
    check_api_key(x_api_key)
    request_id, _job_name, _in_dir, _out_dir = submit_job(file, image_mode, concurrency)
    return JSONResponse(
        {"request_id": request_id, "status": "queued", "result_url": f"/v1/ocr/async/{request_id}"},
        status_code=202,
        headers={"X-Request-Id": request_id},
    )


@app.get("/v1/ocr/async/{request_id}")
def ocr_async_result(
    request_id: str = PathParam(..., pattern="^[0-9a-f]{12}$"),
    raw: bool = Query(False, description="return raw grounding output instead of cleaned GFM markdown"),
    x_api_key: Optional[str] = Header(default=None),
):
    """Poll for the result of a job submitted via POST /v1/ocr/async.
    202 {"status": "queued"} while waiting on a free GPU, 202 {"status": "running"}
    once actually processing, 200 with the Markdown once it's done, 502 if the
    job failed (OCR-SVC-2: JSON with `reason` and `ran`), 404 for an unknown request_id. Only a successful read cleans
    up the Job and its data (consumed on read); a failure -- either the Job
    itself failing, or it succeeding but producing no output -- leaves both in
    place so `kubectl logs job/<name>` and the raw output dir stay inspectable
    until the Job's own TTL (OCR_JOB_TTL_SECONDS) sweeps them."""
    check_api_key(x_api_key)
    job_name = f"ocr-api-{request_id}"
    in_dir, out_dir = job_paths(request_id)

    try:
        status = batch_v1.read_namespaced_job_status(name=job_name, namespace=NAMESPACE).status
    except client.exceptions.ApiException as e:
        if e.status == 404:
            raise HTTPException(404, f"unknown request_id: {request_id}")
        raise

    if status.succeeded:
        text = read_result(out_dir, raw)  # raises 500 without touching the Job/dirs if empty
        cleanup_job(job_name)
        shutil.rmtree(in_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        return PlainTextResponse(
            text, media_type="text/markdown", headers={"X-Request-Id": request_id}
        )

    if status.failed:
        return failed_response(request_id, job_name, status)

    return JSONResponse({"request_id": request_id, "status": job_phase(job_name)}, status_code=202)
