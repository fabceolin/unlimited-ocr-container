#!/usr/bin/env python3
"""Patch the Unlimited-OCR-2 SGLang wheel.

1. Memory, for 12 GB GPUs. UnlimitedOCRV2ForCausalLM.__init__ calls the v1 parent
constructor, which builds a full v1 language tower on the GPU, and only then builds
the v2 tower. Both towers (~5.9 GB each) and the vision encoders are alive at the
same time, which does not fit in an RTX 3060 (12 GB): model construction fails with
CUDA OOM before any weight loads. Deleting the v1 tower first keeps one tower alive.

`del` alone is not enough. Each SGLang weight stores `weight_loader=self.weight_loader`,
a bound method that points back to its layer, so every layer is in a reference
cycle and only Python's cycle collector frees it. Whether that collector runs
before the v2 tower fills the GPU is a matter of timing: five test runs passed
and the first production run failed (2026-11-14). `gc.collect()` frees the v1
tower every time. Reported upstream: https://github.com/baidu/Unlimited-OCR/issues/116.
Drop this patch when a new wheel builds the v2 tower without the v1 one.

2. Periodic-tail stop. The logit processor can stop a tail that repeats one unit
(opt-in `rep_*` params), but it forces EOS, which ends the whole window: on a 2-page
window a loop on page 1 also loses page 2. The patch ends the page the way the
per-page cap does: it turns the page while the window has pages left and stops on the
last one. The n-gram ban does not stop a loop, it only shifts its phase
(https://github.com/baidu/Unlimited-OCR/issues/55); without the stop, a loop runs to
the page cap, 62 s per page on an RTX 3060 (2026-12-12).

Each anchor must occur exactly once, so a new wheel cannot be patched silently in the
wrong place. scripts/check_patched_sglang.py checks the patched stop in the build.
"""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path
from typing import NamedTuple


class Patch(NamedTuple):
    target: str  # path relative to the sglang package
    anchor: str
    replacement: str


MODEL = "srt/models/unlimited_ocr_v2.py"
PROCESSOR = "srt/sampling/custom_logit_processor.py"

PATCHES = [
    Patch(
        MODEL,
        "        text_config.sparse_attention_config = config.sparse_attention_config\n"
        "        self.model = UnlimitedOCRV2LanguageModel(\n",
        "        text_config.sparse_attention_config = config.sparse_attention_config\n"
        "        # Patched by unlimited-ocr-container: free the v1 tower built by the parent\n"
        "        # before building the v2 tower, so peak GPU memory holds one tower, not two.\n"
        "        # del alone leaves the tower to the cycle collector (weights point back to\n"
        "        # their layers through weight_loader), so collect now.\n"
        "        del self.model\n"
        "        import gc\n"
        "        gc.collect()\n"
        "        self.model = UnlimitedOCRV2LanguageModel(\n",
    ),
    Patch(
        PROCESSOR,
        "                and _tail_has_repeat(req.output_ids, rep_min, rep_max, rep_min_count)\n"
        "            ):\n"
        "                forced_rows.append(batch_idx)\n"
        "                forced_cols.append(eos_id)\n"
        "                continue\n",
        "                and _tail_has_repeat(req.output_ids, rep_min, rep_max, rep_min_count)\n"
        "            ):\n"
        "                # Patched by unlimited-ocr-container: end the page, not the window.\n"
        "                forced_rows.append(batch_idx)\n"
        "                forced_cols.append(_uocr_periodic_stop(req, params, eos_id, logits.shape[-1]))\n"
        "                continue\n",
    ),
    Patch(
        PROCESSOR,
        "# Adapted from DeepSeek's implementation: ",
        "def _uocr_periodic_stop(req, params, eos_id: int, vocab_size: int) -> int:\n"
        '    """Patched by unlimited-ocr-container: the token that ends a periodic tail.\n'
        "\n"
        "    The page guard decides as if the page had reached its cap: ``<PAGE>`` while the\n"
        "    window has pages left, EOS on the last page. EOS when the request has no page.\n"
        '    """\n'
        "    try:\n"
        "        page_token_id = int(params.get(\"page_token_id\"))\n"
        "        lookahead = int(params.get(KEY_LOOKAHEAD) or 0)\n"
        "    except (TypeError, ValueError):\n"
        "        return eos_id\n"
        "    if not 0 <= page_token_id < vocab_size:\n"
        "        return eos_id\n"
        "    action = _page_guard(\n"
        "        req, page_token_id, 1, eos_id,\n"
        "        stop_only=bool(params.get(\"page_stop_only\")), lookahead=lookahead,\n"
        "    )\n"
        "    if action is None or action[0] is None:\n"
        "        return eos_id\n"
        "    return action[0]\n"
        "\n"
        "\n"
        "# Adapted from DeepSeek's implementation: ",
    ),
]


def apply(patch: Patch, source: str) -> str:
    """Return source with the anchor replaced; ValueError unless the anchor occurs once."""
    count = source.count(patch.anchor)
    if count != 1:
        raise ValueError(f"anchor found {count} times in {patch.target}; expected 1")
    return source.replace(patch.anchor, patch.replacement)


def main() -> int:
    import sglang

    root = Path(sglang.__file__).parent
    for target in dict.fromkeys(p.target for p in PATCHES):
        path = root / target
        source = path.read_text(encoding="utf-8")
        try:
            for patch in (p for p in PATCHES if p.target == target):
                source = apply(patch, source)
        except ValueError as exc:
            print(f"patch_sglang: {exc}", file=sys.stderr)
            return 1
        path.write_text(source, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        print(f"patch_sglang: patched {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
