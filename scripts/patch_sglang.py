#!/usr/bin/env python3
"""Patch the Unlimited-OCR-2 SGLang wheel for 12 GB GPUs.

UnlimitedOCRV2ForCausalLM.__init__ calls the v1 parent constructor, which
builds a full v1 language tower on the GPU, and only then builds the v2 tower.
Both towers (~5.9 GB each) and the vision encoders are alive at the same time,
which does not fit in an RTX 3060 (12 GB): model construction fails with CUDA
OOM before any weight loads. Deleting the v1 tower first keeps one tower alive.

`del` alone is not enough. Each SGLang weight stores `weight_loader=self.weight_loader`,
a bound method that points back to its layer, so every layer is in a reference
cycle and only Python's cycle collector frees it. Whether that collector runs
before the v2 tower fills the GPU is a matter of timing: five test runs passed
and the first production run failed (2026-11-14). `gc.collect()` frees the v1
tower every time.

The script fails when the anchor text is not found exactly once, so a new wheel
cannot be patched silently in the wrong place.

Reported upstream: https://github.com/baidu/Unlimited-OCR/issues/116. Drop this
patch when a new wheel builds the v2 tower without the v1 one.
"""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

import sglang

TARGET = Path(sglang.__file__).parent / "srt" / "models" / "unlimited_ocr_v2.py"
ANCHOR = (
    "        text_config.sparse_attention_config = config.sparse_attention_config\n"
    "        self.model = UnlimitedOCRV2LanguageModel(\n"
)
REPLACEMENT = (
    "        text_config.sparse_attention_config = config.sparse_attention_config\n"
    "        # Patched by unlimited-ocr-container: free the v1 tower built by the parent\n"
    "        # before building the v2 tower, so peak GPU memory holds one tower, not two.\n"
    "        # del alone leaves the tower to the cycle collector (weights point back to\n"
    "        # their layers through weight_loader), so collect now.\n"
    "        del self.model\n"
    "        import gc\n"
    "        gc.collect()\n"
    "        self.model = UnlimitedOCRV2LanguageModel(\n"
)


def main() -> int:
    source = TARGET.read_text(encoding="utf-8")
    count = source.count(ANCHOR)
    if count != 1:
        print(f"patch_sglang: anchor found {count} times in {TARGET}; expected 1", file=sys.stderr)
        return 1
    TARGET.write_text(source.replace(ANCHOR, REPLACEMENT), encoding="utf-8")
    py_compile.compile(str(TARGET), doraise=True)
    print(f"patch_sglang: patched {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
