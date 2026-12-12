#!/usr/bin/env python3
"""Check the patched periodic-tail stop of the SGLang logit processor, on the CPU.

The image build runs this script after scripts/patch_sglang.py and fails when the
processor does not behave as patched: a periodic tail turns the page while the window
has pages left, and stops the request on the last page.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import torch
from sglang.srt.sampling.custom_logit_processor import DeepseekOCRNoRepeatNGramLogitProcessor

PAGE, EOS, VOCAB = 128827, 1, 129280
LOOP = [5001, 5002] * 30
PARAMS = {
    "ngram_size": 35,
    "window_size": 1024,
    "page_token_id": PAGE,
    "eos_token_id": EOS,
    "max_page_tokens": 12000,
    "rep_min_pattern_size": 1,
    "rep_max_pattern_size": 64,
    "rep_min_count": 30,
}


def forced_token(pages: int, output: list[int]) -> int | None:
    """Run the processor once; return the only allowed token, or None when the row is free."""
    req = SimpleNamespace(origin_input_ids=[9, PAGE, 9] * pages, output_ids=list(output))
    logits = torch.zeros(1, VOCAB)
    DeepseekOCRNoRepeatNGramLogitProcessor()(logits, [{**PARAMS, "__req__": req}])
    allowed = torch.isfinite(logits[0]).nonzero().flatten().tolist()
    return allowed[0] if len(allowed) == 1 else None


def main() -> int:
    cases = [
        ("loop on page 1 of 2 turns the page", forced_token(2, [PAGE, 7] + LOOP), PAGE),
        ("loop on the last page stops", forced_token(2, [PAGE, 7, PAGE, 8] + LOOP), EOS),
        ("loop in a one-page request stops", forced_token(1, [PAGE, 7] + LOOP), EOS),
        ("text without a loop is left alone", forced_token(2, [PAGE] + list(range(6000, 6060))), None),
    ]
    failed = [(name, got, want) for name, got, want in cases if got != want]
    for name, got, want in failed:
        print(f"check_patched_sglang: {name}: got {got}, want {want}", file=sys.stderr)
    if not failed:
        print(f"check_patched_sglang: {len(cases)} cases pass")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
