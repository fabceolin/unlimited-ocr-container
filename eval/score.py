#!/usr/bin/env python3
"""Score OCR output against the PDF text layer, page by page.

Reference: `pdftotext -layout` output, pages split on form feed (\\f).
Candidates (one or more):
  --v2 LABEL=FILE.md   Unlimited-OCR-2 output (<stem>.v2.md), pages split on <PAGE>
  --v1 LABEL=DIR       Unlimited-OCR v1 per-page files (*_page_NNNN.md)

Metrics, on normalized word tokens (NFKC, lower case, \\w+):
  recall     share of reference words that the OCR produced (multiset match)
  precision  share of OCR words that are in the reference
  seq        difflib ratio of the two word sequences (order-aware, 0..1)
  loops      pages where one 8-word sequence repeats more than 5 times

Pages with no text layer (scans, images) have no reference and are skipped.
The text layer is ground truth for words only, not for table structure.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import html
import json
import os
import re
import unicodedata
from collections import Counter

DET_RE = re.compile(r"<\|det\|>.*?<\|/det\|>", re.S)  # v1: <|det|>label [x1, y1, x2, y2]<|/det|>
# v2: <BLOCK>label[x1, y1, x2, y2]<FORK> and <BLOCK>title<LEVEL1>[x1, y1, x2, y2]<FORK>
BLOCK_RE = re.compile(r"<BLOCK>\s*[a-z_]+(?:<LEVEL\d+>)?\s*\[[\d,\s]+\]\s*<FORK>")
SPECIAL_RE = re.compile(r"<\|[^|]*\|>")
TAG_RE = re.compile(r"<[^>]+>")
WORD_RE = re.compile(r"\w+", re.U)
PAGE_MARKER = "<PAGE>"


def words(text: str) -> list[str]:
    text = DET_RE.sub(" ", text)
    text = BLOCK_RE.sub(" ", text)
    text = SPECIAL_RE.sub(" ", text)
    text = TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text).lower()
    return WORD_RE.findall(text)


def load_reference(path: str) -> list[str]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        pages = fh.read().split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    return pages


def load_v2(path: str) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    head, *bodies = text.split(PAGE_MARKER)
    return bodies if not head.strip() else [head, *bodies]


def load_v1(directory: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(directory, "*_page_*.md")))
    out = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            out.append(fh.read())
    return out


def max_ngram_repeat(tokens: list[str], n: int = 8) -> int:
    if len(tokens) < n:
        return 0
    counts = Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    return max(counts.values())


def score(ref_pages: list[str], ocr_pages: list[str]) -> dict:
    per_page = []
    tot_ref = tot_ocr = tot_hit_r = tot_hit_p = 0
    doc_ref: Counter = Counter()
    doc_ocr: Counter = Counter()
    for i, ref_text in enumerate(ref_pages):
        ref = words(ref_text)
        ocr = words(ocr_pages[i]) if i < len(ocr_pages) else []
        doc_ref.update(ref)
        doc_ocr.update(ocr)
        if not ref:
            per_page.append({"page": i + 1, "ref_words": 0, "ocr_words": len(ocr), "skipped": True})
            continue
        rc, oc = Counter(ref), Counter(ocr)
        hit = sum((rc & oc).values())
        tot_ref += len(ref)
        tot_ocr += len(ocr)
        tot_hit_r += hit
        tot_hit_p += hit
        seq = difflib.SequenceMatcher(None, ref, ocr, autojunk=False).ratio() if ocr else 0.0
        per_page.append(
            {
                "page": i + 1,
                "ref_words": len(ref),
                "ocr_words": len(ocr),
                "recall": round(hit / len(ref), 4),
                "precision": round(hit / len(ocr), 4) if ocr else 0.0,
                "seq": round(seq, 4),
                "max_8gram_repeat": max_ngram_repeat(ocr),
            }
        )
    scored = [p for p in per_page if not p.get("skipped")]
    doc_hit = sum((doc_ref & doc_ocr).values())
    return {
        "pages_ref": len(ref_pages),
        "pages_ocr": len(ocr_pages),
        "pages_scored": len(scored),
        "pages_no_text_layer": len(per_page) - len(scored),
        "recall_micro": round(tot_hit_r / tot_ref, 4) if tot_ref else None,
        "precision_micro": round(tot_hit_p / tot_ocr, 4) if tot_ocr else None,
        "seq_mean": round(sum(p["seq"] for p in scored) / len(scored), 4) if scored else None,
        "doc_bag_recall": round(doc_hit / sum(doc_ref.values()), 4) if doc_ref else None,
        "doc_bag_precision": round(doc_hit / sum(doc_ocr.values()), 4) if doc_ocr else None,
        "pages_recall_lt_0_9": [p["page"] for p in scored if p["recall"] < 0.9],
        "pages_recall_lt_0_5": [p["page"] for p in scored if p["recall"] < 0.5],
        "pages_with_loops": [p["page"] for p in scored if p["max_8gram_repeat"] > 5],
        "per_page": per_page,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="pdftotext -layout output with form feeds")
    ap.add_argument("--v1", action="append", default=[], metavar="LABEL=DIR")
    ap.add_argument("--v2", action="append", default=[], metavar="LABEL=FILE")
    ap.add_argument("--json", help="Write the full result here")
    ap.add_argument("--pages", type=int, default=0, help="Score only the first N pages; 0 = all.")
    args = ap.parse_args()

    ref_pages = load_reference(args.ref)
    if args.pages > 0:
        ref_pages = ref_pages[: args.pages]
    results = {}
    for spec in args.v1:
        label, path = spec.split("=", 1)
        results[label] = score(ref_pages, load_v1(path))
    for spec in args.v2:
        label, path = spec.split("=", 1)
        results[label] = score(ref_pages, load_v2(path))

    cols = ["pages_ocr", "recall_micro", "precision_micro", "seq_mean", "doc_bag_recall"]
    print(f"{'candidate':<22}" + "".join(f"{c:>17}" for c in cols) + "   recall<0.9  recall<0.5  loops")
    for label, r in results.items():
        print(
            f"{label:<22}"
            + "".join(f"{str(r[c]):>17}" for c in cols)
            + f"   {len(r['pages_recall_lt_0_9']):>10}  {len(r['pages_recall_lt_0_5']):>10}  {len(r['pages_with_loops']):>5}"
        )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
