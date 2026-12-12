# OCR evaluation

`score.py` scores OCR output against a PDF's text layer, page by page. Use it
to compare model versions or settings on real documents before a change ships.

## Method

1. Make the reference: `pdftotext -layout doc.pdf doc.txt`. Pages are split on
   form feeds. Use PDFs whose text layer is sound; scanned PDFs have none.
2. OCR the PDF with each candidate. Keep the raw output: the per-page files
   (`*_page_NNNN.md`) for v1, the `<stem>.v2.md` document for v2.
3. Score:

   ```bash
   python eval/score.py --ref doc.txt \
     --v1 v1=outputs-v1/ \
     --v2 v2=outputs-v2/doc.v2.md \
     --json scores.json
   ```

Metrics use normalized words (NFKC, lower case, `\w+`), with layout tags and
bounding boxes removed:

- **recall**: share of reference words that the OCR produced (multiset match).
- **precision**: share of OCR words that are in the reference.
- **seq**: order-aware similarity of the two word sequences (0 to 1).
- **loops**: pages where one 8-word sequence repeats more than 5 times.

The text layer is ground truth for words only, not for table structure. It is a
weak reference on screenshot pages, on drawings, and where the PDF maps glyphs
wrongly (for example `do po` for `do tipo`).

## Results that chose Unlimited-OCR-2 (2026-11-14)

One RTX 3060 12 GB. v1 is the production service before the change (base mode,
one page per request). v2 is `scripts/gpu_infer.py` with its defaults (gundam,
3-page windows, page retry).

| Edital | Version | OCR time | Recall | Precision | Word order |
|---|---|---|---|---|---|
| real-saude-ciruspar (98 p.) | v1 | 16 min 18 s | 0.970 | 0.896 | 0.873 |
| | v2 | 13 min 15 s | 0.993 | 0.916 | 0.898 |
| real-infra-tcero (86 p.) | v1 | 15 min 12 s | 0.866 | 0.899 | 0.907 |
| | v2 | 12 min 21 s | 0.874 | 0.948 | 0.916 |

Both editais are in `~/src/licityeasy/v0/tests/editais-reais/`, with their
reference `.txt` files. Pages 55 to 57 of real-infra-tcero are A0 drawings that
neither version reads; without them recall is 0.950 (v1) and 0.955 (v2).

Findings that shaped the runner defaults:

- Baidu's SGLang build runs out of memory on 12 GB while it builds the model;
  `scripts/patch_sglang.py` fixes it.
- Decode CUDA graphs are off by default in v2; with them on, v2 is 7 times
  faster and the text is unchanged.
- A page that loops until the page cap makes the next page come out empty. The
  runner parses such pages again one by one; a retried page loses its link to
  the previous page.

## Results that raised the page cap to 12000 tokens (2026-12-12)

One RTX 3060 12 GB, image `unlimited-ocr-gpu:5d0a110`. The old settings are a cap of 5000 tokens per page and
3-page windows; the new settings are 12000 tokens and 2-page windows. Two 12000-token pages fit the KV pool of
31264 tokens; three do not.

Gazette pages from the Jornal Minas Gerais. Each page was rasterized at 200 dpi, as `pdf_parts` does, and sent
with `--image_dir`, one page per request:

| Set | Cap 5000 | Cap 12000 |
|---|---|---|
| 15 dense pages with a text layer: median recall | 0.387 | 0.461 (no page lower) |
| Same 15 pages: pages that end in a loop | 4 | 10 |
| 32 scanned pages: words without the loop tail | 52,594 | 86,651 |
| Time of a page that runs to the cap | 26 s | 62 s |

Editais, `--pdf` with 2-page windows (the API path):

| Edital | Cap 5000 (row above) | Cap 12000 |
|---|---|---|
| real-saude-ciruspar (98 p.) | recall 0.993, precision 0.916, seq 0.898 | recall 0.9937, precision 0.9157, seq 0.8975; first pass 705.5 s, no retry |
| real-infra-tcero (86 p.) | recall 0.874, precision 0.948, seq 0.916 | recall 0.8721, precision 0.8786, seq 0.9158; first pass 691.6 s, retry 137 s |

The precision of real-infra-tcero falls because of page 57, an A0 drawing: it loops to the cap and gives 3992
words that are not in the reference. Without pages 55 to 58, precision is 0.9647 and recall is 0.9549.

Findings:

- A dense gazette page needs about 9300 tokens. With the 5000 cap, 14 of 23 scanned pages without a loop stopped
  in the middle of a word.
- With more budget, the model reaches loops that the old cap cut before they started. The loop is now the main
  loss of text. The next change is to stop the generation when the tail of a page repeats.
