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

## Results that chose how to handle the repetition loop (2026-12-12)

One RTX 3060 12 GB, image `unlimited-ocr-gpu:5d0a110`, cap 12000 tokens. The 11 dense gazette pages of the
section above that end in a loop, each sent alone as an image (`gundam`). Every reading goes through the loop cut
of `scripts/loop_guard.py` before the score, as the API returns it.

| Reading | Median recall | Pages still in a loop | Time per page |
|---|---|---|---|
| Whole page, no server stop (row above) | 0.324 | 11 of 11 | 62 s (to the cap) |
| Whole page, server stop at 30 copies of 1-64 tokens | 0.324 (same words) | 10 of 11 | 33 s |
| Horizontal halves | 0.701 | 7 of 11 | 51 s |
| Vertical halves at the column gutter | 0.632 | 9 of 11 | 54 s |
| Horizontal halves, then vertical ones when the first still loops | 0.758 | | 83 s |
| Quarters: each column at the gutter, cut in two at a blank band | 0.981 | 3 of 11 | 71 s |

On the 2 normal pages the server stop changed nothing: the same words and the same recall (0.929 and 0.966).

Findings:

- The server stop removes the loop and the time it costs, not the loss: the text after the loop point is still
  missing. A second reading in parts recovers it. A smaller part loops less often and, when it loops, loses less.
- The detector of `loop_guard.py` was calibrated on 611 pages (the sets above, the two editais and 11 API outputs).
  The old runner rules (a word 8-gram seen 6 times, zlib ratio under 0.15) flagged 14 normal pages that repeat a
  phrase across the page and missed 4 loops (runs of empty blocks, a cycle of table rows).
- The cut in the Markdown changes only the 50 pages with a loop of text and leaves the other 559 pages identical.

## Results of the loop handling on the runner path (2026-12-12)

Image `unlimited-ocr-gpu:050bc78` (server stop, quarters then halves), `--pdf` with 2-page windows and a cap of
12000 tokens. The rows before it are image `5d0a110` with the same settings (r2) or one image per request (r1).
All outputs go through the Markdown conversion of the API (loop cut, no header or footer) before the score, so
these numbers differ from the table of 2026-11-14.

| Edital | `5d0a110` | `050bc78` |
|---|---|---|
| real-saude-ciruspar (98 p.) | recall 0.9116, precision 0.9393, seq 0.8458; 705.5 s | the same scores; 707.7 s + 4.6 s retry |
| real-infra-tcero (86 p.) | recall 0.847, precision 0.9637, seq 0.8923; 691.6 s + 137 s | recall 0.8549, precision 0.9407, seq 0.8944; 572.6 s + 195.2 s |
| real-infra-tcero without pages 55 to 58 | recall 0.9278, precision 0.9646, seq 0.9254 | recall 0.9284, precision 0.9648, seq 0.9263 |

The precision of real-infra-tcero falls because pages 55 and 57, A0 drawings, now give 235 and 1135 words that
the reference does not have.

The 15 dense gazette pages and the 32 scans of the section on the page cap, in one PDF of 47 pages, no deadline:

| Set | One image per request (r1) | `050bc78`, 2-page windows |
|---|---|---|
| 15 dense pages: median recall | 0.405 | 0.881 |
| 15 dense pages: words, pages in a loop | 29,052, 11 | 52,136, 6 |
| 32 scans: words, pages in a loop | 63,745, 25 | 76,429, 13 |
| Time | | first pass 864 s, retries 1790 s (36 pages) |

Findings:

- The page guard reads `output_ids` one token late (overlap scheduling). After it forces `<PAGE>`, the next step
  still sees the old tail and forces a second one. In a window with pages after it, the extra marker ends the
  window, and the page after the loop comes out empty: 21 of 47 pages. In the last window it is an extra page:
  the API smoke test (F01470 and F01483) returned `<PAGE>p1<PAGE><PAGE><BLOCK>`, 3 pages for 2, and the Job
  failed. Since `e5ecab9` the runner drops the extra wordless pages. The cause in the processor is not fixed.
- An empty page read again whole looped again in 11 of 21 cases. Since `c74006e` the runner reads the empty
  pages first, then reads in parts every looping page, these 11 included.
- The server stops a loop at 30 copies; `loop_guard.py` needs 100 characters of text or 100 copies of markup.
  8 of 47 gazette pages end in a stopped loop that the runner does not read again and the API does not mark
  (`/SP` 30 times, 30 empty table rows); none in the editais. A rule for a run of 20 or more copies up to the
  end of the page finds all 8 and flags none of 246 pages read without the server stop.
- 11 of 47 pages have fewer than 90% of the words of r1. The loop starts earlier in the window than on the single
  image; the server stop does not change the text before the loop.
- The API deadline (600 s + 20 s per page) gives the 47 pages 1540 s; the first pass alone took 864 s.

API smoke test on `e5ecab9` (Helm revision 19): HTTP 200 in 405 s. The runner dropped 1 extra page, read page 2
again whole (loop) and then in halves (3477 words), and page 1 in quarters (410 to 4421 words).

real-infra-tcero on `e5ecab9`, with the API deadline (2320 s): recall 0.8561, precision 0.9316, seq 0.8946, 1014.5 s
in all. The empty pages 56 and 58 went first; page 56 looped again and its halves gave 514 words (59 before).
Without pages 55 to 58 the scores are those of `050bc78`.
