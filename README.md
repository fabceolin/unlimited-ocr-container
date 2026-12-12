# unlimited-ocr-container

Ready-to-run container images for Baidu's [Unlimited-OCR](https://github.com/baidu/Unlimited-OCR) models.

- The GPU image runs [baidu/Unlimited-OCR-2](https://huggingface.co/baidu/Unlimited-OCR-2). It parses a whole PDF in one
  request, so tables and paragraphs that cross a page break stay together.
- The CPU image runs [baidu/Unlimited-OCR](https://huggingface.co/baidu/Unlimited-OCR) (v1), one page at a time.

## Images

The images are published to GHCR from every commit to `main`.

```text
ghcr.io/say4n/unlimited-ocr-container:cpu
ghcr.io/say4n/unlimited-ocr-container:gpu
```

Use the GPU image when you have NVIDIA Docker support. Use the CPU image only for testing or small jobs; it is much slower.

The CPU image is published for `linux/amd64` and `linux/arm64`, so it works on Intel/AMD Linux machines and Apple Silicon Docker. The GPU image is published for `linux/amd64`.

Apple Silicon Docker runs Linux containers, so the CPU image cannot access the macOS MPS backend or the Apple GPU. The bundled runner prefers MPS only when it is run natively on macOS with an MPS-enabled PyTorch build.

## Requirements

GPU:

- Docker with NVIDIA GPU support.
- NVIDIA Container Toolkit installed on the host.
- NVIDIA driver 580 or newer (the image uses CUDA 13.0).
- An NVIDIA GPU of compute capability 7.5 or newer (Turing and later) with 12 GB or more.
  Tested on an RTX 3060 12 GB. Pascal cards such as the Tesla P40 are not supported.

CPU:

- Docker.
- Enough system RAM for the model.

Both images download their model from Hugging Face on first use (`baidu/Unlimited-OCR-2` for GPU,
`baidu/Unlimited-OCR` for CPU) into the `/models` mount. The GPU image pins the model revision.

## Setup

Create folders for input files, OCR output, and model cache:

```bash
mkdir -p data outputs log models
```

The `models` mount keeps the Hugging Face cache between runs.

## PDF raster safety

Both images limit each rendered PDF page to 25,000,000 pixels before it is
encoded or sent to the model. Pages below the limit keep the requested DPI;
only oversized pages have their DPI reduced, independently and with the same
aspect ratio. Override the limit with a positive integer:

```bash
docker run --rm -e OCR_MAX_PAGE_PIXELS=12000000 \
  -v "$PWD/data:/data:ro" \
  -v "$PWD/outputs:/workspace/outputs" \
  ghcr.io/say4n/unlimited-ocr-container:cpu \
  --pdf /data/document.pdf
```

An empty value uses the 25,000,000-pixel default. Invalid values fail before
inference. When a page is reduced, the runner prints one short
`PDF raster limit` line with the page number, requested/effective dimensions
and DPI; it never includes encoded image content.

## Run with GPU

PDF:

```bash
docker run --rm --gpus all --shm-size 8g \
  -v "$PWD/data:/data:ro" \
  -v "$PWD/outputs:/workspace/outputs" \
  -v "$PWD/log:/workspace/log" \
  -v "$PWD/models:/models" \
  ghcr.io/say4n/unlimited-ocr-container:gpu \
  --pdf /data/document.pdf \
  --output_dir /workspace/outputs \
  --gpu 0 \
  --image_mode gundam
```

Image directory:

```bash
docker run --rm --gpus all --shm-size 8g \
  -v "$PWD/data:/data:ro" \
  -v "$PWD/outputs:/workspace/outputs" \
  -v "$PWD/log:/workspace/log" \
  -v "$PWD/models:/models" \
  ghcr.io/say4n/unlimited-ocr-container:gpu \
  --image_dir /data/images \
  --output_dir /workspace/outputs \
  --gpu 0 \
  --image_mode gundam
```

For a PDF named `document.pdf`, the GPU image writes to `outputs/`:

- `document.v2.md`: the raw model output for the whole document, with `<PAGE>` markers.
- `document_page_NNNN.md`: the same output split per page.
- `document.metrics.json`: timings, token counts, retried pages and peak GPU memory.

Convert the output to clean Markdown with `scripts/grounding_to_markdown.py outputs/ --md - --gfm`.
It joins the tables and paragraphs that the model marks as continued across a page break.

Pages that come back empty are parsed again one by one. `--shm-size 8g` lets the
server pass image tensors through shared memory; without it the runner falls back to slower
transfer. The SGLang server log is written to `log/sglang_server.log`.

### Repetition loops

On dense pages the model can write one unit again and again (`Ajuste Ajuste ...`, `000.000.`,
empty table rows, empty blocks) until the page cap stops it. The text after the loop point is
lost. The n-gram ban of the server does not stop a loop: it only shifts its phase
([upstream issue 55](https://github.com/baidu/Unlimited-OCR/issues/55)). Three layers handle it:

1. The server stops a tail that repeats one unit of 1 to 64 tokens 30 times in a row
   (`rep_*` params). The patched processor ends the page there, as the page cap does: it turns
   the page while the window has pages left. This saves the time of the loop, not the next
   page: after a turn in the middle of a loop the model usually stops, and the next page of the
   window comes out empty (the page cap did the same before).
2. The runner reads the failed pages again, empty pages first. An empty page is read again
   whole, and in parts when that loops. A looping page is read in parts: quarters (each column
   at the gutter, cut in two at a blank band), or horizontal halves when the page has no gutter
   or the quarters still loop. The reading with the most words stays. A part loops less often
   and loses less. No retry starts when its worst case would pass `--deadline_s`.
3. The Markdown converter (and the API) keeps the first copy of each loop that remains and
   writes `<!-- laço do OCR cortado nesta página -->` after the page marker. The raw output
   (`raw=true`) keeps the loop.

`scripts/loop_guard.py` holds the detector and its calibration on 611 pages.

## Run with CPU

The CPU image supports `--pdf`, `--image_file`, and `--image_dir`. It does not accept GPU/SGLang options such as `--gpu`, `--concurrency`, or `--server_log`.

OCR text is printed to container stdout and also written as Markdown files in `/workspace/outputs`. The CPU image also writes visualization images with detected boxes when the upstream model returns box annotations.

PDF:

```bash
docker run --rm \
  -v "$PWD/data:/data:ro" \
  -v "$PWD/outputs:/workspace/outputs" \
  -v "$PWD/models:/models" \
  ghcr.io/say4n/unlimited-ocr-container:cpu \
  --pdf /data/document.pdf \
  --output_dir /workspace/outputs
```

Image directory:

```bash
docker run --rm \
  -v "$PWD/data:/data:ro" \
  -v "$PWD/outputs:/workspace/outputs" \
  -v "$PWD/models:/models" \
  ghcr.io/say4n/unlimited-ocr-container:cpu \
  --image_dir /data/images \
  --output_dir /workspace/outputs \
  --image_mode gundam
```

Single image:

```bash
docker run --rm \
  -v "$PWD/data:/data:ro" \
  -v "$PWD/outputs:/workspace/outputs" \
  -v "$PWD/models:/models" \
  ghcr.io/say4n/unlimited-ocr-container:cpu \
  --image_file /data/page.png \
  --output_dir /workspace/outputs
```

For PDFs and single images, the stable output file is named after the input, for example `outputs/document.md` or `outputs/page.md`. Visualization files are named like `outputs/page_with_boxes.jpg` or `outputs/document_page_0001_with_boxes.jpg`. For image directories, each image gets its own Markdown and visualization files under `outputs/`, with nested path separators replaced by `__`.

## Hugging Face Token

If your Hugging Face setup needs a token, pass it at runtime:

```bash
docker run --rm --gpus all \
  -e HF_TOKEN="$HF_TOKEN" \
  -v "$PWD/data:/data:ro" \
  -v "$PWD/outputs:/workspace/outputs" \
  -v "$PWD/log:/workspace/log" \
  -v "$PWD/models:/models" \
  ghcr.io/say4n/unlimited-ocr-container:gpu \
  --pdf /data/document.pdf \
  --output_dir /workspace/outputs
```

## Options

GPU image:

```text
--pdf PATH                       Parse a PDF as one document.
--image_dir PATH                 Parse every supported image under a directory, one by one.
--output_dir PATH                Directory for output files.
--gpu GPU                        CUDA_VISIBLE_DEVICES value for the SGLang server.
--model_dir MODEL                Hugging Face model ID or local snapshot path.
--model_revision REV             Model revision used with a model ID (pinned by default).
--image_mode {gundam,base}       gundam (default) tiles each page at high resolution.
--server_log PATH                SGLang server log path.
--page_window N                  Pages per server window (default 2; change it with the cap).
--max_page_tokens N              Output cap per page (default 12000).
--mem_fraction F                 SGLang static memory fraction (default 0.72, fits 12 GB).
--retry_mode {gundam,base,off}   Mode for re-parsing empty or looping pages (default gundam).
--deadline_s N                   Job deadline in seconds; no retry starts near it (default 0: none).
--no_decode_cuda_graph           Decode without CUDA graphs (about 7 times slower).
--concurrency N                  Accepted for compatibility with v1 callers; ignored.
```

CPU image:

```text
--pdf PATH                       Convert a PDF to page images and OCR it.
--image_file PATH                OCR one image.
--image_dir PATH                 OCR every supported image under a directory sequentially.
--output_dir PATH                Directory for Markdown output files.
--model_dir MODEL                Hugging Face model ID or local model path.
--image_mode {gundam,base}       Upstream single-image mode.
--max_length N                   Maximum generated sequence length.
--pdf_dpi N                      DPI used when converting PDF pages to images.
```

`OCR_MAX_PAGE_PIXELS` is an environment variable shared by both images, not a
command-line option.

## Publishing

The GitHub Actions workflow at `.github/workflows/publish.yml` builds and pushes both images on every commit to `main`:

- `ghcr.io/say4n/unlimited-ocr-container:cpu`
- `ghcr.io/say4n/unlimited-ocr-container:gpu`
- `ghcr.io/say4n/unlimited-ocr-container:cpu-<commit-sha>`
- `ghcr.io/say4n/unlimited-ocr-container:gpu-<commit-sha>`

The `cpu` tags are multi-arch (`linux/amd64`, `linux/arm64`). The `gpu` tags are `linux/amd64`.

## Development

Local builds are only needed when changing the image definitions:

```bash
docker build --target cpu -t unlimited-ocr:cpu .
docker build --target gpu -t unlimited-ocr:gpu .
```

Plain `docker build -t unlimited-ocr:latest .` builds the CPU target.
