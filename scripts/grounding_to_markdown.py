#!/usr/bin/env python3
"""Convert Unlimited-OCR grounding output to clean Markdown or layout-preserving HTML.

Two output formats exist.

Unlimited-OCR v1 / DeepSeek-OCR writes one file per page, with blocks shaped like:

    <|det|>{label} [x1, y1, x2, y2]<|/det|>{content}

Unlimited-OCR-2 writes one stream for the whole document (``<stem>.v2.md``):

    <PAGE><BLOCK>{label}[x1, y1, x2, y2]<FORK>{content}<BLOCK>...<PAGE>...

where a heading carries its level (``title<LEVEL2>[...]``). In both formats
{label} is a layout role (text, title, header, footer, table, image,
page_number, ...), the coordinates are normalized to 0-999, and tables arrive as
embedded HTML <table>.

v2 also marks content that a page break cut in two. The converter joins it:

    cross_text  (end of page N) + append_text  (start of page N+1) -> one paragraph
    table       (end of page N) + append_table (start of page N+1) -> one table

An append_table whose first row has empty leading cells continues the last row
of the previous table (a cell cut by the page break); its text joins that row.

Usage:
    # a directory with <stem>.v2.md or per-page .md files, or the files themselves:
    grounding_to_markdown.py outputs/ --md clean.md --html layout.html
    grounding_to_markdown.py doc_page_0001.md doc_page_0002.md --md -   # stdout
    grounding_to_markdown.py outputs/ --md clean.md --gfm                # HTML tables -> GFM
"""
import argparse
import glob
import html as _html
import os
import re
import sys
from pathlib import Path

from loop_guard import cut_blocks

V2_SUFFIX = ".v2.md"
V2_PAGE_MARKER = "<PAGE>"
V2_BLOCK_RE = re.compile(
    r"<BLOCK>\s*([a-z_]+)(?:<LEVEL(\d+)>)?\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]\s*<FORK>(.*?)(?=<BLOCK>|\Z)",
    re.S,
)
CHROME_LABELS = ("header", "footer", "page_number")
# Written after the page marker when a repetition loop of the OCR was cut on that page: the page
# lost the text after the loop. The raw output (raw=True) keeps the loop.
LOOP_CUT_NOTE = "<!-- laço do OCR cortado nesta página -->"
TABLE_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
TABLE_CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S | re.I)

BLOCK_RE = re.compile(
    r"<\|det\|>\s*([a-z_]+)\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]\s*<\|/det\|>(.*?)"
    r"(?=<\|det\|>|\Z)",
    re.S,
)
PAGE_NUM_RE = re.compile(r"page[_-]?(\d+)", re.I)


def parse_blocks(text):
    blocks = []
    for m in BLOCK_RE.finditer(text):
        x1, y1, x2, y2 = (int(m.group(i)) for i in range(2, 6))
        blocks.append(
            dict(label=m.group(1), box=(x1, y1, x2, y2), content=m.group(6).strip())
        )
    return blocks


def reading_order(blocks):
    # top-to-bottom in coarse 25-unit bands, then left-to-right within a band
    return sorted(blocks, key=lambda b: (b["box"][1] // 25, b["box"][0]))


def html_table_to_gfm(table_html):
    """Best-effort conversion of a simple <table> to GitHub-Flavored Markdown.
    Falls back to the raw HTML when the table uses colspan/rowspan (GFM can't
    represent spans)."""
    if re.search(r"colspan|rowspan", table_html, re.I):
        return table_html  # GFM cannot express spans; keep HTML
    rows = re.findall(r"<tr.*?>(.*?)</tr>", table_html, re.S | re.I)
    if not rows:
        return table_html
    grid = []
    for r in rows:
        cells = re.findall(r"<t[dh].*?>(.*?)</t[dh]>", r, re.S | re.I)
        grid.append([re.sub(r"\s+", " ", _html.unescape(c)).strip() for c in cells])
    width = max(len(r) for r in grid)
    grid = [r + [""] * (width - len(r)) for r in grid]
    out = ["| " + " | ".join(grid[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    for r in grid[1:]:
        out.append("| " + " | ".join(c.replace("|", "\\|") for c in r) + " |")
    return "\n".join(out)


def load_pages(inputs):
    """inputs: list of files and/or directories. Returns [(pageno, blocks), ...]."""
    files = []
    for item in inputs:
        if os.path.isdir(item):
            files += sorted(glob.glob(os.path.join(item, "*_page_*.md"))) or sorted(
                glob.glob(os.path.join(item, "*.md"))
            )
        else:
            files.append(item)
    pages = []
    for i, f in enumerate(files, 1):
        m = PAGE_NUM_RE.search(os.path.basename(f))
        pageno = int(m.group(1)) if m else i
        with open(f, encoding="utf-8") as fh:
            pages.append((pageno, parse_blocks(fh.read())))
    pages.sort(key=lambda p: p[0])
    return pages


def to_markdown(pages, gfm=False):
    out = []
    for pageno, blocks in pages:
        out.append(f"\n\n---\n\n<!-- página {pageno} -->\n")
        blocks, cut = cut_blocks(blocks)
        if cut:
            out.append(LOOP_CUT_NOTE + "\n")
        para = []

        def flush():
            if para:
                out.append(" ".join(para))
                para.clear()

        for b in reading_order(blocks):
            c, lab = b["content"], b["label"]
            if lab == "title":
                flush()
                out.append(f"\n## {c}\n")
            elif lab in ("header", "footer", "page_number"):
                continue  # ruído de cabeçalho/rodapé/numeração
            elif lab == "image":
                flush()
                out.append("\n*[imagem/carimbo]*\n")
            elif lab == "table":
                flush()
                out.append("\n" + (html_table_to_gfm(c) if gfm else c) + "\n")
            else:
                # acumula linhas de texto contíguas num parágrafo
                if c.endswith((".", ":", ";", "!", "?")) or len(c) > 80:
                    para.append(c)
                    flush()
                else:
                    para.append(c)
        flush()
    return "\n".join(out).strip() + "\n"


def is_v2(text):
    """True when the text is Unlimited-OCR-2 output."""
    return "<BLOCK>" in text and "<FORK>" in text


def parse_v2_document(text):
    """Parse a whole v2 document. Returns [(pageno, blocks), ...] like load_pages()."""
    head, *bodies = text.split(V2_PAGE_MARKER)
    if head.strip():
        bodies = [head, *bodies]
    pages = []
    for pageno, body in enumerate(bodies, 1):
        blocks = []
        for m in V2_BLOCK_RE.finditer(body):
            x1, y1, x2, y2 = (int(m.group(i)) for i in range(3, 7))
            blocks.append(
                dict(
                    label=m.group(1),
                    level=int(m.group(2)) if m.group(2) else 0,
                    box=(x1, y1, x2, y2),
                    content=m.group(7).strip(),
                )
            )
        pages.append((pageno, blocks))
    return pages


class _Table:
    """A table under construction; v2 continuation pages append to it."""

    def __init__(self, table_html):
        self.raw = [table_html]
        self.has_spans = bool(re.search(r"colspan|rowspan", table_html, re.I))
        self.rows = [
            [re.sub(r"\s+", " ", _html.unescape(re.sub(r"<[^>]+>", " ", c))).strip()
             for c in TABLE_CELL_RE.findall(row)]
            for row in TABLE_ROW_RE.findall(table_html)
        ]

    def append(self, cont):
        """Add the rows of a continuation; join a cut first row into the last row."""
        self.raw.extend(cont.raw)
        self.has_spans = self.has_spans or cont.has_spans
        rows = list(cont.rows)
        if rows and self.rows:
            first, last = rows[0], self.rows[-1]
            if first and not first[0] and len(first) == len(last):
                self.rows[-1] = [(a + " " + b).strip() if b else a for a, b in zip(last, first)]
                rows = rows[1:]
        self.rows.extend(rows)

    def render(self, gfm):
        if not gfm or self.has_spans or not self.rows:
            return "\n".join(self.raw)
        width = max(len(r) for r in self.rows)
        grid = [r + [""] * (width - len(r)) for r in self.rows]
        out = ["| " + " | ".join(c.replace("|", "\\|") for c in grid[0]) + " |",
               "| " + " | ".join(["---"] * width) + " |"]
        out += ["| " + " | ".join(c.replace("|", "\\|") for c in r) + " |" for r in grid[1:]]
        return "\n".join(out)


def v2_to_markdown(pages, gfm=False):
    """Clean Markdown for a v2 document, with cross-page text and tables merged."""
    items = []  # str or _Table, in reading order
    open_text = None  # index in items of a cross_text paragraph waiting for its rest
    for pageno, blocks in pages:
        items.append(f"<!-- página {pageno} -->")
        blocks, cut = cut_blocks(blocks)
        if cut:
            items.append(LOOP_CUT_NOTE)
        for b in blocks:
            label, content = b["label"], b["content"]
            if label in CHROME_LABELS:
                continue
            if label == "append_text" and open_text is not None:
                items[open_text] = f"{items[open_text]} {content}".strip()
                open_text = None
                continue
            if label == "append_table":
                previous = next((it for it in reversed(items) if isinstance(it, _Table)), None)
                if previous is not None:
                    previous.append(_Table(content))
                else:
                    items.append(_Table(content))
                continue
            open_text = None
            if label == "cross_text":
                items.append(content)
                open_text = len(items) - 1
            elif label == "title":
                items.append("#" * min(max(b.get("level", 0), 1), 6) + " " + content)
            elif label == "table":
                items.append(_Table(content))
            elif label == "image":
                items.append("*[imagem]*" + (f" {content}" if content else ""))
            elif label == "image_caption":
                items.append(f"*{content}*")
            elif label == "equation":
                items.append(f"$$\n{content}\n$$")
            elif content:
                items.append(content)
    parts = [it.render(gfm) if isinstance(it, _Table) else it for it in items]
    return "\n\n".join(p for p in parts if p).strip() + "\n"


def find_v2_documents(directory):
    return sorted(Path(directory).glob(f"*{V2_SUFFIX}"))


def load_inputs(inputs):
    """Load files and/or directories. Returns (pages, fmt) with fmt "v1" or "v2"."""
    for item in inputs:
        if os.path.isdir(item):
            docs = find_v2_documents(item)
            if docs:
                return parse_v2_document(docs[0].read_text(encoding="utf-8")), "v2"
        elif os.path.isfile(item):
            with open(item, encoding="utf-8") as fh:
                text = fh.read()
            if is_v2(text) and len(inputs) == 1:
                return parse_v2_document(text), "v2"
    return load_pages(inputs), "v1"


def read_output(out_dir, raw=False, gfm=True):
    """Result of one OCR job directory, in either format.

    Raises FileNotFoundError when the directory holds no OCR output.
    """
    docs = find_v2_documents(out_dir)
    if docs:
        text = docs[0].read_text(encoding="utf-8")
        return text if raw else v2_to_markdown(parse_v2_document(text), gfm=gfm)
    page_files = sorted(Path(out_dir).glob("*_page_*.md"))
    if not page_files:
        raise FileNotFoundError(f"no OCR output in {out_dir}")
    if raw:
        return "\n\n".join(p.read_text(encoding="utf-8") for p in page_files)
    return to_markdown(load_pages([str(out_dir)]), gfm=gfm)


PAGE_W, PAGE_H = 700, 990
COLORS = {"title": "#1a4d80", "header": "#999", "footer": "#999",
          "page_number": "#bbb", "table": "#0a7", "image": "#c33", "text": "#111"}


def to_html(pages):
    parts = ["""<!doctype html><html><head><meta charset="utf-8"><style>
body{background:#666;font-family:Arial,Helvetica,sans-serif;margin:0;padding:1px;}
.page{position:relative;background:#fff;margin:24px auto;box-shadow:0 2px 12px #0008;
      width:%dpx;height:%dpx;overflow:hidden;}
.blk{position:absolute;font-size:11px;line-height:1.15;overflow:hidden;
     border:1px solid #eee;padding:1px 2px;box-sizing:border-box;}
table{border-collapse:collapse;width:100%%;font-size:9px;}
td,th{border:1px solid #999;padding:1px 2px;}
.lab-title{font-weight:bold;}
</style></head><body>""" % (PAGE_W, PAGE_H)]
    for pageno, blocks in pages:
        parts.append(f'<div class="page" title="página {pageno}">')
        for b in blocks:
            x1, y1, x2, y2 = b["box"]
            left, top = x1 / 1000 * PAGE_W, y1 / 1000 * PAGE_H
            w, h = max(4, (x2 - x1) / 1000 * PAGE_W), max(4, (y2 - y1) / 1000 * PAGE_H)
            col = COLORS.get(b["label"], "#111")
            if b["label"] in ("table", "append_table"):
                inner = b["content"]
            elif b["label"] == "image":
                inner = '<span style="color:#c33;font-size:8px">[imagem]</span>'
            else:
                inner = _html.escape(b["content"])
            parts.append(
                f'<div class="blk lab-{b["label"]}" style="left:{left:.1f}px;'
                f'top:{top:.1f}px;width:{w:.1f}px;height:{h:.1f}px;color:{col}">'
                f"{inner}</div>"
            )
        parts.append("</div>")
    parts.append("</body></html>")
    return "\n".join(parts)


def _write(path, data):
    if path == "-":
        sys.stdout.write(data)
    else:
        with open(path, "w", encoding="utf-8") as f:
            f.write(data)
        print(f"wrote {path}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+",
                    help="a directory, a <stem>.v2.md document, or per-page .md files")
    ap.add_argument("--md", metavar="OUT", help="write clean Markdown ('-' = stdout)")
    ap.add_argument("--html", metavar="OUT", help="write layout-preserving HTML")
    ap.add_argument("--gfm", action="store_true",
                    help="convert simple HTML tables to GitHub-Flavored Markdown")
    args = ap.parse_args()

    pages, fmt = load_inputs(args.inputs)
    if not pages:
        print("no grounding blocks found", file=sys.stderr)
        sys.exit(1)

    if not args.md and not args.html:
        args.md = "-"  # default: clean markdown to stdout
    if args.md:
        convert = v2_to_markdown if fmt == "v2" else to_markdown
        _write(args.md, convert(pages, gfm=args.gfm))
    if args.html:
        _write(args.html, to_html(pages))


if __name__ == "__main__":
    main()
