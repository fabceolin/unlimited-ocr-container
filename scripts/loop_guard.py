"""Find and cut the repetition loops of Unlimited-OCR-2 output.

A loop is one unit written again and again with nothing between the copies, until the page cap
stops it. The server's n-gram ban does not stop it: it only shifts the loop's phase
(https://github.com/baidu/Unlimited-OCR/issues/55). The API and the GPU runner share this module.

Calibration, 611 pages of 12/12/2026 (Diário do Executivo scans, two tenders, API outputs):

- a unit with a letter or a digit: loops repeat it 30 to 4,465 times; normal pages 8 times at most;
- a unit of markup only (empty table cells, dot leaders): loops repeat it 438 to 4,668 times;
  normal pages 12 times at most;
- empty blocks in a row: loops write 70 to 726; normal pages 2 at most;
- blocks with the same text in a row: one loop wrote 367; normal pages 2 at most;
- the longest unit of a loop: 257 characters (three rows of a table); none on normal pages.

The thresholds sit between the two groups, nearer to the normal side: a missed loop costs a page,
a false one cuts real text.
"""

from __future__ import annotations

import re
from typing import NamedTuple

MAX_UNIT_CHARS = 400
TEXT_MIN_COPIES = 20
TEXT_MIN_CHARS = 100
MARKUP_MIN_COPIES = 100
MARKUP_MIN_CHARS = 2000
EMPTY_BLOCK_MIN_RUN = 20
SAME_BLOCK_MIN_RUN = 20

# The smallest unit at the earliest position that repeats at least TEXT_MIN_COPIES times in a row.
# Greedy copies: the match ends where the next full copy is missing.
_RUN_RE = re.compile(r"(.{1,%d}?)\1{%d,}" % (MAX_UNIT_CHARS, TEXT_MIN_COPIES - 1), re.S)
# Whole tags, and a tag cut at either end of the run.
_TAG_RE = re.compile(r"<[^>]*>|^[^<]*>|<[^>]*$")
_ALNUM_RE = re.compile(r"[^\W_]")
_BLOCK_RE = re.compile(r"<BLOCK>\s*([a-z_]+)(?:<LEVEL\d+>)?\s*\[[\d,\s]+\]\s*<FORK>(.*?)(?=<BLOCK>|\Z)", re.S)


class Loop(NamedTuple):
    start: int
    end: int
    unit: str
    copies: int


def find_loops(text: str) -> list[Loop]:
    """Return the runs of text that repeat one unit more often than a document does."""
    loops = []
    for match in _RUN_RE.finditer(text):
        run, unit = match.group(0), match.group(1)
        copies = len(run) // len(unit)
        if _ALNUM_RE.search(_TAG_RE.sub("", run)):
            is_loop = copies >= TEXT_MIN_COPIES and len(run) >= TEXT_MIN_CHARS
        else:
            is_loop = copies >= MARKUP_MIN_COPIES and len(run) >= MARKUP_MIN_CHARS
        if is_loop:
            loops.append(Loop(match.start(), match.end(), unit, copies))
    return loops


def cut_loops(text: str) -> tuple[str, int]:
    """Keep the first copy of each loop and drop the others. Return (text, loops cut).

    A loop that runs to the end of the text usually ends in a part of a copy, where the page cap
    stopped it; that part goes too.
    """
    loops = find_loops(text)
    if not loops:
        return text, 0
    out, position = [], 0
    for loop in loops:
        out.append(text[position:loop.start] + loop.unit)
        position = loop.end
        if loop.unit.startswith(text[position:]):
            position = len(text)
    out.append(text[position:])
    return "".join(out), len(loops)


def empty_block_run(body: str) -> int:
    """Longest run of empty blocks in a v2 page body. An image block has no text and does not count."""
    longest = current = 0
    for match in _BLOCK_RE.finditer(body):
        if match.group(1) != "image" and not match.group(2).strip():
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def same_block_run(body: str) -> int:
    """Longest run of blocks with the same text in a v2 page body. Empty blocks do not count."""
    longest = current = 0
    previous = None
    for match in _BLOCK_RE.finditer(body):
        content = match.group(2).strip()
        current = current + 1 if content and content == previous else (1 if content else 0)
        longest = max(longest, current)
        previous = content
    return longest


def has_loop(body: str) -> bool:
    """True when a v2 page body holds a loop of text, of markup, of empty blocks or of equal blocks."""
    return (
        bool(find_loops(body))
        or empty_block_run(body) >= EMPTY_BLOCK_MIN_RUN
        or same_block_run(body) >= SAME_BLOCK_MIN_RUN
    )


def cut_blocks(blocks: list[dict]) -> tuple[list[dict], int]:
    """Cut the loops of one page, as parsed blocks with a "content" key. Return (blocks, loops cut).

    A loop inside a block keeps its first copy. A run of blocks with the same text keeps its first
    block. Empty blocks stay: they add no text to the Markdown.
    """
    cut = 0
    cleaned: list[dict] = []
    for block in blocks:
        content, n = cut_loops(block["content"])
        cut += n
        cleaned.append({**block, "content": content} if n else block)
    out: list[dict] = []
    i = 0
    blocks = cleaned
    while i < len(blocks):
        text = blocks[i]["content"].strip()
        j = i + 1
        while text and j < len(blocks) and blocks[j]["content"].strip() == text:
            j += 1
        if j - i >= SAME_BLOCK_MIN_RUN:
            out.append(blocks[i])
            cut += 1
        else:
            out.extend(blocks[i:j])
        i = j
    return out, cut
