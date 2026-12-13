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

Two rules for the loops those thresholds missed, calibrated on 1,360 page texts of 12/12/2026
(the 611 pages above and later outputs; some pages appear twice):

- a short loop at the end of the text or of a block: the server stops a loop after 30 copies, so
  the run is short (",00" 30 times, 90 characters). At 20 copies at the end it is a loop; no normal
  page ends in 10 copies of a unit with a letter or a digit;
- a loop that counts ("de 4231, de 4232, ..."): pieces between separators, with digits masked, as
  PR #118 of the upstream repository does. Loops wrote 587 and 1,332 pieces; normal pages 28 at
  most. It counts only at the end of the text or of a block, so a table or list of numbers stays.

The two rules found 17 loops in that corpus and no normal page.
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
COUNT_MIN_COPIES = 30
COUNT_MIN_CHARS = 2000

# The smallest unit at the earliest position that repeats at least TEXT_MIN_COPIES times in a row.
# Greedy copies: the match ends where the next full copy is missing.
_RUN_RE = re.compile(r"(.{1,%d}?)\1{%d,}" % (MAX_UNIT_CHARS, TEXT_MIN_COPIES - 1), re.S)
# Whole tags, and a tag cut at either end of the run.
_TAG_RE = re.compile(r"<[^>]*>|^[^<]*>|<[^>]*$")
_ALNUM_RE = re.compile(r"[^\W_]")
# The pieces of a text, for the counting rule: a tag, a separator, or the text between them.
_PIECE_RE = re.compile(r"<[^>]*>?|[,;\n]|[^<,;\n]+")
_DIGITS_RE = re.compile(r"\d+")
_TAIL_SEPARATORS_RE = re.compile(r"[\s,;]*")
_BLOCK_RE = re.compile(r"<BLOCK>\s*([a-z_]+)(?:<LEVEL\d+>)?\s*\[[\d,\s]+\]\s*<FORK>(.*?)(?=<BLOCK>|\Z)", re.S)


class Loop(NamedTuple):
    start: int
    end: int
    unit: str
    copies: int


def _ends_the_text(text: str, end: int, unit: str) -> bool:
    """True when only blanks, or the start of one more copy, follow the run in its text or v2 block."""
    rest = text[end:]
    next_block = rest.find("<BLOCK>")
    rest = (rest if next_block < 0 else rest[:next_block]).rstrip()
    return not rest or unit.startswith(rest)


def find_loops(text: str) -> list[Loop]:
    """Return the runs of text that repeat one unit more often than a document does.

    A run of a unit with a letter or a digit is a loop at TEXT_MIN_COPIES copies and TEXT_MIN_CHARS
    characters. At the end of the text it needs no length: the server stops a loop after 30 copies,
    and the page then ends in the run (",00" 30 times, 90 characters). A unit of one character still
    needs the length. A run of markup only needs more copies and more length.
    """
    loops = []
    for match in _RUN_RE.finditer(text):
        run, unit = match.group(0), match.group(1)
        copies = len(run) // len(unit)
        if _ALNUM_RE.search(_TAG_RE.sub("", run)):
            is_loop = copies >= TEXT_MIN_COPIES and (
                len(run) >= TEXT_MIN_CHARS
                or (len(set(unit)) > 1 and _ends_the_text(text, match.end(), unit))
            )
        else:
            is_loop = copies >= MARKUP_MIN_COPIES and len(run) >= MARKUP_MIN_CHARS
        if is_loop:
            loops.append(Loop(match.start(), match.end(), unit, copies))
    counting = counting_loop(text)
    if counting and all(loop.end <= counting.start for loop in loops):
        loops.append(counting)
    return loops


def counting_loop(text: str) -> Loop | None:
    """Return the loop that counts at the end of the text, or None.

    A loop that counts writes the same text with other digits in each copy ("de 4231, de 4232, ...";
    https://github.com/baidu/Unlimited-OCR/issues/55), so no unit repeats. The pieces between commas,
    semicolons, line breaks and tags are compared with their digits masked, as PR #118 of the
    upstream repository does. The model leaves such a loop only at the page cap, so the run must end
    the text: a list or a table of numbers ends in other text or in a closing tag. The last piece
    can be a part of a copy.
    """
    end = len(text.rstrip())
    pieces = [m for m in _PIECE_RE.finditer(text, 0, end) if m.group()[0] not in "<,;\n" and m.group().strip()]
    if len(pieces) < COUNT_MIN_COPIES:
        return None
    masks = [_DIGITS_RE.sub("0", m.group().strip()) for m in pieces]
    last = len(pieces) - 1
    if masks[last] != masks[last - 1] and masks[last - 1].startswith(masks[last]):
        last -= 1  # a part of a copy, where the page cap stopped the loop
    partial = pieces[-1] if last < len(pieces) - 1 else None
    rest = text[pieces[last].end():partial.start() if partial else end] + (text[partial.end():end] if partial else "")
    if not _TAIL_SEPARATORS_RE.fullmatch(rest):
        return None  # a tag or other text after the run
    mask = masks[last]
    if "0" not in mask:
        return None  # no digit: the run of exact copies above covers it
    first = last
    while first > 0 and masks[first - 1] == mask:
        first -= 1
    copies = last - first + 1
    start = pieces[first].start()
    if copies < COUNT_MIN_COPIES or end - start < COUNT_MIN_CHARS:
        return None
    return Loop(start, end, text[start:pieces[first + 1].start()], copies)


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
    """True when a v2 page body holds a loop of text, of markup, of empty blocks or of equal blocks.

    A loop at the end of any block counts, as in cut_blocks.
    """
    return (
        bool(find_loops(body))
        or any(counting_loop(match.group(2)) for match in _BLOCK_RE.finditer(body))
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
