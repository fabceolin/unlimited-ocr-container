"""Tests for the runner's second reading of a looping page, in parts.

Run from the repository root:
    python -m pytest tests/test_loop_retry.py
"""

import base64
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gpu_infer  # noqa: E402

LOOP_BODY = "<BLOCK>text[1, 1, 999, 30]<FORK>Portaria 12. " + "Ajuste " * 40


def two_column_page(width=1000, height=1400, gutter=(480, 520)) -> Image.Image:
    """A page with two columns of text lines and a white gutter between them."""
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    for y in range(50, height - 50, 30):
        if 680 <= y <= 740:
            continue  # a blank band across the page, near the middle
        draw.rectangle((40, y, gutter[0] - 20, y + 12), fill="black")
        draw.rectangle((gutter[1] + 20, y, width - 40, y + 12), fill="black")
    return image


def as_part(image: Image.Image) -> dict:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=92)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


class CropTests(unittest.TestCase):
    def test_part_image_round_trips(self):
        self.assertEqual(gpu_infer.part_image(as_part(two_column_page())).size, (1000, 1400))

    def test_vertical_halves_cut_in_the_gutter(self):
        (left, right) = gpu_infer.crop_boxes(two_column_page(), "V")
        self.assertEqual(left[0], 0)
        self.assertTrue(480 <= left[2] <= 520, left)
        self.assertEqual(right, (left[2], 0, 1000, 1400))

    def test_horizontal_halves_cut_in_a_blank_band(self):
        (top, bottom) = gpu_infer.crop_boxes(two_column_page(), "H")
        self.assertTrue(680 <= top[3] <= 750, top)
        self.assertEqual(bottom, (0, top[3], 1000, 1400))

    def test_quarters_cut_each_column_in_two(self):
        boxes = gpu_infer.crop_boxes(two_column_page(), "Q")
        self.assertEqual(len(boxes), 4)
        self.assertEqual(boxes[0][:3], (0, 0, boxes[1][2]))

    def test_a_page_without_a_gutter_has_no_vertical_plan(self):
        image = Image.new("RGB", (1000, 1400), "white")
        ImageDraw.Draw(image).rectangle((40, 40, 960, 1360), fill="black")
        self.assertIsNone(gpu_infer.crop_boxes(image, "V"))
        self.assertIsNone(gpu_infer.crop_boxes(image, "Q"))


class RemapTests(unittest.TestCase):
    def test_boxes_move_from_the_crop_to_the_page(self):
        body = "<BLOCK>text[0, 0, 999, 999]<FORK>Texto<BLOCK>title<LEVEL2>[0, 499, 999, 999]<FORK>Título"
        out = gpu_infer.remap_body(body, (500, 700, 1000, 1400), (1000, 1400))
        self.assertIn("<BLOCK>text[500, 500, 999, 999]<FORK>Texto", out)
        self.assertIn("<BLOCK>title<LEVEL2>[500, 749, 999, 999]<FORK>Título", out)


class UsefulWordsTests(unittest.TestCase):
    def test_a_loop_counts_once(self):
        self.assertEqual(gpu_infer.useful_words(LOOP_BODY), 3)

    def test_block_markup_does_not_count(self):
        self.assertEqual(gpu_infer.useful_words("<BLOCK>text[210, 999, 274, 999]<FORK>\n" * 30), 0)


class RetryLoopPageTests(unittest.TestCase):
    def setUp(self):
        self.args = gpu_infer.parse_args(["--pdf", "x.pdf"])
        self.part = as_part(two_column_page())

    def run_retry(self, results: dict, deadline_at: float):
        def fake_read(args, base_url, image, boxes, ngram):
            plan = {2: "H" if boxes[0][2] == 1000 else "V", 4: "Q"}[len(boxes)]
            return results[plan], 10.0
        with mock.patch.object(gpu_infer, "read_crops", side_effect=fake_read) as read:
            body, entry = gpu_infer.retry_loop_page(self.args, "http://x", self.part, LOOP_BODY, "p", deadline_at)
        return body, entry, [c.args[3] for c in read.call_args_list]

    def test_quarters_come_first(self):
        clean = "<BLOCK>text[1, 1, 9, 9]<FORK>" + " ".join(f"palavra{i}" for i in range(300))
        body, entry, calls = self.run_retry({"H": clean, "V": clean, "Q": clean}, deadline_at=float("inf"))
        self.assertEqual(entry["plan"], "Q")
        self.assertEqual(len(calls[0]), 4)

    def test_keeps_the_plan_with_the_most_useful_words(self):
        more = "<BLOCK>text[1, 1, 9, 9]<FORK>" + " ".join(f"palavra{i}" for i in range(300))
        loop = LOOP_BODY + "<BLOCK>text[1, 1, 9, 9]<FORK>" + " ".join(f"termo{i}" for i in range(50))
        body, entry, calls = self.run_retry({"Q": loop, "H": more, "V": loop}, deadline_at=float("inf"))
        self.assertEqual(body, more)
        self.assertEqual(entry["plan"], "H")
        self.assertTrue(entry["accepted"])

    def test_a_page_without_a_gutter_is_cut_in_horizontal_halves(self):
        image = Image.new("RGB", (1000, 1400), "white")
        ImageDraw.Draw(image).rectangle((40, 40, 960, 600), fill="black")
        ImageDraw.Draw(image).rectangle((40, 760, 960, 1360), fill="black")
        self.part = as_part(image)
        clean = "<BLOCK>text[1, 1, 9, 9]<FORK>" + " ".join(f"palavra{i}" for i in range(300))
        body, entry, calls = self.run_retry({"H": clean, "V": clean, "Q": clean}, deadline_at=float("inf"))
        self.assertEqual(entry["plan"], "H")

    def test_stops_at_the_first_plan_without_a_loop(self):
        clean = "<BLOCK>text[1, 1, 9, 9]<FORK>" + " ".join(f"palavra{i}" for i in range(300))
        body, entry, calls = self.run_retry({"H": clean, "V": clean, "Q": clean}, deadline_at=float("inf"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(body, clean)

    def test_a_worse_retry_is_not_kept(self):
        body, entry, calls = self.run_retry({"H": "", "V": "", "Q": ""}, deadline_at=float("inf"))
        self.assertIsNone(body)
        self.assertFalse(entry["accepted"])

    def test_no_plan_runs_without_time_left(self):
        body, entry, calls = self.run_retry({"H": "x", "V": "x", "Q": "x"}, deadline_at=0.0)
        self.assertEqual(calls, [])
        self.assertIsNone(body)
        self.assertEqual(entry["skipped"], "no time left")


class DeadlineArgTests(unittest.TestCase):
    def test_deadline_defaults_to_none(self):
        self.assertEqual(gpu_infer.parse_args(["--pdf", "x.pdf"]).deadline_s, 0)
        self.assertEqual(gpu_infer.parse_args(["--pdf", "x.pdf", "--deadline_s", "1800"]).deadline_s, 1800)


if __name__ == "__main__":
    unittest.main()
