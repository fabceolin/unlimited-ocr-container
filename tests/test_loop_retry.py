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


class RetryPagesTests(unittest.TestCase):
    """In a 2-page window, a page that loops is often followed by an empty one: the server turns
    the page and the model stops (2026-12-12, 47 gazette pages). The empty page has no text at all."""

    CLEAN = "<BLOCK>text[1, 1, 9, 9]<FORK>" + " ".join(f"palavra{i}" for i in range(300))

    def setUp(self):
        self.args = gpu_infer.parse_args(["--pdf", "x.pdf"])
        self.parts = [as_part(two_column_page()) for _ in range(2)]

    def run_pages(self, bodies, whole_page_text, deadline_at=float("inf")):
        order = []

        def fake_stream(base_url, payload, timeout, progress=False):
            order.append(("whole", payload["messages"][0]["content"][0] is self.parts[1]))
            return {"text": whole_page_text, "elapsed_s": 5.0}

        def fake_loop(args, base_url, part, body, ngram, deadline):
            order.append(("parts", part is self.parts[1]))
            return self.CLEAN, {"plan": "Q", "accepted": True}

        with mock.patch.object(gpu_infer, "stream_request", side_effect=fake_stream), \
                mock.patch.object(gpu_infer, "retry_loop_page", side_effect=fake_loop):
            log = gpu_infer.retry_pages(self.args, "http://x", self.parts, bodies, "p", deadline_at)
        return order, log

    def test_an_empty_page_is_retried_before_a_looping_page(self):
        order, log = self.run_pages([LOOP_BODY, ""], "<PAGE>" + self.CLEAN)
        self.assertEqual(order[0], ("whole", True))
        self.assertEqual([e["page"] for e in log], [2, 1])

    def test_an_empty_page_whose_retry_loops_is_read_in_parts(self):
        bodies = [self.CLEAN, ""]
        order, log = self.run_pages(bodies, "<PAGE>" + LOOP_BODY)
        self.assertEqual(order, [("whole", True), ("parts", True)])
        self.assertEqual(bodies[1], self.CLEAN)
        self.assertEqual([(e["page"], e["reason"]) for e in log], [(2, "empty"), (2, "loop")])
        self.assertEqual(log[0]["retry_problem"], "loop")
        self.assertEqual(log[1]["plan"], "Q")

    def test_every_empty_page_is_read_whole_before_any_page_is_read_in_parts(self):
        order, log = self.run_pages([LOOP_BODY, ""], "<PAGE>" + LOOP_BODY)
        self.assertEqual(order, [("whole", True), ("parts", False), ("parts", True)])
        self.assertEqual([(e["page"], e["reason"]) for e in log], [(2, "empty"), (1, "loop"), (2, "loop")])


class FitPageCountTests(unittest.TestCase):
    """The page guard reads output_ids one token late (overlap scheduling): after it forces <PAGE>,
    the next step still sees the old tail and forces a second one. In the last window the extra
    marker becomes an extra page (2026-12-12 smoke test: <PAGE>p1<PAGE><PAGE><BLOCK>, 3 for 2)."""

    def test_the_last_wordless_body_goes(self):
        bodies, dropped = gpu_infer.fit_page_count([LOOP_BODY, "", "<BLOCK>"], 2)
        self.assertEqual(bodies, [LOOP_BODY, ""])
        self.assertEqual(dropped, 1)

    def test_text_after_a_double_marker_stays_on_its_page(self):
        bodies, dropped = gpu_infer.fit_page_count([LOOP_BODY, "", "<BLOCK>text[1, 1, 9, 9]<FORK>Página dois"], 2)
        self.assertEqual(bodies, [LOOP_BODY, "<BLOCK>text[1, 1, 9, 9]<FORK>Página dois"])

    def test_bodies_with_words_are_never_dropped(self):
        two = ["<BLOCK>text[1, 1, 9, 9]<FORK>Um", "<BLOCK>text[1, 1, 9, 9]<FORK>Dois", "<BLOCK>text[1, 1, 9, 9]<FORK>Três"]
        bodies, dropped = gpu_infer.fit_page_count(list(two), 2)
        self.assertEqual(bodies, two)
        self.assertEqual(dropped, 0)

    def test_a_matching_count_is_left_alone(self):
        self.assertEqual(gpu_infer.fit_page_count([LOOP_BODY, ""], 2), ([LOOP_BODY, ""], 0))


class DeadlineArgTests(unittest.TestCase):
    def test_deadline_defaults_to_none(self):
        self.assertEqual(gpu_infer.parse_args(["--pdf", "x.pdf"]).deadline_s, 0)
        self.assertEqual(gpu_infer.parse_args(["--pdf", "x.pdf", "--deadline_s", "1800"]).deadline_s, 1800)


if __name__ == "__main__":
    unittest.main()
