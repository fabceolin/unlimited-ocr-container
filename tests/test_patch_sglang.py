"""Tests for the patch applier of scripts/patch_sglang.py (no SGLang needed).

The patched behavior itself is checked in the image build by scripts/check_patched_sglang.py.
"""

import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import patch_sglang  # noqa: E402


class ApplyTests(unittest.TestCase):
    def test_replaces_an_anchor_found_once(self):
        patch = patch_sglang.Patch("x.py", "b = 2\n", "b = 3\n")
        self.assertEqual(patch_sglang.apply(patch, "a = 1\nb = 2\n"), "a = 1\nb = 3\n")

    def test_refuses_a_missing_or_repeated_anchor(self):
        patch = patch_sglang.Patch("x.py", "b = 2\n", "b = 3\n")
        for source in ("a = 1\n", "b = 2\nb = 2\n"):
            with self.assertRaises(ValueError):
                patch_sglang.apply(patch, source)

    def test_every_patch_changes_its_anchor(self):
        self.assertGreaterEqual(len(patch_sglang.PATCHES), 3)
        for patch in patch_sglang.PATCHES:
            self.assertNotEqual(patch.anchor, patch.replacement)
            self.assertIn("unlimited-ocr-container", patch.replacement)

    def test_the_periodic_stop_no_longer_forces_eos_directly(self):
        stop = next(p for p in patch_sglang.PATCHES if "_tail_has_repeat" in p.anchor)
        self.assertIn("forced_cols.append(eos_id)", stop.anchor)
        self.assertNotIn("forced_cols.append(eos_id)", stop.replacement)
        self.assertIn("_uocr_periodic_stop(", stop.replacement)


if __name__ == "__main__":
    unittest.main()
