"""Tests for the loop detector that the API and the GPU runner share.

Run from the repository root:
    python -m pytest tests/test_loop_guard.py
"""

import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import loop_guard  # noqa: E402


class FindLoopsTests(unittest.TestCase):
    def test_a_word_repeated_forty_times_is_a_loop(self):
        text = "Gerência de Contratos. " + "Ajuste\n" * 40
        loops = loop_guard.find_loops(text)
        self.assertEqual(len(loops), 1)
        self.assertGreaterEqual(loops[0].copies, 39)

    def test_eight_copies_of_a_phrase_are_legitimate(self):
        # The most copies a normal page held in the 611-page corpus of 12/12/2026.
        self.assertEqual(loop_guard.find_loops("Total geral: R$ 0,00; " * 8), [])

    def test_digit_only_loop_is_a_loop(self):
        # F01576: "000." repeated 4,465 times; it has no letter.
        self.assertEqual(len(loop_guard.find_loops("Valor 1." + "000." * 100)), 1)

    def test_a_single_character_needs_a_long_run(self):
        self.assertEqual(loop_guard.find_loops("Código 0" + "0" * 50), [])
        self.assertEqual(len(loop_guard.find_loops("Código 0" + "0" * 150)), 1)

    def test_empty_table_cells_are_legitimate_until_a_long_run(self):
        row = "<td></td>"
        self.assertEqual(loop_guard.find_loops("<table><tr>" + row * 50 + "</tr></table>"), [])
        self.assertEqual(len(loop_guard.find_loops("<table><tr>" + row * 300 + "</tr></table>")), 1)

    def test_dot_leaders_are_legitimate(self):
        self.assertEqual(loop_guard.find_loops("Capítulo 1 " + "." * 150 + " 12"), [])

    def test_a_cycle_of_three_table_rows_is_a_loop(self):
        # F01689: three rows of a balance sheet, 257 characters, repeated 87 times.
        rows = "".join(f"<tr><td>{name}</td><td></td><td></td><td></td><td></td></tr>"
                       for name in ("Realização da reserva de reavaliação", "Prejuízo líquido do exercício",
                                    "SALDO EM 31 DE Dezembro de 2004"))
        self.assertGreater(len(rows), 200)
        self.assertEqual(len(loop_guard.find_loops("<table>" + rows * 25)), 1)


class CutLoopsTests(unittest.TestCase):
    def test_keeps_the_first_copy_and_drops_a_tail_loop(self):
        text, cut = loop_guard.cut_loops("Texto. " + "Ajuste " * 40 + "Aju")
        self.assertEqual(text, "Texto. Ajuste")
        self.assertEqual(cut, 1)

    def test_keeps_the_text_after_a_loop_in_the_middle(self):
        text, cut = loop_guard.cut_loops("Início " + "abc " * 30 + "fim.")
        self.assertEqual(text, "Início abc fim.")
        self.assertEqual(cut, 1)

    def test_text_without_a_loop_is_unchanged(self):
        source = "Edital 12/2025. Objeto: aquisição de 8 notebooks."
        self.assertEqual(loop_guard.cut_loops(source), (source, 0))


class EmptyBlockRunTests(unittest.TestCase):
    def test_counts_consecutive_empty_text_blocks(self):
        empty = "".join(f"<BLOCK>text[210, {y}, 275, {y + 6}]<FORK>\n" for y in range(100, 400, 6))
        body = "<BLOCK>text[10, 10, 900, 40]<FORK>Edital" + empty + "<BLOCK>text[10, 900, 900, 940]<FORK>fim"
        self.assertEqual(loop_guard.empty_block_run(body), 50)

    def test_image_blocks_do_not_count(self):
        images = "<BLOCK>image[10, 10, 90, 90]<FORK>\n" * 30
        self.assertEqual(loop_guard.empty_block_run(images), 0)

    def test_identical_blocks_in_a_row_are_a_loop(self):
        # F01720: 367 blocks in a row, each with "1999 1999" and its own box.
        same = "".join(f"<BLOCK>text[747, {y}, 980, {y + 12}]<FORK>1999 1999\n" for y in range(100, 400, 12))
        self.assertEqual(loop_guard.same_block_run(same), 25)
        self.assertTrue(loop_guard.has_loop("<BLOCK>text[1, 1, 9, 9]<FORK>Edital\n" + same))
        two = "<BLOCK>text[1, 1, 9, 9]<FORK>CIRUSPAR\n" * 2
        self.assertEqual(loop_guard.same_block_run(two), 2)
        self.assertFalse(loop_guard.has_loop(two))

    def test_page_with_many_empty_blocks_is_a_loop(self):
        empty = "<BLOCK>text[210, 999, 274, 999]<FORK>\n" * 25
        self.assertTrue(loop_guard.has_loop("<BLOCK>text[1, 1, 9, 9]<FORK>Edital\n" + empty))
        self.assertFalse(loop_guard.has_loop("<BLOCK>text[1, 1, 9, 9]<FORK>Edital\n" + empty[: len(empty) // 25 * 2]))


class CutBlocksTests(unittest.TestCase):
    def block(self, content, label="text"):
        return {"label": label, "level": 0, "box": (1, 1, 9, 9), "content": content}

    def test_cuts_a_loop_inside_a_block(self):
        blocks, cut = loop_guard.cut_blocks([self.block("Gerência. " + "Ajuste " * 40)])
        self.assertEqual(blocks[0]["content"], "Gerência. Ajuste")
        self.assertEqual(cut, 1)

    def test_keeps_one_of_many_identical_blocks(self):
        blocks, cut = loop_guard.cut_blocks(
            [self.block("Edital")] + [self.block("1999 1999") for _ in range(30)] + [self.block("fim")]
        )
        self.assertEqual([b["content"] for b in blocks], ["Edital", "1999 1999", "fim"])
        self.assertEqual(cut, 1)

    def test_two_identical_blocks_stay(self):
        source = [self.block("CIRUSPAR"), self.block("CIRUSPAR")]
        self.assertEqual(loop_guard.cut_blocks(source), (source, 0))


if __name__ == "__main__":
    unittest.main()
