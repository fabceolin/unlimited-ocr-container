"""Tests for the Unlimited-OCR-2 runner checks and the v2 Markdown converter.

Run from the repository root:
    python -m unittest tests/test_unlimited_ocr2.py
"""

import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))  # gpu_infer imports pdf_raster as a top-level module

import gpu_infer  # noqa: E402
import grounding_to_markdown as g2m  # noqa: E402

HEADER = "<BLOCK>header[10, 10, 900, 40]<FORK>ÓRGÃO X"
FOOTER = "<BLOCK>footer[10, 950, 900, 970]<FORK>Edital 1/2025<BLOCK>page_number[960, 970, 980, 990]<FORK>{n}"


def page(n: int, *blocks: str) -> str:
    return "<PAGE>" + HEADER + "".join(blocks) + FOOTER.format(n=n)


class V2ConverterTests(unittest.TestCase):
    def convert(self, doc: str, gfm: bool = False) -> str:
        return g2m.v2_to_markdown(g2m.parse_v2_document(doc), gfm=gfm)

    def test_cross_text_joins_append_text_and_drops_chrome(self):
        doc = page(1, "<BLOCK>cross_text[1, 900, 9, 920]<FORK>A empresa deverá atender qualquer") + page(
            2, "<BLOCK>append_text[1, 50, 9, 60]<FORK>que seja a quantidade."
        )
        md = self.convert(doc)
        self.assertIn("A empresa deverá atender qualquer que seja a quantidade.", md)
        self.assertNotIn("ÓRGÃO X", md)
        self.assertNotIn("Edital 1/2025", md)

    def test_append_table_continues_cut_cell_and_adds_rows(self):
        t1 = "<table><tr><td>Item</td><td>Descrição</td></tr><tr><td>1</td><td>Desfibrilador com ECG</td></tr></table>"
        t2 = "<table><tr><td></td><td>através das pás</td></tr><tr><td>2</td><td>Monitor</td></tr></table>"
        doc = page(1, f"<BLOCK>table[1, 100, 9, 900]<FORK>{t1}") + page(2, f"<BLOCK>append_table[1, 50, 9, 300]<FORK>{t2}")
        md = self.convert(doc, gfm=True)
        self.assertIn("| 1 | Desfibrilador com ECG através das pás |", md)
        self.assertIn("| 2 | Monitor |", md)
        self.assertEqual(md.count("| --- |"), 1, "one merged table, one header separator")

    def test_table_with_spans_stays_html_after_merge(self):
        t1 = '<table><tr><td colspan="2">Lote 1</td></tr><tr><td>1</td><td>A</td></tr></table>'
        t2 = "<table><tr><td>2</td><td>B</td></tr></table>"
        doc = page(1, f"<BLOCK>table[1, 1, 9, 9]<FORK>{t1}") + page(2, f"<BLOCK>append_table[1, 1, 9, 9]<FORK>{t2}")
        md = self.convert(doc, gfm=True)
        self.assertIn(t1, md)
        self.assertIn(t2, md)

    def test_title_level_maps_to_heading_depth(self):
        doc = page(1, "<BLOCK>title<LEVEL2>[1, 1, 9, 9]<FORK>3. CONDIÇÕES")
        self.assertIn("## 3. CONDIÇÕES", self.convert(doc))


class ReadOutputTests(unittest.TestCase):
    def test_v2_document_wins_over_per_page_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            doc = page(1, "<BLOCK>text[1, 1, 9, 9]<FORK>Objeto da licitação")
            (out / "input.v2.md").write_text(doc, encoding="utf-8")
            (out / "input_page_0001.md").write_text(doc[len("<PAGE>"):], encoding="utf-8")
            self.assertIn("Objeto da licitação", g2m.read_output(out))
            self.assertEqual(g2m.read_output(out, raw=True), doc)

    def test_v1_per_page_files_still_convert(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "input_page_0001.md").write_text(
                "<|det|>text [1, 1, 9, 9]<|/det|>Objeto da licitação.", encoding="utf-8"
            )
            self.assertIn("Objeto da licitação.", g2m.read_output(out))

    def test_empty_directory_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                g2m.read_output(Path(tmp))


class LoopCutTests(unittest.TestCase):
    LOOP = "<BLOCK>text[1, 100, 9, 120]<FORK>Gerência de Contratos. " + "Ajuste " * 40 + "Aju"

    def test_a_loop_keeps_one_copy_and_marks_its_page(self):
        doc = page(1, "<BLOCK>text[1, 50, 9, 60]<FORK>Primeira página.") + page(2, self.LOOP)
        md = g2m.v2_to_markdown(g2m.parse_v2_document(doc))
        self.assertIn("Gerência de Contratos. Ajuste", md)
        self.assertEqual(md.count("Ajuste"), 1)
        self.assertEqual(md.count(g2m.LOOP_CUT_NOTE), 1)
        self.assertLess(md.index("<!-- página 2 -->"), md.index(g2m.LOOP_CUT_NOTE))

    def test_a_page_without_a_loop_has_no_note(self):
        md = g2m.v2_to_markdown(g2m.parse_v2_document(page(1, "<BLOCK>text[1, 50, 9, 60]<FORK>Texto.")))
        self.assertNotIn(g2m.LOOP_CUT_NOTE, md)

    def test_raw_output_keeps_the_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "input.v2.md").write_text(page(1, self.LOOP), encoding="utf-8")
            self.assertEqual(g2m.read_output(Path(tmp), raw=True).count("Ajuste"), 40)
            self.assertEqual(g2m.read_output(Path(tmp)).count("Ajuste"), 1)


class PageProblemTests(unittest.TestCase):
    def test_clean_page_has_no_problem(self):
        body = HEADER + "<BLOCK>text[1, 1, 9, 9]<FORK>" + " ".join(f"palavra{i}" for i in range(300))
        self.assertIsNone(gpu_infer.page_problem(body))

    def test_chrome_only_page_is_empty(self):
        self.assertEqual(gpu_infer.page_problem(HEADER + FOOTER.format(n=28)), "empty")

    def test_word_loop_is_detected(self):
        body = "<BLOCK>append_table[1, 1, 9, 9]<FORK>" + "cabo de alimentação para 12 VDC com conector tipo acendedor; " * 40
        self.assertEqual(gpu_infer.page_problem(body), "loop")

    def test_character_and_empty_cell_loops_are_detected(self):
        body = "<BLOCK>text[1, 1, 9, 9]<FORK>As pais adivos" + "肖" * 600 + "<table><tr>" + "<td></td>" * 400
        self.assertEqual(gpu_infer.page_problem(body), "loop")

    def test_a_phrase_repeated_across_a_page_is_not_a_loop(self):
        # F01565: "companhia de tecnologia da informação do estado de" eleven times, each in its own act.
        acts = "".join(
            f"<BLOCK>text[1, {i}, 9, {i + 1}]<FORK>Extrato {i}. Contratante: Companhia de Tecnologia da "
            f"Informação do Estado de Minas Gerais. Objeto: serviço {i}; valor R$ {i},00.\n"
            for i in range(11)
        )
        self.assertIsNone(gpu_infer.page_problem(acts))

    def test_a_run_of_empty_blocks_is_a_loop(self):
        # F01466: empty text blocks whose box moves down 6 points each time, to the page cap.
        empty = "".join(f"<BLOCK>text[210, {y}, 275, {y + 6}]<FORK>\n" for y in range(100, 700, 6))
        self.assertEqual(gpu_infer.page_problem("<BLOCK>text[1, 1, 9, 9]<FORK>Portaria 12.\n" + empty), "loop")

    def test_split_pages_ignores_text_before_first_marker_only_when_blank(self):
        self.assertEqual(gpu_infer.split_pages("<PAGE>a<PAGE>b"), ["a", "b"])
        self.assertEqual(gpu_infer.split_pages("x<PAGE>b"), ["x", "b"])


class RunnerArgsTests(unittest.TestCase):
    def test_v1_flags_still_parse(self):
        args = gpu_infer.parse_args(
            ["--pdf", "/data/input.pdf", "--output_dir", "/o", "--image_mode", "base",
             "--concurrency", "8", "--gpu", "0", "--server_log", "/l/s.log"]
        )
        self.assertEqual((args.image_mode, args.concurrency, args.gpu), ("base", 8, "0"))

    def test_payload_asks_the_server_to_end_a_periodic_tail(self):
        args = gpu_infer.parse_args(["--pdf", "x.pdf"])
        params = gpu_infer.build_payload(args, [{}, {}], "processor", "gundam")["custom_params"]
        self.assertEqual(
            (params["rep_min_pattern_size"], params["rep_max_pattern_size"], params["rep_min_count"]), (1, 64, 30)
        )
        # The patched server turns the page on a periodic tail, so EOS cannot end a window early.
        self.assertEqual(params["page_token_id"], gpu_infer.PAGE_TOKEN_ID)

    def test_defaults_fit_a_12gb_card(self):
        args = gpu_infer.parse_args(["--pdf", "x.pdf"])
        self.assertEqual(args.image_mode, "gundam")
        self.assertEqual((args.page_window, args.max_page_tokens, args.mem_fraction), (2, 12000, 0.72))
        self.assertFalse(args.no_decode_cuda_graph)
        self.assertIn("--cuda-graph-backend-decode", gpu_infer.server_command(args, "/m"))


if __name__ == "__main__":
    unittest.main()
