"""K4: kiểm k4_citation_sheet.py (không mạng). Chạy: python -m unittest test_k4_citation_sheet"""
import csv
import io
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout

import k4_citation_sheet as s

ARTS = {1: (0, 100), 2: (100, 250), 3: (250, 400)}


class HintTest(unittest.TestCase):
    def test_sources_are_mapped_to_articles_by_character_span(self):
        record = {"post_hits": [{"chunk_index": "0", "start_char": "90", "end_char": "160"},
                                {"chunk_index": "7", "start_char": "None", "end_char": "None"}],
                  "message": {"rag_sources": [{"chunk_index": 0}, {"chunk_index": 7}]}}
        self.assertEqual(s.source_articles(record, ARTS), {"Điều 1", "Điều 2", "?"})

    def test_hint_reports_missing_gold_in_answer_and_sources(self):
        self.assertEqual(s.hint("x", set(), ["Điều 2"], refused=True), "từ chối")
        self.assertEqual(s.hint("Theo Điều 2 và Điều 3", {"Điều 2", "Điều 9"}, ["Điều 2"], refused=False),
                         "trả lời: thêm Điều 3 | nguồn: đủ căn cứ (2 điều)")
        self.assertEqual(s.hint("Không nêu", {"Điều 9"}, ["khoản 1 Điều 2"], refused=False),
                         "trả lời: không nêu điều nào | nguồn: THIẾU Điều 2 (1 điều)")


class ScoreTest(unittest.TestCase):
    def test_unmarked_cells_block_the_score_and_refusals_do_not_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / s.SHEET
            with path.open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["qid", "cham_R1", "cham_R3"])
                w.writeheader()
                w.writerows([{"qid": "a", "cham_R1": "1", "cham_R3": "1"}, {"qid": "b", "cham_R1": "r", "cham_R3": ""},
                             {"qid": "c", "cham_R1": "0", "cham_R3": "1"}, {"qid": "d", "cham_R1": "1", "cham_R3": "0"}])
            out = io.StringIO()
            with redirect_stdout(out):
                s.score(path, ["R1", "R3"])
            self.assertIn("R1: Citation Accuracy 2/4 = 50.0% (từ chối nhầm 1", out.getvalue())
            self.assertIn("R3: còn 1/4 ô chưa chấm", out.getvalue())


if __name__ == "__main__":
    unittest.main()
