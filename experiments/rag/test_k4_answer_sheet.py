"""K4: kiểm k4_answer_sheet.py (không mạng). Chạy: python -m unittest test_k4_answer_sheet"""
import csv
import io
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout

import k4_answer_sheet as s

TEXT = "Điều 1. Một\nNội dung một.\nĐiều 2. Hai\n1. Khoản một.\n2. Khoản hai.\n"
ARTS = {1: (0, 26), 2: (26, len(TEXT))}


class EvidenceTest(unittest.TestCase):
    def test_span_inside_article_gets_the_article_title_and_gaps_are_marked(self):
        k1 = TEXT.index("1. Khoản")
        k2 = TEXT.index("2. Khoản")
        ev = s.evidence_text(TEXT, [{"start": k2, "end": len(TEXT)}, {"start": 0, "end": 26}], ARTS)
        self.assertEqual(ev, "Điều 1. Một\nNội dung một.\n[…]\n[Điều 2. Hai]\n2. Khoản hai.")
        joined = s.evidence_text(TEXT, [{"start": k1, "end": k2}, {"start": k2, "end": len(TEXT)}], ARTS)
        self.assertEqual(joined, "[Điều 2. Hai]\n1. Khoản một.\n2. Khoản hai.")

    def test_overlap_and_warnings(self):
        self.assertAlmostEqual(s.overlap("Khoản Hai mới", "khoản hai"), 2 / 3)
        q = {"evidence": [{"start": 0, "end": 6000}], "provisions": ["khoản 1 Điều 2"],
             "answers": ["Theo Điều 2 và Điều 5"], "date_mode": "law_as_published", "reference_date": None}
        w = s.warnings(q, "", 0.5)
        self.assertIn("trùng từ thấp (50%)", w)
        self.assertIn("6000 ký tự > ngân sách", w)
        self.assertIn("Điều 5 không có trong căn cứ", w)


class SummaryTest(unittest.TestCase):
    def test_lists_questions_to_fix_and_unchecked_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / s.SHEET
            with path.open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["qid", "dap_an_dung", "can_cu_dung"])
                w.writeheader()
                w.writerows([{"qid": "A", "dap_an_dung": "1", "can_cu_dung": "1"},
                             {"qid": "B", "dap_an_dung": "0", "can_cu_dung": "1"},
                             {"qid": "C", "dap_an_dung": "?", "can_cu_dung": ""}])
            out = io.StringIO()
            with redirect_stdout(out):
                s.summary(path)
            text = out.getvalue()
            self.assertIn("dap_an_dung: đúng 1, sai 1, chưa chắc 1, chưa kiểm 0", text)
            self.assertIn("can_cu_dung: đúng 2, sai 0, chưa chắc 0, chưa kiểm 1", text)
            self.assertIn("Cần sửa: B", text)
            self.assertIn("Chưa chắc: C", text)


if __name__ == "__main__":
    unittest.main()
