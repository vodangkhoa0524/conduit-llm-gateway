"""Kiểm tra prepare_k4 trên văn bản luật nhỏ tự soạn, không cần tệp docx hay golden thật."""
import unittest

import tempfile
import zipfile
import pathlib

from prepare_k4 import Stop, articles, docx_text, evidence_spans, normalize, subset

DOCX_XML = (
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
    "<w:p><w:r><w:t>Chương II</w:t></w:r></w:p>"
    '<w:p><w:r><w:t xml:space="preserve">QUYỀN HẠN CỦA NHÀ NƯỚC, </w:t></w:r><w:r><w:br/>'
    "<w:t>QUYỀN CỦA CÔNG DÂN</w:t></w:r></w:p>"
    "<w:p><w:r><w:t>________</w:t></w:r></w:p>"
    "<w:p><w:r><w:t>Điều 1. Phạm vi</w:t></w:r></w:p>"
    "</w:body></w:document>"
)

LAW = (
    "Chương I\nQUY ĐỊNH CHUNG\n"
    "Điều 1. Phạm vi\nLuật này quy định về đất.\n"
    "Điều 2. Quyền hạn\n"
    "1. Nhà nước có quyền sau:\na) Quyết định quy hoạch;\nb) Thu hồi đất;\nđ) Định giá đất.\n"
    "2. Ủy ban nhân dân cấp xã có quyền hạn sau:\na) Đăng ký đất;\nb) Hòa giải tranh chấp.\n"
    "3. Công dân có nghĩa vụ.\n"
    "Chương II\nĐIỀU KHOẢN THI HÀNH\n"
    "Điều 3. Hiệu lực\nLuật có hiệu lực.\n"
)


def spans_text(provision):
    return [LAW[s:e] for s, e in evidence_spans(LAW, provision, articles(LAW))]


class DocxTextTest(unittest.TestCase):
    def test_text_is_what_ai_service_stores(self):
        # Dòng có <w:br/> giữ khoảng trắng cuối; ai-service bỏ nó khi normalize, nên offset evidence phải tính trên
        # bản đã normalize, nếu không sẽ lệch với start_char/end_char của kho.
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "law.docx"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("word/document.xml", DOCX_XML)
            text = docx_text(path)
        self.assertEqual(text, normalize(text))
        self.assertIn("NHÀ NƯỚC,\nQUYỀN CỦA CÔNG DÂN", text)
        self.assertNotIn("____", text)


class ArticlesTest(unittest.TestCase):
    def test_article_stops_at_next_article_or_chapter(self):
        arts = articles(LAW)
        self.assertEqual(sorted(arts), [1, 2, 3])
        self.assertTrue(LAW[slice(*arts[2])].endswith("3. Công dân có nghĩa vụ.\n"))  # không lấn sang "Chương II"

    def test_duplicate_article_is_rejected(self):
        with self.assertRaises(Stop):
            articles("Điều 1. A\nx\nĐiều 1. B\ny\n")


class EvidenceSpansTest(unittest.TestCase):
    def test_whole_article(self):
        self.assertEqual(spans_text("Điều 1"), ["Điều 1. Phạm vi\nLuật này quy định về đất.\n"])

    def test_clause_list_with_va(self):
        self.assertEqual(spans_text("khoản 1 và 3 Điều 2")[1], "3. Công dân có nghĩa vụ.\n")
        self.assertEqual(len(spans_text("khoản 1, 2 và 3 Điều 2")), 3)

    def test_points_carry_the_clause_lead_line(self):
        got = spans_text("điểm a và b khoản 2 Điều 2")
        self.assertEqual(got, ["2. Ủy ban nhân dân cấp xã có quyền hạn sau:\n", "a) Đăng ký đất;\n",
                               "b) Hòa giải tranh chấp.\n"])

    def test_point_d_stroke_and_mixed_parts(self):
        got = spans_text("điểm đ khoản 1 và khoản 3 Điều 2")
        self.assertIn("đ) Định giá đất.\n", got)
        self.assertEqual(got[-1], "3. Công dân có nghĩa vụ.\n")

    def test_missing_provision_stops(self):
        for bad in ("Điều 9", "khoản 7 Điều 2", "điểm c khoản 2 Điều 2", "mục 1 Điều 2"):
            with self.assertRaises(Stop, msg=bad):
                spans_text(bad)


class SubsetTest(unittest.TestCase):
    def test_keeps_negatives_and_splits_answerable_by_category(self):
        qs = [{"qid": f"A{i:02d}", "answerable": True, "category": "scenario" if i < 30 else "direct"}
              for i in range(60)]
        qs += [{"qid": f"N{i}", "answerable": False, "category": "neg"} for i in range(5)]
        got = subset(qs)
        self.assertEqual(sum(not q["answerable"] for q in got), 5)
        answerable = [q for q in got if q["answerable"]]
        self.assertEqual(len(answerable), 43)
        self.assertEqual({q["category"] for q in answerable}, {"scenario", "direct"})
        self.assertEqual(got, subset(qs))  # cùng seed -> cùng tập


if __name__ == "__main__":
    unittest.main()
