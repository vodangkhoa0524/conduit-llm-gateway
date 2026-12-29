import collections
import unittest

import numpy as np

import eval_retrieval_combo as combo
import retrieval_diagnostics as d
import retrieval_experiments as x


def corpus(doc_lengths, size=100, prefix="s"):
    spans, by_doc = [], collections.defaultdict(dict)
    for doc, n in doc_lengths.items():
        for k in range(n):
            by_doc[doc][k] = len(spans)
            spans.append(d.Span(doc, k * size, (k + 1) * size, k, prefix, f"{doc}{k}".ljust(size, "x")))
    return spans, by_doc


class LostAtTest(unittest.TestCase):
    def check(self, expected, ev, ranked, chosen, lengths={"a": 40, "b": 100}):
        spans, by_doc = corpus(lengths)
        self.assertEqual(expected, d.lost_at({"start": ev[0], "end": ev[1]}, "a", ranked, chosen, spans, by_doc))

    def test_stage_is_where_the_evidence_sits_in_the_list(self):
        other = list(range(40, 140))
        self.check("CANDIDATE+wrong_doc", (500, 600), other, other[:5])
        self.check("BUDGET", (500, 600), [0, 9, 5], [0])
        self.check("RANKING", (500, 600), [0] + other[:30] + [5], [0])
        self.check("CANDIDATE", (500, 600), [0] + other[:30], [0])
        self.check("LABEL", (9000, 9100), [0], [0])

    def test_a_neighbour_is_reported_beside_the_stage_and_never_replaces_it(self):
        other = list(range(40, 140))
        self.check("CANDIDATE+neighbour", (500, 600), [4] + other[:99], [4])
        self.check("BUDGET+neighbour", (500, 600), [4, 9, 5], [4])
        self.check("RANKING+neighbour", (500, 600), [4] + other[:30] + [5], [4])
        self.check("BUDGET+partial+neighbour", (400, 800), [4, 5, 6], [4])

    def test_coverage_merges_overlapping_chunks_and_ignores_other_documents(self):
        spans, _ = corpus({"a": 3, "b": 3})
        ev = {"start": 50, "end": 150}
        self.assertEqual(0.5, d.coverage([0], spans, "a", ev))
        self.assertEqual(1.0, d.coverage([0, 1, 0], spans, "a", ev))
        self.assertEqual(0.0, d.coverage([3, 4], spans, "a", ev))


class RetrievalTest(unittest.TestCase):
    def test_select_follows_the_backend_budget_rule(self):
        spans, _ = corpus({"a": 30})
        self.assertEqual([0, 1, 2], d.select(list(range(30)), spans, 350))
        self.assertEqual([0], d.select([0, 1], spans, 10))
        self.assertEqual(20, len(d.select(list(range(30)), spans, 10 ** 6)))
        # Ngân sách lớn: cần cả ký tự lẫn max_chunks; chỉ tăng ký tự thì vẫn dừng ở 20 đoạn.
        many, _ = corpus({"a": 60})
        self.assertEqual(40, len(d.select(list(range(60)), many, 10 ** 6, 40)))
        self.assertEqual(25, len(d.select(list(range(60)), many, 2500, 40)))

    def test_bm25_and_rrf_match_the_reference_implementation(self):
        texts = ["luật đất đai mới", "đất đai", "giá đất đất đất", "không liên quan"]
        tokens = [combo.tokens(t) for t in texts]
        ref = combo.bm25_scores(set(combo.tokens("đất đai")), [collections.Counter(t) for t in tokens],
                                np.array([len(t) for t in tokens], float))
        want = [int(i) for i in np.argsort(-ref, kind="stable") if ref[i] > 0]
        self.assertEqual(want, d.Bm25(texts).rank("đất đai", 10))
        self.assertEqual(combo.rrf([1, 2, 3], [3, 4]), d.fuse([1, 2, 3], [3, 4]))

    def test_neighbours_stay_in_the_same_document_and_section(self):
        spans, by_doc = corpus({"a": 3, "b": 2})
        spans[2] = spans[2]._replace(prefix="other section")
        self.assertEqual([1, 0], x.with_neighbours([1], spans, by_doc, 3))
        self.assertEqual([3, 4], x.with_neighbours([3], spans, by_doc, 3))

    def test_a_title_inside_another_title_and_elsewhere_is_ambiguous(self):
        titles = {"1": "Deep Parsing", "2": "Deep Parsing of Tables"}
        q = "Compare Deep Parsing of Tables with Deep Parsing"
        self.assertEqual((None, q), x.named_document(q, titles))
        self.assertEqual("2", x.named_document("Deep Parsing of Tables: which data?", titles)[0])

    def test_named_document_needs_exactly_one_title(self):
        titles = {"1": "Deep Parsing", "2": "Deep Parsing of Tables", "3": "Other paper"}
        self.assertEqual(("2", "What data?"), x.named_document("deep parsing of tables What data?", titles))
        self.assertEqual(("1", "What data?"), x.named_document("Deep Parsing What data?", titles))
        for q in ("Deep Parsing and Other paper: which?", "What data?", "Deep Parsing", "Deep Parsings are what?"):
            self.assertEqual((None, q), x.named_document(q, titles))

    def test_the_rest_of_the_question_is_byte_identical_to_the_original(self):
        titles = {"1": "Deep Parsing"}
        for original in ("What data? ", " What data?", "which corpus is used?\n", "What (data) - exactly?"):
            self.assertEqual(("1", original), x.named_document("Deep Parsing " + original, titles))
        self.assertEqual(("1", "What data does use?"), x.named_document("What data does Deep Parsing use?", titles))


if __name__ == "__main__":
    unittest.main()
