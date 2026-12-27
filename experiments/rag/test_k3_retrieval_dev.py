"""K3: kiểm k3_retrieval_dev.py không mạng (backend giả, dữ liệu nhỏ tạm). Chạy: python -m unittest test_k3_retrieval_dev"""
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import eval_rag_product as p
import k3_index
import k3_retrieval_dev as k

FEES = "Tuition is ten million per term for every student in the regular programme. " * 6
LIBRARY = "The library opens at eight in the morning and closes at ten at night. " * 6
DOCS = {"d1": "# Fees\n\n" + FEES + "\n\n# Scholarships\n\n" + "Merit grants cover half the tuition. " * 8,
        "d2": "# Library\n\n" + LIBRARY}


def question(qid, doc_id, text, start=None, end=None):
    q = {"qid": qid, "doc_id": doc_id, "question": text, "answerable": start is not None,
         "answers": ["x"] if start is not None else []}
    q["evidence"] = [{"start": start, "end": end}] if start is not None else []
    return q


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name) / "dev"
        self.dir.mkdir()
        fees_at = DOCS["d1"].index("Tuition")
        lib_at = DOCS["d2"].index("The library")
        questions = [question("q1", "d1", "How much is tuition per term?", fees_at, fees_at + 60),
                     question("q2", "d2", "When does the library open?", lib_at, lib_at + 60),
                     question("q3", "d1", "Who is the dean of the faculty?"),
                     question("q4", "d1", "Tuition " + "per term " * 100, fees_at, fees_at + 60)]  # > 500 ký tự
        with open(self.dir / "docs.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps({"doc_id": d, "text": t}) + "\n" for d, t in DOCS.items())
        with open(self.dir / "questions.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(q) + "\n" for q in questions)
        agents = {("mlqa", "r0"): "a-r0", ("mlqa", "plain"): "a-plain", ("mlqa", "meta"): "a-meta",
                  ("mlqa", "s1000"): "a-s1000", ("mlqa", "legal"): "a-legal"}
        self.manifest = k3_index.manifest("http://mock/api", agents, {"mlqa": {"d1.md": "d1", "d2.md": "d2"}},
                                          list(k3_index.INDEXES), "dev")
        self.manifest["datasets"]["mlqa"]["data"] = [str(self.dir)]

    def backend(self):
        return k.MockBackend(self.manifest, {"mlqa": p.load_dataset(self.manifest["datasets"]["mlqa"])})


class CallGuardTest(unittest.TestCase):
    class Echo:
        def retrieval_test(self, agent, question):
            return {"hits": []}

        def knowledge_base(self, agent):
            return ["kb"]

    def test_counts_calls_and_stops_before_the_call_that_would_pass_a_cap(self):
        guard = k.CallGuard(self.Echo(), max_calls=2, max_usd=1.0)
        guard.retrieval_test("a", "one")
        guard.retrieval_test("a", "two")
        with self.assertRaises(p.Stop):
            guard.retrieval_test("a", "three")
        self.assertEqual(guard.calls, 2)
        self.assertEqual(guard.knowledge_base("a"), ["kb"])      # phương thức khác đi thẳng xuống backend

    def test_money_cap_is_checked_before_sending(self):
        guard = k.CallGuard(self.Echo(), max_calls=100, max_usd=k.PRICE_PER_TOKEN * 3)
        with self.assertRaises(p.Stop):
            guard.retrieval_test("a", "a much longer question than three tokens")
        self.assertEqual((guard.calls, guard.usd), (0, 0.0))


class CountTest(Fixture):
    def test_upper_bound_is_two_calls_per_question_and_code(self):
        out = k.count(self.manifest, ["mlqa"], list(k.CODES), None)
        self.assertEqual(out["by_dataset"]["mlqa"], {"questions": 4, "codes": 9, "retrieval_tests_max": 2 * 4 * 9})
        self.assertEqual(out["too_long"], 0)                  # 2.000 ký tự của backend, không phải 500 của runner
        self.assertGreater(out["usd_max"], 0)

    def test_codes_without_an_index_are_skipped(self):
        del self.manifest["datasets"]["mlqa"]["agents"]["R0"]
        self.assertEqual(k.count(self.manifest, ["mlqa"], list(k.CODES), None)["by_dataset"]["mlqa"]["codes"], len(k.CODES) - 1)


class MeasureTest(Fixture):
    def test_mock_run_covers_every_code_including_prefixed_indexes(self):
        backend, store = self.backend(), p.Store(":memory:")
        limit = p.MAX_QUESTION_CHARS
        rows, stopped = k.measure(self.manifest, ["mlqa"], list(k.CODES), backend, store, None)
        self.assertIsNone(stopped)
        self.assertEqual(p.MAX_QUESTION_CHARS, limit)          # không để lại thay đổi cho runner
        self.assertEqual(len(rows), 4 * len(k.CODES))
        self.assertFalse([r for r in rows if r["error"]])      # câu > 500 ký tự vẫn đo, R3/R4 định vị được
        self.assertEqual(sum(r.get("pre_unlocated") or 0 for r in rows), 0)
        self.assertEqual(backend.configs, {})                  # cấu hình agent trả về như cũ (chưa có gì)
        summary, compare = k.summarise(rows)
        self.assertEqual({s["config"] for s in summary}, set(k.CODES))
        by_code = {s["config"]: s for s in summary}
        self.assertEqual(by_code["R1"]["answerable"], 3)
        self.assertEqual(by_code["R1"]["pre_recall"], 1.0)
        self.assertEqual({(c["a"], c["b"]) for c in compare}, set(k.PAIRS))

    def test_second_run_reads_the_cache_and_sends_nothing(self):
        store = p.Store(":memory:")
        k.measure(self.manifest, ["mlqa"], ["R1"], self.backend(), store, None)
        guard = k.CallGuard(self.backend(), max_calls=0, max_usd=0.0)
        rows, stopped = k.measure(self.manifest, ["mlqa"], ["R1"], guard, store, None)
        self.assertIsNone(stopped)
        self.assertEqual((len(rows), guard.calls), (4, 0))

    def test_cap_stops_the_run_and_still_restores_the_config(self):
        backend = self.backend()
        backend.configs["a-plain"] = {"marker": "creator config"}
        guard = k.CallGuard(backend, max_calls=1, max_usd=1.0)
        _, stopped = k.measure(self.manifest, ["mlqa"], ["R1"], guard, p.Store(":memory:"), None)
        self.assertIn("trần", stopped)
        self.assertEqual(backend.configs["a-plain"], {"marker": "creator config"})


class MainTest(Fixture):
    def test_real_mode_needs_approval_flags_and_a_dev_manifest(self):
        path = self.dir.parent / "manifest.json"
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        with self.assertRaises(SystemExit), mock.patch.object(k.p, "HttpBackend") as http:
            k.main(["--mode", "real", "--manifest", str(path), "--max-calls", "5", "--max-usd", "1"])
        http.assert_not_called()                               # thiếu --confirm-cost: dừng trước khi tạo backend
        k.main(["--mode", "count", "--manifest", str(path)])   # manifest dev: được
        self.manifest["datasets"]["mlqa"]["data"] = [str(self.dir.parent / "test")]
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        with self.assertRaises(SystemExit):
            k.main(["--mode", "count", "--manifest", str(path)])


if __name__ == "__main__":
    unittest.main()
