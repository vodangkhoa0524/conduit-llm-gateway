"""K3: kiểm k3_index.py không mạng (backend giả). Chạy: python -m unittest test_k3_index"""
import unittest
from unittest import mock

import eval_rag_product as runner
import k3_index as k


def step(config, name):
    return next(s for s in config["pipeline"] if s["step"] == name)


class ConfigTest(unittest.TestCase):
    def test_large_budget_and_scope_codes_change_only_the_retrieve_step(self):
        c = k.code_configs()
        large = {"context_chars": 10000, "max_chunks": 40}
        expected = {"R3S": ("R3", {"context_chars": 5000, "document_scope": True}),
                    "R3SL": ("R3", large | {"document_scope": True}), "R3L": ("R3", large),
                    "R4L": ("R4", large | {"bm25": True, "bm25_metadata": True})}
        for code, (base, params) in expected.items():
            self.assertEqual(params, step(c[code], "retrieve")["params"], code)
            self.assertEqual(c[base]["chunking"], c[code]["chunking"], code)
            self.assertEqual([s for s in c[base]["pipeline"] if s["step"] != "retrieve"],
                             [s for s in c[code]["pipeline"] if s["step"] != "retrieve"], code)
            self.assertEqual("meta", k.index_of(code))
            self.assertNotIn(code, runner.DEFAULT_CODES)
            self.assertIsNone(runner.rag_config_for({}, "qasper", code))

    def test_codes_share_indexes_and_only_differ_where_intended(self):
        c = k.code_configs()
        self.assertEqual(c["R1"]["chunking"], c["R2"]["chunking"])
        self.assertEqual(c["R3"]["chunking"], c["R4"]["chunking"])
        self.assertTrue(c["R3"]["chunking"]["params"]["metadata_prefix"])
        self.assertNotIn("metadata_prefix", c["R1"]["chunking"]["params"])
        self.assertEqual(step(c["R1"], "retrieve")["params"], {"context_chars": 5000})
        self.assertEqual(step(c["R2"], "retrieve")["params"], {"context_chars": 5000, "bm25": True})
        # R2h: cùng kho plain với R1/R2, tiêu đề chỉ vào BM25
        self.assertEqual(c["R2h"]["chunking"], c["R1"]["chunking"])
        self.assertEqual(step(c["R2h"], "retrieve")["params"],
                         {"context_chars": 5000, "bm25": True, "bm25_metadata": True})
        self.assertEqual(step(c["R4"], "retrieve")["params"],
                         {"context_chars": 5000, "bm25": True, "bm25_metadata": True})
        # Cùng pipeline và chunking với cấu hình mặc định của runner.
        self.assertEqual(c["R1"], runner.default_rag_config("R1") | {"pipeline": c["R1"]["pipeline"]})
        self.assertEqual([s["step"] for s in c["R1"]["pipeline"]],
                         [s["step"] for s in runner.default_rag_config("R1")["pipeline"]])
        for code in c:
            runner.check_config(c[code])

    def test_manifest_points_codes_to_the_agent_of_their_index(self):
        m = k.manifest("http://x/api", {("qasper", "plain"): "A", ("qasper", "meta"): "B", ("mlqa", "plain"): "C"},
                       {"qasper": {"1.txt": "1"}, "mlqa": {"Adele.txt": "Adele"}}, ["plain", "meta"], "dev")
        self.assertEqual(m["datasets"]["qasper"]["agents"], {"R1": "A", "R2": "A", "R2h": "A"} | dict.fromkeys(("R3", "R4", "R3S", "R3SL", "R3L", "R4L"), "B"))
        self.assertEqual(m["datasets"]["qasper"]["question_mode"], "title+question")
        self.assertEqual(m["datasets"]["mlqa"]["agents"], {"R1": "C", "R2": "C", "R2h": "C"})
        self.assertNotIn("question_mode", m["datasets"]["mlqa"])
        self.assertEqual(m["datasets"]["mlqa"]["data"], ["data/prepared-k1/mlqa/dev"])
        self.assertEqual(sorted(m["rag_config"]), ["R1", "R2", "R2h", "R3", "R3L", "R3S", "R3SL", "R4", "R4L"])

    def test_runner_refuses_r3_on_a_plain_index(self):
        docs = {"1": "text"}
        spec = {"files": {"1.txt": "1"}}

        def kb(params):
            return [{"file_name": "1.txt", "status": "ready", "created_at": "t",
                     "chunking_used": {"kb_type": "vector", "requested_method": "structure", "method": "structure",
                                       "params": params}}]

        c = k.code_configs()
        runner.check_knowledge_base(kb(k.INDEXES["meta"]["params"]), spec, docs, c["R3"])
        runner.check_knowledge_base(kb(k.INDEXES["plain"]["params"]), spec, docs, c["R2"])
        with self.assertRaises(runner.Stop):
            runner.check_knowledge_base(kb(k.INDEXES["plain"]["params"]), spec, docs, c["R3"])


class LawTest(unittest.TestCase):
    """K4: kho luật, ứng viên S1000 và R5 = cấu hình chọn trên dev (đăng ký trước 27/12)."""

    def test_s1000_is_structure_1000_like_the_offline_pre_measure(self):
        c = k.code_configs()["S1000"]
        self.assertEqual(c["chunking"], {"method": "structure",
                                         "params": {"chunk_size": 1000, "overlap": 0, "min_size": 200}})
        self.assertEqual(step(c, "retrieve")["params"], {"context_chars": 5000})
        self.assertEqual(step(c, "filter_relevance")["params"], step(k.code_configs()["R1"], "filter_relevance")["params"])
        self.assertEqual(k.index_of("S1000"), "s1000")
        self.assertNotIn("s1000", k.EVAL_INDEXES["mlqa"])

    def test_legal_index_cuts_to_clauses_and_is_only_for_the_law(self):
        c = k.code_configs()
        self.assertEqual(c["RL"]["chunking"], {"method": "legal",
                                               "params": {"chunk_size": 500, "overlap": 0, "min_size": 200}})
        self.assertEqual(step(c["RL2"], "retrieve")["params"], {"context_chars": 5000, "bm25": True})
        self.assertEqual((k.index_of("RL"), k.index_of("RL2")), ("legal", "legal"))
        self.assertIn("legal", k.EVAL_INDEXES[k.LAW])
        self.assertNotIn("legal", k.EVAL_INDEXES["qasper"])

    def test_runner_does_not_mix_the_500_and_1000_indexes(self):
        docs, spec = {"1": "text"}, {"files": {"1.txt": "1"}}

        def kb(index):
            return [{"file_name": "1.txt", "status": "ready", "created_at": "t",
                     "chunking_used": {"kb_type": "vector", "requested_method": "structure", "method": "structure",
                                       "params": dict(k.INDEXES[index]["params"])}}]

        c = k.code_configs()
        runner.check_knowledge_base(kb("s1000"), spec, docs, c["S1000"])
        with self.assertRaises(runner.Stop):
            runner.check_knowledge_base(kb("s1000"), spec, docs, c["R1"])
        with self.assertRaises(runner.Stop):
            runner.check_knowledge_base(kb("plain"), spec, docs, c["S1000"])

    def law_manifest(self, r5):
        agents = {(k.LAW, i): i.upper() for i in k.EVAL_INDEXES[k.LAW]}
        return k.manifest("http://x/api", agents, {k.LAW: {"luat.txt": "luat"}}, list(k.INDEXES), "test", r5)

    def test_chosen_code_becomes_r5_for_the_runner(self):
        m = self.law_manifest({k.LAW: "S1000"})
        entry = m["datasets"][k.LAW]
        self.assertEqual(entry["data"], ["data/prepared-k4/luat-dat-dai/test"])
        self.assertEqual(entry["agents"]["R5"], "S1000")
        self.assertEqual(entry["agents"]["R1"], "PLAIN")
        self.assertEqual(m["r5_choice"], {k.LAW: "S1000"})
        self.assertEqual(runner.rag_config_for(m, k.LAW, "R5"), k.code_configs()["S1000"])
        self.assertEqual(runner.rag_config_for(m, k.LAW, "R0"), k.code_configs()["R0"])
        self.assertIsNone(runner.rag_config_for(m, "mlqa", "R5"))      # bộ khác chưa chọn R5
        self.assertNotIn("R5", self.law_manifest({})["datasets"][k.LAW]["agents"])

    def test_bad_r5_choice_stops_before_any_network_call(self):
        for bad in ({k.LAW: "R9"}, {k.LAW: "R5"}, {"mlqa": "R1"}):
            with self.assertRaises(k.Stop):
                self.law_manifest(bad)
        with mock.patch.object(k, "Backend") as backend, self.assertRaises(SystemExit):
            k.main(["--mode", "real", "--confirm-cost", "--max-usd", "1", "--datasets", k.LAW,
                    "--indexes", "plain", "--r5", f"{k.LAW}=S1000"])            # chưa nạp s1000 trong lần này
        backend.assert_not_called()
        with mock.patch.object(k, "Backend") as backend, self.assertRaises(SystemExit):
            k.main(["--mode", "real", "--confirm-cost", "--max-usd", "1", "--r5", "S1000"])
        backend.assert_not_called()

    @unittest.skipUnless((k.data_dir(k.LAW) / "files.json").exists(), "chưa chạy prepare_k4.py")
    def test_law_files_load_from_prepared_k4(self):
        self.assertEqual(list(k.load_files(k.LAW).values()), ["luat-dat-dai-47-2026-qh16"])


class FakeBackend:
    """Kho giả: tệp tải lên ở processing, mỗi lần GET danh sách thì 2 tệp đầu chuyển ready (giống 2 luồng nạp).
    Tệp trong `fail_once` lỗi ở lần nạp đầu."""

    def __init__(self, fail_once=()):
        self.items, self.uploads, self.deleted, self.max_processing = {}, [], [], 0
        self.fail_once = set(fail_once)

    def json(self, method, path, payload=None):
        if method == "GET":
            done = 0
            for item in self.items.values():
                if item["status"] == "processing" and done < 2:
                    failed = item["file_name"] in self.fail_once
                    self.fail_once.discard(item["file_name"])
                    item["status"] = "failed" if failed else "ready"
                    done += 1
            return [dict(i) for i in self.items.values()]
        if method == "DELETE":
            kb_id = path.rsplit("/", 1)[1]
            self.deleted.append(self.items.pop(kb_id)["file_name"])
            return None
        raise AssertionError(method)

    def upload(self, agent_id, path):
        kb_id = f"kb{len(self.uploads)}"
        self.uploads.append(path.name)
        self.items[kb_id] = {"id": kb_id, "file_name": path.name, "status": "processing",
                             "chunking_used": {"requested_method": "structure",
                                               "params": dict(k.INDEXES["plain"]["params"])}}
        self.max_processing = max(self.max_processing,
                                  sum(1 for i in self.items.values() if i["status"] == "processing"))
        return self.items[kb_id]


class IndexFilesTest(unittest.TestCase):
    def setUp(self):
        self.files = {f"{n}.txt": str(n) for n in range(9)}

    def test_uploads_are_throttled_and_failed_files_are_uploaded_again(self):
        fake = FakeBackend(fail_once={"3.txt"})
        k.index_files(fake, "A", "qasper", "plain", self.files, in_flight=4, retries=2, poll=0)
        self.assertLessEqual(fake.max_processing, 4)
        self.assertEqual(fake.deleted, ["3.txt"])
        self.assertEqual(sorted(fake.uploads), sorted(list(self.files) + ["3.txt"]))
        self.assertTrue(all(i["status"] == "ready" for i in fake.items.values()))

    def test_a_file_outside_the_corpus_or_indexed_differently_stops_the_run(self):
        fake = FakeBackend()
        fake.items["x"] = {"id": "x", "file_name": "other.txt", "status": "ready", "chunking_used": {}}
        with self.assertRaises(k.Stop):
            k.index_files(fake, "A", "qasper", "plain", self.files, 4, 2, 0)
        fake = FakeBackend()
        fake.items["y"] = {"id": "y", "file_name": "1.txt", "status": "ready",
                           "chunking_used": {"requested_method": "structure", "params": {"chunk_size": 1000}}}
        with self.assertRaises(k.Stop):
            k.index_files(fake, "A", "qasper", "plain", self.files, 4, 2, 0)

    def test_a_file_that_keeps_failing_stops_the_run(self):
        class AlwaysFail(FakeBackend):
            def json(self, method, path, payload=None):
                if method == "GET":
                    for item in self.items.values():
                        item["status"] = "failed"
                    return [dict(i) for i in self.items.values()]
                return super().json(method, path, payload)

        with self.assertRaises(k.Stop):
            k.index_files(AlwaysFail(), "A", "qasper", "plain", {"1.txt": "1"}, 4, 1, 0)


if __name__ == "__main__":
    unittest.main()
