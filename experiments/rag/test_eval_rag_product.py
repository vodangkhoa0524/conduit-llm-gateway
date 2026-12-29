"""Test offline cho runner H3, thống kê, chế độ cache-only và các nhánh H2. Không mạng.
Chạy: python -m unittest test_eval_rag_product"""
import csv
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import eval_rag_e2e as e2e
import eval_rag_product as p
import k3_index
import h2_experiment as h2
import rag_stats
import usage_report

DOCS = {"d1": "Tuition is ten million per term. " * 40, "d2": "The library opens at eight. " * 40}


def question(qid, answerable=True, text="How much is tuition per term?"):
    return {"qid": qid, "doc_id": "d1", "question": text, "answerable": answerable,
            "answers": ["ten million"] if answerable else [],
            "evidence": [{"start": 0, "end": 32}] if answerable else []}


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = pathlib.Path(self.tmp.name)
        with open(self.dir / "docs.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps({"doc_id": k, "text": v}) + "\n" for k, v in DOCS.items())
        with open(self.dir / "questions.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(q) + "\n" for q in (question("q1"), question("q2", text="When is the library?"),
                                                         question("q3", answerable=False, text="Who is the dean?")))
        self.manifest = {"model": "gpt-4o-mini",
                         "datasets": {"qasper": {"data": [str(self.dir)], "agents": {"R0": "a0", "R1": "a1"}}}}

    def backend(self):
        return p.MockBackend(self.manifest, {"qasper": p.load_dataset(self.manifest["datasets"]["qasper"])})

    def run_mock(self, backend, store, codes=("R0", "R1"), guard=None, **kw):
        guard = guard or p.Guard(100, 1.0)
        stopped = p.run(self.manifest, ["qasper"], list(codes), backend, store, guard, self.dir / "raw.jsonl", **kw)
        rows = [p.process(json.loads(x)) for x in (self.dir / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
        return stopped, rows, guard


class ConfigTest(unittest.TestCase):
    def test_default_config_uses_the_character_budget_and_the_locked_gate(self):
        steps = {s["step"]: s for s in p.default_rag_config("R1")["pipeline"]}
        self.assertEqual({"context_chars": 5000}, steps["retrieve"]["params"])
        self.assertEqual({"max_distance": 0.67, "gate_only": True}, steps["filter_relevance"]["params"])
        self.assertFalse(steps["recall_memory"]["enabled"])
        self.assertFalse(steps["rewrite_query"]["enabled"])

    def test_pure_retrieval_turns_off_filter_and_web_search_only_on_a_copy(self):
        config = p.default_rag_config("R1")
        pure = {s["step"]: s["enabled"] for s in p.pure_retrieval(config)["pipeline"]}
        self.assertFalse(pure["filter_relevance"] or pure["web_search"])
        self.assertTrue(pure["retrieve"])
        self.assertTrue(all(s["enabled"] for s in config["pipeline"] if s["step"] == "filter_relevance"))

    def test_features_missing_from_the_backend_are_not_invented(self):
        for code in ("R2", "R3", "R4", "R5"):
            self.assertIsNone(p.rag_config_for({}, "qasper", code))
        custom = p.default_rag_config("R1")
        self.assertEqual(custom, p.rag_config_for({"rag_config": {"R5": {"qasper": custom}}}, "qasper", "R5"))
        self.assertIsNone(p.rag_config_for({"rag_config": {"R5": {"qasper": custom}}}, "mlqa", "R5"))

    def test_recall_memory_is_refused(self):
        config = p.default_rag_config("R1")
        config["pipeline"][2]["enabled"] = True
        with self.assertRaises(p.Stop):
            p.check_config(config)


class KnowledgeBaseTest(unittest.TestCase):
    def item(self, name="d1.md", method="structure", size=500, status="ready"):
        return {"file_name": name, "status": status, "created_at": "t",
                "chunking_used": {"method": method, "params": {"chunk_size": size, "overlap": 0, "min_size": 200}}}

    def check(self, kb, docs=("d1",)):
        return p.check_knowledge_base(kb, {}, dict.fromkeys(docs, "x"), p.default_rag_config("R1"))

    def test_accepts_the_exact_document_list(self):
        self.assertEqual({"d1.md": "d1"}, self.check([self.item()])[0])

    def test_rejects_stale_index_missing_extra_duplicate_and_unready(self):
        for kb, docs in (([self.item(method="fixed", size=1000)], ["d1"]), ([self.item(size=1000)], ["d1"]),
                         ([self.item()], ["d1", "d2"]), ([self.item(), self.item("zz.md")], ["d1"]),
                         ([self.item(), self.item()], ["d1"]), ([self.item(status="processing")], ["d1"])):
            with self.subTest(kb=kb, docs=docs), self.assertRaises(p.Stop):
                self.check(kb, docs)


class DatasetTest(Fixture):
    def test_missing_labels_are_an_error_not_unanswerable(self):
        with open(self.dir / "questions.jsonl", "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"qid": "x", "doc_id": "d1", "question": "?"}) + "\n")
        with self.assertRaises(p.Stop):
            p.load_dataset(self.manifest["datasets"]["qasper"])


class SseTest(unittest.TestCase):
    def test_done_message_is_returned(self):
        raw = 'event:chunk\ndata:{"delta":"a"}\n\nevent: done\ndata: {"message":{"content":"a"}}\n\n'
        self.assertEqual({"content": "a"}, p.parse_sse(raw))

    def test_error_event_or_cut_stream_raises(self):
        for raw in ('event:error\ndata:{"message":"Insufficient credit balance"}\n\n', 'event:chunk\ndata:{}\n\n'):
            with self.assertRaises(p.ApiError):
                p.parse_sse(raw)


class LocateTest(unittest.TestCase):
    def test_prefixed_index_is_located_like_the_plain_one(self):
        """Review K6 26/12: R3/R4 có metadata_prefix trong chunking.params; locate từng ném ValueError."""
        doc = "# Fees\n\n" + "Tuition is ten million per term. " * 40
        plain = p.default_rag_config("R1")
        prefixed = json.loads(json.dumps(plain))
        prefixed["chunking"]["params"]["metadata_prefix"] = True
        first = p.chunk(doc, "structure", {"size": 500, "overlap": 0, "min_size": 200})[1]
        hit = {"source_file": "d1.md", "chunk_index": 1, "text": first.text}
        want = p.locate(hit, {"d1.md": "d1"}, {}, {"d1": doc}, plain, {})
        self.assertIsNotNone(want)
        self.assertEqual(p.locate(hit, {"d1.md": "d1"}, {}, {"d1": doc}, prefixed, {}), want)


class RunnerTest(Fixture):
    def test_mock_run_scores_each_config_and_saves_the_retrieved_chunks(self):
        stopped, rows, guard = self.run_mock(self.backend(), p.Store(":memory:"))
        self.assertIsNone(stopped)
        self.assertEqual((6, 6), (len(rows), guard.calls))
        first = rows[0]
        self.assertEqual((0, 1, 1.0), (first["post_unlocated"], first["sources_match"], first["ctx_recall"]))
        self.assertNotIn("f1", rows[2])                      # câu không trả lời được
        summary, _ = p.summarise(rows)
        self.assertEqual(["R0", "R1"], [s["config"] for s in summary])
        self.assertIn("BACKEND GIẢ", p.markdown(summary, "mock"))
        self.assertIn("| R2 | chưa đo", p.markdown(summary, "mock"))

    def test_second_run_reuses_the_store_and_sends_nothing(self):
        backend, store = self.backend(), p.Store(str(self.dir / "s.sqlite"))
        self.addCleanup(store.db.close)
        self.run_mock(backend, store)
        sent = backend.sent
        _, rows, guard = self.run_mock(backend, store)
        self.assertEqual((sent, 0, 6), (backend.sent, guard.calls, len(rows)))

    def test_call_cap_stops_and_a_later_run_only_asks_the_rest(self):
        backend, store = self.backend(), p.Store(":memory:")
        stopped, rows, _ = self.run_mock(backend, store, guard=p.Guard(2, 1.0))
        self.assertIn("trần", stopped)
        self.assertEqual((2, 2), (backend.sent, len(rows)))
        self.assertIsNone(self.run_mock(backend, store)[0])
        self.assertEqual(6, backend.sent)

    def test_money_cap_stops_before_sending(self):
        backend = self.backend()
        stopped, _, _ = self.run_mock(backend, p.Store(":memory:"), guard=p.Guard(100, 0.001))
        self.assertEqual(0, backend.sent)
        self.assertIn("USD", stopped)

    def test_every_request_reserves_money_first_and_the_ledger_survives_a_resume(self):
        path = str(self.dir / "ledger.sqlite")
        store = p.Store(path)
        first = p.Guard(100, 1.0, store)
        backend = self.backend()
        self.run_mock(backend, store, guard=first)
        store.db.close()
        store = p.Store(path)
        self.addCleanup(store.db.close)
        resumed = p.Guard(100, 1.0, store)
        self.assertEqual((first.calls, first.usd), (resumed.calls, resumed.usd))
        self.assertEqual(6, resumed.calls)
        self.assertGreater(resumed.usd, 0)

    def test_money_cap_also_stops_retrieval_tests(self):
        backend = self.backend()
        with mock.patch.object(backend, "retrieval_test", side_effect=AssertionError("sent")):
            stopped, _, guard = self.run_mock(backend, p.Store(":memory:"), guard=p.Guard(100, 1e-9))
        self.assertIn("USD", stopped)
        self.assertEqual(0, guard.usd)

    def test_ceiling_grows_with_the_budget_and_missing_usage_keeps_it(self):
        small = p.default_rag_config("R1")
        large = k3_index.code_configs()["R3L"]
        # thêm 5.000 ký tự và 20 nhãn đoạn, tính theo byte
        self.assertAlmostEqual(p.turn_ceiling_usd(small, "q?") + 10000 * p.BYTES_PER_CHAR * p.CHAT_IN_USD,
                               p.turn_ceiling_usd(large, "q?"))
        guard = p.Guard(5, 1.0)
        ceiling = p.turn_ceiling_usd(small, "q?")
        guard.before_chat(ceiling)
        guard.settle(ceiling, None, False, "q?")
        self.assertEqual(ceiling, guard.usd)
        guard.before_chat(ceiling)
        guard.settle(ceiling, 0.0001, True, "q?")
        self.assertAlmostEqual(ceiling + 0.0001 + p.embed_ceiling_usd("q?") + p.suggestion_ceiling_usd("q?"), guard.usd)

    def test_unbudgeted_memory_step_is_refused(self):
        config = p.default_rag_config("R1")
        next(s for s in config["pipeline"] if s["step"] == "recall_memory")["enabled"] = True
        with self.assertRaisesRegex(p.Stop, "recall_memory"):
            p.turn_ceiling_usd(config, "q?")

    def test_a_locked_sample_runs_only_its_questions_and_reports_its_hash(self):
        sample = self.dir / "sample.json"
        sample.write_bytes(json.dumps({"datasets": {"qasper": {"qids": ["q1", "q3"], "smoke": ["q3"]}}}).encode())
        only, sha = p.load_sample(str(sample), "smoke")
        self.assertEqual(({"qasper": {"q3"}}, 64), (only, len(sha)))
        _, rows, _ = self.run_mock(self.backend(), p.Store(":memory:"), only=only)
        self.assertEqual(["q3", "q3"], [r["qid"] for r in rows])
        with self.assertRaisesRegex(p.Stop, "chỉ khớp"):
            p.pick([question("q1")], {"qasper": {"q1", "gone"}}, "qasper")

    def test_cli_rejects_zero_negative_nan_and_infinite_limits(self):
        path = self.dir / "manifest.json"
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        base = ["--mode", "real", "--manifest", str(path), "--confirm-cost", "--provider", "openai",
                "--usage-db", "x", "--store", str(self.dir / "real.sqlite")]
        bad = [("0", "0.1"), ("-1", "0.1"), ("45", "0"), ("45", "-0.1"), ("45", "nan"), ("45", "inf")]
        with mock.patch.object(p, "HttpBackend") as backend, mock.patch.object(sys, "stderr", io.StringIO()):
            for calls, usd in bad:
                with self.subTest(calls=calls, usd=usd), self.assertRaises(SystemExit) as raised:
                    p.main(base + [f"--max-calls={calls}", f"--max-usd={usd}"])
                self.assertEqual(2, raised.exception.code)
        backend.assert_not_called()
        self.assertFalse((self.dir / "real.sqlite").exists())

    def test_cache_of_one_provider_is_never_read_for_another(self):
        fake = p.Store(str(self.dir / "fake.sqlite"))
        self.addCleanup(fake.db.close)
        p.bind_provider(fake, "fake", False)
        fake.put("chat:x", {"message": {"content": "fake"}})
        p.bind_provider(fake, "fake", False)
        for replay in (False, True):
            with self.assertRaisesRegex(p.Stop, "thuộc nhà cung cấp"):
                p.bind_provider(fake, "openai", replay)
        untagged = p.Store(str(self.dir / "old.sqlite"))
        self.addCleanup(untagged.db.close)
        untagged.put("chat:x", {})
        with self.assertRaisesRegex(p.Stop, "không ghi nguồn"):
            p.bind_provider(untagged, "openai", False)
        p.bind_provider(untagged, "openai", True)    # chỉ đọc lại, không đóng dấu
        self.assertIsNone(untagged.get("provider"))

    def test_missing_or_mispriced_usage_keeps_the_reservation_and_stops(self):
        good = {"token_input": 1000, "token_output": 20, "cost_usd": 1000 * 0.15e-6 + 20 * 0.6e-6}
        self.assertIsNone(p.usage_problem(good))
        for usage in ({}, good | {"token_input": 0}, good | {"cost_usd": 0.0}, good | {"cost_usd": good["cost_usd"] * 2}):
            with self.subTest(usage=usage):
                backend, store = self.backend(), p.Store(":memory:")
                backend.put_config("a1", p.default_rag_config("R1"))
                guard = p.Guard(10, 1.0, store)
                guard.verify_usage = True
                with mock.patch.object(backend, "usage", return_value=usage), self.assertRaisesRegex(p.Stop, "usage_check"):
                    p.ask(backend, store, "chat:k", "a1", "q?", guard, False, p.default_rag_config("R1"))
                ceiling = p.turn_ceiling_usd(p.default_rag_config("R1"), "q?")
                self.assertAlmostEqual(ceiling, store.get("ledger")["usd"])
                with self.assertRaisesRegex(p.Stop, "usage_check"):    # chạy lại vẫn dừng, không gửi lại
                    p.ask(backend, store, "chat:k", "a1", "q?", guard, False, p.default_rag_config("R1"))
                self.assertEqual(1, backend.sent)

    def test_usage_report_splits_requests_by_kind(self):
        def line(call_type, max_tokens, tin, tout, status="success"):
            return "EVAL_USAGE " + json.dumps({"status": status, "call_type": call_type, "max_tokens": max_tokens,
                                               "prompt_tokens": tin, "completion_tokens": tout})

        report = usage_report.summarise([
            "INFO: noise", line("aembedding", None, 10, None), line("acompletion", 1024, 1000, 20),
            line("acompletion", 150, 100, 10), line("acompletion", 1024, None, None, "failure")])
        self.assertEqual({"embedding", "chat", "suggestion"}, set(report))
        self.assertEqual((2, 1), (report["chat"]["requests"], report["chat"]["failures"]))
        self.assertAlmostEqual(1000 * 0.15e-6 + 20 * 0.6e-6, report["chat"]["usd"])
        self.assertAlmostEqual(10 * 0.02e-6, report["embedding"]["usd"])

    def test_interrupted_request_is_adopted_not_resent(self):
        backend, store = self.backend(), p.Store(":memory:")
        real_send = backend.send

        def cut_after_server_answered(cid, q):
            real_send(cid, q)
            raise KeyboardInterrupt

        with mock.patch.object(backend, "send", cut_after_server_answered), self.assertRaises(KeyboardInterrupt):
            self.run_mock(backend, store, codes=("R1",))
        _, rows, guard = self.run_mock(backend, store, codes=("R1",))
        self.assertEqual((3, 2), (backend.sent, guard.calls))
        self.assertTrue(all(not r["error"] for r in rows))

    def test_failed_turns_are_not_refusals_and_three_in_a_row_stop_the_run(self):
        backend = self.backend()
        with mock.patch.object(backend, "send", side_effect=p.ApiError(200, "Chat provider error")):
            stopped, rows, _ = self.run_mock(backend, p.Store(":memory:"))
        self.assertIn("lỗi liên tiếp", stopped)
        summary, _ = p.summarise(rows)
        self.assertIsNone(summary[0]["false_refusal"])

    def test_wrong_model_is_flagged_and_stops(self):
        self.manifest["model"] = "other-model"
        stopped, rows, _ = self.run_mock(self.backend(), p.Store(":memory:"))
        self.assertTrue(stopped.startswith("wrong_model"))
        self.assertTrue(rows[0]["error"].startswith("wrong_model"))

    def test_long_question_is_recorded_not_truncated(self):
        with open(self.dir / "questions.jsonl", "w", encoding="utf-8") as fh:
            fh.write(json.dumps(question("long", text="x" * (p.MAX_QUESTION_CHARS + 1))) + "\n")
        backend = self.backend()
        _, rows, _ = self.run_mock(backend, p.Store(":memory:"))
        self.assertEqual(0, backend.sent)
        self.assertEqual("question_too_long_for_retrieval_test", rows[0]["error"])

    def test_count_and_offline_do_not_touch_a_backend(self):
        counted = p.count(self.manifest, ["qasper"], list(p.CONFIGS), None)
        self.assertEqual((6, 12), (counted["chat_calls"], counted["retrieval_tests"]))
        self.assertIn("qasper:R2", counted["skipped"])
        path = self.dir / "manifest.json"
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        out = self.dir / "out"
        with mock.patch.object(p.HttpBackend, "_open", side_effect=AssertionError("network")):
            p.main(["--mode", "mock", "--manifest", str(path), "--out", str(out)])
            before = (out / "summary.csv").read_text(encoding="utf-8")
            (out / "summary.csv").unlink()
            p.main(["--mode", "offline", "--out", str(out)])
        self.assertEqual(before, (out / "summary.csv").read_text(encoding="utf-8"))
        with open(out / "per_question.csv", encoding="utf-8") as fh:
            self.assertEqual(6, len(list(csv.DictReader(fh))))

    def test_real_mode_needs_explicit_approval_flags(self):
        path = self.dir / "manifest.json"
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        with self.assertRaises(SystemExit):
            p.main(["--mode", "real", "--manifest", str(path), "--max-calls", "5", "--max-usd", "1"])


class StatsTest(unittest.TestCase):
    def test_holm_is_monotone_and_capped(self):
        for got, want in zip(rag_stats.holm([0.04, 0.01, 0.5]), [0.08, 0.03, 0.5]):
            self.assertAlmostEqual(want, got)
        self.assertEqual([1.0, 1.0], rag_stats.holm([0.9, 0.8]))

    def test_paired_difference(self):
        same = rag_stats.paired([1, 0, 1], [1, 0, 1])
        self.assertEqual((0.0, 1.0), (same["diff"], same["p"]))
        better = rag_stats.paired([1] * 30, [0] * 30)
        self.assertEqual((1.0, 1.0, 1.0), (better["diff"], better["ci_low"], better["ci_high"]))
        self.assertLess(better["p"], 0.001)


class CacheAndRestoreTest(Fixture):
    """P0.5A (28/12): khóa cache, đọc lại K3, khôi phục chế độ, chat mất ngữ cảnh."""

    def test_fingerprint_covers_ranking_code_and_environment_but_not_credentials(self):
        for needle in ("KnowledgeBaseRepository", "KnowledgeRetrievalService", "RrfFusion", "StructuredRetrieval",
                       "V16__", "chunking.py", "chunk_context.py", "application.yml"):
            self.assertTrue(any(needle in f for f in p.VERSIONED), needle)
        before = p.code_version()
        with mock.patch.dict("os.environ", {"RAG_RELEVANCE_MAX_DISTANCE": "0.5"}):
            self.assertNotEqual(before, p.code_version())
        with mock.patch.dict("os.environ", {"RAG_EVAL_BUYER_PASSWORD": "x"}):
            self.assertEqual(before, p.code_version())
        real = pathlib.Path.read_text
        with mock.patch.object(pathlib.Path, "read_text", lambda f, **k: real(f, **k) + (
                " " if f.name == "KnowledgeBaseRepository.java" else "")):
            self.assertNotEqual(before, p.code_version())

    def test_old_cache_is_neither_reused_silently_nor_paid_for_again(self):
        backend = mock.Mock()
        backend.retrieval_test.return_value = [{"text": "new"}]
        store = p.Store(":memory:")
        self.addCleanup(store.db.close)
        store.put("ret:" + p.digest("a", "kb", {}, p.K3_VERSION, "q?"), {"hits": [{"text": "old"}]})
        args = (store, "a", "kb", {})
        with self.assertRaises(p.Stop):
            p.retrieve_all(backend, *args, "new-version", [question("q1", text="q?")])
        backend.retrieval_test.assert_not_called()
        replay = p.ReplayOnly(backend)
        got = p.retrieve_all(replay, *args, p.K3_VERSION, [question("q1", text="q?")])
        self.assertEqual("old", got["q1"]["hits"][0]["text"])
        with self.assertRaises(p.Stop):
            replay.send("c", "q?")
        store.refresh = True
        got = p.retrieve_all(backend, *args, "new-version", [question("q1", text="q?")])
        self.assertEqual("new", got["q1"]["hits"][0]["text"])
        self.assertIsNotNone(store.get("ret:" + p.digest("a", "kb", {}, p.K3_VERSION, "q?")))

    def test_restore_keeps_automatic_custom_and_unconfigured_agents(self):
        for setup, want in ((lambda b: b.put_automatic("a1"), ("automatic", p.default_rag_config("R1"))),
                            (lambda b: b.put_config("a1", p.default_rag_config("R0")),
                             ("custom", p.default_rag_config("R0"))),
                            (lambda b: None, (None, None))):
            backend, store = self.backend(), p.Store(":memory:")
            self.addCleanup(store.db.close)
            setup(backend)
            self.run_mock(backend, store, codes=("R1",))
            self.assertEqual(want, (backend.modes.get("a1"), backend.configs.get("a1")))
            self.assertIsNone(store.get("orig:a1"))

    def test_restore_after_a_killed_run_uses_the_first_saved_state(self):
        backend, store = self.backend(), p.Store(":memory:")
        self.addCleanup(store.db.close)
        backend.put_automatic("a1")
        store.put("orig:a1", backend.get_state("a1"))      # tiến trình trước bị giết sau khi đã đổi cấu hình
        backend.put_config("a1", p.default_rag_config("R0"))
        self.run_mock(backend, store, codes=("R1",))
        self.assertEqual("automatic", backend.modes["a1"])

    def test_restore_does_not_upgrade_an_old_automatic_snapshot(self):
        backend, store = self.backend(), p.Store(":memory:")
        self.addCleanup(store.db.close)
        old = p.default_rag_config("R0")
        store.put("orig:a1", {"config": old, "mode": "automatic"})
        p.restore_config(backend, store, "a1")
        self.assertEqual(old, backend.configs["a1"])
        self.assertIsNotNone(store.get("orig:a1"))

    def test_chat_that_lost_its_context_is_an_error_not_an_answer(self):
        backend = self.backend()
        real_send = backend.send

        def without_context(cid, q):
            return real_send(cid, q) | {"answer_status": None, "rag_sources": None}

        with mock.patch.object(backend, "send", without_context):
            stopped, rows, _ = self.run_mock(backend, p.Store(":memory:"))
        self.assertTrue(stopped.startswith("no_context_sent"))
        self.assertIsNone(p.summarise(rows)[0][0]["f1"])

    def test_refusal_and_gated_turns_are_not_mistaken_for_lost_context(self):
        hits = [{"text": "x"}]
        refusal = {"answer_status": "INSUFFICIENT_EVIDENCE", "rag_sources": None}
        self.assertIsNone(p.context_problem(refusal, hits))
        self.assertIsNone(p.context_problem({"answer_status": None}, []))
        self.assertIsNone(p.context_problem({"answer_status": "UNKNOWN", "rag_sources": hits}, hits))

    def test_empty_after_the_gate_with_a_close_chunk_is_a_failure_not_a_gate_rejection(self):
        config = p.default_rag_config("R1")
        self.assertIsNotNone(p.gate_contradiction(config, {"hits": [{"distance": 0.5}]}, {"hits": []}))
        self.assertIsNone(p.gate_contradiction(config, {"hits": [{"distance": 0.7}]}, {"hits": []}))


class PinnedK1Test(unittest.TestCase):
    def test_exclusion_list_is_frozen_and_does_not_follow_new_results(self):
        import prepare_k1
        qids, texts = prepare_k1.pinned_questions()
        self.assertEqual((1950, 34), (len(qids), len(texts)))
        self.assertFalse(hasattr(prepare_k1, "used_questions"))

    def test_prepare_k1_refuses_to_overwrite_a_registered_set(self):
        import prepare_k1
        with tempfile.TemporaryDirectory() as tmp:
            (pathlib.Path(tmp) / "mlqa").mkdir()
            with mock.patch.object(prepare_k1, "OUT", pathlib.Path(tmp)), \
                    mock.patch("sys.argv", ["prepare_k1.py", "mlqa"]), self.assertRaises(SystemExit):
                prepare_k1.main()


class RetrievalCacheTest(unittest.TestCase):
    def test_stale_empty_and_old_length_errors_are_rechecked_under_the_backend_limit(self):
        self.assertTrue(p.question_too_long("x" * 1999 + "🙂"))
        backend = mock.Mock()
        backend.retrieval_test.return_value = [{"chunk_text": "ok"}]
        store = p.Store(":memory:")
        self.addCleanup(store.db.close)
        for n, record in [(600, {"hits": []}), (2000, {"error": "question_too_long_for_retrieval_test"})]:
            text = "x" * n
            key = "ret:" + p.digest("a", "kb", {}, "v", text)
            store.put(key, record)
            p.retrieve_all(backend, store, "a", "kb", {}, "v", [question("q1", text=text)])
            backend.retrieval_test.assert_called_with("a", text)
            self.assertEqual(store.get(key)["hits"], [{"chunk_text": "ok"}])

    def test_empty_hits_are_not_cached(self):
        # Backend trả rỗng cả khi lỗi truy hồi: không được lưu thành kết quả vĩnh viễn.
        answers = [[], [{"chunk_text": "x"}], [{"chunk_text": "y"}]]
        backend = mock.Mock()
        backend.retrieval_test.side_effect = lambda agent, q: answers.pop(0)
        store, q = p.Store(":memory:"), [question("q1")]
        first = p.retrieve_all(backend, store, "a", "kb", {}, "v", q)
        second = p.retrieve_all(backend, store, "a", "kb", {}, "v", q)
        third = p.retrieve_all(backend, store, "a", "kb", {}, "v", q)
        self.assertEqual([], first["q1"]["hits"])
        self.assertEqual("x", second["q1"]["hits"][0]["chunk_text"])
        self.assertEqual(second, third)   # hit thật thì lấy từ cache, không gọi lần 3
        self.assertEqual(2, backend.retrieval_test.call_count)


class CacheOnlyTest(unittest.TestCase):
    def test_offline_and_count_never_reach_the_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("offline", "count"):
                llm = e2e.LLM(mode, pathlib.Path(tmp) / f"{mode}.sqlite")
                with mock.patch.object(e2e.urllib.request, "urlopen", side_effect=AssertionError("network")):
                    with self.assertRaises(e2e.CacheMiss):
                        llm.complete([{"role": "user", "content": "x"}])
                llm.db.close()


class H2BudgetTest(unittest.TestCase):
    body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1024}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ledger = pathlib.Path(self.tmp.name) / "l.json"

    def budget(self, calls=10, usd=1.0):
        return h2.Budget(self.ledger, calls, usd, lambda messages: 1000)

    def test_every_attempt_counts_even_if_it_fails_and_survives_a_restart(self):
        b = self.budget(calls=2)
        b.on_attempt(self.body)
        b.on_attempt(self.body)          # lần đầu lỗi, không có on_response
        with self.assertRaises(SystemExit):
            self.budget(calls=2).on_attempt(self.body)
        self.assertEqual(2, self.budget().state["attempts"])

    def test_money_cap_reserves_the_worst_case_before_sending(self):
        with self.assertRaises(SystemExit):
            self.budget(usd=0.0005).on_attempt(self.body)
        self.assertEqual(0, self.budget().state["attempts"])

    def test_success_settles_to_the_real_cost_and_hidden_retries_stop_the_run(self):
        b = self.budget()
        b.on_attempt(self.body)
        b.on_response(self.body, {}, {"prompt_tokens": 1000, "completion_tokens": 100})
        self.assertAlmostEqual(0.00021, b.state["usd"])
        b.on_attempt(self.body)
        with self.assertRaises(SystemExit):
            b.on_response(self.body, {"x-litellm-attempted-retries": "1"}, {})
        self.assertEqual(3, b.state["attempts"])

    def test_cap_is_checked_on_each_retry_of_the_llm_client(self):
        llm = e2e.LLM("real", pathlib.Path(self.tmp.name) / "c.sqlite")
        b = self.budget(calls=2)
        llm.on_attempt = b.on_attempt
        fail = mock.patch.object(e2e.urllib.request, "urlopen", side_effect=TimeoutError())
        with fail as sent, mock.patch.object(e2e.time, "sleep"), \
                mock.patch.dict(e2e.os.environ, {"LITELLM_MASTER_KEY": "k"}), self.assertRaises(SystemExit):
            llm.complete(self.body["messages"], 1024)
        self.assertEqual(2, sent.call_count)
        llm.db.close()


class H2ArmTest(unittest.TestCase):
    q = {"qid": "1", "doc_id": "d", "question": "?", "evidence": [{"start": 0, "end": 10}]}
    ranked = [{"doc": "d", "index": i, "text": f"doan {i}", "start": i * 10, "end": i * 10 + 10, "len": 6}
              for i in (3, 1, 2, 0)]

    def ctx(self, arm):
        return h2.context_for(arm, self.q, self.ranked, self.ranked)

    def test_coverage_ignores_whitespace_between_chunks_but_not_missing_text(self):
        q = {"doc_id": "d", "evidence": [{"start": 0, "end": 5}]}
        chunk = lambda a, b: {"doc": "d", "start": a, "end": b}  # noqa: E731
        self.assertEqual(1.0, h2.evidence_coverage([chunk(0, 2), chunk(3, 5)], q, "ab cd"))
        self.assertEqual(0.5, h2.evidence_coverage([chunk(0, 2)], q, "ab cd"))

    def test_each_arm_changes_one_thing(self):
        base = self.ctx("A1")
        self.assertEqual(3, self.ctx("A3").count("<excerpt "))
        self.assertEqual(1, self.ctx("A2").count("<excerpt "))
        self.assertIn('index="0"', self.ctx("A2"))
        self.assertEqual(base.replace(h2.OLD_RULE, h2.NEW_RULE), self.ctx("A4"))
        self.assertNotEqual(base, self.ctx("A4"))
        plain = self.ctx("A5")
        self.assertIn("doan 3", plain)
        self.assertNotIn("ˆ", plain)
        self.assertIn(e2e.PRODUCT["closing"], plain)
        self.assertIn(e2e.PRODUCT["contract"], plain)


if __name__ == "__main__":
    unittest.main()
