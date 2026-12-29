import json
import pathlib
import tempfile
import unittest

import audit_context as a
import blind_grading as b
import eval_rag_product as p


def record(config, qid, answerable=True, status="ANSWERED"):
    hits = [{"source_file": "a.md", "chunk_index": 0, "text": "ngữ cảnh"}]
    sent = [{"role": "user", "content": a.reference_context(a.frame(), hits, hits)},
            {"role": "user", "content": "hỏi?"}]
    calls = [{"call_type": "aembedding", "start": 1.0, "prompt_tokens": 5},
             {"call_type": "acompletion", "max_tokens": 1024, "start": 2.0, "sent": sent}]
    if status == "INSUFFICIENT_EVIDENCE":
        calls.append({"call_type": "acompletion", "max_tokens": 150, "start": 3.0, "prompt_tokens": 100})
    return {"dataset": "mlqa", "config": config, "qid": qid, "post_hits": hits, "pre_hits": hits, "calls": calls,
            "effective_config": p.default_rag_config("R1"),
            "pre_spans": [None], "post_spans": [None], "wall_seconds": 1.0, "usage": {"cost_usd": 0.001},
            "question": {"qid": qid, "question": "hỏi?", "answerable": answerable, "answers": ["đáp"] * answerable,
                         "doc_id": "a", "evidence": []},
            "message": {"content": "trả lời", "answer_status": status, "model_used": "m", "credit_charged": 0}}


class BlindGradingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = pathlib.Path(self.tmp.name) / "blind"
        self.records = [record(c, q) for c in ("R1", "R4", "R4L") for q in ("q1", "q2", "q3")]
        self.records += [record(c, "neg", False, "INSUFFICIENT_EVIDENCE") for c in ("R1", "R4", "R4L")]

    def test_sheets_do_not_name_the_configuration_and_are_never_overwritten(self):
        b.export(self.records, {"mlqa": {"q1"}}, self.out)
        for name in ("sheet.csv", "evidence.csv"):
            text = (self.out / name).read_text(encoding="utf-8-sig")
            self.assertNotIn("R4", text)
            self.assertNotIn("q1", text)
        with self.assertRaisesRegex(p.Stop, "không ghi đè"):
            b.export(self.records, {}, self.out)
        with self.assertRaisesRegex(p.Stop, "chưa điền"):
            b.filled(b.read_csv(self.out / "sheet.csv"), "grade", b.GRADES)

    def test_score_follows_the_registered_rules_with_and_without_seen_questions(self):
        b.export(self.records, {"mlqa": {"q1"}}, self.out)
        key = json.loads((self.out / "key.json").read_text(encoding="utf-8"))
        grades = {i: ("dung" if m["config"] == "R4" or m["qid"] == "q1" else "tu_choi") for i, m in key.items()}
        evidence = {i: "co" for i in key}
        full = b.score(key, grades, evidence)["mlqa"]
        self.assertEqual((1, 3, 1), tuple(full["configs"][c]["correct"] for c in ("R1", "R4", "R4L")))
        self.assertEqual(2, full["configs"]["R1"]["groups"]["nguoi_cham_xac_nhan"]["4 đủ mà từ chối"])
        self.assertEqual("R4", full["r5"])
        self.assertAlmostEqual(0.5, full["tests"][0]["p"])    # 2 cặp chỉ R4 đúng
        reduced = b.score(key, grades, evidence, drop_seen=True)["mlqa"]
        self.assertEqual(2, reduced["configs"]["R4"]["answerable"])

    def configs(self, r4=4, r4l=4, usd_r4=1.0, usd_r4l=2.0, known_r4=10):
        def one(correct, usd, known=10, rejected=5):
            return {"correct": correct, "rejected": rejected, "p95": 1.0, "questions": 10,
                    "usd_by_qid": {f"q{i}": usd for i in range(known)}}

        return {"R1": one(3, 3.0), "R4": one(r4, usd_r4, known_r4), "R4L": one(r4l, usd_r4l)}

    def pick(self, configs):
        return b.choose(configs, ("R1", "R4", "R4L"))[0]

    def test_registered_choice_rules(self):
        roles = self.configs(r4=9, r4l=6)
        roles["R4"]["rejected"] = 3    # từ chối ít hơn R1 quá 1 câu
        self.assertEqual("R4L", self.pick(roles))
        self.assertEqual("R4", self.pick(self.configs(r4=5, r4l=6)))    # chênh 1 câu: lấy rẻ hơn
        self.assertEqual("R1", self.pick(self.configs(r4=3, r4l=3)))

    def test_cost_is_compared_on_the_shared_complete_questions_only(self):
        configs = self.configs(r4=5, r4l=5, known_r4=9)
        configs["R4L"]["usd_by_qid"]["q9"] = -100.0    # câu R4 thiếu chi phí không được tính cho R4L
        pick, basis = b.choose(configs, ("R1", "R4", "R4L"))
        self.assertEqual(("R4", 9, 10), (pick, basis["cost_n"], basis["of"]))
        pick, basis = b.choose(self.configs(r4=5, r4l=5, known_r4=7), ("R1", "R4", "R4L"))
        self.assertEqual((None, 7), (pick, basis["cost_n"]))    # thiếu chi phí không phải 0 USD
        self.assertIsNone(self.pick(self.configs(r4=5, r4l=5, known_r4=0)))

    def test_cost_and_p95_match_the_runner(self):
        records = self.records
        b.export(records, {}, self.out)
        key = json.loads((self.out / "key.json").read_text(encoding="utf-8"))
        scored = b.score(key, {i: "dung" for i in key}, {i: "co" for i in key})["mlqa"]["configs"]["R1"]
        rows = [p.cost_row(r, p.process(r), {}) for r in records if r["config"] == "R1"]
        runner = p.summarise(rows)[0][0]
        self.assertAlmostEqual(runner["cost_usd_per_q"], scored["usd_per_q"], 9)
        self.assertEqual(runner["p95_seconds"], scored["p95"])

    def test_evidence_sheet_shows_what_the_model_really_got(self):
        changed = [{"source_file": "b.md", "chunk_index": 3, "text": "đoạn khác hẳn"}]
        self.records[0]["calls"][1]["sent"][0]["content"] = a.reference_context(a.frame(), changed, changed)
        lost = self.records[1]
        del lost["calls"]    # không có lời gọi, không khớp token: chưa xác minh
        lost["usage"] = {"token_input": 1}
        b.export(self.records, {}, self.out)
        self.assertIn("đoạn khác hẳn", (self.out / "evidence.csv").read_text(encoding="utf-8-sig"))
        self.assertEqual(1, len(b.read_csv(self.out / "evidence_unverified.csv")))
        key = json.loads((self.out / "key.json").read_text(encoding="utf-8"))
        self.assertEqual(1, sum(m["context_basis"] == "unverified" for m in key.values()))
        self.assertGreaterEqual(len(b.read_csv(self.out / "sheet_khoa.csv")), 0.2 * len(key))

    def test_sheets_with_missing_duplicate_or_extra_ids_and_incomplete_samples_are_refused(self):
        rows = [{"id": "C1", "grade": "dung"}, {"id": "C2", "grade": "sai"}]
        self.assertEqual(2, len(b.filled(rows, "grade", b.GRADES, {"C1", "C2"})))
        for bad, expected, message in ((rows[:1], {"C1", "C2"}, "thiếu 1"), (rows, {"C1"}, "thừa 1"),
                                       (rows + rows[:1], {"C1", "C2"}, "trùng")):
            with self.assertRaisesRegex(p.Stop, message):
                b.filled(bad, "grade", b.GRADES, expected)
        key = {f"{c}{q}": {"dataset": "mlqa", "config": c, "qid": q} for c in ("R1", "R4", "R4L") for q in ("q1", "q2")}
        b.check_sample(key, {"mlqa": {"q1", "q2"}})
        del key["R4q2"]
        with self.assertRaisesRegex(p.Stop, "mlqa R4: thiếu 1"):
            b.check_sample(key, {"mlqa": {"q1", "q2"}})

    def test_a_truncated_row_is_reported_by_id_not_as_a_crash(self):
        with self.assertRaisesRegex(p.Stop, "C1"):
            b.filled([{"id": "C1", "grade": None}], "grade", b.GRADES, {"C1"})

    def test_mcnemar_and_kappa(self):
        self.assertEqual(1.0, b.mcnemar(0, 0))
        self.assertAlmostEqual(0.03125, b.mcnemar(6, 0))
        self.assertEqual(1.0, b.cohen_kappa(["dung", "sai"], ["dung", "sai"]))
        self.assertEqual(0.0, b.cohen_kappa(["dung", "dung", "sai", "sai"], ["dung", "sai", "dung", "sai"]))


if __name__ == "__main__":
    unittest.main()
