import json
import pathlib
import tempfile
import unittest

import audit_context as a
import eval_rag_product as p

HITS = [{"source_file": "a.md", "chunk_index": 0, "text": "one two"},
        {"source_file": "a.md", "chunk_index": 1, "text": "three"}]


def record(status="ANSWERED", hits=HITS):
    return {"dataset": "qasper", "config": "R1", "qid": "q1", "question": {"question": "what is it?"},
            "post_hits": hits, "pre_hits": HITS, "message": {"answer_status": status},
            "effective_config": p.default_rag_config("R1")}


def line(kind, start, sent, tokens=5, out_tokens=0):
    """Một dòng EVAL_CALL_LOG đúng như LiteLLM ghi."""
    if kind == "embedding":
        return {"call_type": "aembedding", "max_tokens": None, "start": start, "prompt_tokens": tokens,
                "sent": [{"role": "user", "content": sent}]}
    return {"call_type": "acompletion", "max_tokens": {"chat": 1024, "suggestion": 150}[kind], "start": start,
            "prompt_tokens": tokens, "completion_tokens": out_tokens, "sent": sent}


def calls(context, question="what is it?", suggestion=False, start=1.0):
    out = [line("embedding", start, question),
           line("chat", start + 1, [{"role": "user", "content": context}, {"role": "user", "content": question}], 100)]
    if suggestion:
        out.append(line("suggestion", start + 2, [], 200, 30))
    return out


class AuditContextTest(unittest.TestCase):
    def setUp(self):
        self.frame = a.frame()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = pathlib.Path(self.tmp.name) / "calls.jsonl"

    def write(self, rows, partial=""):
        with self.path.open("a", encoding="utf-8", newline="") as fh:
            fh.write("".join(json.dumps(x) + "\n" for x in rows) + partial)

    def context(self, hits, pre=HITS):
        return a.reference_context(self.frame, hits, pre)

    def audited(self, rec, earlier=None):
        encoding = a.tiktoken.encoding_for_model("gpt-4o-mini")
        return a.audit_turn(self.frame, encoding, rec, earlier, None, {})

    def test_frame_is_read_from_the_java_source(self):
        context = self.context(HITS)
        self.assertTrue(context.startswith("NGỮ CẢNH THAM KHẢO"))
        self.assertIn('<excerpt source="a.md" index="0">\noneˆtwo\n</excerpt>\n', context)
        self.assertTrue(context.endswith("INSUFFICIENT_EVIDENCE khi không có đáp án."))
        blocked = self.context([], HITS + HITS)
        self.assertIn("độ liên quan THẤP", blocked)
        self.assertEqual(2, blocked.count("<excerpt "))
        self.assertIn('"Tài liệu của agent không có thông tin về câu hỏi này."', blocked)

    def test_every_turn_gets_a_verdict_however_little_the_contexts_overlap(self):
        other = [{"source_file": "b.md", "chunk_index": i, "text": "khác"} for i in range(3)]
        changed = [HITS[0], HITS[1] | {"text": "bốn"}]
        for sent, expected in ((HITS, "exact"), (HITS[::-1], "order_only"), (HITS[:1], "different_set"),
                               (other, "different_set"), (changed, "different_text")):
            rec = record() | {"calls": calls(self.context(sent))}
            self.assertEqual(expected, a.verdict(self.frame, rec))
        self.assertEqual("unmatched", a.verdict(self.frame, record()))
        rec = record() | {"calls": calls(self.context(other))}
        self.assertEqual(["b.md"] * 3, [h["source_file"] for h in a.actual_hits(self.frame, rec)])

    def test_a_new_turn_without_its_call_is_reported_not_skipped(self):
        cached = record() | {"conversation_id": "old"}
        new = record() | {"conversation_id": "new", "usage": {"token_input": 1}}
        self.assertEqual(("missing_call", "unmatched"),
                         tuple(self.audited(new, earlier={"old"})[k] for k in ("basis", "verdict")))
        self.assertEqual("indirect", self.audited(cached, earlier={"old"})["basis"])
        rows = [self.audited(new, earlier={"old"})]
        self.assertEqual({"unmatched": 1}, a.summarise_audit(rows)["qasper R1"]["verdict"])

    def test_the_call_log_gives_each_turn_its_own_calls_even_with_identical_prompts(self):
        log = p.CallLog(str(self.path), wait=0.3)
        context, question = self.context(HITS), "what is it?"
        self.write([line("embedding", 0.5, question, 999)])    # retrieval-test trước lượt
        first_mark = log.mark()
        self.write(calls(context, start=1.0))
        first = log.turn(first_mark, question, False)
        second_mark = log.mark()
        self.write(calls(context, suggestion=True, start=10.0), partial='{"call_type": "acomp')
        second = log.turn(second_mark, question, True)
        self.assertEqual([1.0, 2.0], [c["start"] for c in first])
        self.assertEqual([10.0, 11.0, 12.0], [c["start"] for c in second])

    def test_a_lost_or_doubled_call_stops_the_run(self):
        log = p.CallLog(str(self.path), wait=0.3)
        with self.assertRaisesRegex(p.Stop, "mất log"):
            log.turn(0, "what is it?", False)
        mark = log.mark()
        self.write(calls(self.context(HITS)))
        with self.assertRaisesRegex(p.Stop, "mất log"):    # từ chối mà không thấy lời gọi gợi ý
            log.turn(mark, "what is it?", True)
        with self.assertRaisesRegex(p.Stop, "câu hỏi khác"):
            log.turn(mark, "câu khác?", False)
        self.write(calls(self.context(HITS), start=5.0))
        with self.assertRaisesRegex(p.Stop, "2 lời gọi chat"):
            log.turn(mark, "what is it?", False)

    def test_a_turn_whose_call_is_lost_keeps_its_reservation_and_is_not_resent(self):
        sent = []

        class Backend:
            def create_conversation(self, agent):
                return "c1"

            def send(self, conversation, question):
                sent.append(question)
                return {"id": "m", "content": "x", "answer_status": "ANSWERED"}

            def usage(self, message_id):
                return {"token_input": 10, "token_output": 1, "cost_usd": 10 * p.CHAT_IN_USD + p.CHAT_OUT_USD}

        store = p.Store(":memory:")
        self.addCleanup(store.db.close)
        guard = p.Guard(10, 1.0, store)
        guard.call_log = p.CallLog(str(self.path), wait=0.1)
        for _ in range(2):
            with self.assertRaisesRegex(p.Stop, "call_log"):
                p.ask(Backend(), store, "chat:k", "agent", "q?", guard, False, p.default_rag_config("R1"))
        self.assertEqual(1, len(sent))
        self.assertAlmostEqual(p.turn_ceiling_usd(p.default_rag_config("R1"), "q?"), store.get("ledger")["usd"])

    def test_document_scope_embeds_the_question_without_its_title(self):
        self.assertTrue(p.within("Which datasets?", "Some Paper Title Which datasets?"))
        self.assertFalse(p.within("Which models?", "Some Paper Title Which datasets?"))
        self.assertFalse(p.within("", "anything"))

    def test_turn_costs_come_from_the_recorded_calls_and_missing_is_not_zero(self):
        context = self.context(HITS)
        rec = record("INSUFFICIENT_EVIDENCE") | {"calls": calls(context, suggestion=True)}
        embed, suggestion = p.turn_costs(rec)
        self.assertAlmostEqual(5 * p.EMBED_USD, embed)
        self.assertAlmostEqual(200 * p.CHAT_IN_USD + 30 * p.CHAT_OUT_USD, suggestion)
        self.assertIsNone(p.turn_costs(record("INSUFFICIENT_EVIDENCE") | {"calls": calls(context)})[1])
        self.assertEqual(0.0, p.turn_costs(record() | {"calls": calls(context)})[1])
        self.assertEqual((None, None), p.turn_costs(record()))

    def test_cost_per_question_is_blank_when_any_call_is_unknown(self):
        def row(qid, suggestion):
            return {"dataset": "qasper", "config": "R1", "qid": qid, "answerable": True, "error": "", "refused": 1,
                    "cost_usd": 0.001, "cost_embed_usd": 1e-6, "cost_suggestion_usd": suggestion}

        known = p.summarise([row("q1", 0.0001), row("q2", 0.0003)])[0][0]
        self.assertAlmostEqual(0.001 + 1e-6 + 0.0002, known["cost_usd_per_q"])
        unknown = p.summarise([row("q1", 0.0001), row("q2", None)])[0][0]
        self.assertIsNone(unknown["cost_usd_per_q"])
        self.assertEqual(1, unknown["cost_complete_n"])
        self.assertAlmostEqual(0.001 + 1e-6 + 0.0001, unknown["cost_usd_per_q_complete"])
        self.assertAlmostEqual(0.001, unknown["cost_chat_usd_per_q"])


if __name__ == "__main__":
    unittest.main()
