import contextlib
import io
import pathlib
import tempfile
import unittest
from unittest import mock

import embed_questions as eq
import numpy as np


def reply(texts, model="text-embedding-3-small"):
    return {"model": model, "usage": {"prompt_tokens": len(texts)},
            "data": [{"index": i, "embedding": [float(i + 1)] * eq.DIM} for i in range(len(texts))]}


class EmbedQuestionsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        store = pathlib.Path(tmp.name) / "new.sqlite"
        self.texts = [f"q{i}" for i in range(5)]

        def missing():
            have = eq.d.Vectors([store])
            try:
                return {"qasper": [t for t in self.texts if t not in have.get(self.texts)]} if store.exists() \
                    else {"qasper": self.texts}
            finally:
                for db in have.dbs:
                    db.close()
        for name, value in (("STORE", store), ("BATCH", 2), ("missing_questions", missing),
                            ("call", lambda path, body=None: {"data": [{"id": eq.MODEL}]})):
            patch = mock.patch.object(eq, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.missing = missing

    def run_main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            eq.main(list(argv))

    def test_counting_never_calls_the_api(self):
        with mock.patch.object(eq, "request", side_effect=AssertionError("network")):
            self.run_main()

    def test_failure_is_not_retried_and_a_second_run_sends_only_the_rest(self):
        sent = []

        def flaky(batch):
            sent.append(batch)
            if len(sent) == 2:
                raise OSError("cut")
            return reply(batch)
        with mock.patch.object(eq, "request", flaky):
            with self.assertRaises(OSError):
                self.run_main("--confirm-cost", "--max-usd", "0.01")
            self.assertEqual([["q0", "q1"], ["q2", "q3"]], sent)
            self.run_main("--confirm-cost", "--max-usd", "0.01")
        self.assertEqual([["q2", "q3"], ["q4"]], sent[2:])
        self.assertEqual([], self.missing()["qasper"])

    def test_other_proxy_or_too_many_requests_send_nothing(self):
        with mock.patch.object(eq, "request", side_effect=AssertionError("network")):
            with mock.patch.object(eq, "call", lambda path, body=None: {"data": [{"id": eq.MODEL}, {"id": "gpt-4o"}]}):
                with self.assertRaises(SystemExit):
                    self.run_main("--confirm-cost", "--max-usd", "0.01")
            with mock.patch.object(eq, "MAX_REQUESTS", 2), self.assertRaises(SystemExit):
                self.run_main("--confirm-cost", "--max-usd", "0.01")

    def test_cap_wrong_model_and_bad_vectors_stop_before_saving(self):
        for argv in (["--confirm-cost"], ["--confirm-cost", "--max-usd", "1"]):
            with self.assertRaises(SystemExit):
                self.run_main(*argv)
        with self.assertRaises(SystemExit):
            eq.check(reply(["a"], model="other-embedding"), 1)
        with self.assertRaises(SystemExit):
            eq.check(reply(["a"]), 2)
        self.assertEqual(np.float32, eq.check(reply(["a"]), 1)[0].dtype)


if __name__ == "__main__":
    unittest.main()
