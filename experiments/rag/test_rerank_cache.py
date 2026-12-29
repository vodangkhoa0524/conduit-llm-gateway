import unittest

import rerank_eval
from rerank_pairs import pair_key


class RerankCacheTest(unittest.TestCase):
    """Điểm chấm cho danh sách ứng viên khác, hoặc câu chưa chấm, phải dừng chứ không được dùng nhầm."""

    def test_scores_are_used_only_for_the_same_question_and_passages(self):
        key = pair_key("q", ["a", "b"])
        cache = {"keys": {"1": key}, "scores": {"1": [0.1, 0.9]}}
        self.assertEqual([-0.1, -0.9], list(rerank_eval.scores_of(cache, "1", key, "m")))
        for other in (pair_key("q", ["b", "a"]), pair_key("q2", ["a", "b"]), pair_key("q", ["a", "c"])):
            with self.assertRaises(SystemExit):
                rerank_eval.scores_of(cache, "1", other, "m")
        for bad in ({"scores": {"1": [1]}}, {"keys": {"2": key}, "scores": {}}, {"keys": {"1": key}, "scores": {}}):
            with self.assertRaises(SystemExit):
                rerank_eval.scores_of(bad, "2" if "2" in bad.get("keys", {}) else "1", key, "m")


if __name__ == "__main__":
    unittest.main()
