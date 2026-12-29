"""P0.5E bước 3/3: xếp lại 50 ứng viên theo điểm reranker rồi đóng gói cùng ngân sách, so với không xếp lại. Không mạng.
  python rerank_eval.py qasper mlqa"""
import json
import sys

import numpy as np

import rag_stats
import retrieval_diagnostics as d
import retrieval_matrix as m
from rerank_pairs import DIR, N, candidates, pair_key, passages

MODELS = ("mminilm", "bge-m3")


def scores_of(cache, qid, key, name):
    """Điểm đã chấm cho ĐÚNG câu và đúng 50 đoạn này; thiếu hay lệch thì dừng, không dùng nhầm cache cũ."""
    if cache.get("keys", {}).get(qid) != key or qid not in cache["scores"]:
        raise SystemExit(f"{name} {qid}: chưa có điểm hoặc điểm của danh sách ứng viên khác, chạy rerank_pairs.py rồi "
                         "rerank_score.py")
    return -np.array(cache["scores"][qid])


def main(datasets):
    sys.stdout.reconfigure(encoding="utf-8")
    vectors = d.Vectors(d.EXPORTED)
    for ds in datasets:
        scores = {name: json.loads((DIR / f"scores-{name}-{ds}.json").read_text(encoding="utf-8")) for name in MODELS
                  if (DIR / f"scores-{name}-{ds}.json").exists()}
        cells = {name: [] for name in ("base", *scores)}
        for q, text, ranked, c, distance in candidates(ds, vectors):
            key = pair_key(text, passages(c, ranked))
            for name in cells:
                order = ranked if name == "base" else [ranked[i] for i in np.argsort(
                    scores_of(scores[name], q["qid"], key, name), kind="stable")] + ranked[N:]
                cells[name].append(m.row_of(ds, f"rerank-{name}", q, c, order, distance, with_oracle=name == "base"))
        out = m.OUT / ds
        summary = [m.summarise(rows) for rows in cells.values()]
        tests = [t for post in (False, True) for t in with_holm(
            [m.compare(f"{name} - base", cells[name], cells["base"], post=post) for name in scores])]
        m.write_csv(out / "rerank_metrics.csv", summary)
        m.write_csv(out / "rerank_tests.csv", tests)
        m.write_csv(out / "rerank_per_question.csv", [r for rows in cells.values() for r in rows])
        (out / "rerank_info.json").write_text(json.dumps({n: s["reports"] for n, s in scores.items()}, indent=1),
                                              encoding="utf-8")
        for s in summary:
            print({k: s.get(k) for k in ("config", "candidate_recall@5", "candidate_recall@10", "candidate_recall@20",
                                         "context_recall", "post_recall", "context_precision", "mrr", "gated_answerable",
                                         "gated_unanswerable", "oracle@50")})
        for t in tests:
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in t.items()})


def with_holm(tests):
    for t, adj in zip(tests, rag_stats.holm([t["p"] for t in tests])):
        t["p_holm"] = adj
    return tests


if __name__ == "__main__":
    main(sys.argv[1:])
