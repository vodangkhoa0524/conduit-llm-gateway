"""Kiểm định và hiệu chỉnh cổng từ per_question.csv của retrieval_matrix.py. Không mạng, chạy vài giây.
Luật đã đăng ký: docs/tasks/2026-12-21/retrieval-optimization.md mục 1."""
from __future__ import annotations

import collections
import csv
import json
import sys

import numpy as np

import rag_stats
import retrieval_diagnostics as d
from retrieval_matrix import OUT, write_csv

FOLDS, MAX_BLOCKED_EVIDENCE = 5, 0.05
FAMILIES = {"qasper": [("C1", "bare/doc/meta", "bare/all/meta"), ("C2", "bare/doc/meta", "full/doc/meta"),
                       ("C3", "bare/doc/meta", "bare/doc/plain"), ("C4", "bare/doc/meta", "K3-R3")]}
# Thêm sau khi thấy luật lỏng khoanh sai ở MLQA: không đăng ký trước, báo riêng, không vào họ Holm.
EXPLORATORY = {"qasper": [("X1", "document_scope", "K3-R3"), ("X3", "bare/doc/meta", "document_scope"),
                          ("X4", "full/doc/meta", "K3-R3"), ("X5", "bare/doc/plain", "full/doc/plain")], "mlqa": [("X2", "any-title/R4", "offline-R4")]}
GATES = {"qasper": ("K3-R1", "K3-R3", "full/doc/meta", "bare/doc/plain", "bare/doc/meta", "document_scope"),
         "conditionalqa": ("K3-R1", "K3-R3", "K3-R4"), "mlqa": ("K3-R1", "K3-R2", "K3-R4")}


def load(dataset) -> dict[str, dict[str, dict]]:
    cells = collections.defaultdict(dict)
    with (OUT / dataset / "per_question.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            row = {"answerable": r["answerable"] == "True", "gated": int(r["gated"]), "top1": float(r["top1"]),
                   "mean5": float(r["mean5"])}
            if r["context_recall"]:
                row["recall"] = float(r["context_recall"])
            cells[r["config"]][r["qid"]] = row
    return cells


def paired(cells, a, b, post):
    keys = sorted(q for q in cells[a] if "recall" in cells[a][q] and "recall" in cells[b].get(q, {}))
    x, y = ([cells[c][q]["recall"] * (1 - cells[c][q]["gated"] if post else 1) for q in keys] for c in (a, b))
    return {"a": a, "b": b, "phase": "post" if post else "pre", "mean_a": round(float(np.mean(x)), 4),
            "mean_b": round(float(np.mean(y)), 4), **rag_stats.paired(x, y),
            "better": sum(i > j for i, j in zip(x, y)), "worse": sum(i < j for i, j in zip(x, y))}


def auc(negatives, positives) -> float:
    """P(khoảng cách câu không có đáp án > câu có bằng chứng), hòa tính nửa."""
    n, p = np.array(negatives)[:, None], np.array(positives)[None, :]
    return float(((n > p) + 0.5 * (n == p)).mean())


def folds(qids, group_of):
    groups = sorted({group_of[q] for q in qids})
    order = np.random.default_rng(rag_stats.SEED).permutation(len(groups))
    fold = {groups[g]: i % FOLDS for i, g in enumerate(order)}
    return {q: fold[group_of[q]] for q in qids}


def logistic(x, y, steps=400, ridge=1e-2):
    """Newton, có chuẩn hóa; đủ cho 3 đặc trưng."""
    mean, std = x.mean(0), x.std(0) + 1e-9
    z = np.c_[np.ones(len(x)), (x - mean) / std]
    w = np.zeros(z.shape[1])
    for _ in range(min(steps, 50)):
        prob = 1 / (1 + np.exp(-z @ w))
        w -= np.linalg.solve((z.T * (prob * (1 - prob))) @ z + ridge * np.eye(len(w)), z.T @ (prob - y) + ridge * w)
    return lambda v: np.c_[np.ones(len(v)), (v - mean) / std] @ w


def gate(cells, config, group_of) -> list[dict]:
    rows = cells[config]
    qids = sorted(rows)
    fold = folds(qids, group_of)
    ans = [q for q in qids if "recall" in rows[q]]
    has, lacks = [q for q in ans if rows[q]["recall"] > 0], [q for q in ans if rows[q]["recall"] == 0]
    neg = [q for q in qids if not rows[q]["answerable"]]
    feat = {q: np.array([rows[q]["top1"], rows[q]["mean5"], rows[q]["mean5"] - rows[q]["top1"]]) for q in qids}
    base = {"config": config, "with_evidence": len(has), "answerable_no_evidence": len(lacks), "unanswerable": len(neg),
            "median_with_evidence": round(float(np.median([rows[q]["top1"] for q in has])), 4),
            "median_no_evidence": round(float(np.median([rows[q]["top1"] for q in lacks])), 4) if lacks else None,
            "median_unanswerable": round(float(np.median([rows[q]["top1"] for q in neg])), 4) if neg else None}
    policies = {"0.67": {q: rows[q]["top1"] > d.GATE for q in qids}, "own": {}, "logistic": {}}
    thresholds, scores = [], {}
    for f in range(FOLDS):
        cal = [q for q in qids if fold[q] != f]
        t = float(np.quantile([rows[q]["top1"] for q in cal if q in set(has)], 1 - MAX_BLOCKED_EVIDENCE, method="higher"))
        thresholds.append(t)
        policies["own"] |= {q: rows[q]["top1"] > t for q in qids if fold[q] == f}
        if len(neg) >= 20:
            train = [q for q in cal if q in set(has) or q in set(neg)]
            score = logistic(np.stack([feat[q] for q in train]), np.array([float(q in set(neg)) for q in train]))
            cut = float(np.quantile(score(np.stack([feat[q] for q in cal if q in set(has)])), 1 - MAX_BLOCKED_EVIDENCE,
                                    method="higher"))
            for q in (q for q in qids if fold[q] == f):
                scores[q] = float(score(feat[q][None])[0]) - cut
                policies["logistic"][q] = scores[q] > 0
    out = []
    for name, blocked in policies.items():
        if not blocked:
            continue
        kept = [rows[q]["recall"] * (not blocked[q]) for q in ans]
        now = [rows[q]["recall"] * (not policies["0.67"][q]) for q in ans]
        value = {q: rows[q]["top1"] for q in qids} if name != "logistic" else scores
        out.append(base | {
            "gate": name, "threshold": {"0.67": d.GATE, "own": [round(t, 4) for t in thresholds]}.get(name),
            "auc_unanswerable_vs_evidence": round(auc([value[q] for q in neg], [value[q] for q in has]), 4) if neg else None,
            "pre_recall": round(float(np.mean([rows[q]["recall"] for q in ans])), 4),
            "post_recall": round(float(np.mean(kept)), 4),
            "blocked_answerable": sum(blocked[q] for q in ans), "blocked_with_evidence": sum(blocked[q] for q in has),
            "blocked_unanswerable": sum(blocked[q] for q in neg),
            **{f"vs_067_{k}": round(v, 4) for k, v in rag_stats.paired(kept, now).items()}})
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for ds in ("qasper", "conditionalqa", "mlqa"):
        if not (OUT / ds / "per_question.csv").exists():
            continue
        cells = load(ds)
        _, questions = d.load(ds)
        group_of = {q["qid"]: q["doc_id"] for q in questions}
        tests = []
        for post in (False, True):
            family = [{"dataset": ds, "test": n, **paired(cells, a, b, post)} for n, a, b in FAMILIES.get(ds, [])
                      if a in cells and b in cells]
            for t, adj in zip(family, rag_stats.holm([t["p"] for t in family])):
                t["p_holm"] = adj
            tests += family + [{"dataset": ds, "test": n, **paired(cells, a, b, post)}
                               for n, a, b in EXPLORATORY.get(ds, []) if a in cells and b in cells]
        gates = [{"dataset": ds, **g} for c in GATES[ds] if c in cells for g in gate(cells, c, group_of)]
        for name, rows in (("tests.csv", tests), ("gate.csv", gates)):
            if rows:
                write_csv(OUT / ds / name, rows)
        for r in tests + gates:
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
