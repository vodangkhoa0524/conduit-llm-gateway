"""P0.5C-E trên DEV, KHÔNG mạng: ma trận truy hồi theo tài liệu, cổng liên quan, trần của reranker.
Đăng ký phương pháp trước: docs/tasks/2026-12-21/retrieval-optimization.md mục 1.

  python retrieval_matrix.py --datasets qasper     # ghi results/retrieval-optimization-20261229/

Ô nào thiếu vector câu hỏi thì ghi "missing", không bỏ câu. Vế R1-R4 lấy từ cache K3 (k3_replay, backend thật).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import sys

import numpy as np

import k3_index
import k3_replay
import rag_stats
import retrieval_diagnostics as d
from retrieval_experiments import named_document, referenced_document

OUT = d.HERE / "results" / "retrieval-optimization-20261229"
K3_CODES = {"qasper": ("R0", "R1", "R3", "R4"), "conditionalqa": ("R1", "R3", "R4"), "mlqa": ("R1", "R2", "R3", "R4")}
ORACLE_N = (20, 50, 100)
FUSED = {"qasper": ("R4",), "conditionalqa": ("R4",), "mlqa": ("R2", "R4")}    # vector + BM25, tính offline
# Ngân sách lớn (k3_index.LARGE_BUDGET): ô "+10k" so với ô 5.000/20 cùng cách xếp hạng. THĂM DÒ, chưa đăng ký trước.
LARGE = (k3_index.LARGE_BUDGET["context_chars"], k3_index.LARGE_BUDGET["max_chunks"])
BUDGET_BASE = {"R1+10k": "full/all/plain", "R3+10k": "full/all/meta", "R4+10k": "offline-R4",
               "document_scope+10k": "document_scope-offline"}
PARITY = {"R1": "full/all/plain", "R2": "offline-R2", "R3": "full/all/meta", "R4": "offline-R4"}


class Corpus:
    """Kho đủ tài liệu của một bộ, cho một chỉ mục."""

    def __init__(self, dataset, docs, names, index, vectors):
        self.index, self.spans = index, d.build_chunks(docs, names, index)
        texts = [d.embed_input(s, index) for s in self.spans]
        have = vectors.get(texts)
        if len(have) != len(set(texts)):
            raise SystemExit(f"{dataset} {index}: kho thiếu vector")
        self.matrix = np.stack([have[t] for t in texts])
        self.by_doc = collections.defaultdict(dict)
        for i, s in enumerate(self.spans):
            self.by_doc[s.doc][s.index] = i

    def rank(self, vector, doc=None, depth=d.DEPTH):
        distance = 1 - self.matrix @ vector
        ids = np.array(list(self.by_doc[doc].values())) if doc else np.arange(len(self.spans))
        return [int(i) for i in ids[np.argsort(distance[ids], kind="stable")][:depth]], distance


def titles_of(docs, names):
    return {doc: d.chunk_context.document_title(names.get(doc), text) or "" for doc, text in docs.items()}


def features(distances) -> dict:
    """Đặc trưng khoảng cách của các đoạn trong ngữ cảnh, cho cổng."""
    v = sorted(distances)
    return {"top1": v[0], "mean5": float(np.mean(v[:5]))}


def oracle(q, ranked, spans, n) -> float:
    """Trần của reranker: tham lam theo độ phủ bằng chứng mới, trong 5.000 ký tự và 20 đoạn. Là trần ĐẠT ĐƯỢC (cận dưới
    của trần tối ưu); candidate_recall@n là cận trên khi bỏ ngân sách."""
    pool = [i for i in ranked[:n] if spans[i].doc == q["doc_id"]]
    out, total = [], 0
    done = [0.0] * len(q["evidence"])
    while len(out) < d.MAX_CHUNKS:
        best, gain = None, 0.0
        for i in pool:
            size = len(spans[i].text)
            if i in out or (out and total + size > d.BUDGET):
                continue
            new = [d.coverage([*out, i], spans, q["doc_id"], ev) for ev in q["evidence"]]
            g = sum(min(b, d.RELEVANT_FRACTION) - min(a, d.RELEVANT_FRACTION) for a, b in zip(done, new)) / size
            if g > gain:
                best, gain, cover = i, g, new
        if best is None:
            break
        out.append(best)
        total += len(spans[best].text)
        done = cover
    return float(np.mean([c >= d.RELEVANT_FRACTION for c in done]))


def row_of(dataset, config, q, corpus, ranked, distance, with_oracle=True):
    chosen = d.select(ranked, corpus.spans)
    row = {"dataset": dataset, "config": config,
           **d.measure(q, ranked, chosen, distance, corpus.spans, corpus.by_doc),
           **features([float(distance[i]) for i in chosen])}
    if "context_recall" in row and with_oracle:
        row |= {f"oracle@{n}": oracle(q, ranked, corpus.spans, n) for n in ORACLE_N}
    return row


def large_row(dataset, config, q, corpus, ranked, distance):
    """Như row_of ở ngân sách lớn; bỏ "lost" và oracle vì cả hai định nghĩa theo 5.000/20."""
    chosen = d.select(ranked, corpus.spans, *LARGE)
    row = {"dataset": dataset, "config": config,
           **d.measure(q, ranked, chosen, distance, corpus.spans, corpus.by_doc),
           **features([float(distance[i]) for i in chosen])}
    row["utilization"] = round(row["chars"] / LARGE[0], 4)
    row.pop("lost", None)
    return row


def k3_rows(dataset, code, docs, questions, corpora):
    """Dòng cùng dạng từ cache K3; chỉ có đoạn trong ngữ cảnh nên không có chỉ số @50/@100 và oracle."""
    spans, by_doc = corpora[d.CONFIGS[code][0]].spans, corpora[d.CONFIGS[code][0]].by_doc
    out = []
    for q in questions:
        got = REPLAY[dataset, code][q["qid"]]
        ids = [by_doc[doc][i] for doc, i, *_ in got["hits"]]
        assert all(spans[i].text == h[3] for i, h in zip(ids, got["hits"]))
        distance = {i: h[2] for i, h in zip(ids, got["hits"])}
        row = {"dataset": dataset, "config": f"K3-{code}", **d.measure(q, ids, ids, distance, spans, by_doc),
               **features(list(distance.values()))}
        if "context_recall" in row:
            if abs(row["context_recall"] - got["pre_recall"]) > 6e-5:
                raise SystemExit(f"{dataset} {code} {q['qid']}: recall lệch K3")
            for k in ("candidate_recall@50", "candidate_recall@100", "evidence_hit@50", "evidence_hit@100", "lost"):
                row.pop(k)
            row["all_in_doc"] = int(all(doc == q["doc_id"] for doc, *_ in got["hits"]))
        out.append(row)
    return out


REPLAY: dict = {}


def compare(name, a, b, key="context_recall", post=False):
    def value(r):
        return r[key] * (1 - r["gated"] if post else 1)
    a, b = ({r["qid"]: value(r) for r in rows if key in r} for rows in (a, b))
    keys = sorted(a.keys() & b.keys())
    x, y = [a[k] for k in keys], [b[k] for k in keys]
    return {"comparison": name, "phase": "sau cổng" if post else "trước cổng", "a": round(float(np.mean(x)), 4),
            "b": round(float(np.mean(y)), 4), **rag_stats.paired(x, y),
            "better": sum(i > j for i, j in zip(x, y)), "worse": sum(i < j for i, j in zip(x, y))}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def summarise(rows) -> dict:
    ans = [r for r in rows if "context_recall" in r]
    out = {"dataset": rows[0]["dataset"], "config": rows[0]["config"], "n": len(rows), "answerable": len(ans)}
    for m in d.METRICS + [f"oracle@{n}" for n in ORACLE_N]:
        if all(m in r for r in ans):
            out[m] = round(float(np.mean([r[m] for r in ans])), 4)
    neg = [r for r in rows if not r["answerable"]]
    return out | {"post_recall": round(float(np.mean([r["context_recall"] * (1 - r["gated"]) for r in ans])), 4),
                  "recall_0": sum(r["context_recall"] == 0 for r in ans),
                  "gated_answerable": sum(r["gated"] for r in ans), "unanswerable": len(neg),
                  "gated_unanswerable": sum(r["gated"] for r in neg),
                  "gate_rejected_evidence": sum(r["gate_rejected_evidence"] for r in ans),
                  "utilization": round(float(np.mean([r["utilization"] for r in rows])), 4)}


def run(dataset, vectors) -> tuple[dict[str, list[dict]], dict]:
    docs, questions = d.load(dataset)
    names = d.file_names(dataset)
    corpora = {i: Corpus(dataset, docs, names, i, vectors) for i in ("r0", "plain", "meta")}
    titles, cells, info = titles_of(docs, names), {}, {"docs": len(docs), "questions": len(questions)}
    for code in K3_CODES[dataset]:
        REPLAY[dataset, code] = k3_replay.load(dataset, code, docs, questions)
        cells[f"K3-{code}"] = k3_rows(dataset, code, docs, questions, corpora)
    routed = {q["qid"]: named_document(q["question"], titles) for q in questions}
    info["routing"] = {"matched": sum(doc is not None for doc, _ in routed.values()),
                       "correct": sum(routed[q["qid"]][0] == q["doc_id"] for q in questions),
                       "wrong_answerable": [q["qid"] for q in questions if q["answerable"]
                                            and routed[q["qid"]][0] not in (None, q["doc_id"])]}
    full, bare = [q["question"] for q in questions], [routed[q["qid"]][1] for q in questions]
    qv = vectors.get(full + bare)
    info["missing_question_vectors"] = {"full": sum(t not in qv for t in full), "bare": sum(t not in qv for t in bare)}
    # Chỉ ghi tên ô khác nhau khi luật nhận diện làm đổi câu hỏi hoặc phạm vi; bộ không có tên bài thì chỉ có ô gốc.
    plans = [("full", "all"), ("full", "doc"), ("bare", "all"), ("bare", "doc")] if info["routing"]["matched"] \
        else [("full", "all")]
    for query, scope in plans:
        texts = full if query == "full" else bare
        if any(t not in qv for t in texts):
            info.setdefault("missing_cells", []).append(f"{query}/{scope}")
            continue
        for index in ("plain", "meta"):
            cells[f"{query}/{scope}/{index}"] = [
                row_of(dataset, f"{query}/{scope}/{index}", q, corpora[index],
                       *corpora[index].rank(qv[t], routed[q["qid"]][0] if scope == "doc" else None))
                for q, t in zip(questions, texts)]
    have = [q for q in questions if q["question"] in qv]
    info["offline_questions"] = len(have)
    if have:
        for code in FUSED[dataset]:
            index, _, prefix = d.CONFIGS[code]
            c = corpora[index]
            lexical = d.Bm25([d.chunk_context.index_text(s.prefix, s.text) if prefix else s.text for s in c.spans])
            rows = []
            for q in have:
                ranked, distance = c.rank(qv[q["question"]])
                rows.append(row_of(dataset, f"offline-{code}", q, c, d.fuse(ranked, lexical.rank(q["question"], d.BRANCH)),
                                   distance))
            cells[f"offline-{code}"] = rows
    if dataset == "mlqa" and have:
        # Tác hại của luật lỏng: khoanh vào tài liệu có tên ĐƯỢC NHẮC TỚI (giữ nguyên câu hỏi vì phần còn lại chưa có
        # vector). Câu không khớp giữ nguyên dòng R4.
        c, base = corpora["meta"], {r["qid"]: r for r in cells["offline-R4"]}
        cells["any-title/R4"] = [
            row_of(dataset, "any-title/R4", q, c, *c.rank(qv[q["question"]], routed[q["qid"]][0]))
            if routed[q["qid"]][0] else base[q["qid"]] | {"config": "any-title/R4"} for q in have]
    # Đúng luật của sản phẩm (document_scope): chỉ khi câu hỏi chỉ tới tài liệu; còn lại chạy như R3 của K3.
    strict = {q["qid"]: referenced_document(q["question"], titles)[0] for q in questions}
    info["routing_strict"] = {"matched": sum(v is not None for v in strict.values()),
                              "correct": sum(strict[q["qid"]] == q["doc_id"] for q in questions)}
    if "bare/doc/meta" in cells:
        inside, outside = ({r["qid"]: r for r in cells[c]} for c in ("bare/doc/meta", "K3-R3"))
        shared = set(next(iter(outside.values())))
        cells["document_scope"] = [
            {k: v for k, v in (inside if strict[qid] else outside)[qid].items() if k in shared | {"context_recall"}}
            | {"config": "document_scope"} for qid in outside]
        if "full/all/meta" in cells:    # như trên nhưng nền R3 cũng tính offline, để có Recall@50/@100
            base = {r["qid"]: r for r in cells["full/all/meta"]}
            cells["document_scope-offline"] = [(inside if strict[qid] else base)[qid] | {"config": "document_scope-offline"}
                                               for qid in base]
        info["strict_query_same_as_loose"] = all(
            referenced_document(q["question"], titles)[1] == routed[q["qid"]][1] for q in questions if strict[q["qid"]])
    if have:
        plain, meta = corpora["plain"], corpora["meta"]
        lexical = d.Bm25([d.chunk_context.index_text(s.prefix, s.text) for s in meta.spans])
        large = collections.defaultdict(list)
        for q in have:
            qid, dense = q["qid"], meta.rank(qv[q["question"]])
            large["R1+10k"].append(large_row(dataset, "R1+10k", q, plain, *plain.rank(qv[q["question"]])))
            large["R3+10k"].append(large_row(dataset, "R3+10k", q, meta, *dense))
            large["R4+10k"].append(large_row(dataset, "R4+10k", q, meta,
                                             d.fuse(dense[0], lexical.rank(q["question"], d.BRANCH)), dense[1]))
            if "document_scope-offline" in cells:
                inside = meta.rank(qv[routed[qid][1]], strict[qid]) if strict[qid] else dense
                large["document_scope+10k"].append(large_row(dataset, "document_scope+10k", q, meta, *inside))
        cells |= large
    # Đối chiếu bản offline (cosine chính xác) với K3 (backend, HNSW) theo từng câu có đáp án.
    info["k3_parity"] = {}
    for code, cell in PARITY.items():
        if f"K3-{code}" in cells and cell in cells:
            ours = {r["qid"]: r["context_recall"] for r in cells[cell] if "context_recall" in r}
            k3 = {r["qid"]: r["context_recall"] for r in cells[f"K3-{code}"] if r["qid"] in ours}
            info["k3_parity"][code] = {"n": len(k3), "same": sum(abs(ours[k] - v) < 1e-9 for k, v in k3.items()),
                                       "offline": round(float(np.mean(list(ours.values()))), 4),
                                       "k3": round(float(np.mean(list(k3.values()))), 4)}
    return cells, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(K3_CODES))
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    args = ap.parse_args()
    vectors = d.Vectors(d.EXPORTED)
    for ds in args.datasets:
        cells, info = run(ds, vectors)
        out = args.out / ds
        out.mkdir(parents=True, exist_ok=True)
        summary = [summarise(rows) for rows in cells.values()]
        write_csv(out / "metrics.csv", summary)
        write_csv(out / "per_question.csv", [r for rows in cells.values() for r in rows])
        tests = [compare(f"{big} - {base}", cells[big], cells[base], key, post)
                 for big, base in BUDGET_BASE.items() if big in cells and base in cells
                 for key, post in (("context_recall", False), ("context_recall", True), ("context_precision", False))]
        if tests:
            write_csv(out / "budget_tests.csv", [{"dataset": ds, "metric": k, **t} for t, k in
                                                 zip(tests, ["context_recall", "context_recall", "context_precision"]
                                                     * (len(tests) // 3))])
        write_csv(out / "lost_at.csv", [b for rows in cells.values() if any("lost" in r for r in rows)
                                        for b in d.breakdown(rows)])
        info |= {"code_version": d.p.code_version(), "k3_version": d.p.K3_VERSION, "seed": rag_stats.SEED, "api_calls": 0,
                 "usd": 0, "search": "K3-*: backend HNSW ef_search=400; các ô khác: cosine chính xác"}
        (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(info, ensure_ascii=False)[:1800])
        for s in summary:
            print({k: s.get(k) for k in ("config", "context_recall", "post_recall", "context_precision", "mrr", "doc_hit@1",
                                         "candidate_recall@20", "candidate_recall@50", "candidate_recall@100", "oracle@20",
                                         "oracle@50", "recall_0", "gated_answerable", "gated_unanswerable",
                                         "gate_rejected_evidence")}, flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
