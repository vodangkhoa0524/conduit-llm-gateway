"""P0.5.0: bằng chứng chuẩn mất ở bước nào của truy hồi? Chạy lại truy hồi OFFLINE trên tập DEV K1, sâu tới 100 đoạn.

KHÔNG có mã gọi mạng: vector chỉ đọc từ các cache trong EXPORTED (và --extra-cache). Thiếu vector thì `count` báo số
token và USD cần có, `run` dừng (hoặc bỏ tài liệu thiếu khi --cached-corpus, ghi rõ trong run_info).

Khác backend: tìm vector CHÍNH XÁC (không HNSW). So với K3 bằng --k3 để biết lệch bao nhiêu trước khi tin kết quả.
Chỉ số Context Recall/Precision giữ đúng định nghĩa K3 (eval_chunking_size.budget_recall); mọi chỉ số khác là BỔ SUNG.

  python retrieval_diagnostics.py count
  python retrieval_diagnostics.py run --datasets mlqa --configs R1 R2 --cached-corpus

Mỗi bằng chứng chưa phủ đủ 50% trong ngữ cảnh được ghi NƠI NÓ BỊ MẤT (loại trừ nhau) và các DẤU HIỆU (độc lập). Đây là
mô tả vị trí trong danh sách, KHÔNG phải nguyên nhân: "thêm đoạn kề thì đủ" không chứng minh lỗi do biên cắt.
  LABEL      tất cả đoạn của tài liệu cũng không phủ nổi 50% (lỗi định vị nhãn)
  CANDIDATE  100 ứng viên đầu không phủ đủ 50%
  RANKING    phủ đủ 50% khi lấy tới hạng 21-100
  BUDGET     20 ứng viên đầu phủ đủ 50% nhưng ngân sách ký tự cắt mất
Dấu hiệu: wrong_doc (100 ứng viên không có đoạn nào của tài liệu đúng), partial (ngữ cảnh đã chạm bằng chứng),
neighbour (thêm đoạn +-1 của các đoạn đã lấy thì đủ 50%, chưa tính ngân sách).
Cổng tính riêng ở mức câu: gate_rejected_evidence (ngữ cảnh có bằng chứng nhưng cổng chặn cả câu).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import sqlite3
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "ai-service")]
import chunk_context  # noqa: E402
import eval_rag_product as p  # noqa: E402
import eval_retrieval_combo as combo  # noqa: E402
import k3_index  # noqa: E402
from chunking import chunk  # noqa: E402
from eval_chunking import Embedder  # noqa: E402
from eval_chunking_size import RELEVANT_FRACTION, budget_recall  # noqa: E402

DEPTHS = (5, 10, 20, 50, 100)
DEPTH, BRANCH = 100, 50              # BRANCH: độ sâu mỗi nhánh khi gộp RRF, như RagPipeline.BM25_DEPTH
BUDGET, MAX_CHUNKS, GATE = 5000, 20, 0.67
# mã: (chỉ mục, BM25?, BM25 trên tiền tố?) - như k3_index.code_configs
CONFIGS = {"R0": ("r0", False, False), "R1": ("plain", False, False), "R2": ("plain", True, False),
           "R2h": ("plain", True, True), "R3": ("meta", False, False), "R4": ("meta", True, True)}
STAGES, SIGNALS = ("LABEL", "CANDIDATE", "RANKING", "BUDGET"), ("wrong_doc", "partial", "neighbour")

Span = collections.namedtuple("Span", "doc start end index prefix text")


# ---- dữ liệu ---------------------------------------------------------------------------------------------------------

def load(dataset: str, question_mode: str | None = None) -> tuple[dict, list[dict]]:
    base = k3_index.data_dir(dataset)
    mode = question_mode or k3_index.QUESTION_MODE.get(dataset, "original")
    data = p.load_dataset({"data": [str(base / "dev")], "question_mode": mode})
    return data["docs"], data["questions"]


def file_names(dataset: str) -> dict[str, str]:
    files = json.loads((k3_index.data_dir(dataset) / "files.json").read_text(encoding="utf-8"))
    return {doc: name for name, doc in files.items()}


def build_chunks(docs: dict, names: dict, index: str) -> list[Span]:
    spec = k3_index.INDEXES[index]
    params = {k: v for k, v in spec["params"].items() if k != "metadata_prefix"}
    params["size"] = params.pop("chunk_size")
    out = []
    for doc_id, text in docs.items():
        title = chunk_context.document_title(names.get(doc_id), text)
        for c in chunk(text, spec["method"], params):
            prefix = chunk_context.chunk_prefix(title, (c.metadata or {}).get("heading_path"))
            out.append(Span(doc_id, c.start_char, c.start_char + len(c.text), c.index, prefix, c.text))
    return out


def embed_input(span: Span, index: str) -> str:
    return chunk_context.index_text(span.prefix, span.text) if index == "meta" else span.text


EXPORTED = [HERE / "cache" / "audit-20261228" / "k1-vectors.sqlite", HERE / "cache" / "embeddings.sqlite",
            HERE / "cache" / "khoa-20261228" / "question-embeddings-k1-dev.sqlite",
            HERE / "cache" / "question-embeddings-k3-protocol.sqlite"]    # file cuối do embed_questions.py ghi


class Vectors:
    """Chỉ đọc. Vector chuẩn hóa về độ dài 1 để tích vô hướng = cosine."""

    def __init__(self, paths: list[pathlib.Path]):
        self.dbs = [sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) for path in paths if path.exists()]

    def get(self, texts: list[str]) -> dict[str, np.ndarray]:
        keys = {Embedder.key(t): t for t in dict.fromkeys(texts)}
        out: dict[str, np.ndarray] = {}
        for db in self.dbs:
            todo = [k for k, t in keys.items() if t not in out]
            for i in range(0, len(todo), 500):
                part = todo[i:i + 500]
                for key, blob in db.execute(f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(part))})", part):
                    v = np.frombuffer(blob, dtype=np.float32)
                    out[keys[key]] = v / np.linalg.norm(v)
        return out


# ---- truy hồi --------------------------------------------------------------------------------------------------------

class Bm25:
    """Cùng công thức và cách tách từ với eval_retrieval_combo.bm25_scores; ma trận thưa theo từ để chạy nhanh."""

    def __init__(self, texts: list[str]):
        tokens = [combo.tokens(t) for t in texts]
        self.n, lengths = len(texts), np.array([len(t) for t in tokens], float)
        self.norm = combo.K1 * (1 - combo.B + combo.B * lengths / lengths.mean())
        self.postings: dict[str, list] = collections.defaultdict(list)
        for i, ts in enumerate(tokens):
            for term, tf in collections.Counter(ts).items():
                self.postings[term].append((i, tf))

    def rank(self, question: str, depth: int) -> list[int]:
        scores = np.zeros(self.n)
        for term in set(combo.tokens(question)):
            post = self.postings.get(term)
            if post:
                ids, tf = np.array(post).T
                idf = np.log(1 + (self.n - len(post) + 0.5) / (len(post) + 0.5))
                scores[ids] += idf * tf * (combo.K1 + 1) / (tf + self.norm[ids])
        order = np.argsort(-scores, kind="stable")[:depth]
        return [int(i) for i in order if scores[i] > 0]


def fuse(first: list[int], second: list[int]) -> list[int]:
    scores: dict[int, float] = collections.defaultdict(float)
    for ranked in (first[:BRANCH], second[:BRANCH]):
        for r, i in enumerate(ranked, 1):
            scores[i] += 1 / (combo.RRF_K + r)
    best = {i: min((ranked.index(i) for ranked in (first, second) if i in ranked)) for i in scores}
    return sorted(scores, key=lambda i: (-scores[i], best[i]))


def select(ranked: list[int], spans: list[Span], budget: int = BUDGET, max_chunks: int = MAX_CHUNKS) -> list[int]:
    """RagPipeline.withinBudget: luôn lấy đoạn đầu, dừng hẳn ở đoạn đầu tiên làm vượt ngân sách, tối đa max_chunks đoạn
    (tham số max_chunks của bước retrieve, mặc định 20)."""
    out, total = [], 0
    for i in ranked[:max_chunks]:
        n = len(spans[i].text)
        if out and total + n > budget:
            break
        out.append(i)
        total += n
    return out


# ---- đo --------------------------------------------------------------------------------------------------------------

def coverage(ids, spans: list[Span], doc: str, ev: dict) -> float:
    """Tỷ lệ ký tự của MỘT bằng chứng được hợp các đoạn phủ."""
    marks = np.zeros(max(1, ev["end"] - ev["start"]), bool)
    for i in ids:
        s = spans[i]
        if s.doc == doc and s.start < ev["end"] and s.end > ev["start"]:
            marks[max(0, s.start - ev["start"]):s.end - ev["start"]] = True
    return float(marks.mean())


def lost_at(ev: dict, doc: str, ranked: list[int], chosen: list[int], spans: list[Span], by_doc: dict) -> str:
    """"NƠI[+dấu hiệu...]", xem đầu file."""
    def enough(ids):
        return coverage(ids, spans, doc, ev) >= RELEVANT_FRACTION
    top = ranked[:DEPTH]
    stage = ("LABEL" if not enough(by_doc[doc].values()) else "BUDGET" if enough(top[:MAX_CHUNKS])
             else "RANKING" if enough(top) else "CANDIDATE")
    near = set(chosen) | {by_doc[doc][k] for i in chosen if spans[i].doc == doc
                          for k in (spans[i].index - 1, spans[i].index + 1) if k in by_doc[doc]}
    signals = {"wrong_doc": not any(spans[i].doc == doc for i in top),
               "partial": coverage(chosen, spans, doc, ev) > 0, "neighbour": enough(near)}
    return "+".join([stage, *(name for name, on in signals.items() if on)])


def measure(q: dict, ranked: list[int], chosen: list[int], distance, spans: list[Span], by_doc: dict) -> dict:
    row = {"qid": q["qid"], "answerable": q["answerable"], "n_chunks": len(chosen),
           "chars": sum(len(spans[i].text) for i in chosen),
           "gated": int(min(distance[i] for i in chosen) > GATE)}
    row["utilization"] = round(row["chars"] / BUDGET, 4)
    if not (q["answerable"] and q.get("evidence")):
        return row
    doc, evidence = q["doc_id"], q["evidence"]

    def span_of(i):
        return spans[i].doc, spans[i].start, spans[i].end, len(spans[i].text)
    as_k3 = [span_of(i) for i in ranked[:DEPTH]]

    def touches(i):
        s = spans[i]
        return s.doc == doc and any(s.start < ev["end"] and s.end > ev["start"] for ev in evidence)
    first = next((r for r, i in enumerate(ranked[:DEPTH], 1) if touches(i)), None)
    row |= {"n_evidence": len(evidence), "evidence_chars": sum(ev["end"] - ev["start"] for ev in evidence),
            "context_recall": budget_recall([span_of(i) for i in chosen], q, 10 ** 9),
            "context_precision": float(np.mean([touches(i) for i in chosen])),
            "evidence_coverage": float(np.mean([coverage(chosen, spans, doc, ev) for ev in evidence])),
            "evidence_rank": first, "mrr": 1 / first if first else 0.0,
            "doc_hit@1": int(spans[ranked[0]].doc == doc), "doc_hit@5": int(any(spans[i].doc == doc for i in ranked[:5]))}
    for k in DEPTHS:
        row[f"candidate_recall@{k}"] = budget_recall(as_k3[:k], q, 10 ** 9)
        row[f"evidence_hit@{k}"] = int(first is not None and first <= k)
    missing = [lost_at(ev, doc, ranked, chosen, spans, by_doc) for ev in evidence
               if coverage(chosen, spans, doc, ev) < RELEVANT_FRACTION]
    row["lost"] = "|".join(missing)
    row["gate_rejected_evidence"] = int(row["gated"] and row["context_recall"] > 0)
    return row


def evaluate(dataset: str, codes: list[str], vectors: Vectors, cached_corpus: bool, question_mode: str | None,
             oracle_doc: bool) -> tuple[dict[str, list[dict]], dict]:
    docs, questions = load(dataset, question_mode)
    names, results, info = file_names(dataset), {}, {}
    qv = vectors.get([q["question"] for q in questions])
    skipped = [q["qid"] for q in questions if q["question"] not in qv]
    if skipped and not (cached_corpus and qv):
        raise SystemExit(f"{dataset}: thiếu vector của {len(skipped)} câu hỏi, chạy `count`")
    questions = [q for q in questions if q["question"] in qv]
    info["questions_without_vectors"] = len(skipped)
    qm = np.stack([qv[q["question"]] for q in questions])
    built: dict[str, tuple] = {}
    for code in codes:
        index, use_bm25, bm25_prefix = CONFIGS[code]
        if index not in built:
            spans = build_chunks(docs, names, index)
            have = vectors.get([embed_input(s, index) for s in spans])
            lacking = {s.doc for s in spans if embed_input(s, index) not in have}
            gold = {q["doc_id"] for q in questions if q["answerable"]}
            if lacking and (not cached_corpus or lacking & gold):
                raise SystemExit(f"{dataset} {index}: thiếu vector của {len(lacking)} tài liệu "
                                 f"({len(lacking & gold)} tài liệu chứa đáp án), chạy `count`")
            spans = [s for s in spans if s.doc not in lacking]
            matrix = np.stack([have[embed_input(s, index)] for s in spans])
            by_doc: dict[str, dict[int, int]] = collections.defaultdict(dict)
            for i, s in enumerate(spans):
                by_doc[s.doc][s.index] = i
            built[index] = (spans, 1 - qm @ matrix.T, by_doc)
            info[index] = {"chunks": len(spans), "docs": len(by_doc), "docs_without_vectors": len(lacking)}
        spans, distances, by_doc = built[index]
        lexical = Bm25([(chunk_context.index_text(s.prefix, s.text) if bm25_prefix else s.text) for s in spans]) \
            if use_bm25 else None
        rows = []
        for q, distance in zip(questions, distances):
            if oracle_doc:
                ids = np.array(list(by_doc[q["doc_id"]].values())) if q["doc_id"] in by_doc else np.arange(len(spans))
                ranked = [int(i) for i in ids[np.argsort(distance[ids], kind="stable")]][:DEPTH]
            else:
                ranked = [int(i) for i in np.argsort(distance, kind="stable")[:DEPTH]]
            if lexical is not None:
                if oracle_doc:
                    raise SystemExit("--oracle-doc chỉ dùng với cấu hình vector")
                ranked = fuse(ranked, lexical.rank(q["question"], BRANCH))
            chosen = select(ranked, spans)
            rows.append({"dataset": dataset, "config": code, **measure(q, ranked, chosen, distance, spans, by_doc)})
        results[code] = rows
    return results, info


# ---- báo cáo ---------------------------------------------------------------------------------------------------------

METRICS = [f"candidate_recall@{k}" for k in DEPTHS] + [f"evidence_hit@{k}" for k in DEPTHS] + [
    "doc_hit@1", "doc_hit@5", "mrr", "context_recall", "context_precision", "evidence_coverage"]


def summarise(rows: list[dict]) -> dict:
    ans = [r for r in rows if "context_recall" in r]
    out = {"dataset": rows[0]["dataset"], "config": rows[0]["config"], "n": len(rows), "answerable": len(ans)}
    out |= {m: round(float(np.mean([r[m] for r in ans])), 4) for m in METRICS}
    out |= {"utilization": round(float(np.mean([r["utilization"] for r in rows])), 4),
            "gated_answerable": sum(r["gated"] for r in ans),
            "gated_unanswerable": sum(r["gated"] for r in rows if not r["answerable"]),
            "gate_rejected_evidence": sum(r["gate_rejected_evidence"] for r in ans)}
    return out


def breakdown(rows: list[dict]) -> list[dict]:
    """Đếm bằng chứng thiếu theo nơi mất và dấu hiệu; và số câu Context Recall = 0 có ít nhất một bằng chứng như vậy."""
    out = []
    for group, sel in (("moi_bang_chung_thieu", [r for r in rows if r.get("lost")]),
                       ("cau_recall_0", [r for r in rows if r.get("context_recall") == 0])):
        labels = [[set(x.split("+")) for x in r["lost"].split("|")] for r in sel]
        total = sum(map(len, labels))
        for name in STAGES + SIGNALS:
            hits = sum(name in x for q in labels for x in q)
            out.append({"dataset": rows[0]["dataset"], "config": rows[0]["config"], "group": group,
                        "kind": "noi_mat" if name in STAGES else "dau_hieu", "name": name, "evidence": hits,
                        "evidence_share": round(hits / max(1, total), 4),
                        "questions": sum(any(name in x for x in q) for q in labels), "questions_in_group": len(sel)})
    return out


def compare_k3(dataset: str, code: str, rows: list[dict]) -> dict | None:
    """Khớp từng câu với K3 (backend thật, HNSW): kiểm tra runner offline có đáng tin không."""
    path = HERE / "results" / f"k3-retrieval-dev-{dataset}-efs400-20261227" / "per_question.csv"
    if not path.exists():
        return None
    k3 = {r["qid"]: r for r in csv.DictReader(path.open(encoding="utf-8")) if r["config"] == code and r["pre_recall"]}
    pairs = [(r["context_recall"], float(k3[r["qid"]]["pre_recall"])) for r in rows
             if "context_recall" in r and r["qid"] in k3]
    if not pairs:
        return None
    a, b = np.array(pairs).T
    return {"n": len(pairs), "offline": round(float(a.mean()), 4), "k3": round(float(b.mean()), 4),
            "same_question_share": round(float((np.abs(a - b) < 1e-3).mean()), 4)}


def count(datasets: list[str], vectors: Vectors) -> None:
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    total = 0
    for ds in datasets:
        docs, questions = load(ds)
        names = file_names(ds)
        jobs = {"question": [q["question"] for q in questions]}
        jobs |= {i: [embed_input(s, i) for s in build_chunks(docs, names, i)] for i in ("r0", "plain", "meta")}
        for name, texts in jobs.items():
            texts = list(dict.fromkeys(texts))
            have = vectors.get(texts)
            missing = [t for t in texts if t not in have]
            tokens = sum(len(x) for x in enc.encode_batch(missing, disallowed_special=()))
            total += tokens
            print(f"{ds:14} {name:9} có {len(have):6}/{len(texts):6}  thiếu {tokens:9,} token  "
                  f"{tokens * k3_index.PRICE_PER_TOKEN:.5f} USD", flush=True)
    print(f"Tổng thiếu {total:,} token ~ {total * k3_index.PRICE_PER_TOKEN:.4f} USD")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("count", "run"))
    ap.add_argument("--datasets", nargs="+", default=list(k3_index.K1_DATASETS))
    ap.add_argument("--configs", nargs="+", default=["R1", "R2"], choices=list(CONFIGS))
    ap.add_argument("--cached-corpus", action="store_true", help="bỏ câu hỏi và tài liệu nhiễu chưa có vector (kho nhỏ hơn K3)")
    ap.add_argument("--question-mode", choices=("original", "title+question"))
    ap.add_argument("--oracle-doc", action="store_true", help="chỉ tìm trong tài liệu đúng: CẬN TRÊN, không phải kết quả")
    ap.add_argument("--extra-cache", nargs="*", default=[])
    ap.add_argument("--out", default=str(HERE / "results" / f"retrieval-diagnostics-{time.strftime('%Y%m%d')}"))
    args = ap.parse_args()
    vectors = Vectors([*EXPORTED, *map(pathlib.Path, args.extra_cache)])
    if args.mode == "count":
        return count(args.datasets, vectors)
    for ds in args.datasets:
        out = pathlib.Path(args.out) / ds
        out.mkdir(parents=True, exist_ok=True)
        results, info = evaluate(ds, args.configs, vectors, args.cached_corpus, args.question_mode, args.oracle_doc)
        summary = [summarise(rows) for rows in results.values()]
        checks = {code: compare_k3(ds, code, rows) for code, rows in results.items()}
        for name, rows in (("metrics.csv", summary), ("per_question.csv", [r for rs in results.values() for r in rs]),
                           ("failure_breakdown.csv", [b for rs in results.values() for b in breakdown(rs)])):
            fields = list(dict.fromkeys(k for r in rows for k in r))
            with (out / name).open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
        (out / "run_info.json").write_text(json.dumps(
            {"args": vars(args), "index": info, "k3_check": checks, "code_version": p.code_version(),
             "questions_sha256": p.digest((k3_index.data_dir(ds) / "dev" / "questions.jsonl").read_text(encoding="utf-8")),
             "search": "exact cosine", "budget": BUDGET, "max_chunks": MAX_CHUNKS, "gate": GATE, "api_calls": 0},
            ensure_ascii=False, indent=1), encoding="utf-8")
        for s in summary:
            print(json.dumps(s, ensure_ascii=False))
            print("   K3:", checks[s["config"]], "| kho:", info[CONFIGS[s["config"]][0]])
            print("   recall 0:", {b["name"]: b["questions"] for b in breakdown(results[s["config"]])
                                   if b["group"] == "cau_recall_0" and b["questions"]}, flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
