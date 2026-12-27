"""K4: đo trước bằng BM25 offline trên câu DEV của Luật Đất đai, 0 USD (không embedding, không LLM).

Mục đích: có giả thuyết về cỡ đoạn và tiền tố tiêu đề cho văn bản luật trước khi nạp thật (K3/K4).
KHÔNG phải kết quả của sản phẩm: sản phẩm xếp hạng bằng vector (R0, R1, R3) hoặc vector + BM25 (R2, R4).
Chỉ chạy trên dev; tập test 50 câu không được dùng để chọn cấu hình (tasks.md mục 4).

Cùng quy ước với eval_chunking_size / eval_retrieval_combo của Hùng:
  - tách từ \\w+ sau NFC + chữ thường, BM25 k1 = 1,2, b = 0,75 (cũng là công thức của V16 trong PostgreSQL);
  - ngân sách 5.000 ký tự, tối đa 20 đoạn, luôn lấy đoạn đầu, dừng hẳn khi đoạn kế làm vượt ngân sách;
  - một đoạn bằng chứng tính là tìm thấy nếu các đoạn đã lấy phủ >= 50% ký tự của nó (budget_recall).
Tiền tố (như bm25_metadata của K2b): BM25 chấm trên "tên tài liệu > tiêu đề" + nội dung; ngân sách vẫn tính trên nội dung.

Chạy: python k4_bm25_offline.py [--data data/prepared-k4/luat-dat-dai] [--out results/k4-bm25-offline-dev-<ngày>]
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import pathlib
import sys

import numpy as np

from eval_chunking import chunk, paired_bootstrap
from eval_chunking_size import budget_recall, params_for
from eval_retrieval_combo import BUDGET, MAX_CHUNKS, bm25_scores, tokens

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ai-service"))
from chunk_context import chunk_prefix, document_title, index_text  # noqa: E402

CONFIGS = {
    "fixed-1000": ("fixed", {"size": 1000, "overlap": 0}),            # R0
    "structure-300": ("structure", params_for("structure", 300)),
    "structure-500": ("structure", params_for("structure", 500)),     # R1
    "structure-1000": ("structure", params_for("structure", 1000)),
    # 27/12: cắt tới khoản, điểm (chunker `legal`), đo sau khi đã chạy test K4 -> chỉ là đề xuất, chọn trên dev.
    "legal-500": ("legal", {"size": 500, "overlap": 0, "min_size": 200}),
    "legal-1000": ("legal", {"size": 1000, "overlap": 0, "min_size": 200}),
}
BASELINE = ("structure-500", False)


def rank(questions: list[dict], doc_id: str, text: str, title: str, method: str, params: dict,
         prefix: bool) -> dict[str, float]:
    chunks = chunk(text, method, params)
    bags = [collections.Counter(tokens(index_text(chunk_prefix(title, c.metadata.get("heading_path") or []), c.text)
                                       if prefix else c.text)) for c in chunks]
    lengths = np.array([sum(b.values()) for b in bags], dtype=float)
    meta = [(doc_id, c.start_char, c.end_char, len(c.text)) for c in chunks]
    out = {}
    for q in questions:
        scores = bm25_scores(set(tokens(q["question"])), bags, lengths)
        order = np.argsort(-scores, kind="stable")[:MAX_CHUNKS]
        out[q["qid"]] = budget_recall([meta[i] for i in order], q, BUDGET)
    return out, len(chunks)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, default=HERE / "data/prepared-k4/luat-dat-dai")
    ap.add_argument("--out", type=pathlib.Path,
                    default=HERE / f"results/k4-bm25-offline-dev-{dt.date.today():%Y%m%d}")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    dev = args.data / "dev"
    docs = [json.loads(line) for line in (dev / "docs.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(docs) != 1:
        sys.exit("DỪNG: kho K4 phải có đúng một tài liệu")
    doc_id, text = docs[0]["doc_id"], docs[0]["text"]
    files = json.loads((args.data / "files.json").read_text(encoding="utf-8"))
    file_name = next(f for f, d in files.items() if d == doc_id)
    questions = [q for q in (json.loads(line) for line in (dev / "questions.jsonl").read_text(encoding="utf-8")
                             .splitlines()) if q["answerable"]]
    # ai-service chuẩn hóa văn bản trước khi cắt; offset của evidence tính trên văn bản đã chuẩn hóa này (prepare_k4).
    title = document_title(file_name, text)

    results, n_chunks = {}, {}
    for name, (method, params) in CONFIGS.items():
        for prefix in (False, True):
            if method == "fixed" and prefix:
                continue    # R0 không có tiền tố
            results[(name, prefix)], n_chunks[name] = rank(questions, doc_id, text, title, method, params, prefix)

    args.out.mkdir(parents=True, exist_ok=True)
    base = results[BASELINE]
    keys = [q["qid"] for q in questions]
    summary = []
    for (name, prefix), rec in results.items():
        x, b = np.array([rec[k] for k in keys]), np.array([base[k] for k in keys])
        lo, hi = paired_bootstrap(x, b)
        by_cat = collections.defaultdict(list)
        for q in questions:
            by_cat[q["category"]].append(rec[q["qid"]])
        summary.append({
            "config": name, "prefix": int(prefix), "chunks": n_chunks[name], "n": len(keys),
            "recall_5000c": round(float(x.mean()), 4), "all_evidence_found": int(sum(v >= 0.999 for v in x)),
            "diff_vs_structure500_plain": round(float((x - b).mean()), 4), "ci95_low": round(lo, 4),
            "ci95_high": round(hi, 4),
            **{f"recall_{c}": round(float(np.mean(v)), 4) for c, v in sorted(by_cat.items())},
        })
    with (args.out / "summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with (args.out / "per_question.csv").open("w", encoding="utf-8", newline="") as fh:
        cols = [f"{n}{'+prefix' if p else ''}" for n, p in results]
        w = csv.writer(fh)
        w.writerow(["qid", "category", "n_evidence", "evidence_chars", *cols])
        for q in questions:
            w.writerow([q["qid"], q["category"], len(q["evidence"]), sum(e["end"] - e["start"] for e in q["evidence"]),
                        *[round(results[k][q["qid"]], 4) for k in results]])
    (args.out / "run_info.json").write_text(json.dumps({
        "data": str(args.data.relative_to(HERE)) if args.data.is_relative_to(HERE) else str(args.data),
        "split": "dev", "questions": len(keys), "budget_chars": BUDGET, "max_chunks": MAX_CHUNKS,
        "ranker": "BM25 offline (k1 1.2, b 0.75)", "baseline": "structure-500 không tiền tố", "usd": 0,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    for row in summary:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
