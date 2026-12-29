"""Đọc lại từng lượt truy hồi K3 (backend thật, HNSW) từ bản Khoa xuất, KHÔNG mạng, chỉ đọc.

K3 lưu danh sách đoạn SAU ngân sách (tối đa 20 đoạn, 5.000 ký tự), kèm khoảng cách. Vì vậy dùng được cho xếp hạng trong
ngữ cảnh và cho cổng, KHÔNG dùng được cho Recall@50/100. Mỗi câu được đối chiếu recall với per_question.csv đã commit.
"""
from __future__ import annotations

import csv
import datetime as dt
import gzip
import json
import pathlib
import sqlite3
import sys

import eval_rag_product as p

HERE = pathlib.Path(__file__).resolve().parent
EXPORT = HERE / "cache" / "khoa-20261228"
TAG = {"qasper": "qasper", "conditionalqa": "qc", "mlqa": "mlqa"}


def _created_at(value: str) -> str:
    """Postgres CSV -> dạng ISO của API (Java Instant: 0, 3 hoặc 6 chữ số lẻ), vì created_at nằm trong khóa cache."""
    text = dt.datetime.fromisoformat(value).strftime("%Y-%m-%dT%H:%M:%S.%f")
    if text.endswith("000"):
        text = text[:-3]
    return text.removesuffix(".000") + "Z"


def results_dir(dataset: str) -> pathlib.Path:
    return HERE / "results" / f"k3-retrieval-dev-{dataset}-efs400-20261227"


def load(dataset: str, code: str, docs: dict, questions: list[dict]) -> dict[str, dict]:
    """qid -> {"hits": [(doc_id, chunk_index, distance, text)], "gated": bool}. Dừng nếu thiếu hoặc lệch một câu."""
    manifest = json.loads((EXPORT / f"product-manifest-k3-{TAG[dataset]}.json").read_text(encoding="utf-8"))
    spec = manifest["datasets"][dataset]
    agent, config = spec["agents"][code], p.rag_config_for(manifest, dataset, code)
    for step in config["pipeline"]:
        step.setdefault("params", {})
    csv.field_size_limit(sys.maxsize if sys.maxsize < 2 ** 31 else 2 ** 31 - 1)
    with gzip.open(EXPORT / "postgres-k1" / "knowledge_bases.csv.gz", "rt", encoding="utf-8-sig") as fh:
        kb = [r | {"chunking_used": json.loads(r["chunking_used"]), "created_at": _created_at(r["created_at"])}
              for r in csv.DictReader(fh) if r["agent_id"] == agent]
    mapping, kb_print = p.check_knowledge_base(kb, spec, docs, config)
    version = json.loads((results_dir(dataset) / "run_info.json").read_text(encoding="utf-8"))["code_version"]
    with (results_dir(dataset) / "per_question.csv").open(encoding="utf-8") as fh:
        reference = {r["qid"]: r for r in csv.DictReader(fh) if r["config"] == code}
    db = sqlite3.connect(f"file:{(EXPORT / 'product-eval-k3-dev.sqlite').as_posix()}?mode=ro", uri=True)
    out = {}
    try:
        for q in questions:
            found = None
            for effective in (config, p.pure_retrieval(config)):    # câu bị cổng chặn chỉ có lượt trước cổng
                key = "ret:" + p.digest(agent, kb_print, effective, version, q["question"])
                row = db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
                if row:
                    found = json.loads(row[0])["hits"]
                    break
            ref = reference[q["qid"]]
            if not found or len(found) != int(ref["pre_n_chunks"]):
                raise SystemExit(f"{dataset} {code} {q['qid']}: cache K3 thiếu hoặc lệch số đoạn")
            out[q["qid"]] = {"gated": ref["gated"] == "1", "pre_recall": float(ref["pre_recall"] or 0),
                             "hits": [(mapping[h["source_file"]], h["chunk_index"], h["distance"], h["text"])
                                      for h in found]}
    finally:
        db.close()
    return out
