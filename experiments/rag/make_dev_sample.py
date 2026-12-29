"""Mẫu DEV cho đánh giá đầu-cuối (dev-e2e-dang-ky.md): mỗi bộ 48 câu có đáp án + 12 câu âm, 5 câu smoke nằm trong đó.

Không mạng, chỉ đọc dev. Chạy lại cho ra đúng tệp cũ (seed 42, xếp qid trước khi bốc). Ghi dev_e2e_sample.json và in
SHA-256 để khóa trước khi chạy.
"""
from __future__ import annotations

import hashlib
import json
import random

import eval_rag_product as p
import retrieval_diagnostics as d

OUT = d.HERE / "dev_e2e_sample.json"
SEED, ANSWERABLE, UNANSWERABLE, SMOKE = 42, 48, 12, (4, 1)


def sample(questions: list[dict], dataset: str) -> dict:
    rng = random.Random(f"{SEED}:{dataset}")
    usable = [q for q in questions if not p.question_too_long(q["question"])]
    out = {"qids": [], "smoke": []}
    for answerable, size, smoke in ((True, ANSWERABLE, SMOKE[0]), (False, UNANSWERABLE, SMOKE[1])):
        pool = sorted(q["qid"] for q in usable if q["answerable"] == answerable)
        if len(pool) < size:
            raise SystemExit(f"{dataset}: chỉ có {len(pool)} câu answerable={answerable}, cần {size}")
        picked = rng.sample(pool, size)
        out["qids"] += picked
        out["smoke"] += picked[:smoke]    # thứ tự bốc đã ngẫu nhiên
    return out


def main() -> None:
    body = {"seed": SEED, "datasets": {ds: sample(d.load(ds)[1], ds) for ds in ("qasper", "conditionalqa", "mlqa")}}
    data = (json.dumps(body, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    OUT.write_bytes(data)
    print(OUT.name, "sha256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
