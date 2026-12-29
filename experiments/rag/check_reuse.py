"""Trước khi chạy tiếp một đợt thật: các lượt đã trả tiền có còn được lấy lại từ cache không. Chỉ đọc, 0 USD.

Tính lại khóa đúng như eval_rag_product.run() với MÃ HIỆN TẠI rồi tra trong kho. Câu bị cổng chặn hết không có bản ghi
truy hồi (cố ý không lưu danh sách rỗng): chạy lại sẽ gọi retrieval-test lại, và nếu lần đó cổng cho qua thì lượt chat
được gửi lại.

  python check_reuse.py --run cache/<lần chạy> --manifest product-manifest-dev-e2e.json --store cache/<kho>.sqlite
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sqlite3
import sys

import blind_grading
import eval_rag_product as p


def check(records: list[dict], manifest: dict, db: sqlite3.Connection, version: str) -> dict:
    def get(key):
        row = db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    out = {"turns": len(records), "chat_reusable": 0, "retrieval_cached": 0, "retrieval_to_repeat": 0, "missing": []}
    for r in records:
        q = r["question"]
        cached = get("ret:" + p.digest(r["agent_id"], r["kb_fingerprint"], r["effective_config"], version, q["question"]))
        if cached and cached.get("hits"):
            out["retrieval_cached"] += 1
        else:
            out["retrieval_to_repeat"] += 1
        hits = (cached or {}).get("hits") or r["post_hits"]
        key = "chat:" + p.digest(r["dataset"], r["qid"], q["question"], r["agent_id"], r["kb_fingerprint"],
                                 r["effective_config"], version, manifest.get("model"),
                                 manifest.get("instructions_sha"), [h["text"] for h in hits])
        saved = get(key)
        if saved and not saved.get("error"):
            out["chat_reusable"] += 1
        else:
            out["missing"].append(f"{r['dataset']}|{r['config']}|{r['qid']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--store", required=True)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    run = pathlib.Path(args.run)
    records = [r for ds in blind_grading.DATASETS if (run / ds / "raw.jsonl").exists()
               for r in p.read_jsonl(run / ds / "raw.jsonl")]
    db = sqlite3.connect(f"{pathlib.Path(args.store).resolve().as_uri()}?mode=ro", uri=True)
    manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
    version = p.code_version()
    out = {"code_version": version, "provider": json.loads(
        (db.execute("SELECT value FROM kv WHERE key='provider'").fetchone() or ['null'])[0]),
        "ledger": json.loads((db.execute("SELECT value FROM kv WHERE key='ledger'").fetchone() or ['null'])[0]),
    } | check(records, manifest, db, version)
    print(json.dumps(out, indent=1))
    db.close()
    if out["missing"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
