"""Embedding các câu hỏi DEV còn thiếu theo đúng giao thức K3, ghi vào cache RIÊNG (không đụng cache cũ).

  python embed_questions.py                              # chỉ đếm, KHÔNG mạng
  python embed_questions.py --confirm-cost --max-usd 0.01     # gọi API, chỉ sau khi Hùng duyệt (D1)

Chỉ text-embedding-3-small, qua LiteLLM. Mỗi lô gửi MỘT lần: lỗi là dừng, chạy lại thì chỉ gửi phần chưa có (mỗi lô
được ghi ngay khi nhận). Không có lượt sinh văn bản nào.

LiteLLM phải chạy bằng litellm-embed-once.yaml ở cổng riêng: cấu hình thường gửi lại lỗi tới 9 lần dù yêu cầu có
num_retries=0. Script kiểm proxy chỉ có đúng một model embedding rồi mới gửi.
  docker run -d --rm --name conduit-embed-once -p 54000:4000 -e DEFAULT_MAX_RETRIES=0 -e OPENAI_API_KEY \\
      -e LITELLM_MASTER_KEY -v <đường dẫn>/litellm-embed-once.yaml:/app/config.yaml:ro \\
      ghcr.io/berriai/litellm:v1.83.14-stable --config /app/config.yaml --port 4000
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import urllib.request

import numpy as np

import retrieval_diagnostics as d
from eval_chunking import MODEL, Embedder
from k3_index import K1_DATASETS, PRICE_PER_TOKEN

STORE, BATCH, DIM, MAX_REQUESTS = d.EXPORTED[-1], 128, 1536, 7


def missing_questions() -> dict[str, list[str]]:
    vectors, out = d.Vectors(d.EXPORTED), {}
    for ds in K1_DATASETS:
        texts = list(dict.fromkeys(q["question"] for q in d.load(ds)[1]))
        have = vectors.get(texts)
        out[ds] = [t for t in texts if t not in have]
    return out


def call(path: str, body: dict | None = None) -> dict:
    key = os.environ.get("LITELLM_MASTER_KEY")
    if not key:
        raise SystemExit("LITELLM_MASTER_KEY chưa đặt")
    base = os.environ.get("LITELLM_BASE_URL", "http://localhost:54000/v1").rstrip("/")
    req = urllib.request.Request(base + path, json.dumps(body).encode() if body else None, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def check_proxy() -> None:
    models = [m["id"] for m in call("/models")["data"]]
    if models != [MODEL]:
        raise SystemExit(f"Proxy có {models}: không phải cấu hình litellm-embed-once.yaml, có thể có retry ẩn. Không gửi")


def request(texts: list[str]) -> dict:
    return call("/embeddings", {"model": MODEL, "input": texts, "num_retries": 0, "max_retries": 0,
                                "disable_fallbacks": True})


def check(reply: dict, n: int) -> list[np.ndarray]:
    if MODEL not in str(reply.get("model", "")):
        raise SystemExit(f"Model trả về là {reply.get('model')}, không phải {MODEL}: dừng, không lưu")
    rows = sorted(reply["data"], key=lambda r: r["index"])
    vectors = [np.asarray(r["embedding"], dtype=np.float32) for r in rows]
    if [r["index"] for r in rows] != list(range(n)) or any(v.shape != (DIM,) or not np.isfinite(v).all() for v in vectors):
        raise SystemExit("Phản hồi thiếu hoặc sai kích thước vector: dừng, không lưu")
    return vectors


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirm-cost", action="store_true", help="đã được Hùng duyệt")
    ap.add_argument("--max-usd", type=float)
    args = ap.parse_args(argv)
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    todo = missing_questions()
    for ds, texts in todo.items():
        n = sum(len(enc.encode(t, disallowed_special=())) for t in texts)
        print(f"{ds:14} thiếu {len(texts):4} câu  {n:6,} token  {n * PRICE_PER_TOKEN:.6f} USD")
    texts = [t for part in todo.values() for t in part]
    batches = [texts[i:i + BATCH] for i in range(0, len(texts), BATCH)]
    print(f"Tổng {len(texts)} câu, {len(batches)} yêu cầu")
    if not args.confirm_cost:
        return
    if args.max_usd is None or args.max_usd > 0.01:
        ap.error("cần --max-usd, tối đa 0.01 (trần Hùng đặt)")
    if len(batches) > MAX_REQUESTS:
        raise SystemExit(f"{len(batches)} yêu cầu, vượt {MAX_REQUESTS} đã duyệt")
    check_proxy()
    db = sqlite3.connect(STORE)
    db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")
    spent = 0
    for batch in batches:
        planned = sum(len(enc.encode(t, disallowed_special=())) for t in batch)
        if (spent + planned) * PRICE_PER_TOKEN > args.max_usd:
            raise SystemExit("Sắp vượt trần, dừng trước khi gửi")
        reply = request(batch)
        vectors = check(reply, len(batch))
        spent += reply["usage"]["prompt_tokens"]
        with db:
            db.executemany("INSERT INTO emb VALUES (?, ?)", [(Embedder.key(t), v.tobytes()) for t, v in zip(batch, vectors)])
        print(f"đã lưu {len(batch)} câu, cộng dồn {spent:,} token, {spent * PRICE_PER_TOKEN:.6f} USD", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
