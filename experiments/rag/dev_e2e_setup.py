"""Dựng DATABASE RIÊNG cho đánh giá đầu-cuối trên dev, 0 USD. Không dùng cho database dev hay production.

Kho K1 nạp từ bản xuất của Khoa (cache/khoa-20261228), không embed lại. Trước đó: createdb, rồi chạy backend một lần
vào database đó để Flyway tạo bảng.

  python dev_e2e_setup.py users --api http://127.0.0.1:8581/api     # đăng ký creator và buyer
  python dev_e2e_setup.py load                                      # 9 agent, 90.549 đoạn, dựng lại HNSW (vài phút)
  python dev_e2e_setup.py seed --api http://127.0.0.1:8581/api      # publish, mua, ví, giá model, ghi manifest

Tài khoản lấy từ RAG_EVAL_CREATOR_EMAIL/_PASSWORD và RAG_EVAL_BUYER_EMAIL/_PASSWORD.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import urllib.request

import k3_index
import k3_replay

PACK = k3_replay.EXPORT
CHUNK_COLUMNS = {"id": "uuid", "knowledge_base_id": "uuid", "agent_id": "uuid", "chunk_text": "text",
                 "chunk_index": "int", "embedding": "vector", "source_file": "text", "created_at": "timestamptz",
                 "conversation_id": "uuid", "context_prefix": "text", "chunk_metadata": "jsonb", "start_char": "int",
                 "end_char": "int"}    # các cột tsvector là cột sinh tự động, không nạp
HNSW = ("CREATE INDEX idx_kb_chunks_embedding_hnsw ON kb_chunks USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)")    # như V5


class Db:
    def __init__(self, container: str, name: str):
        if name in ("conduit", "postgres"):
            raise SystemExit("Chỉ chạy trên database tạm riêng, không phải database dev")
        self.cmd = ["docker", "exec", "-i", container, "psql", "-U", "conduit", "-d", name, "-v", "ON_ERROR_STOP=1",
                    "-q", "-At"]

    def sql(self, statement: str) -> str:
        done = subprocess.run([*self.cmd, "-c", statement], capture_output=True, text=True, encoding="utf-8")
        if done.returncode:
            raise SystemExit(done.stderr[:500])
        return done.stdout.strip()

    def copy(self, table_and_columns: str, stream):
        """Đẩy CSV (có header) vào bảng; bỏ BOM ở đầu nếu có."""
        statement = f"\\copy {table_and_columns} FROM STDIN WITH (FORMAT csv, HEADER)"
        proc = subprocess.Popen([*self.cmd, "-c", statement], stdin=subprocess.PIPE)
        head = stream.read(3)
        if head != b"\xef\xbb\xbf":
            proc.stdin.write(head)
        shutil.copyfileobj(stream, proc.stdin, 1 << 20)
        proc.stdin.close()
        if proc.wait():
            raise SystemExit(f"COPY {table_and_columns.split('(')[0]} lỗi")


def account(role: str) -> tuple[str, str]:
    email, password = os.environ.get(f"RAG_EVAL_{role}_EMAIL"), os.environ.get(f"RAG_EVAL_{role}_PASSWORD")
    if not email or not password:
        raise SystemExit(f"Thiếu RAG_EVAL_{role}_EMAIL / _PASSWORD")
    return email, password


def users(api: str):
    for role, kind in (("CREATOR", "creator"), ("BUYER", "user")):
        email, password = account(role)
        body = json.dumps({"email": email, "password": password, "full_name": f"eval {kind}", "role": kind}).encode()
        request = urllib.request.Request(api + "/auth/register", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            print(kind, response.status)


def load(db: Db):
    creator = account("CREATOR")[0].replace("'", "''")
    db.sql("CREATE TABLE tmp_agents(id uuid, title text, status text, rag_config jsonb, created_at timestamptz, "
           "updated_at timestamptz)")
    with (PACK / "postgres-k1" / "agents.csv").open("rb") as fh:
        db.copy("tmp_agents", fh)
    db.sql("INSERT INTO agents(id, creator_id, title, status, rag_config, created_at, updated_at) "
           "SELECT a.id, u.id, a.title, a.status::agent_status, a.rag_config, a.created_at, a.updated_at "
           f"FROM tmp_agents a CROSS JOIN users u WHERE u.email = '{creator}'; DROP TABLE tmp_agents")
    with gzip.open(PACK / "postgres-k1" / "knowledge_bases.csv.gz", "rb") as fh:
        db.copy("knowledge_bases(id,agent_id,file_name,file_url,status,created_at,conversation_id,chunking_used)", fh)
    path = PACK / "kb_chunks.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8-sig") as fh:
        header = fh.readline().strip().split(",")
    db.sql(f"CREATE UNLOGGED TABLE tmp_chunks({', '.join(c + ' text' for c in header)})")
    with gzip.open(path, "rb") as fh:
        db.copy("tmp_chunks", fh)
    db.sql("DROP INDEX IF EXISTS idx_kb_chunks_embedding_hnsw")
    db.sql(f"INSERT INTO kb_chunks({','.join(CHUNK_COLUMNS)}) SELECT "
           f"{','.join(f'{c}::{t}' for c, t in CHUNK_COLUMNS.items())} FROM tmp_chunks")
    db.sql("DROP TABLE tmp_chunks")
    db.sql("SET maintenance_work_mem='1GB'; SET max_parallel_maintenance_workers=0; " + HNSW)
    db.sql("ANALYZE kb_chunks")
    print("kb_chunks:", db.sql("SELECT count(*) FROM kb_chunks"))


def manifest(api: str) -> dict:
    agents, files = {}, {}
    for dataset, tag in k3_replay.TAG.items():
        spec = json.loads((PACK / f"product-manifest-k3-{tag}.json").read_text(encoding="utf-8"))["datasets"][dataset]
        files[dataset] = spec["files"]
        agents[dataset, "plain"], agents[dataset, "meta"] = spec["agents"]["R1"], spec["agents"]["R3"]
    return k3_index.manifest(api, agents, files, ["plain", "meta"], "dev")


def seed(db: Db, api: str, out: str):
    buyer = account("BUYER")[0].replace("'", "''")
    who = f"(SELECT id FROM users WHERE email = '{buyer}')"
    db.sql("UPDATE agents SET status = 'published'")
    db.sql("INSERT INTO agent_purchases(user_id, agent_id, amount_vnd, default_credit_granted, payment_status, "
           f"transaction_ref, paid_at) SELECT {who}, id, 0, 0, 'paid', 'dev-e2e-' || id, now() FROM agents "
           "ON CONFLICT (transaction_ref) DO NOTHING")
    db.sql(f"INSERT INTO credit_wallets(user_id, balance) VALUES ({who}, 1000000000) "
           "ON CONFLICT (user_id) DO UPDATE SET balance = 1000000000")
    if db.sql("SELECT count(*) FROM model_pricing WHERE model = 'gpt-4o-mini'") == "0":
        db.sql("INSERT INTO model_pricing(provider, model, unit_type, price_usd_per_unit, effective_from) VALUES "
               "('openai', 'gpt-4o-mini', 'token_input', 0.00000015, now() - interval '1 day'), "
               "('openai', 'gpt-4o-mini', 'token_output', 0.0000006, now() - interval '1 day')")
    body = manifest(api)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(body, fh, ensure_ascii=False, indent=1)
    print("manifest ->", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["users", "load", "seed"])
    ap.add_argument("--api", default="http://127.0.0.1:8581/api")
    ap.add_argument("--container", default="conduit-evaltmp-pg")
    ap.add_argument("--db", default="k3parity")
    ap.add_argument("--out", default="product-manifest-dev-e2e.json")    # .gitignore: product-manifest*.json
    args = ap.parse_args()
    if args.step == "users":
        users(args.api)
    elif args.step == "load":
        load(Db(args.container, args.db))
    else:
        seed(Db(args.container, args.db), args.api, args.out)


if __name__ == "__main__":
    main()
