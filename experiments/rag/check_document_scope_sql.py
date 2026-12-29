"""P0.5C: chạy ĐÚNG câu SQL của KnowledgeBaseRepository (findDocumentTitles, findChunksInDocument) trên kho Qasper K1 có tiền
tố metadata, trong Postgres TẠM, rồi so với bản offline. Không gọi API. Chỉ nhận cổng 55432 để không đụng DB dev.

  docker run -d --rm --name conduit-p05-test-pg -e POSTGRES_DB=conduit -e POSTGRES_USER=conduit \\
      -e POSTGRES_PASSWORD=conduit -p 55432:5432 pgvector/pgvector:pg16      # rồi cho Flyway chạy (mvnw test một lần)
  .venv/Scripts/python check_document_scope_sql.py"""
import csv
import gzip
import json
import pathlib
import re
import sys
import time
import uuid

import numpy as np
import psycopg

import eval_rag_product as p
import k3_replay
import retrieval_diagnostics as d
import retrieval_matrix as m
from retrieval_experiments import named_document, referenced_document

DSN = "postgresql://conduit:conduit@localhost:55432/conduit"
COLUMNS = ("id", "knowledge_base_id", "agent_id", "chunk_text", "chunk_index", "embedding", "source_file", "context_prefix",
           "chunk_metadata", "start_char", "end_char")


def java_query(name: str) -> str:
    """Lấy câu SQL từ chính file Java để không đo một bản chép lệch."""
    source = (p.BACKEND / "repository/KnowledgeBaseRepository.java").read_text(encoding="utf-8")
    block = source[:re.search(rf"\b{name}\(", source).start()].rsplit("@Query(value = ", 1)[1].split("nativeQuery", 1)[0]
    sql = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', block))
    return re.sub(r"(?<!:):(\w+)", r"%(\1)s", sql.replace("%", "%%"))


def load(con, agent):
    if con.execute("SELECT count(*) FROM kb_chunks WHERE agent_id = %s", [agent]).fetchone()[0]:
        return
    owner = uuid.uuid4()
    con.execute("INSERT INTO users (id, email, password_hash, full_name, role) VALUES (%s, %s, 'x', 'temp', 'creator')",
                [owner, f"{owner}@example.invalid"])
    con.execute("INSERT INTO agents (id, creator_id, title, agent_type, price_vnd, default_credit_granted)"
                " VALUES (%s, %s, 'temp', 'text', 0, 0)", [agent, owner])
    csv.field_size_limit(2 ** 31 - 1)
    with gzip.open(k3_replay.EXPORT / "postgres-k1" / "knowledge_bases.csv.gz", "rt", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["agent_id"] == agent:
                con.execute("INSERT INTO knowledge_bases (id, agent_id, file_name, file_url, status)"
                            " VALUES (%s, %s, %s, 'temp', 'ready')", [r["id"], agent, r["file_name"]])
    con.execute("DROP INDEX IF EXISTS idx_kb_chunks_embedding_hnsw")    # DB tạm; câu SQL này không dùng HNSW
    with gzip.open(k3_replay.EXPORT / "kb_chunks.csv.gz", "rt", encoding="utf-8-sig") as fh, \
            con.cursor().copy(f"COPY kb_chunks ({', '.join(COLUMNS)}) FROM STDIN") as copy:
        for r in csv.DictReader(fh):
            if r["agent_id"] == agent:
                copy.write_row([r[c] if r[c] != "" else None for c in COLUMNS])
    con.commit()
    con.execute("ANALYZE kb_chunks")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    manifest = json.loads((k3_replay.EXPORT / "product-manifest-k3-qasper.json").read_text(encoding="utf-8"))
    agent = manifest["datasets"]["qasper"]["agents"]["R3"]
    docs, questions = d.load("qasper")
    names, vectors = d.file_names("qasper"), d.Vectors(d.EXPORTED)
    corpus, titles = m.Corpus("qasper", docs, names, "meta", vectors), m.titles_of(docs, names)
    routed = {q["qid"]: named_document(q["question"], titles) for q in questions}
    qv = vectors.get([t for _, t in routed.values()])
    with psycopg.connect(DSN) as con:
        load(con, agent)
        print("đoạn:", con.execute("SELECT count(*) FROM kb_chunks WHERE agent_id = %s", [agent]).fetchone()[0])
        titles_sql, chunks_sql = java_query("findDocumentTitles"), java_query("findChunksInDocument")
        times = {"titles": [], "chunks": []}
        for _ in range(20):
            start = time.perf_counter()
            rows = con.execute(titles_sql, {"agentId": agent}).fetchall()
            times["titles"].append(time.perf_counter() - start)
        by_doc = {names_to_doc: (kb, title) for kb, name, title in rows
                  for names_to_doc in [next(doc for doc, n in names.items() if n == name)]}
        print("tên tài liệu khớp Python:", sum(by_doc[doc][1] == t for doc, t in titles.items()), "/", len(titles))
        same = recall = answerable = 0
        for q in questions:
            doc, text = routed[q["qid"]]
            literal = "[" + ",".join(map(repr, map(float, qv[text]))) + "]"
            start = time.perf_counter()
            got = con.execute(chunks_sql, {"agentId": agent, "documentId": by_doc[doc][0], "queryEmbedding": literal,
                                           "limit": d.MAX_CHUNKS}).fetchall()
            times["chunks"].append(time.perf_counter() - start)
            ids = [corpus.by_doc[doc][r[2]] for r in got]
            assert all(corpus.spans[i].text == r[0] for i, r in zip(ids, got))
            chosen = d.select(ids, corpus.spans)
            same += chosen == d.select(corpus.rank(qv[text], doc)[0], corpus.spans)
            if q["answerable"]:
                answerable += 1
                recall += np.mean([d.coverage(chosen, corpus.spans, doc, ev) >= d.RELEVANT_FRACTION for ev in q["evidence"]])
        print(f"ngữ cảnh trùng offline: {same}/{len(questions)}; Context Recall qua SQL: {recall / answerable:.4f}")
        strict = sum(referenced_document(q["question"], titles)[0] is not None for q in questions)
        print("luật chặt nhận ra:", strict)
        for name, t in times.items():
            print(name, "p50 %.1f ms, p95 %.1f ms" % tuple(1000 * np.percentile(t, [50, 95])))


if __name__ == "__main__":
    main()
