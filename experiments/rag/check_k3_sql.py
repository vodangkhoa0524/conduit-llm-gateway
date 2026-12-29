"""Parity K3 theo từng câu trên BACKEND THẬT + SQL thật, 0 USD: ai-service giả trả vector câu hỏi từ cache.

Chuẩn bị (database tạm, KHÔNG dùng database dev): backend chạy ở --api với AI_SERVICE_BASE_URL=http://127.0.0.1:18000,
đã nạp agents/knowledge_bases/kb_chunks của cache/khoa-20261228, chủ 9 agent là tài khoản RAG_EVAL_CREATOR_*.

  python check_k3_sql.py --api http://127.0.0.1:18081/api --out results/k3-parity-sql-20261229

So mã R0-R4 với cache K3 (cùng danh sách đoạn, đúng thứ tự). Mã ngân sách lớn (R3SL, R3L, R4L) và R3S không có
trong K3: so Context Recall từng câu với phép đo offline (results/retrieval-budget-20261229, cosine chính xác).
"""
from __future__ import annotations

import argparse
import csv
import http.server
import json
import pathlib
import sys
import threading

import k3_index
import k3_replay
import retrieval_diagnostics as d
import retrieval_matrix as m
from eval_chunking_size import budget_recall
from retrieval_experiments import referenced_document

LARGE_CODES = {"qasper": {"R3S": "document_scope-offline", "R3SL": "document_scope+10k"},
               "conditionalqa": {"R3L": "R3+10k"}, "mlqa": {"R4L": "R4+10k"}}
OFFLINE = d.HERE / "results" / "retrieval-budget-20261229"


def read_body(handler) -> bytes:
    """RestClient của Spring gửi chunked, không có Content-Length."""
    length = handler.headers.get("Content-Length")
    if length is not None:
        return handler.rfile.read(int(length))
    out = b""
    while size := int(handler.rfile.readline().split(b";")[0], 16):
        out += handler.rfile.read(size)
        handler.rfile.readline()
    handler.rfile.readline()
    return out


def serve_embeddings(vectors: dict, port: int) -> None:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):    # noqa: N802
            text = json.loads(read_body(self))["text"]
            if self.path != "/embed" or text not in vectors:
                self.send_error(404, "no cached vector")
                return
            body = json.dumps({"model": "text-embedding-3-small", "prompt_tokens": 0,
                               "embedding": vectors[text].tolist()}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()


def texts_of(docs, names, questions):
    titles = m.titles_of(docs, names)
    return [q["question"] for q in questions] + [referenced_document(q["question"], titles)[1] for q in questions]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(m.K3_CODES))
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--k3-only", action="store_true", help="chỉ mã có trong K3 (backend trước khi sửa không có mã mới)")
    ap.add_argument("--compare", type=pathlib.Path, help="lists.json của lần chạy khác: so danh sách đoạn từng câu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    loaded = {ds: (*d.load(ds), d.file_names(ds)) for ds in args.datasets}
    store = d.Vectors(d.EXPORTED)
    vectors = store.get([t for docs, qs, names in loaded.values() for t in texts_of(docs, names, qs)])
    serve_embeddings(vectors, args.port)
    backend, rows, summary = d.p.HttpBackend(args.api), [], []
    lists: dict[str, list] = {}
    for ds, (docs, questions, names) in loaded.items():
        manifest = json.loads((k3_replay.EXPORT / f"product-manifest-k3-{k3_replay.TAG[ds]}.json")
                              .read_text(encoding="utf-8"))
        spec = manifest["datasets"][ds]
        doc_of = {name: doc for name, doc in spec["files"].items()}
        with (OFFLINE / ds / "per_question.csv").open(encoding="utf-8") as fh:
            offline = {(r["config"], r["qid"]): r["context_recall"] for r in csv.DictReader(fh)}
        configs = k3_index.code_configs()
        for code in (*m.K3_CODES[ds], *(() if args.k3_only else LARGE_CODES[ds])):
            old = code in m.K3_CODES[ds]
            agent = spec["agents"]["R3" if code.startswith("R3") else "R4" if code == "R4L" else code]
            config = d.p.rag_config_for(manifest, ds, code) if old else configs[code]
            backend.put_config(agent, d.p.pure_retrieval(config))
            replay = k3_replay.load(ds, code, docs, questions) if old else None
            same = n = 0
            recalls = []
            for q in questions:
                if d.p.question_too_long(q["question"]):
                    continue
                got = backend.retrieval_test(agent, q["question"])
                lists[f"{ds}|{code}|{q['qid']}"] = [[h["source_file"], h["chunk_index"]] for h in got]
                row = {"dataset": ds, "config": code, "qid": q["qid"], "n_chunks": len(got),
                       "chars": sum(len(h["text"]) for h in got)}
                if old:
                    want = [(doc, i) for doc, i, *_ in replay[q["qid"]]["hits"]]
                    row["same"] = int([(doc_of[h["source_file"]], h["chunk_index"]) for h in got] == want)
                if q["answerable"] and q.get("evidence"):
                    spans = [(doc_of[h["source_file"]], h["start_char"], h["end_char"], len(h["text"])) for h in got]
                    row["context_recall"] = budget_recall(spans, q, 10 ** 9) if spans else 0.0
                    before = replay[q["qid"]]["pre_recall"] if old else float(offline[LARGE_CODES[ds][code], q["qid"]])
                    row["reference_recall"] = before
                    row["same_recall"] = int(abs(row["context_recall"] - before) < 6e-5)
                    recalls.append((row["context_recall"], before))
                n += 1
                same += row.get("same", row.get("same_recall", 1))
                rows.append(row)
            item = {"dataset": ds, "config": code, "against": "K3 cache" if old else "offline exact cosine",
                    "n": n, "same": same, "recall": round(sum(a for a, _ in recalls) / len(recalls), 4),
                    "reference": round(sum(b for _, b in recalls) / len(recalls), 4),
                    "recall_differs": sum(abs(a - b) >= 6e-5 for a, b in recalls),
                    "max_chunks_seen": max(r["n_chunks"] for r in rows if r["dataset"] == ds and r["config"] == code)}
            summary.append(item)
            print(item, flush=True)
    m.write_csv(args.out / "per_question.csv", rows)
    m.write_csv(args.out / "summary.csv", summary)
    (args.out / "lists.json").write_text(json.dumps(lists), encoding="utf-8")
    if args.compare:
        other = json.loads(args.compare.read_text(encoding="utf-8"))
        shared = lists.keys() & other.keys()
        differs = sorted(k for k in shared if lists[k] != other[k])
        print(f"so với {args.compare}: {len(shared)} lượt chung, {len(differs)} lượt khác danh sách", differs[:20])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
