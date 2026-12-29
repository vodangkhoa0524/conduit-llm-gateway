"""Nhà cung cấp giả kiểu OpenAI cho phép kiểm 0 USD: trả embedding từ cache offline (chữ lạ thì vector giả tất định),
chat trả câu cố định, đếm mọi yêu cầu nhận được và tiêm lỗi theo lệnh.

  python fake_provider.py --port 8595
  POST /control {"fail": "429"|"500"|"timeout"|"", "kinds": ["embedding","chat","suggestion"], "reply": "..."}
  GET  /hits    -> số yêu cầu theo loại kể từ lần /control gần nhất
"""
from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import http.server
import json
import time

import numpy as np

import retrieval_diagnostics as d
from check_k3_sql import read_body

REPLY = "This is a canned reply from the fake provider.\nSTATUS: ANSWERED"
STATE = {"fail": "", "kinds": [], "reply": REPLY, "sleep": 60.0}
HITS: collections.Counter = collections.Counter()


@functools.cache
def raw_questions() -> dict:
    """ai-service chuẩn hóa khoảng trắng trước khi embed, cache offline khóa theo chữ gốc: map ngược để tìm đúng vector."""
    return {" ".join(q["question"].split()): q["question"]
            for ds in ("qasper", "conditionalqa", "mlqa") for q in d.load(ds)[1]}


class Handler(http.server.BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, kind: str = "application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value, status: int = 200):
        self._send(status, json.dumps(value).encode())

    def do_GET(self):    # noqa: N802
        self._json(dict(HITS))

    def do_POST(self):    # noqa: N802
        body = json.loads(read_body(self))
        if self.path == "/control":
            STATE.update({"fail": "", "kinds": [], "reply": REPLY} | body)
            HITS.clear()
            return self._json(STATE)
        if self.path.endswith("/embeddings"):
            kind = "embedding"
        else:
            kind = "suggestion" if body.get("response_format") else "chat"
        HITS[kind] += 1
        if kind in STATE["kinds"] and STATE["fail"]:
            if STATE["fail"] == "timeout":
                time.sleep(STATE["sleep"])
            status = 500 if STATE["fail"] == "timeout" else int(STATE["fail"])
            return self._json({"error": {"message": f"injected {STATE['fail']}", "type": "injected"}}, status)
        if kind == "embedding":
            return self._embed(body)
        content = json.dumps({"questions": ["Q1?", "Q2?"]}) if kind == "suggestion" else STATE["reply"]
        return self._chat(body, content)

    def _embed(self, body):
        texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
        keys = [raw_questions().get(t, t) for t in texts]
        have, data = d.Vectors(d.EXPORTED).get(keys), []    # mở theo luồng (sqlite)
        for i, text in enumerate(texts):
            vector = have.get(keys[i])
            if vector is None:
                HITS["unknown_embedding"] += 1    # vector giả: truy hồi của câu này vô nghĩa
                rng = np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest()[:16], 16))
                vector = rng.standard_normal(1536)
                vector /= np.linalg.norm(vector)
            data.append({"object": "embedding", "index": i, "embedding": [float(x) for x in vector]})
        tokens = sum(len(t) for t in texts) // 4
        self._json({"object": "list", "data": data, "model": body["model"],
                    "usage": {"prompt_tokens": tokens, "total_tokens": tokens}})

    def _chat(self, body, content):
        usage = {"prompt_tokens": len(json.dumps(body["messages"])) // 4, "completion_tokens": len(content) // 4}
        usage["total_tokens"] = sum(usage.values())
        base = {"id": "chatcmpl-fake", "created": int(time.time()), "model": body["model"]}
        if not body.get("stream"):
            return self._json(base | {"object": "chat.completion", "usage": usage, "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}]})
        chunk = base | {"object": "chat.completion.chunk"}
        events = [chunk | {"choices": [{"index": 0, "delta": {"role": "assistant", "content": content}}]},
                  chunk | {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                  chunk | {"choices": [], "usage": usage}]
        out = "".join(f"data: {json.dumps(x)}\n\n" for x in events) + "data: [DONE]\n\n"
        self._send(200, out.encode(), "text/event-stream")

    def log_message(self, *args):
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8595)
    args = ap.parse_args()
    # đa luồng để GET /hits không bị chặn khi một yêu cầu đang treo (tiêm timeout)
    http.server.ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
