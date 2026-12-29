"""Lỗi 429/500/timeout ở nhà cung cấp: mỗi loại lời gọi của một lượt chat chỉ được gửi ĐÚNG MỘT lần, 0 USD.

Cần sẵn (dev_e2e_setup.py): backend -> LiteLLM (litellm-eval-once.yaml, api_base trỏ vào fake_provider.py) và
ai-service -> cùng LiteLLM. Chạy qua đường thật: POST /conversations/{id}/messages của buyer.

  python check_eval_calls.py --manifest product-manifest-dev-e2e.json --fake http://127.0.0.1:8595
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request

import eval_rag_product as p
import retrieval_diagnostics as d

REFUSE = "The documents do not contain this.\nSTATUS: INSUFFICIENT_EVIDENCE"
# loại bị tiêm lỗi -> số yêu cầu mỗi loại phải tới nhà cung cấp (lỗi embedding thì không được gọi chat)
EXPECTED = {"embedding": {"embedding": 1}, "chat": {"embedding": 1, "chat": 1},
            "suggestion": {"embedding": 1, "chat": 1, "suggestion": 1}}


def fake(base: str, path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(base + path, data), timeout=120) as response:
        return json.loads(response.read())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fake", default="http://127.0.0.1:8595")
    ap.add_argument("--modes", nargs="+", default=["429", "500", "timeout"])
    args = ap.parse_args()
    manifest = json.loads(open(args.manifest, encoding="utf-8").read())
    backend = p.HttpBackend(manifest["api"])
    agent = manifest["datasets"]["conditionalqa"]["agents"]["R1"]
    backend.put_config(agent, manifest["rag_config"]["R1"])
    question = d.load("conditionalqa")[1][0]["question"]
    failed = 0
    for mode in args.modes:
        for kind, expected in EXPECTED.items():
            fake(args.fake, "/control", {"fail": mode, "kinds": [kind]} | ({"reply": REFUSE} if kind == "suggestion" else {}))
            conversation = backend.create_conversation(agent)
            try:
                message = backend.send(conversation, question)
                outcome = message.get("answer_status")
            except p.ApiError as exc:
                outcome = f"error: {str(exc)[:80]}"
            hits = fake(args.fake, "/hits")
            ok = hits == expected
            failed += not ok
            print(f"{'PASS' if ok else 'FAIL'} {mode:>7} lỗi ở {kind:<10} nhà cung cấp nhận {hits} -> {outcome}",
                  flush=True)
    fake(args.fake, "/control", {})
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
