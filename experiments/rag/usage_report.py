"""Tổng hợp dòng EVAL_USAGE của LiteLLM (litellm_usage_log.py) theo loại lời gọi.

  docker logs <container> 2>&1 | python usage_report.py
"""
from __future__ import annotations

import json
import sys

import eval_rag_product as p


def kind(row: dict) -> str:
    if "embedding" in (row.get("call_type") or ""):
        return "embedding"
    return {p.SUGGEST_MAX_OUTPUT: "suggestion", p.REWRITE_MAX_OUTPUT: "rewrite",
            p.CHAT_MAX_OUTPUT: "chat"}.get(row.get("max_tokens"), "other")


def summarise(lines) -> dict:
    out: dict = {}
    for line in lines:
        _, found, body = line.partition("EVAL_USAGE ")
        if not found:
            continue
        row = json.loads(body)
        group = out.setdefault(kind(row), {"requests": 0, "failures": 0, "no_usage": 0, "prompt_tokens": 0,
                                           "completion_tokens": 0, "usd": 0.0})
        group["requests"] += 1
        if row["status"] != "success":
            group["failures"] += 1
            continue
        tin, tout = row.get("prompt_tokens"), row.get("completion_tokens") or 0
        if not tin:
            group["no_usage"] += 1
            continue
        group["prompt_tokens"] += tin
        group["completion_tokens"] += tout
        group["usd"] += (tin * p.EMBED_USD if kind(row) == "embedding"
                         else tin * p.CHAT_IN_USD + tout * p.CHAT_OUT_USD)
    return out


if __name__ == "__main__":
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    result = summarise(sys.stdin)
    print(json.dumps({"by_kind": result, "total_requests": sum(g["requests"] for g in result.values()),
                      "total_usd": round(sum(g["usd"] for g in result.values()), 8)}, indent=1))
