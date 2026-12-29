"""Kiểm offline, 0 USD: ngữ cảnh ĐÃ vào prompt của các lượt chat đã chạy.

Hai bằng chứng độc lập:
1. Số token. Dựng lại prompt từ khung của ReferenceContext.java + các đoạn, đếm bằng tokenizer của gpt-4o-mini, so với
   token_input mà nhà cung cấp trả về. Cách dựng được kiểm trước trên các lượt có rag_sources (nguồn thật).
2. Log backend (--backend-log): dòng truy hồi của đúng lượt chat (số đoạn, khoảng cách) so với lượt retrieval-test.

Khớp số token KHÔNG phải chứng minh: là xác minh gián tiếp. Lượt mới có bằng chứng trực tiếp (xem litellm_usage_log.py).

Chỉ đúng với cấu hình không có system prompt, không trí nhớ, không detect_language, không structured (các cấu hình
của dev-e2e); gặp cấu hình khác thì dừng.

Lượt mới: lời gọi thực nằm ngay trong bản ghi (runner lưu từ EVAL_CALL_LOG), nên không phải ghép. Phân loại exact,
order_only, different_set, different_text, unmatched; còn unmatched thì thoát với mã lỗi.

  python audit_context.py --run cache/<lần chạy> --manifest product-manifest-dev-e2e.json --earlier cache/dev-e2e-smoke-20261229
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import sys

import tiktoken

import eval_rag_product as p

JAVA = p.REPO / "backend-gateway/src/main/java/com/conduit/backendgateway/rag/ReferenceContext.java"
SPACE = re.compile("[ \t\n\x0b\f\r\u00a0]")    # \s của Java cộng NBSP (ReferenceContext.WHITESPACE)
FRAME_TAG = re.compile(r"(?i)<\s*/?\s*(reference_context|excerpt|user_memory|web_result)\b[^>]*>?")
CONTROL = re.compile(r"(?i:<\|\s*(?:im_start|im_end|system|user|assistant|endoftext|begin_of_text|end_of_text|eot_id"
                     r"|start_header_id|end_header_id)\s*\|>)|\[/?INST\]|<</?SYS>>")


def text_block(source: str, name: str) -> str:
    """Giá trị của một text block Java: bỏ lề chung, bỏ khoảng trắng cuối dòng, nối dòng kết thúc bằng '\\'."""
    found = re.search(rf'String {name} = """\n(.*?)"""', source, re.S)
    if not found:
        raise p.Stop(f"Không thấy hằng {name} trong ReferenceContext.java")
    lines = found.group(1).split("\n")
    indent = min(len(x) - len(x.lstrip(" ")) for i, x in enumerate(lines) if x.strip() or i == len(lines) - 1)
    out = "\n".join(x[indent:].rstrip() for x in lines)
    return out.replace("\\\n", "").replace('\\"', '"')


def frame() -> dict:
    source = JAVA.read_text(encoding="utf-8").replace("\r\n", "\n")
    names = ("HEADER_HARDENED", "CLOSING", "ANSWER_CONTRACT", "NO_RELEVANT_CONTEXT")
    out = {n: text_block(source, n) for n in names}
    phrase = re.search(r'NO_DOC_PHRASE = "(.*?)";', source).group(1)
    out["NO_RELEVANT_CONTEXT"] = out["NO_RELEVANT_CONTEXT"].replace("%s", phrase)
    return out


def neutralise(text: str) -> str:
    return CONTROL.sub("[tag removed]", FRAME_TAG.sub("[tag removed]", text or ""))


def excerpts(f: dict, hits: list[dict]) -> str:
    out = f["HEADER_HARDENED"] + "\n<reference_context>\n"
    for h in hits:
        source = neutralise(h["source_file"]).replace('"', "'").replace("<", "(").replace(">", ")")
        out += (f'<excerpt source="{source}" index="{h["chunk_index"]}">\n'
                f'{SPACE.sub("ˆ", neutralise(h["text"]))}\n</excerpt>\n')
    return out + "</reference_context>\n" + f["CLOSING"]


def reference_context(f: dict, hits: list[dict], nearest_low: list[dict]) -> str:
    """hits rỗng = cổng chặn hết: khung 'không có đoạn liên quan' kèm tối đa 2 đoạn gần nhất."""
    if hits:
        return excerpts(f, hits) + "\n" + f["ANSWER_CONTRACT"]
    if not nearest_low:
        return f["NO_RELEVANT_CONTEXT"]
    return (f["NO_RELEVANT_CONTEXT"]
            + "\nCác đoạn gần nhất dưới đây có độ liên quan THẤP, chỉ để biết tài liệu nói về chủ đề gì:\n"
            + excerpts(f, nearest_low[:2]))


def prompt_tokens(encoding, contents: list[str]) -> int:
    """Cách tính token của chat completions: 3 mỗi lượt + role + nội dung, cộng 3 mở đầu câu trả lời."""
    return 3 + sum(3 + len(encoding.encode("user")) + len(encoding.encode(c, disallowed_special=())) for c in contents)


def check_supported(config: dict) -> None:
    for name in ("detect_language", "rewrite_query", "recall_memory"):
        if p.enabled(config, name):
            raise p.Stop(f"Chưa dựng được prompt khi bật {name}")
    params = (p.enabled(config, "retrieve") or {}).get("params") or {}
    unknown = set(params) - {"context_chars", "max_chunks", "bm25", "bm25_metadata", "document_scope"}
    if unknown:
        raise p.Stop(f"Chưa dựng được prompt với tham số retrieve {sorted(unknown)}")


def verify_turn(f: dict, encoding, record: dict) -> dict:
    check_supported(record["effective_config"])
    hits = record["post_hits"]
    sources = (record["message"] or {}).get("rag_sources")
    by_key = {(h["source_file"], h["chunk_index"]): h for h in hits}
    if sources:    # nguồn thật của lượt chat, đúng thứ tự vào prompt
        used = [by_key.get((s["source_file"], s["chunk_index"])) for s in sources]
        if None in used:
            return {"basis": "rag_sources", "token_diff": None}
    else:
        used = hits
    contents = [reference_context(f, used, record["pre_hits"]), record["question"]["question"]]
    return {"basis": "rag_sources" if sources else ("retrieval_test" if hits else "gate_blocked"),
            "token_diff": record["usage"]["token_input"] - prompt_tokens(encoding, contents)}


LOG_LINE = re.compile(r"RAG (retrieval|hybrid retrieval|document scope): agent=([0-9a-f-]{36}) (.*)")


def read_log(path: pathlib.Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        found = LOG_LINE.search(line)
        if not found:
            continue
        kind, agent, rest = found.groups()
        distances = re.search(r"distances=\[(.*?)\]", rest)
        out.append({"kind": kind, "agent": agent,
                    "counts": [int(x) for x in re.findall(r"(?:chunks|vector|bm25|bm25_metadata)=(\d+)", rest)],
                    "prompt_tokens": int(re.search(r"prompt_tokens=(\d+)", rest).group(1)),
                    "distances": [float(x) for x in distances.group(1).split(",")] if distances else None})
    return out


def chat_lines(log: list[dict], records: list[dict]) -> dict:
    """{(bộ, mã, qid): (dòng lúc retrieval-test, dòng lúc chat)}. Runner chạy tuần tự: mỗi (bộ, mã) là mọi
    retrieval-test (lượt sau cổng, rồi lượt thuần cho câu bị chặn hết) rồi mới tới các lượt chat."""
    groups: dict = {}
    for r in records:
        groups.setdefault((r["dataset"], r["config"]), []).append(r)
    at: dict = {}
    out = {}
    for (ds, code), rows in groups.items():
        agent = rows[0]["agent_id"]
        lines = [x for x in log if x["agent"] == agent]
        start = at.get(agent, 0)
        tests = len(rows) + sum(not r["post_hits"] for r in rows)
        chunk = lines[start:start + tests + len(rows)]
        if len(chunk) != tests + len(rows):
            raise p.Stop(f"{ds} {code}: log thiếu dòng truy hồi của agent {agent}")
        at[agent] = start + len(chunk)
        for i, r in enumerate(rows):
            test, chat = chunk[i], chunk[tests + i]
            if test["prompt_tokens"] != chat["prompt_tokens"]:
                raise p.Stop(f"{ds} {code} {r['qid']}: ghép sai dòng log")
            out[(ds, code, r["qid"])] = (test, chat)
    if sum(at.values()) != len(log):
        raise p.Stop(f"Log có {len(log)} dòng truy hồi, chỉ ghép được {sum(at.values())}")
    return out


def compare_distances(test: dict, chat: dict) -> dict:
    a, b = test["distances"], chat["distances"]
    out = {"same_counts": test["counts"] == chat["counts"], "max_distance_delta": None}
    if a is not None and b is not None and len(a) == len(b):
        out["max_distance_delta"] = max((abs(x - y) for x, y in zip(a, b)), default=0.0)
    return out


BLOCK = re.compile(r'<excerpt source="([^"]*)" index="(\d+)"[^>]*>\n(.*?)\n</excerpt>', re.S)


def sent_context(record: dict) -> str | None:
    """Khung ngữ cảnh đã gửi LLM ở đúng lượt này; None nếu bản ghi không lưu lời gọi hoặc prompt khác dạng."""
    chat = next((c for c in record.get("calls") or [] if p.call_kind(c) == "chat"), None)
    if chat is None or len(chat["sent"]) != 2 or chat["sent"][-1]["content"] != record["question"]["question"]:
        return None
    return chat["sent"][0]["content"]


def verdict(f: dict, record: dict) -> str:
    """exact | order_only | different_set | different_text | unmatched, so prompt đã gửi với khung dựng từ
    retrieval-test."""
    context = sent_context(record)
    if context is None:
        return "unmatched"
    expected = reference_context(f, record["post_hits"], record["pre_hits"])
    if context == expected:
        return "exact"
    sent, want = BLOCK.findall(context), BLOCK.findall(expected)
    if sorted((s, i) for s, i, _ in sent) != sorted((s, i) for s, i, _ in want):
        return "different_set"
    return "order_only" if sorted(sent) == sorted(want) and sent != want else "different_text"


def actual_hits(f: dict, record: dict) -> list[dict] | None:
    """Đoạn THỰC SỰ vào prompt. Lượt có lời gọi lưu lại: đọc từ prompt (khoảng trắng đã bị datamark). Lượt không có:
    đoạn của retrieval-test, chỉ khi số token khớp (xác minh gián tiếp); không khớp thì None."""
    context = sent_context(record)
    if context is not None:
        return [{"source_file": s, "chunk_index": int(i), "text": t.replace("ˆ", " "), "marked": t}
                for s, i, t in BLOCK.findall(context)]
    encoding = tiktoken.encoding_for_model("gpt-4o-mini")
    if not record.get("usage") or verify_turn(f, encoding, record)["token_diff"] != 0:
        return None
    return record["post_hits"] or record["pre_hits"][:2]


def recall_of(f: dict, record: dict, data: dict | None, spec: dict) -> float | None:
    """Context Recall (định nghĩa đã đăng ký: đoạn thực sự vào prompt). Cổng chặn thì đoạn 'liên quan thấp' không tính,
    như runner. Trùng hoặc chỉ khác thứ tự với retrieval-test thì như retrieval-test; khác thì định vị lại từng đoạn đã
    gửi trong tài liệu; không định vị được thì None."""
    q = record["question"]
    if not (q.get("answerable") and q.get("evidence")):
        return None
    if record.get("calls") and verdict(f, record) in ("different_set", "different_text", "unmatched"):
        if data is None:
            return None
        context = sent_context(record)
        if context is None:
            return None
        # khung "không có đoạn liên quan": các đoạn gần nhất đi kèm không tính là ngữ cảnh, như khi runner đo cổng chặn
        hits, found, chunks = [] if f["NO_RELEVANT_CONTEXT"] in context else actual_hits(f, record), [], {}
        for h in hits:
            doc = (spec.get("files") or {}).get(h["source_file"], h["source_file"].rsplit(".", 1)[0])
            if doc not in data["docs"]:
                return None
            if doc not in chunks:
                params = dict(record["effective_config"]["chunking"]["params"])
                params["size"] = params.pop("chunk_size")
                params.pop("metadata_prefix", None)
                chunks[doc] = p.chunk(data["docs"][doc], record["effective_config"]["chunking"]["method"], params)
            i = h["chunk_index"]
            if not (i < len(chunks[doc]) and SPACE.sub("ˆ", neutralise(chunks[doc][i].text)) == h["marked"]):
                return None
            found.append((doc, chunks[doc][i].start_char, chunks[doc][i].start_char + len(chunks[doc][i].text),
                          len(chunks[doc][i].text)))
    else:
        spans = record.get("post_spans") or []
        if any(s is None for s in spans):
            return None
        found = [tuple(s) for s in spans]
    return round(p.budget_recall(found, q, 10 ** 9), 4) if found else 0.0


def audit_turn(f: dict, encoding, record: dict, earlier: set, data: dict | None, spec: dict) -> dict:
    row = {"dataset": record["dataset"], "config": record["config"], "qid": record["qid"]}
    if not record.get("message"):
        return row | {"basis": "no_answer", "verdict": "unmatched"}
    row["status"] = record["message"].get("answer_status")
    token_diff = verify_turn(f, encoding, record)["token_diff"] if record.get("usage") else None
    if record.get("calls"):
        row |= {"basis": "direct", "verdict": verdict(f, record)}
    elif earlier is None or record.get("conversation_id") in earlier:
        # lượt trả tiền trước khi có EVAL_CALL_LOG: chỉ xác minh gián tiếp bằng số token
        row |= {"basis": "indirect", "verdict": "exact" if token_diff == 0 else "unmatched"}
    else:    # lượt mới mà không có lời gọi đi kèm
        row |= {"basis": "missing_call", "verdict": "unmatched"}
    row["token_diff"] = token_diff
    if row["verdict"] != "unmatched" or row["basis"] == "direct":
        spans = record.get("post_spans") or []
        test = (round(p.budget_recall([tuple(s) for s in spans], record["question"], 10 ** 9), 4) if spans else 0.0) \
            if record["question"].get("evidence") and all(s is not None for s in spans) else None
        row |= {"recall_retrieval_test": test, "recall_actual": recall_of(f, record, data, spec)}
    return row


def summarise_audit(rows: list[dict]) -> dict:
    out: dict = {}
    for row in rows:
        group = out.setdefault(f"{row['dataset']} {row['config']}",
                               {"turns": 0, "basis": {}, "verdict": {}, "recall_pairs": []})
        group["turns"] += 1
        for key in ("basis", "verdict"):
            group[key][row[key]] = group[key].get(row[key], 0) + 1
        if row.get("recall_retrieval_test") is not None:
            group["recall_pairs"].append((row["recall_retrieval_test"], row.get("recall_actual")))
    for group in out.values():
        pairs = group.pop("recall_pairs")
        known = [(a, b) for a, b in pairs if b is not None]
        group["recall"] = {
            "n": len(pairs), "n_actual_unverified": len(pairs) - len(known), "n_differs": sum(a != b for a, b in known),
            "retrieval_test": round(sum(a for a, _ in known) / len(known), 4) if known else None,
            "actual": round(sum(b for _, b in known) / len(known), 4) if known else None}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="thư mục có <bộ>/raw.jsonl")
    ap.add_argument("--manifest", help="để định vị đoạn thực tế khi prompt khác retrieval-test")
    ap.add_argument("--earlier", help="lần chạy trước khi có EVAL_CALL_LOG: các lượt của nó được lấy lại từ cache")
    ap.add_argument("--backend-log", help="chỉ cho lần chạy cũ: khoảng cách lúc chat so với retrieval-test")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    run, earlier_dir = pathlib.Path(args.run), pathlib.Path(args.earlier) if args.earlier else None
    manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8")) if args.manifest else None
    datasets = [ds for ds in ("qasper", "conditionalqa", "mlqa") if (run / ds / "raw.jsonl").exists()]
    records = [r for ds in datasets for r in p.read_jsonl(run / ds / "raw.jsonl")]
    earlier = None if earlier_dir is None else {
        r.get("conversation_id") for ds in datasets if (earlier_dir / ds / "raw.jsonl").exists()
        for r in p.read_jsonl(earlier_dir / ds / "raw.jsonl")}
    specs = manifest["datasets"] if manifest else {}
    data = {ds: p.load_dataset(specs[ds]) for ds in datasets if ds in specs}
    f, encoding = frame(), tiktoken.encoding_for_model("gpt-4o-mini")
    rows = [audit_turn(f, encoding, r, earlier, data.get(r["dataset"]), specs.get(r["dataset"], {})) for r in records]
    summary: dict = {"turns": len(rows), "unmatched": sum(x["verdict"] == "unmatched" for x in rows),
                     "by_config": summarise_audit(rows)}
    if args.backend_log:    # log theo thứ tự chạy: chỉ dùng được khi mọi lượt trong raw đều được gửi ở lần chạy đó
        lines = chat_lines(read_log(pathlib.Path(args.backend_log)), records)
        costs: dict = {}
        for r, row in zip(records, rows):
            key = (r["dataset"], r["config"], r["qid"])
            row |= compare_distances(*lines[key])
            refused = r["message"].get("answer_status") == "INSUFFICIENT_EVIDENCE"
            costs.setdefault(r["dataset"], {})["|".join(key)] = {
                "embed": lines[key][1]["prompt_tokens"] * p.EMBED_USD, "suggestion": None if refused else 0.0}
        for ds, found in costs.items():
            (run / ds / "call_costs.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
        deltas = [x["max_distance_delta"] for x in rows if x.get("max_distance_delta") is not None]
        summary["log"] = {"turns": len(lines), "same_counts": sum(x["same_counts"] for x in rows),
                          "turns_with_distances": len(deltas), "identical": sum(d == 0 for d in deltas),
                          "max_delta": max(deltas, default=None),
                          "embedding_tokens": sum(x["prompt_tokens"]
                                                  for x in read_log(pathlib.Path(args.backend_log)))}
    if earlier_dir:    # chi phí embedding của các lượt cũ đi theo sang lần chạy này
        for ds in datasets:
            old = p.read_costs(earlier_dir / ds)
            if old:
                (run / ds / "call_costs.json").write_text(json.dumps(old, indent=1) + "\n", encoding="utf-8")
    write_csv = run / "context_audit.csv"
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with write_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fields)
        writer.writeheader()
        writer.writerows(rows)
    (run / "context_audit_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if summary["unmatched"]:
        raise SystemExit(f"{summary['unmatched']} lượt không đối soát được, xem {write_csv}")


if __name__ == "__main__":
    main()
