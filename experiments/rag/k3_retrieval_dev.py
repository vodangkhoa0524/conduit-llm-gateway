"""K3/K4: đo truy hồi R0-R4, R2h (và S1000 cho luật) trên DEV qua backend thật, KHÔNG chat (chỉ gọi retrieval-test).

Mỗi lần retrieval-test, backend embed câu hỏi một lần (text-embedding-3-small); không gọi LLM.
Dùng lại hàm của runner H3 (eval_rag_product): kiểm kho (check_knowledge_base), truy hồi trước/sau cổng
(retrieve_both), định vị đoạn (locate), chỉ số truy hồi (process). Lưu cùng cache với runner (--store mặc định
cache/product-eval.sqlite, cùng khóa), nên H3 dùng lại các lượt truy hồi này, không embed lần hai.

Khác runner (ghi rõ vì là sửa có chủ đích):
  - Định vị đoạn của R3/R4 bỏ `metadata_prefix` trước khi cắt lại (chunk_text của kho có tiền tố giống kho plain);
    runner cũng xử lý tiền tố khi định vị đoạn.
  - R2h: kho plain + bm25 + bm25_metadata (tiêu đề chỉ vào BM25). Chỉ để chẩn đoán dev, không vào bảng cuối.
  - S1000: structure-1000, ứng viên cấu hình luật K4 (chỉ có kho ở luat-dat-dai). Mã chọn được ghi vào R5 bằng
    k3_index.py --r5 trước khi chạy test.

Chỉ số (mỗi câu, mỗi cấu hình): truy hồi thuần = `pre` (trước cổng; cổng gate_only không đổi danh sách khi còn đoạn),
sau cổng = `post`. Context Recall theo budget_recall (bằng chứng được phủ >= 50%), Context Precision, số đoạn, số ký tự,
câu thiếu bằng chứng (pre_recall = 0), câu bị cổng loại hết (gated), đoạn không định vị được.

Chế độ:
  count  KHÔNG mạng: số lượt retrieval-test tối đa và USD embedding (tiktoken). Không cần manifest (dựng từ k3_index).
  mock   backend giả của runner (cắt thật, xếp hạng theo từ chung): chỉ để kiểm luồng.
  real   backend thật. Bắt buộc --confirm-cost, --max-calls, --max-usd (chỉ sau khi Hùng duyệt, D1).

  python k3_retrieval_dev.py --mode count
  python k3_retrieval_dev.py --mode count --datasets luat-dat-dai
  python k3_retrieval_dev.py --mode real --manifest product-manifest.json --confirm-cost --max-calls 7000 --max-usd 0.02
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import json
import pathlib
import sys

import eval_rag_e2e as e
import eval_rag_product as p
import k3_index
import rag_stats

CODES = ("R0", "R1", "R2", "R2h", "R3", "R4", "S1000", "RL", "RL2")
# So sánh mô tả trên dev (không phải kiểm định chính; kiểm định chính là của bảng test, tasks.md mục 3).
PAIRS = (("R2", "R1"), ("R2h", "R1"), ("R3", "R1"), ("R4", "R2"), ("R4", "R2h"), ("R1", "R0"), ("S1000", "R1"),
         ("RL", "R1"), ("RL2", "R2"))       # RL/RL2: cắt tới khoản, điểm (kho legal, chỉ luật, thêm 27/12)
PRICE_PER_TOKEN = k3_index.PRICE_PER_TOKEN


def question_tokens(text: str) -> int:
    try:
        import tiktoken
        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except ImportError:            # ước lượng dư nếu thiếu tiktoken
        return len(text) // 2 + 1


def without_prefix(config: dict) -> dict:
    out = copy.deepcopy(config)
    out["chunking"]["params"].pop("metadata_prefix", None)
    return out


class CallGuard:
    """Bọc backend: đếm lượt retrieval-test thật (lượt lấy từ cache không đi qua đây) và USD embedding ước tính;
    dừng TRƯỚC lượt sẽ vượt trần."""

    def __init__(self, backend, max_calls: int, max_usd: float):
        self.backend, self.max_calls, self.max_usd = backend, max_calls, max_usd
        self.calls, self.usd = 0, 0.0

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def retrieval_test(self, agent_id, question):
        cost = question_tokens(question) * PRICE_PER_TOKEN
        if self.calls >= self.max_calls:
            raise p.Stop(f"Đạt trần {self.max_calls} lượt retrieval-test")
        if self.usd + cost > self.max_usd:
            raise p.Stop(f"Sắp vượt trần {self.max_usd} USD embedding (đã dùng khoảng {self.usd:.5f})")
        self.calls += 1
        self.usd += cost
        return self.backend.retrieval_test(agent_id, question)


class MockBackend(p.MockBackend):
    """MockBackend của runner cắt lại bằng chunking.params của cấu hình; bỏ metadata_prefix như locate ở dưới."""

    def retrieval_test(self, agent_id, question):
        saved = self.configs[agent_id]
        self.configs[agent_id] = without_prefix(saved)
        try:
            return super().retrieval_test(agent_id, question)
        finally:
            self.configs[agent_id] = saved


def plan(manifest: dict, datasets: list[str], codes: list[str], max_q: int | None) -> list[tuple]:
    """(bộ, mã, agent, cấu hình) chạy được, theo thứ tự."""
    out = []
    for ds in datasets:
        spec = manifest["datasets"][ds]
        for code in codes:
            config, agent = manifest.get("rag_config", {}).get(code), spec["agents"].get(code)
            if config is not None and agent is not None:
                out.append((ds, code, agent, config))
    return out


def count(manifest: dict, datasets: list[str], codes: list[str], max_q: int | None) -> dict:
    out = {"retrieval_tests_max": 0, "tokens_max": 0, "too_long": 0, "by_dataset": {}}
    for ds in datasets:
        questions = p.load_dataset(manifest["datasets"][ds])["questions"][:max_q]
        ok = [q for q in questions if not p.question_too_long(q["question"])]
        tokens = sum(question_tokens(q["question"]) for q in ok)
        n_codes = sum(1 for d, *_ in plan(manifest, [ds], codes, max_q) if d == ds)
        # Tối đa 2 lượt mỗi câu mỗi mã (lượt sau cổng + lượt thuần nếu cổng chặn hết); thường gần 1.
        out["by_dataset"][ds] = {"questions": len(questions), "codes": n_codes, "retrieval_tests_max": 2 * len(ok) * n_codes}
        out["retrieval_tests_max"] += 2 * len(ok) * n_codes
        out["tokens_max"] += 2 * tokens * n_codes
        out["too_long"] += len(questions) - len(ok)
    out["usd_max"] = round(out["tokens_max"] * PRICE_PER_TOKEN, 5)
    out["note"] = "Trần: mọi câu bị cổng chặn hết. Lượt đã có trong cache không gọi lại. Không có lượt LLM."
    return out


def measure(manifest: dict, datasets: list[str], codes: list[str], backend, store: p.Store,
            max_q: int | None, replay_version: str | None = None) -> tuple[list[dict], str | None]:
    version, rows, touched, stopped = replay_version or p.code_version(), [], [], None
    backend = p.ReplayOnly(backend) if replay_version else backend
    data = {ds: p.load_dataset(manifest["datasets"][ds]) for ds in datasets}
    try:
        for ds, code, agent, config in plan(manifest, datasets, codes, max_q):
            spec, questions = manifest["datasets"][ds], data[ds]["questions"][:max_q]
            p.check_config(config)
            mapping, kb_print = p.check_knowledge_base(backend.knowledge_base(agent), spec, data[ds]["docs"], config)
            if store.get("orig:" + agent) is None:
                store.put("orig:" + agent, backend.get_state(agent))
            touched.append(agent)
            pre_all, post_all, effective = p.retrieve_both(backend, store, agent, kb_print, config, version, questions)
            located_with, cache = without_prefix(effective), {}
            for q in questions:
                pre, post = pre_all[q["qid"]], post_all[q["qid"]]
                record = {"dataset": ds, "config": code, "question": q}
                if "error" in pre or "error" in post:
                    record["error"] = pre.get("error") or post["error"]
                elif not pre["hits"]:
                    record["error"] = "empty_retrieval"
                elif p.gate_contradiction(effective, pre, post):
                    record["error"] = p.gate_contradiction(effective, pre, post)
                else:
                    for phase, found in (("pre", pre), ("post", post)):
                        record[f"{phase}_hits"] = found["hits"]
                        record[f"{phase}_spans"] = [p.locate(h, mapping, {}, data[ds]["docs"], located_with, cache)
                                                    for h in found["hits"]]
                row = p.process(record)
                row["question_chars"] = len(q["question"])
                rows.append(row)
            if p.check_knowledge_base(backend.knowledge_base(agent), spec, data[ds]["docs"], config)[1] != kb_print:
                raise p.Stop(f"Kho của agent {agent} đổi trong lúc đo, kết quả {ds} {code} không dùng được")
            print(f"  {ds} {code}: {len(questions)} câu", flush=True)
    except (p.Stop, p.ApiError, OSError) as exc:
        stopped = str(exc)
    finally:
        for agent in dict.fromkeys(touched):
            p.restore_config(backend, store, agent)
    return rows, stopped


def _mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def summarise(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["config"]), []).append(r)
    summary = []
    for (ds, code), rs in groups.items():
        ans = [r for r in rs if r["answerable"]]
        unans = [r for r in rs if not r["answerable"]]
        summary.append({
            "dataset": ds, "config": code, "n": len(rs), "answerable": len(ans), "errors": sum(bool(r["error"]) for r in rs),
            "pre_recall": _mean(r.get("pre_recall") for r in ans), "post_recall": _mean(r.get("post_recall") for r in ans),
            "pre_precision": _mean(r.get("pre_precision") for r in ans),
            "post_precision": _mean(r.get("post_precision") for r in ans),
            "pre_right_doc": _mean(r.get("pre_right_doc") for r in ans),
            "pre_n_chunks": _mean(r.get("pre_n_chunks") for r in rs), "pre_chars": _mean(r.get("pre_chars") for r in rs),
            "missing_evidence": sum(r.get("pre_recall") == 0 for r in ans),
            "gated_answerable": sum(r.get("gated") == 1 for r in ans),
            "gated_unanswerable": sum(r.get("gated") == 1 for r in unans),
            "unlocated_chunks": sum(r.get("pre_unlocated") or 0 for r in rs),
            "recall_not_computed": sum(r.get("pre_recall") is None for r in ans),
        })
    compare = []
    for ds in sorted({d for d, _ in groups}):
        for a, b in PAIRS:
            ra = {r["qid"]: r.get("pre_recall") for r in groups.get((ds, a), []) if r["answerable"]}
            rb = {r["qid"]: r.get("pre_recall") for r in groups.get((ds, b), []) if r["answerable"]}
            keys = sorted(k for k in ra.keys() & rb.keys() if ra[k] is not None and rb[k] is not None)
            if not keys:
                continue
            res = rag_stats.paired([ra[k] for k in keys], [rb[k] for k in keys])
            compare.append({"dataset": ds, "a": a, "b": b, "metric": "pre_recall", **res,
                            "note": "mô tả trên dev, không hiệu chỉnh Holm"})
    return summary, compare


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def default_manifest(datasets: list[str]) -> dict:
    """Manifest dựng từ k3_index với agent giả: đủ để đếm, không dùng để chạy thật."""
    agents = {(d, i): f"chua-nap-{d}-{i}" for d in datasets for i in k3_index.EVAL_INDEXES[d]}
    files = {d: k3_index.load_files(d) for d in datasets}
    return k3_index.manifest(p.DEFAULT_API, agents, files, list(k3_index.INDEXES), "dev")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["count", "mock", "real"], default="count")
    ap.add_argument("--manifest", help="product-manifest.json do k3_index.py ghi (tập dev)")
    ap.add_argument("--datasets", nargs="+", choices=list(k3_index.DATASETS))
    ap.add_argument("--configs", nargs="+", choices=list(CODES), default=list(CODES))
    ap.add_argument("--max-q", type=int, help="chỉ lấy N câu đầu mỗi bộ (chạy thử)")
    ap.add_argument("--max-calls", type=int)
    ap.add_argument("--max-usd", type=float)
    ap.add_argument("--confirm-cost", action="store_true", help="đã được Hùng duyệt chi phí (D1)")
    ap.add_argument("--store", default=str(e.HERE / "cache" / "product-eval.sqlite"))
    ap.add_argument("--out")
    cache = ap.add_mutually_exclusive_group()
    cache.add_argument("--replay-version", help="đọc lại cache của phiên bản mã này, chặn mọi lượt gọi có phí")
    cache.add_argument("--refresh", action="store_true", help="đo lại câu đã có trong cache K3 (tốn embedding)")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    datasets = args.datasets or list(k3_index.K1_DATASETS)
    if args.manifest:
        manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
        datasets = [d for d in datasets if d in manifest["datasets"]]
        if any(pathlib.PurePath(f).name != "dev" for d, s in manifest["datasets"].items() if d in datasets
               for f in s["data"]):
            ap.error("manifest không trỏ vào tập dev: K3 chỉ đo trên dev")
    elif args.mode == "real":
        ap.error("--mode real cần --manifest do k3_index.py ghi")
    else:
        manifest = default_manifest(datasets)

    if args.mode == "count":
        print(json.dumps(count(manifest, datasets, args.configs, args.max_q), ensure_ascii=False, indent=1))
        return
    if args.mode == "real":
        p.check_limits(ap, args)
        backend = CallGuard(p.HttpBackend(manifest.get("api", p.DEFAULT_API)), args.max_calls, args.max_usd)
        store = p.Store(args.store, args.refresh)
    else:
        backend = MockBackend(manifest, {ds: p.load_dataset(manifest["datasets"][ds]) for ds in datasets})
        store = p.Store(":memory:")

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = pathlib.Path(args.out) if args.out else e.HERE / "results" / f"k3-retrieval-dev-{args.mode}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    rows, stopped = measure(manifest, datasets, args.configs, backend, store, args.max_q, args.replay_version)
    summary, compare = summarise(rows)
    if rows:
        write_csv(out / "per_question.csv", rows)
    if summary:
        write_csv(out / "summary.csv", summary)
    if compare:
        write_csv(out / "compare.csv", compare)
    info = {"mode": args.mode, "timestamp": stamp, "datasets": datasets, "configs": args.configs, "max_q": args.max_q,
            "split": "dev", "stopped": stopped, "rows": len(rows),
            "retrieval_calls": getattr(backend, "calls", None), "embedding_usd_est": getattr(backend, "usd", None),
            "code_version": args.replay_version or p.code_version()}
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    for row in summary:
        print(json.dumps(row, ensure_ascii=False))
    print("->", out, "| DỪNG SỚM: " + stopped if stopped else "")


if __name__ == "__main__":
    main()
