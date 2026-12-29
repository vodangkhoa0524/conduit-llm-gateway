"""P0.5E bước 2/3: chấm (câu hỏi, đoạn) bằng cross-encoder ONNX chạy trên máy. Không mạng, không API.
Chạy bằng venv riêng: cache/rerank/venv (onnxruntime-directml, tokenizers, numpy).
  cache/rerank/venv/Scripts/python rerank_score.py mminilm qasper [--cpu] [--limit 40] [--file model_int8.onnx]"""
import argparse
import json
import pathlib
import time

import numpy as np
import onnxruntime as ort
from tokenizers import Padding, Tokenizer, Truncation

DIR = pathlib.Path(__file__).resolve().parent / "cache" / "rerank"
ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("dataset")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--limit", type=int)
ap.add_argument("--file", default="model.onnx")
args = ap.parse_args()

tok = Tokenizer.from_file(str(DIR / args.model / "tokenizer.json"))    # API của tokenizers 1.x
tok.truncation = Truncation(max_length=512, strategy="only_second")
tok.padding = Padding(pad_id=1, pad_token="<pad>")
tok = tok.compile()
options = ort.SessionOptions()
if not args.cpu:
    options.enable_mem_pattern = False    # yêu cầu của DirectML
session = ort.InferenceSession(str(DIR / args.model / args.file), options, providers=(
    ["CPUExecutionProvider"] if args.cpu else ["DmlExecutionProvider", "CPUExecutionProvider"]))
inputs = {i.name for i in session.get_inputs()}
rows = [json.loads(x) for x in (DIR / f"pairs-{args.dataset}.jsonl").open(encoding="utf-8")][:args.limit]
name = f"{args.model}-{args.dataset}" + ("" if args.limit is None else "-latency") + ("-cpu-" + args.file if args.cpu else "")
target = DIR / f"scores-{name}.json"
old = json.loads(target.read_text(encoding="utf-8")) if target.exists() and args.limit is None else {}
keys = {r["qid"]: r["key"] for r in rows}
scores = {q: v for q, v in old.get("scores", {}).items() if q in keys and old.get("keys", {}).get(q) == keys[q]}
rows, times, reused = [r for r in rows if r["qid"] not in scores], [], len(scores)    # chỉ chấm phần còn thiếu
if not rows:
    raise SystemExit(f"{name}: đủ {reused} câu, không cần chấm")
for r in rows:
    start = time.perf_counter()
    enc = tok.encode_batch([(r["query"], p) for p in r["passages"]])
    order = np.argsort([len([t for t in e.attention_mask if t]) for e in enc])
    ids = np.array([e.ids for e in enc], np.int64)
    mask = np.array([e.attention_mask for e in enc], np.int64)
    out = np.zeros(len(enc))
    for part in np.array_split(order, max(1, len(order) // 16)):    # lô 16, đoạn cùng cỡ đi với nhau
        width = mask[part].sum(1).max()
        feed = {"input_ids": ids[part, :width], "attention_mask": mask[part, :width],
                "token_type_ids": np.zeros((len(part), width), np.int64)}
        out[part] = session.run(None, {k: v for k, v in feed.items() if k in inputs})[0].reshape(-1)
    times.append(time.perf_counter() - start)
    scores[r["qid"]] = [round(float(v), 5) for v in out]
    assert np.isfinite(out).all()
report = {"model": args.model, "file": args.file, "dataset": args.dataset, "questions": len(rows), "reused": reused, "pairs_per_question": 50,
          "provider": session.get_providers()[0], "p50_ms": round(1000 * float(np.percentile(times[1:], 50))),
          "p95_ms": round(1000 * float(np.percentile(times[1:], 95))), "seconds": round(sum(times), 1)}
try:
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD), ("peak", ctypes.c_size_t),
                    *[(f"x{i}", ctypes.c_size_t) for i in range(7)]]
    c = Counters(cb=ctypes.sizeof(Counters))
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    fn = ctypes.windll.psapi.GetProcessMemoryInfo
    fn.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    if fn(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        report["peak_ram_mb"] = round(c.peak / 1e6)
except Exception:
    pass
print(json.dumps(report))
reports = old.get("reports", [old["report"]] if "report" in old else []) + [report]
target.write_text(json.dumps({"reports": reports, "keys": keys, "scores": scores}), encoding="utf-8")
