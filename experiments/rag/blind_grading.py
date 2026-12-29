"""Chấm mù theo dev-e2e-dang-ky.md (mục 4-8). 0 USD, chỉ đọc raw.jsonl.

  export: python blind_grading.py export --run cache/<lần chạy> --out cache/blind-<tên> --manifest <manifest>
     sheet.csv     bước 1: câu hỏi, đáp án chuẩn, câu trả lời; điền cột grade = dung | sai | tu_choi
     evidence.csv  bước 2 (chỉ mở sau khi chốt bước 1): ngữ cảnh; điền cột evidence = co | khong
     sheet_khoa.csv  ít nhất 20% số câu trả lời (chia đều theo bộ) để Khoa chấm lại, tính Cohen's kappa
     evidence_unverified.csv  lượt không xác minh được ngữ cảnh đã vào prompt: xử lý riêng, không tính là đủ bằng chứng
     key.json      id -> bộ, cấu hình, qid. Người chấm KHÔNG mở.

Ngữ cảnh ở bước 2 là đoạn THỰC SỰ vào prompt (audit_context.actual_hits). USD/câu và p95 tính như eval_rag_product.py;
thiếu chi phí không phải là 0: xem choose().
  score:  python blind_grading.py score --dir cache/blind-<tên>
  kappa:  python blind_grading.py kappa --a sheet.csv --b sheet_khoa.csv

Các câu smoke (tệp mẫu) đã bị xem câu trả lời theo cấu hình trước khi chấm: mọi số được báo hai lần, đủ mẫu và loại
các câu đó. Quy tắc chọn R5 áp trên đủ mẫu như đã đăng ký; bản loại chỉ để xem kết luận có đổi không.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import random
import sys

import audit_context
import eval_rag_product as p

DATASETS = ("qasper", "conditionalqa", "mlqa")
ROLES = {"qasper": ("R1", "R3S", "R3SL"), "conditionalqa": ("R1", "R3", "R3L"), "mlqa": ("R1", "R4", "R4L")}
GRADES, EVIDENCE = ("dung", "sai", "tu_choi"), ("co", "khong")
GROUPS = ("1 lỗi kỹ thuật", "2 cổng chặn", "3 thiếu bằng chứng", "4 đủ mà từ chối", "5 đủ mà sai", "6 đúng")
UNVERIFIED = "chưa xác minh ngữ cảnh"
MIN_COST_SHARE = 0.8    # so chi phí chỉ khi tập câu đủ dữ liệu chung còn ít nhất 80% số câu (đăng ký mục 7c)


def read_csv(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: pathlib.Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:    # BOM để Excel đọc đúng tiếng Việt
        writer = csv.DictWriter(fh, fields)
        writer.writeheader()
        writer.writerows(rows)


def export(records: list[dict], seen: dict, out: pathlib.Path, seed: int = 42, manifest: dict | None = None,
           costs: dict | None = None) -> int:
    if (out / "sheet.csv").exists():
        raise p.Stop(f"{out} đã có phiếu: không ghi đè phiếu có thể đã chấm")
    records = sorted(records, key=lambda r: (r["dataset"], r["config"], r["qid"]))
    random.Random(seed).shuffle(records)
    sheet, evidence, unverified, key = [], [], [], {}
    frame = audit_context.frame()
    specs = (manifest or {}).get("datasets", {})
    data = {ds: p.load_dataset(specs[ds]) for ds in {r["dataset"] for r in records} if ds in specs}
    for n, r in enumerate(records, 1):
        item, q = f"C{n:04d}", r["question"]
        row = p.cost_row(r, p.process(r), costs or {})
        hits, recall, basis = None, None, None
        if not row["error"]:
            hits = audit_context.actual_hits(frame, r)
            basis = "unverified" if hits is None else "direct" if r.get("calls") else "indirect"
            if hits is not None:
                recall = audit_context.recall_of(frame, r, data.get(r["dataset"]), specs.get(r["dataset"], {}))
        parts = [row.get("cost_usd"), row.get("cost_embed_usd"), row.get("cost_suggestion_usd")]
        key[item] = {"dataset": r["dataset"], "config": r["config"], "qid": r["qid"], "answerable": q["answerable"],
                     "seen": r["qid"] in seen.get(r["dataset"], ()), "error": row["error"],
                     "status": row.get("status"), "gated": bool(r.get("pre_hits")) and not r.get("post_hits"),
                     "ctx_recall": recall, "context_basis": basis, "usd": None if None in parts else sum(parts),
                     "wall_seconds": row.get("wall_seconds")}
        if row["error"]:
            continue    # lỗi kỹ thuật không có gì để chấm: nhóm 1
        gold = " | ".join(q.get("answers") or []) or "(không trả lời được từ tài liệu)"
        sheet.append({"id": item, "dataset": r["dataset"], "question": q["question"], "gold": gold,
                      "answer": row.get("answer", ""), "grade": ""})
        if q["answerable"]:
            if hits is None:
                unverified.append({"id": item, "question": q["question"], "gold": gold})
                continue
            context = "\n---\n".join(h["text"] for h in hits) or "(không có đoạn nào)"
            evidence.append({"id": item, "question": q["question"], "gold": gold, "context": context, "evidence": ""})
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "sheet.csv", ["id", "dataset", "question", "gold", "answer", "grade"], sheet)
    write_csv(out / "evidence.csv", ["id", "question", "gold", "context", "evidence"], evidence)
    write_csv(out / "evidence_unverified.csv", ["id", "question", "gold"], unverified)
    second = []
    for ds in DATASETS:    # chấm chéo: ít nhất 20% mỗi bộ
        mine = [x for x in sheet if x["dataset"] == ds]
        second += random.Random(f"{seed}-{ds}").sample(mine, math.ceil(0.2 * len(mine)))
    write_csv(out / "sheet_khoa.csv", ["id", "dataset", "question", "gold", "answer", "grade"],
              sorted(second, key=lambda x: x["id"]))
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(sheet)


def filled(rows: list[dict], column: str, allowed: tuple, expected: set | None = None) -> dict:
    ids = [r["id"] for r in rows]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise p.Stop(f"Phiếu có id trùng: {repeated[:5]}")
    if expected is not None and set(ids) != expected:
        raise p.Stop(f"Phiếu thiếu {len(expected - set(ids))} id và thừa {len(set(ids) - expected)} id so với key.json")
    bad = [r["id"] for r in rows if (r.get(column) or "").strip().lower() not in allowed]
    if bad:
        raise p.Stop(f"Cột {column} chưa điền hoặc sai giá trị ở {len(bad)} dòng, vd. {bad[:5]}: chỉ nhận {allowed}")
    return {r["id"]: r[column].strip().lower() for r in rows}


def group_of(meta: dict, grade: str | None, enough: bool) -> str:
    """Thứ tự của mục 5: lỗi kỹ thuật, cổng chặn, thiếu bằng chứng, đủ mà từ chối, đủ mà sai, đúng. Câu đúng dù thiếu
    bằng chứng vẫn là đúng (ghi riêng)."""
    if meta["error"]:
        return GROUPS[0]
    if grade == "dung":
        return GROUPS[5]
    if meta["gated"]:
        return GROUPS[1]
    if not enough:
        return GROUPS[2]
    return GROUPS[3] if grade == "tu_choi" else GROUPS[4]


def mcnemar(b: int, c: int) -> float:
    """McNemar chính xác hai phía: b, c là số cặp chỉ bên này đúng, chỉ bên kia đúng."""
    n = b + c
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def choose(configs: dict, roles: tuple) -> tuple[str | None, dict]:
    """Mục 7 và 7c. configs: {mã: {correct, rejected, usd_by_qid, questions, p95}}; usd_by_qid chỉ gồm câu có đủ chi phí.
    Trả (mã chọn, căn cứ chi phí); mã None = chưa phân xử được bằng chi phí."""
    base = configs[roles[0]]
    passed = {c: v for c, v in configs.items() if v["rejected"] >= base["rejected"] - 1}
    best = max(v["correct"] for v in passed.values())
    if best <= base["correct"]:
        return roles[0], {}
    near = [c for c in passed if passed[c]["correct"] >= best - 1]
    if len(near) == 1:
        return (near[0] if passed[near[0]]["correct"] > base["correct"] else roles[0]), {}
    shared = set.intersection(*(set(passed[c]["usd_by_qid"]) for c in near))
    total = max(passed[c]["questions"] for c in near)
    info = {"near": near, "cost_n": len(shared), "of": total,
            "usd_per_q": {c: sum(passed[c]["usd_by_qid"][q] for q in sorted(shared)) / len(shared)
                          for c in near} if shared else {}}
    if len(shared) < MIN_COST_SHARE * total:
        return None, info
    pick = min(near, key=lambda c: (round(info["usd_per_q"][c], 10), passed[c]["p95"] or math.inf))
    return (pick if passed[pick]["correct"] > base["correct"] else roles[0]), info


def check_sample(key: dict, expected: dict) -> None:
    """Đủ câu và đủ cặp: mỗi cấu hình của mỗi bộ có đúng các qid của mẫu, mỗi qid một lần."""
    for ds, qids in expected.items():
        for code in ROLES[ds]:
            mine = [m["qid"] for m in key.values() if m["dataset"] == ds and m["config"] == code]
            if sorted(mine) != sorted(qids):
                raise p.Stop(f"{ds} {code}: thiếu {len(set(qids) - set(mine))}, thừa {len(set(mine) - set(qids))}, "
                             f"trùng {len(mine) - len(set(mine))} câu so với mẫu")


def score(key: dict, grades: dict, evidence: dict, drop_seen: bool = False) -> dict:
    out = {}
    for ds in DATASETS:
        items = {i: m for i, m in key.items() if m["dataset"] == ds and not (drop_seen and m["seen"])}
        if not items:
            continue
        configs, correct = {}, {}
        for code in ROLES[ds]:
            mine = {i: m for i, m in items.items() if m["config"] == code}
            if not mine:
                raise p.Stop(f"{ds}: thiếu cấu hình {code}")
            yes = {i: m for i, m in mine.items() if m["answerable"]}
            no = [m for m in mine.values() if not m["answerable"]]
            correct[code] = {m["qid"]: int(grades.get(i) == "dung") for i, m in yes.items() if not m["error"]}
            groups = {name: dict.fromkeys(GROUPS, 0) for name in ("theo_nhan_goc", "nguoi_cham_xac_nhan")}
            for i, m in yes.items():
                for name, enough, known in (("theo_nhan_goc", m["ctx_recall"] == 1, m["ctx_recall"] is not None),
                                            ("nguoi_cham_xac_nhan", evidence.get(i) == "co", i in evidence)):
                    group = group_of(m, grades.get(i), enough)
                    if not known and group in GROUPS[2:5]:    # không biết đoạn nào đã vào prompt thì không xếp nhóm
                        group = UNVERIFIED
                    groups[name][group] = groups[name].get(group, 0) + 1
            usd = {m["qid"]: m["usd"] for m in mine.values() if not m["error"] and m["usd"] is not None}
            configs[code] = {
                "answerable": len(yes), "correct": sum(correct[code].values()),
                "correct_without_evidence": sum(grades.get(i) == "dung" and evidence.get(i) == "khong" for i in yes),
                "unanswerable": len(no), "rejected": sum(m["status"] == "INSUFFICIENT_EVIDENCE" for m in no),
                "usd_by_qid": usd, "questions": len(mine), "cost_n": len(usd),
                "usd_per_q": sum(usd.values()) / len(usd) if usd else None,    # như eval_rag_product: mọi lời gọi lúc hỏi
                "p95": p.p95([m["wall_seconds"] for m in mine.values()
                              if not m["error"] and m["wall_seconds"] is not None]),
                "groups": groups}
        a, b, c = ROLES[ds]
        tests = []
        for left, right in ((b, a), (c, b)):
            shared = correct[left].keys() & correct[right].keys()
            only_left = sum(correct[left][q] > correct[right][q] for q in shared)
            only_right = sum(correct[left][q] < correct[right][q] for q in shared)
            tests.append({"test": f"{left}-{right}", "n": len(shared), "only_left": only_left,
                          "only_right": only_right, "p": mcnemar(only_left, only_right)})
        for test, adjusted in zip(tests, p.rag_stats.holm([t["p"] for t in tests])):
            test["p_holm"] = adjusted
        pick, basis = choose(configs, ROLES[ds])
        for config in configs.values():
            del config["usd_by_qid"]
        out[ds] = {"configs": configs, "tests": tests, "r5": pick or "chưa phân xử được bằng chi phí",
                   "r5_cost_basis": basis}
    return out


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if not n:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(v) / n) * (b.count(v) / n) for v in set(a) | set(b))
    return None if expected == 1 else round((observed - expected) / (1 - expected), 4)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--run", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--sample", default=str(p.e.HERE / "dev_e2e_sample.json"))
    e.add_argument("--manifest", help="để định vị đoạn thực tế khi prompt khác retrieval-test")
    s = sub.add_parser("score")
    s.add_argument("--dir", required=True)
    s.add_argument("--sample", default=str(p.e.HERE / "dev_e2e_sample.json"))
    s.add_argument("--sample-set", choices=["smoke", "all"], default="all")
    k = sub.add_parser("kappa")
    k.add_argument("--a", required=True)
    k.add_argument("--b", required=True)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    if args.cmd == "export":
        run = pathlib.Path(args.run)
        records = [r for ds in DATASETS if (run / ds / "raw.jsonl").exists() for r in p.read_jsonl(run / ds / "raw.jsonl")]
        seen, _ = p.load_sample(args.sample, "smoke")
        manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8")) if args.manifest else None
        costs = {k: v for ds in DATASETS for k, v in p.read_costs(run / ds).items()}
        print(export(records, seen, pathlib.Path(args.out), manifest=manifest, costs=costs), "câu trả lời ->", args.out)
    elif args.cmd == "score":
        folder = pathlib.Path(args.dir)
        key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
        check_sample(key, p.load_sample(args.sample, args.sample_set)[0])
        graded = {i for i, m in key.items() if not m["error"]}
        grades = filled(read_csv(folder / "sheet.csv"), "grade", GRADES, graded)
        evidence = filled(read_csv(folder / "evidence.csv"), "evidence", EVIDENCE,
                          {i for i in graded if key[i]["answerable"] and key[i]["context_basis"] != "unverified"})
        print(json.dumps({"du_mau": score(key, grades, evidence),
                          "loai_cau_da_xem": score(key, grades, evidence, drop_seen=True)},
                         ensure_ascii=False, indent=1))
    else:
        one, two = (filled(read_csv(pathlib.Path(f)), "grade", GRADES) for f in (args.a, args.b))
        shared = sorted(one.keys() & two.keys())
        print(json.dumps({"n": len(shared), "kappa": cohen_kappa([one[i] for i in shared], [two[i] for i in shared])}))


if __name__ == "__main__":
    main()
