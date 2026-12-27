"""K4: bảng chấm tay Citation Accuracy cho bảng test luật (tasks.md mục 4).

Citation Accuracy = số câu có đáp án được dẫn ĐÚNG VÀ ĐỦ căn cứ hỗ trợ kết luận / tổng số câu có đáp án. Thiếu nguồn,
dẫn sai điều hoặc thiếu một khoản bắt buộc đều không đạt. Người kiểm đối chiếu văn bản gốc.

Script chỉ gom dữ liệu: câu hỏi, căn cứ chuẩn (`provisions`), ý bắt buộc, câu trả lời từng cấu hình, và các điều mà
đoạn nguồn sản phẩm hiển thị kèm câu trả lời (`rag_sources`) phủ tới (`dieu_nguon_*`, suy từ vị trí ký tự của đoạn, dùng
được cả cho R0 cắt cố định). Cột `goi_y_*` so điều câu trả lời nhắc tới (regex) và điều của đoạn nguồn với căn cứ chuẩn:
CHỈ để đọc nhanh, không phải điểm, chưa kiểm khoản/điểm. Nhiều câu hỏi đã nêu sẵn số điều nên câu trả lời
nhắc đúng điều chưa chắc là có căn cứ: đối chiếu với cột nguồn. Cột `cham_*` để trống cho người chấm (1 = đúng và đủ,
0 = không đạt, R = từ chối).

  python k4_citation_sheet.py results/k4-test-20261227-160053
  python k4_citation_sheet.py results/k4-test-20261227-160053 --score    # sau khi đã chấm: tính Citation Accuracy
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import sys

import prepare_k4

HERE = pathlib.Path(__file__).resolve().parent
TEST = HERE / "data" / "prepared-k4" / "luat-dat-dai" / "test"
QUESTIONS = TEST / "questions.jsonl"
SHEET = "citation_review.csv"
ARTICLE = re.compile(r"Điều\s+(\d+)", re.IGNORECASE)


def articles(text: str) -> set[str]:
    return {f"Điều {n}" for n in ARTICLE.findall(text or "")}


def _sorted(items: set[str]) -> str:
    return ", ".join(sorted(items, key=lambda s: int(s.split()[1])))


def compare(found: set[str], want: set[str]) -> str:
    parts = []
    if want - found:
        parts.append("thiếu " + _sorted(want - found))
    if found - want:
        parts.append("thêm " + _sorted(found - want))
    return "; ".join(parts) or "khớp"


def hint(answer: str, sources: set[str], gold: list[str], refused: bool) -> str:
    if refused:
        return "từ chối"
    want = set().union(*(articles(g) for g in gold)) if gold else set()
    said = articles(answer)
    text = f"trả lời: {compare(said, want)}" if said else "trả lời: không nêu điều nào"
    # Nguồn = mọi đoạn đã vào prompt (~13 đoạn trong 5.000 ký tự) nên luôn thừa điều; chỉ báo có đủ căn cứ chuẩn không.
    if not sources:
        cover = "không có"
    elif want - sources:
        cover = f"THIẾU {_sorted(want - sources)} ({len(sources)} điều)"
    else:
        cover = f"đủ căn cứ ({len(sources)} điều)"
    return f"{text} | nguồn: {cover}"


def source_articles(record: dict, arts: dict) -> set[str]:
    """Điều mà các đoạn trong rag_sources phủ tới, theo vị trí ký tự của đoạn ở post_hits (cùng chunk_index)."""
    spans = {int(h["chunk_index"]): (int(h["start_char"]), int(h["end_char"])) for h in record.get("post_hits") or []
             if h.get("start_char") not in (None, "None")}
    out = set()
    for src in (record.get("message") or {}).get("rag_sources") or []:
        span = spans.get(int(src["chunk_index"]))
        if span is None:
            out.add("?")
            continue
        out |= {f"Điều {n}" for n, (a, b) in arts.items() if a < span[1] and span[0] < b}
    return out


def build(run: pathlib.Path, configs: list[str]) -> list[dict]:
    questions = {q["qid"]: q for q in map(json.loads, QUESTIONS.read_text(encoding="utf-8").splitlines()) if q["answerable"]}
    text = json.loads((TEST / "docs.jsonl").read_text(encoding="utf-8").splitlines()[0])["text"]
    arts = prepare_k4.articles(text)
    answers: dict[tuple, dict] = {}
    for line in (run / "raw.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["qid"] in questions and r["config"] in configs:
            m = r.get("message") or {}
            answers[(r["qid"], r["config"])] = {"text": m.get("content", ""), "status": m.get("answer_status", ""),
                                                "sources": source_articles(r, arts)}
    missing = [(q, c) for q in questions for c in configs if (q, c) not in answers]
    if missing:
        sys.exit(f"Thiếu câu trả lời: {missing[:5]}")
    rows = []
    for qid, q in questions.items():
        row = {"qid": qid, "nhom": q.get("category", ""), "cau_hoi": q["question"],
               "can_cu_chuan": "; ".join(q.get("provisions", [])),
               "y_bat_buoc": " | ".join(q.get("required_points", []))}
        for c in configs:
            a = answers[(qid, c)]
            refused = a["status"] in ("INSUFFICIENT_EVIDENCE", "REFUSED")
            row[f"tra_loi_{c}"] = a["text"]
            row[f"trang_thai_{c}"] = a["status"]
            row[f"dieu_nguon_{c}"] = _sorted(a["sources"] - {"?"}) + (" (+ đoạn không định vị)" if "?" in a["sources"] else "")
            row[f"goi_y_{c}"] = hint(a["text"], a["sources"] - {"?"}, q.get("provisions", []), refused)
            row[f"cham_{c}"] = ""
        row["ghi_chu"] = ""
        row["nguoi_cham"] = ""
        rows.append(row)
    return rows


def score(path: pathlib.Path, configs: list[str]) -> None:
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    for c in configs:
        marks = [r[f"cham_{c}"].strip().upper() for r in rows]
        if any(m not in ("1", "0", "R") for m in marks):
            print(f"{c}: còn {sum(m not in ('1', '0', 'R') for m in marks)}/{len(marks)} ô chưa chấm hoặc sai ký hiệu")
            continue
        ok, refused = marks.count("1"), marks.count("R")
        print(f"{c}: Citation Accuracy {ok}/{len(marks)} = {ok / len(marks):.1%} (từ chối nhầm {refused}, tính là không đạt)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="thư mục kết quả của eval_rag_product.py (có raw.jsonl)")
    ap.add_argument("--configs", nargs="+", default=["R0", "R1", "R3"])
    ap.add_argument("--score", action="store_true", help="đọc bảng đã chấm và tính Citation Accuracy")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    run = pathlib.Path(args.run)
    path = run / SHEET
    if args.score:
        score(path, args.configs)
        return
    if path.exists():
        sys.exit(f"{path} đã có (có thể đã chấm dở); không ghi đè")
    rows = build(run, args.configs)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:    # BOM để Excel đọc đúng tiếng Việt
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} câu -> {path}")


if __name__ == "__main__":
    main()
