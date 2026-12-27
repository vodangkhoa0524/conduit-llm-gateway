"""K4: bảng kiểm tay đáp án chuẩn của bộ câu luật (do AI soạn ngày 08/12/2026, `manual_check: pending`).

Mỗi dòng đặt cạnh nhau: câu hỏi, căn cứ chuẩn (`provisions`), đáp án, ý bắt buộc, lỗi nghiêm trọng, và NGUYÊN VĂN đoạn
luật của căn cứ (cắt từ văn bản đã nạp theo `evidence`, kèm tên điều). Người kiểm đọc đoạn luật rồi ghi:
  dap_an_dung  1 = đúng theo Luật 47/2026, 0 = sai, ? = chưa chắc
  can_cu_dung  1 = căn cứ đúng và đủ, 0 = sai hoặc thiếu
  sua_dap_an / sua_can_cu: nội dung sửa nếu có.
Bảng KHÔNG chứa câu trả lời của hệ thống, để người kiểm không bị dẫn dắt.

Dòng xếp theo `trung_tu` tăng dần: tỷ lệ từ của đáp án có mặt trong đoạn căn cứ. Thấp không có nghĩa là sai (có thể là
diễn đạt lại), chỉ là nên đọc trước. `canh_bao` ghi các dấu hiệu máy thấy được.

  python k4_answer_sheet.py                       # tập test, 43 câu có đáp án
  python k4_answer_sheet.py --split dev
  python k4_answer_sheet.py --summary             # sau khi kiểm: đếm và liệt kê câu cần sửa
Không gọi API. Không ghi đè bảng đã có.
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
DATA = HERE / "data" / "prepared-k4" / "luat-dat-dai"
SHEET = "answer_review.csv"
BUDGET = 5000  # ngân sách ngữ cảnh của sản phẩm (ký tự)
WORD = re.compile(r"\w+", re.UNICODE)
ARTICLE = re.compile(r"Điều\s+(\d+)", re.IGNORECASE)
MARKS = ("dap_an_dung", "can_cu_dung")


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text or "")]


def overlap(answer: str, evidence: str) -> float:
    """Tỷ lệ từ của đáp án có mặt trong đoạn căn cứ (không phân biệt hoa thường)."""
    a, e = words(answer), set(words(evidence))
    return sum(w in e for w in a) / len(a) if a else 0.0


def article_of(pos: int, arts: dict) -> int | None:
    for n, (a, b) in arts.items():
        if a <= pos < b:
            return n
    return None


def evidence_text(text: str, spans: list[dict], arts: dict) -> str:
    """Nguyên văn các đoạn căn cứ. Đoạn không bắt đầu ở đầu điều thì thêm tên điều; đoạn không liền nhau ngăn bằng […]."""
    parts, prev_end = [], None
    for sp in sorted(spans, key=lambda s: s["start"]):
        start, end = sp["start"], sp["end"]
        piece = text[start:end].strip()
        n = article_of(start, arts)
        if prev_end is not None and start == prev_end:
            parts[-1] += "\n" + piece
        else:
            if n is not None and arts[n][0] != start:
                title = text[arts[n][0]:text.find("\n", arts[n][0])].strip()
                piece = f"[{title}]\n{piece}"
            parts.append(piece)
        prev_end = end
    return "\n[…]\n".join(parts)


def warnings(q: dict, ev: str, ratio: float) -> str:
    out = []
    if ratio < 0.6:
        out.append(f"trùng từ thấp ({ratio:.0%})")
    n_chars = sum(s["end"] - s["start"] for s in q["evidence"])
    if n_chars > BUDGET:
        out.append(f"căn cứ {n_chars} ký tự > ngân sách {BUDGET}")
    gold = set(ARTICLE.findall(" ".join(q.get("provisions", []))))
    named = set(ARTICLE.findall(" ".join(q.get("answers", []))))
    if named - gold:
        out.append("đáp án nhắc Điều " + ", ".join(sorted(named - gold, key=int)) + " không có trong căn cứ")
    if q.get("date_mode") not in (None, "law_as_published") or q.get("reference_date"):
        out.append(f"phụ thuộc thời điểm ({q.get('date_mode')}, {q.get('reference_date')})")
    return "; ".join(out)


def build(split: str) -> list[dict]:
    folder = DATA / split
    text = json.loads((folder / "docs.jsonl").read_text(encoding="utf-8").splitlines()[0])["text"]
    arts = prepare_k4.articles(text)
    rows = []
    for line in (folder / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        if not q["answerable"]:
            continue
        ev = evidence_text(text, q["evidence"], arts)
        answer = " ".join(q["answers"])
        ratio = overlap(answer, ev)
        rows.append({
            "qid": q["qid"], "nhom": q.get("category", ""), "trung_tu": f"{ratio:.2f}",
            "canh_bao": warnings(q, ev, ratio),
            "cau_hoi": q["question"], "can_cu": "; ".join(q.get("provisions", [])),
            "dap_an": answer, "y_bat_buoc": " | ".join(q.get("required_points", [])),
            "loi_nghiem_trong": q.get("critical_error") or "",
            "van_ban_can_cu": ev,
            "dap_an_dung": "", "can_cu_dung": "", "sua_dap_an": "", "sua_can_cu": "", "ghi_chu": "", "nguoi_kiem": "",
        })
    rows.sort(key=lambda r: (float(r["trung_tu"]), r["qid"]))
    return rows


def summary(path: pathlib.Path) -> None:
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    for col in MARKS:
        marks = [r[col].strip() for r in rows]
        blank = sum(m == "" for m in marks)
        print(f"{col}: đúng {marks.count('1')}, sai {marks.count('0')}, chưa chắc {marks.count('?')}, "
              f"chưa kiểm {blank}, ký hiệu lạ {len(marks) - blank - sum(marks.count(k) for k in ('1', '0', '?'))}"
              f" / {len(rows)}")
    fix = [r["qid"] for r in rows if "0" in (r["dap_an_dung"].strip(), r["can_cu_dung"].strip())]
    unsure = [r["qid"] for r in rows if "?" in (r["dap_an_dung"].strip(), r["can_cu_dung"].strip())]
    print("Cần sửa:", ", ".join(sorted(fix)) or "-")
    print("Chưa chắc:", ", ".join(sorted(unsure)) or "-")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--out", type=pathlib.Path, help="mặc định results/k4-answer-check-<split>/")
    ap.add_argument("--summary", action="store_true", help="đọc bảng đã kiểm và tổng hợp")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    out = args.out or HERE / "results" / f"k4-answer-check-{args.split}"
    path = out / SHEET
    if args.summary:
        summary(path)
        return
    if path.exists():
        sys.exit(f"{path} đã có (có thể đã kiểm dở); không ghi đè")
    rows = build(args.split)
    out.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:  # BOM để Excel đọc đúng tiếng Việt
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    low = sum(float(r["trung_tu"]) < 0.6 for r in rows)
    print(f"{len(rows)} câu -> {path} ({low} câu trùng từ dưới 60%, xếp đầu bảng)")


if __name__ == "__main__":
    main()
