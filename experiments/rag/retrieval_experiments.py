"""P0.5.2: so các cách chọn ngữ cảnh trên CÙNG danh sách ứng viên (dev, offline, không gọi mạng).
Đăng ký giả thuyết và luật giữ/bỏ: docs/tasks/2026-12-21/retrieval-diagnostics.md mục 1.

  python retrieval_experiments.py mlqa
  python retrieval_experiments.py qasper
"""
from __future__ import annotations

import collections
import csv
import json
import pathlib
import re
import sys

import numpy as np

import retrieval_diagnostics as d
import rag_stats


def pack(candidates, spans, skip_overflow=False):
    """select() trên danh sách đã sắp; skip_overflow = E5."""
    out, total, texts = [], 0, set()
    for i in candidates:
        if len(out) >= d.MAX_CHUNKS:
            break
        if i in out or (skip_overflow and spans[i].text in texts):
            continue
        n = len(spans[i].text)
        if out and total + n > d.BUDGET:
            if skip_overflow:
                continue
            break
        out.append(i)
        texts.add(spans[i].text)
        total += n
    return out


def with_neighbours(ranked, spans, by_doc, top):
    """E1: sau mỗi đoạn trong `top` đoạn đầu là đoạn trước và đoạn sau của nó, cùng tài liệu và cùng mục."""
    out = []
    for r, i in enumerate(ranked):
        out.append(i)
        if r < top:
            s = spans[i]
            for k in (s.index - 1, s.index + 1):
                j = by_doc[s.doc].get(k)
                if j is not None and spans[j].prefix == s.prefix:
                    out.append(j)
    return out


MIN_TITLE_CHARS = 8


def named_document(question: str, titles: dict[str, str]) -> tuple[str | None, str]:
    """E3: (tài liệu, phần câu hỏi còn lại) khi đúng MỘT tên tài liệu xuất hiện nguyên văn; tên dài thắng tên con.
    Phần còn lại giữ NGUYÊN từng ký tự, chỉ bỏ tên và một dấu cách nối: bản đầu cắt cả khoảng trắng cuối câu nên 10 câu
    Qasper trượt khóa cache. Không khớp, khớp nhiều tên, hoặc bỏ tên xong không còn chữ nào: trả lại câu hỏi gốc."""
    hits = [(doc, m) for doc, t in titles.items() if len(t) >= MIN_TITLE_CHARS
            for m in re.finditer(rf"(?<!\w){re.escape(t)}(?!\w)", question, re.IGNORECASE)]
    # Tên chỉ thấy BÊN TRONG một tên dài hơn thì thuộc tên dài; thấy cả ở chỗ khác nghĩa là nhắc tài liệu thứ hai.
    hits = [(doc, m) for doc, m in hits if not any(o.start() <= m.start() and m.end() <= o.end()
                                                   and o.end() - o.start() > m.end() - m.start() for _, o in hits)]
    if len({doc for doc, _ in hits}) != 1:
        return None, question
    doc, m = min(hits, key=lambda h: h[1].start())
    before, after = question[:m.start()], question[m.end():]
    if after[:1].isspace() and (not before or before[-1].isspace()):
        after = after[1:]
    rest = before + after
    return (doc, rest) if any(ch.isalnum() for ch in rest) else (None, question)


# Từ báo rằng phần theo sau là tên một tài liệu, không phải chủ đề được nhắc tới.
_CUE = re.compile(r"(?<!\w)(?:tài liệu|văn bản|tệp|bài viết|bài báo|file|document|paper|article|titled|entitled)"
                  r"(?:\s+(?:có tên|tên|named|called|titled))?\s*[:,]?\s*$", re.IGNORECASE)
_QUOTES = {'"': '"', "“": "”", "«": "»", "'": "'", "‘": "’"}


def referenced_document(question: str, titles: dict[str, str]) -> tuple[str | None, str]:
    """Luật chặt (thêm 28/12 SAU khi thấy named_document khoanh sai 6/33 câu MLQA): tên chỉ được tính khi câu hỏi CHỈ TỚI
    tài liệu: tên đứng đầu câu và sau nó còn một câu hỏi viết hoa hoặc dấu ngắt, tên trong ngoặc kép, hoặc đứng sau
    "tài liệu", "bài viết", "paper"... "Trái Đất có bao nhiêu..." là chủ đề, không phải tên tài liệu."""
    doc, rest = named_document(question, titles)
    if doc is None:
        return None, question
    m = re.search(rf"(?<!\w){re.escape(titles[doc])}(?!\w)", question, re.IGNORECASE)
    before, after = question[:m.start()], question[m.end():]
    quoted = before[-1:] in _QUOTES and after[:1] == _QUOTES[before[-1:]]
    leading = not before.strip() and re.match(r"\s*[:?.!,;–-]|\s+[^\W\d_]", after) and (
        re.match(r"\s*[:?.!;–-]", after) or after.strip()[:1].isupper())
    if quoted:
        rest = before[:-1] + after[1:]
    return (doc, rest) if quoted or leading or _CUE.search(before) else (None, question)


def main(dataset: str) -> None:
    code = {"mlqa": "R2", "qasper": "R1"}[dataset]
    vectors = d.Vectors(d.EXPORTED)
    docs, questions = d.load(dataset)
    spans = d.build_chunks(docs, d.file_names(dataset), "plain")
    have = vectors.get([s.text for s in spans])
    # Tên phải tra trên TOÀN kho, kể cả tài liệu chưa có vector, để không dễ hơn thật.
    titles = {doc: d.chunk_context.document_title(d.file_names(dataset).get(doc), t) or "" for doc, t in docs.items()}
    lacking = {s.doc for s in spans if s.text not in have}
    spans = [s for s in spans if s.doc not in lacking]
    by_doc = collections.defaultdict(dict)
    for i, s in enumerate(spans):
        by_doc[s.doc][s.index] = i
    matrix = np.stack([have[s.text] for s in spans])
    routed = {q["qid"]: named_document(q["question"], titles) if dataset == "qasper" else (None, q["question"])
              for q in questions}
    qv = vectors.get([t for _, t in routed.values()])
    lexical = d.Bm25([s.text for s in spans]) if code == "R2" else None
    rows, scope = collections.defaultdict(list), collections.Counter()
    for q in questions:
        doc, text = routed[q["qid"]]
        if text not in qv:    # không bỏ câu: bỏ câu là thiên lệch mẫu
            raise SystemExit(f"{q['qid']}: thiếu vector của câu hỏi (doc={doc}), chạy embed_questions.py")
        scope["khong_khop_ten_chay_nhu_E0"] += doc is None
        distance = 1 - matrix @ qv[text]
        ids = np.array(list(by_doc[doc].values())) if doc else np.arange(len(spans))
        ranked = [int(i) for i in ids[np.argsort(distance[ids], kind="stable")][:d.DEPTH]]
        if doc:
            scope["khop_ten"] += 1
            scope["khop_dung_tai_lieu"] += doc == q["doc_id"]
        if lexical:
            ranked = d.fuse(ranked, lexical.rank(text, d.BRANCH))
        base = "E3" if dataset == "qasper" else "E0"
        policies = {base: pack(ranked, spans), "E1a": pack(with_neighbours(ranked, spans, by_doc, 3), spans),
                    "E1b": pack(with_neighbours(ranked, spans, by_doc, 99), spans), "E5": pack(ranked, spans, True)}
        assert policies[base] == d.select(ranked, spans)
        for name, chosen in policies.items():
            # measure() tra hạng trong `ranked`; đoạn liền kề có thể ngoài danh sách nên nối thêm vào cuối.
            full = ranked + [i for i in chosen if i not in ranked]
            rows[name].append({"dataset": dataset, "policy": name,
                               **d.measure(q, full, chosen, distance, spans, by_doc)})
    base = next(iter(rows))
    refs = {}
    if dataset == "qasper":
        path = d.HERE / "results" / "k3-retrieval-dev-qasper-efs400-20261227" / "per_question.csv"
        for r in csv.DictReader(path.open(encoding="utf-8")):
            if r["pre_recall"] and r["config"] in ("R1", "R3"):
                refs.setdefault("K3 " + r["config"], {})[r["qid"]] = (float(r["pre_recall"]), float(r["pre_precision"]))
    value = {n: {r["qid"]: (r["context_recall"], r["context_precision"]) for r in rs if "context_recall" in r}
             for n, rs in rows.items()} | refs
    pairs = [(n, base) for n in rows if n != base] + [(base, r) for r in refs]
    tests = []
    for a, b in pairs:
        keys = sorted(value[a].keys() & value[b].keys())
        x, y = [value[a][k][0] for k in keys], [value[b][k][0] for k in keys]
        tests.append({"dataset": dataset, "a": a, "b": b, "recall_a": round(float(np.mean(x)), 4),
                      "recall_b": round(float(np.mean(y)), 4), **rag_stats.paired(x, y),
                      "better": sum(i > j for i, j in zip(x, y)), "worse": sum(i < j for i, j in zip(x, y)),
                      "precision_a": round(float(np.mean([value[a][k][1] for k in keys])), 4),
                      "precision_b": round(float(np.mean([value[b][k][1] for k in keys])), 4)})
    for t, adj in zip(tests, rag_stats.holm([t["p"] for t in tests])):
        t["p_holm"] = adj
        t["keep"] = t["ci_low"] > 0 and adj < 0.05
    out = d.HERE / "results" / "retrieval-experiments-20261228b" / dataset
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("tests.csv", tests), ("per_question.csv", [r for rs in rows.values() for r in rs])):
        with (out / name).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in data for k in r)))
            w.writeheader()
            w.writerows(data)
    info = {"config": code, "docs": len(by_doc), "docs_without_vectors": len(lacking), "scope": dict(scope),
            "api_calls": 0, "policies": {n: {k: round(float(np.mean([r[k] for r in rs if k in r])), 4) for k in
                                         ("context_recall", "context_precision", "evidence_coverage", "n_chunks", "chars")}
                                         | {"gated_answerable": sum(r["gated"] for r in rs if r["answerable"]),
                                            "gated_unanswerable": sum(r["gated"] for r in rs if not r["answerable"])}
                                         for n, rs in rows.items()}}
    (out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))
    for t in tests:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in t.items()})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
