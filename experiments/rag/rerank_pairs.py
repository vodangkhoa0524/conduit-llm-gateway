"""P0.5E bước 1/3: ghi 50 ứng viên đầu mỗi câu ra JSONL cho rerank_score.py. Không mạng.
  python rerank_pairs.py qasper mlqa"""
import hashlib
import json
import sys

import retrieval_diagnostics as d
import retrieval_matrix as m
from retrieval_experiments import named_document

N, DIR = 50, d.HERE / "cache" / "rerank"


def pair_key(query, passages) -> str:
    """Khóa của điểm reranker: đổi câu hỏi, đoạn hay thứ tự đoạn là điểm cũ không còn dùng được."""
    return hashlib.sha256(json.dumps([query, passages], ensure_ascii=False).encode()).hexdigest()


def passages(corpus, ranked) -> list[str]:
    return [d.chunk_context.index_text(corpus.spans[i].prefix, corpus.spans[i].text) for i in ranked[:N]]


def candidates(dataset, vectors):
    """(câu, câu hỏi đưa vào reranker, 50 ứng viên, kho, khoảng cách) trên cấu hình tốt nhất của bộ."""
    docs, questions = d.load(dataset)
    names = d.file_names(dataset)
    c = m.Corpus(dataset, docs, names, "meta", vectors)
    scoped = dataset == "qasper"
    titles = m.titles_of(docs, names)
    lexical = None if scoped else d.Bm25([d.chunk_context.index_text(s.prefix, s.text) for s in c.spans])
    routed = [named_document(q["question"], titles) if scoped else (None, q["question"]) for q in questions]
    qv = vectors.get([t for _, t in routed])
    for q, (doc, text) in zip(questions, routed):
        if text not in qv:
            continue
        ranked, distance = c.rank(qv[text], doc)
        if lexical:
            ranked = d.fuse(ranked, lexical.rank(text, d.BRANCH))
        yield q, text, ranked, c, distance


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    vectors = d.Vectors(d.EXPORTED)
    for ds in sys.argv[1:]:
        with (DIR / f"pairs-{ds}.jsonl").open("w", encoding="utf-8") as fh:
            n = 0
            for q, text, ranked, c, _ in candidates(ds, vectors):
                p = passages(c, ranked)
                fh.write(json.dumps({"qid": q["qid"], "key": pair_key(text, p), "query": text, "passages": p},
                                    ensure_ascii=False) + "\n")
                n += 1
        print(ds, n, "câu")
