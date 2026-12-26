import json, math, re, sys, unicodedata, collections
sys.stdout.reconfigure(encoding="utf-8")
base = sys.argv[1]
docs = {}
for l in open(f"{base}/test/docs.jsonl", encoding="utf-8"):
    d = json.loads(l); docs[d["doc_id"]] = d["text"]
for l in open(f"{base}/dev/docs.jsonl", encoding="utf-8"):
    d = json.loads(l); docs.setdefault(d["doc_id"], d["text"])
qs = [json.loads(l) for l in open(f"{base}/test/questions.jsonl", encoding="utf-8")]
neg = [q for q in qs if not q["answerable"]]
def norm(t): return unicodedata.normalize("NFC", t).lower()
def toks(t): return re.findall(r"\w+", norm(t))
# passages: sliding windows of ~350 chars on sentence-ish boundaries
P = []
for did, text in docs.items():
    text = re.sub(r"\s+", " ", text)
    i = 0
    while i < len(text):
        j = min(len(text), i + 350)
        P.append((did, text[i:j])); i += 250
tk = [toks(p) for _, p in P]
df = collections.Counter(w for t in tk for w in set(t))
N = len(P); avg = sum(map(len, tk)) / N
tf = [collections.Counter(t) for t in tk]
STOP = set("là của và có các được trong cho với những một người nào gì ai đã khi bao nhiêu ở đâu năm này đó về không từ theo tại như thì để vì do hay hoặc bị sẽ đang rằng mà nên".split())
def bm25(q):
    qt = [w for w in toks(q) if w not in STOP]
    sc = []
    for k, c in enumerate(tf):
        s = 0.0
        for w in qt:
            if w in c:
                idf = math.log(1 + (N - df[w] + .5) / (df[w] + .5))
                s += idf * c[w] * 2.2 / (c[w] + 1.2 * (.25 + .75 * len(tk[k]) / avg))
        if s: sc.append((s, k))
    return sorted(sc, reverse=True)[:3]
for n, q in enumerate(neg, 1):
    caps = [w for w in re.findall(r"\b[A-ZĐÀ-Ỹ][\wÀ-ỹ]+(?:\s+[A-ZĐÀ-Ỹ][\wÀ-ỹ]+)*", q["question"]) if norm(w) not in STOP and len(w) > 2]
    ent = {c: sum(norm(c) in norm(t) for t in docs.values()) for c in caps}
    print(f"### {n}. [{q['qid'][:8]}] nguồn: {q['doc_id']}")
    print(f"Q: {q['question']}")
    print(f"Đáp án gốc: {q['removed_answers']}")
    print(f"Thực thể (số bài trong kho nhắc tới): {ent}")
    for s, k in bm25(q["question"]):
        print(f"  - ({s:.1f}) [{P[k][0]}] {P[k][1]}")
    print()
