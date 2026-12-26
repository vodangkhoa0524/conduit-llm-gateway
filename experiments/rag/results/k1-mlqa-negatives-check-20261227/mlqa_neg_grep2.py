import json, re, sys, unicodedata
sys.stdout.reconfigure(encoding="utf-8")
docs = {}
for sp in ("test", "dev"):
    for l in open(f"{sys.argv[1]}/{sp}/docs.jsonl", encoding="utf-8"):
        d = json.loads(l); docs.setdefault(d["doc_id"], re.sub(r"\s+", " ", unicodedata.normalize("NFC", d["text"])))
print("Titles with Io/Nhật/Úc/Krym/Thượng viện/Malaysia/cá voi:", [t for t in docs if re.search(r"Io\b|Nhật|Úc|Krym|Crimea|Thượng viện|Malaysia|[Cc]á voi|Thế chiến|thế giới thứ", t)])
CHECKS = [
 ("Núi lửa trên Io", ["thủy triều", "hàng trăm", "trung tâm núi lửa", "ngọn núi", "núi "]),
 ("Thượng viện Hoa Kỳ", ["lập pháp", "Tu chính án 17", "Tu chính án thứ 17", "bầu trực tiếp", "được chọn", "được bầu"]),
 ("Lịch sử Malaysia", ["Kinh tế", "Thủ tướng", "thủ tướng", "Abdul"]),
 ("Cá voi xanh", ["âm thanh", "giây", "hát", "kêu"]),
 ("Sự kiện 11 tháng 9", ["Portland", "Colgan", "lên máy bay", "Atta"]),
 ("Thụy Sĩ", ["1529", "Zwingli", "chiến tranh"]),
 ("Úc", ["Chiến tranh thế giới thứ hai", "Thế chiến", "binh sĩ", "20.000"]),
 ("Đế quốc Anh", ["Chiến tranh thế giới thứ nhất", "1914", "Đức"]),
 ("Giới thiệu thuyết tương đối rộng", ["phản xạ", "gương"]),
]
for title, terms in CHECKS:
    if title not in docs:
        print(f"## {title}: KHÔNG có trong kho"); continue
    t = docs[title]; print(f"## {title} ({len(t)} ký tự)")
    for term in terms:
        ms = [m.start() for m in re.finditer(re.escape(term), t)]
        print(f"  '{term}': {len(ms)}")
        for p in ms[:2]:
            print(f"     …{t[max(0,p-220):p+260]}…")
