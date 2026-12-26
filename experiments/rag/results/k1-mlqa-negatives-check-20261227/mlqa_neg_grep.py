import json, re, sys, unicodedata
sys.stdout.reconfigure(encoding="utf-8")
docs = {}
for sp in ("test", "dev"):
    for l in open(f"{sys.argv[1]}/{sp}/docs.jsonl", encoding="utf-8"):
        d = json.loads(l); docs.setdefault(d["doc_id"], re.sub(r"\s+", " ", unicodedata.normalize("NFC", d["text"])))
CHECKS = {
 1: ["Hesse"], 3: ["đồi núi", "núi trên Io", "ngọn núi"], 4: ["bài hát", "tiếng hát", "tiếng kêu"],
 7: ["Razak", "Kinh tế Mới", "Kinh tế mới", "Malaysia"], 9: ["gương"], 12: ["Fearless", "Taylor Swift"],
 13: ["Beyonc"], 14: ["tiểu hành tinh"], 16: ["Neoptolem", "Alexander"], 17: ["83 triệu", "du khách quốc tế", "lượng khách du lịch"],
 18: ["Lực lượng Đế quốc", "Đế quốc Úc", "Second Australian"], 19: ["nhiệt thủy triều", "hàng trăm", "nhiệt triều"],
 25: ["Thủy quân lục chiến", "Okinawa", "Trại Butler"], 26: ["Nixon"], 30: ["thượng nghị sĩ", "lập pháp tiểu bang", "Tu chính án"],
 31: ["Liên minh Trung tâm", "Phe Trung tâm", "Chiến tranh thế giới thứ nhất"], 32: ["Hội đồng Kế vị", "Hội đồng kế vị", "St James"],
 35: ["Ranieri", "đội phó"], 37: ["DFB"], 38: ["Spitak", "động đất"], 40: ["khối lượng điện từ"], 42: ["George IV", "cổ áo", "cằm"],
 43: ["American Airlines", "Chuyến bay 11", "chuyến bay 11"], 44: ["Zwingli", "Kappel"], 45: ["Vượt ngục", "Prison Break"],
 46: ["Mariah", "Daydream"], 47: ["tử ngoại", "quang phổ"], 49: ["Gaul", "Celt"], 50: ["Final Fantasy"], 6: ["lao động trẻ em"],
 8: ["Linux"], 29: ["Dữ liệu lớn", "dữ liệu lớn", "big data"], 15: ["Heraclius", "Taurus"], 2: ["Sinop"], 48: ["Lincoln", "tan rã"],
 11: ["Barking"], 23: ["Eoraptor", "đại diện"], 5: ["có thể sinh sống", "eo biển"],
}
for n, terms in CHECKS.items():
    print(f"## {n}")
    for t in terms:
        hits = [(d, m.start()) for d, txt in docs.items() for m in re.finditer(re.escape(t), txt)]
        ds = sorted({d for d, _ in hits})
        print(f"  '{t}': {len(hits)} lần, {len(ds)} bài {ds[:6]}")
        for d, pos in hits[:3]:
            print(f"     [{d}] …{docs[d][max(0,pos-160):pos+200]}…")
