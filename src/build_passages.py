import json, random, hashlib
import pyarrow.parquet as pq

random.seed(42)
t = pq.read_table(r"D:\datasets\wiki\20231101.simple\train-00000-of-00001.parquet", columns=["id", "title", "text"]).to_pylist()
random.shuffle(t)
out = []
for r in t:
    title, text = r["title"], r["text"]
    if title.startswith("List of") or len(text) < 1200:
        continue
    paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 60 and p.strip()[-1] in ".!?\""]
    buf = ""
    for p in paras:
        if len(buf) + len(p) > 1100:
            break
        buf += (" " if buf else "") + p
    if len(buf) < 600:
        continue
    h = int(hashlib.md5(title.encode()).hexdigest(), 16) % 100
    split = "train" if h < 70 else "val" if h < 80 else "test"
    out.append({"id": f"w{r['id']}", "title": title, "split": split, "text": buf})
    if len(out) == 1600:
        break
with open("data/v2/passages.jsonl", "w", encoding="utf-8") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
from collections import Counter
print(len(out), dict(Counter(o["split"] for o in out)))
print("median chars:", sorted(len(o["text"]) for o in out)[len(out) // 2])
for o in out[:2]:
    print("\n##", o["title"], o["split"], "\n", o["text"][:350])
