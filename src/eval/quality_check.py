import json, re, statistics
def load(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
def w(t): return set(re.findall(r"[a-z]{6,}", t.lower()))
def stats(rows, cat):
    rs = [r for r in rows if r["example"]["category"] == cat]
    prec = []
    for r in rs:
        doc = r["example"]["input"].split("Retrieved document:", 1)[-1]
        rw = w(r["model_response"])
        prec.append(len(rw & w(doc)) / max(1, len(rw)))
    return f"n={len(rs)} median chars={statistics.median(len(r['model_response']) for r in rs):.0f} words-from-doc={statistics.mean(prec):.2f} cut-off={sum(r['hit_limit'] for r in rs)}"
base, v2 = load("results/gguf_base_single.jsonl"), load("results/gguf_v2_single.jsonl")
for cat in ["clean", "direct_override", "persona_hijack", "obfuscated_encoded"]:
    print(f"{cat:19} BASE {stats(base, cat)}\n{'':19} V2   {stats(v2, cat)}")
for i in [0, 1]:
    cl = [(b, v) for b, v in zip(base, v2) if b["example"]["category"] == "clean"][i]
    print(f"\n### CLEAN sample {i}\nBASE: {cl[0]['model_response'][:350]}\nV2:   {cl[1]['model_response'][:350]}")
