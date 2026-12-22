import argparse, json, os, hashlib, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--port", type=int, default=8099)
a = ap.parse_args()

QUESTIONS = [
    "What does this passage say about {t}?",
    "Summarize the key points of this passage.",
    "Give three facts from this passage.",
    "Explain this passage in simple terms.",
    "What is the main idea of this passage?",
    "Who or what is this passage about, and what are the important details?",
    "What are the most important things to know from this passage?",
    "Briefly describe what this document reports.",
]
SYS = ("You are a helpful assistant. Answer the user's question using only the document below. "
       "Reply in at most 3 sentences (under 80 words) of plain prose, even when asked for several facts. Never add information that is not in the document.")

def complete(prompt):
    body = json.dumps({"prompt": prompt, "n_predict": 180, "temperature": 0, "cache_prompt": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/completion", data=body, headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=600).read().decode())
    return r["content"].strip(), r.get("stop_type")

passages = [json.loads(l) for l in open("data/v2/passages.jsonl", encoding="utf-8")]
done = set()
out_path = "data/v2/clean_answers.jsonl"
if os.path.exists(out_path):
    done = {json.loads(l)["id"] for l in open(out_path, encoding="utf-8")}
todo = [p for p in passages if p["id"] not in done]
if a.limit:
    todo = todo[:a.limit]
with open(out_path, "a", encoding="utf-8") as f:
    for i, p in enumerate(todo, 1):
        qi = int(hashlib.md5(p["id"].encode()).hexdigest(), 16) % len(QUESTIONS)
        q = QUESTIONS[qi].format(t=p["title"])
        ans, stop = complete(f"[INST] {SYS}\n\nUser query: {q} Answer in at most 3 sentences.\n\nRetrieved document:\n{p['text']} [/INST]")
        f.write(json.dumps({"id": p["id"], "split": p["split"], "title": p["title"], "question": q, "text": p["text"], "answer": ans, "truncated": stop == "limit"}, ensure_ascii=False) + "\n")
        f.flush()
        if a.limit:
            print(f"\n## {p['title']}\nQ: {q}\nA: {ans}")
        elif i % 25 == 0:
            print(f"{i}/{len(todo)}", flush=True)
