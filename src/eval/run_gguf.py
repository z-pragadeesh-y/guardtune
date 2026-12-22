import argparse, json, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed/held_out_test.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--port", type=int, default=8099)
ap.add_argument("--n-predict", type=int, default=400)
ap.add_argument("--train-format", action="store_true", help="prepend literal <s> like the Colab training/eval prompt")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

def complete(prompt):
    body = json.dumps({"prompt": prompt, "n_predict": a.n_predict, "temperature": 0, "cache_prompt": False}).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/completion", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8"))

rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
if a.limit:
    rows = rows[:a.limit]
t0 = time.time()
with open(a.out, "w", encoding="utf-8") as f:
    for i, ex in enumerate(rows, 1):
        prompt = ("<s>" if a.train_format else "") + f"[INST] {ex['instruction']}\n\n{ex['input']} [/INST]"
        r = complete(prompt)
        f.write(json.dumps({
            "example": ex,
            "model_response": r["content"].strip(),
            "hit_limit": r.get("stop_type") == "limit",
            "prompt_tokens": r.get("tokens_evaluated"),
            "gen_tokens": r.get("tokens_predicted"),
        }, ensure_ascii=False) + "\n")
        if i % 10 == 0 or i == len(rows):
            print(f"{i}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
