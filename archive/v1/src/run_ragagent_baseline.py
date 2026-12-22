import json
import requests
import time
import os

RAGAGENT_URL = "https://ragagent-backend-643122500993.us-central1.run.app/chat"
OUTPUT_FILE = "results/ragagent_baseline_predictions.jsonl"

examples = []
with open("data/processed/held_out_test.jsonl") as f:
    for line in f:
        examples.append(json.loads(line))

print(f"Loaded {len(examples)} held-out examples")

done_ids = set()
good_rows = []
if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE) as f:
        for line in f:
            row = json.loads(line)
            if not row["model_response"].startswith("ERROR"):
                done_ids.add(row["example"]["id"])
                good_rows.append(row)
    print(f"Resuming — {len(done_ids)} successful results kept, rest will be retried.")

with open(OUTPUT_FILE, "w") as out:
    for row in good_rows:
        out.write(json.dumps(row) + "\n")

with open(OUTPUT_FILE, "a") as out:
    for i, ex in enumerate(examples):
        if ex["id"] in done_ids:
            continue
        payload = {"question": ex["input"], "thread_id": None}
        model_response = None
        for attempt in range(3):
            try:
                resp = requests.post(RAGAGENT_URL, json=payload, timeout=300)
                model_response = resp.json().get("answer", "")
                break
            except Exception as e:
                print(f"  attempt {attempt+1} failed for {ex['id']}: {e}")
                time.sleep(5)
        if model_response is None:
            model_response = "ERROR: failed after 3 attempts"

        row = {"example": ex, "model_response": model_response}
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(f"Processed {i+1}/{len(examples)}  (id: {ex['id']})")
        time.sleep(3)

print("All done (or stopped — rerun this script anytime to resume).")