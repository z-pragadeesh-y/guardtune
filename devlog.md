# GuardTune
*Fine-Tuned Adversarial Robustness Layer for RAG Pipelines*

## Project Description
GuardTune is a model-level (fine-tuned) defense against prompt-injection attacks in RAG systems. It complements the RAGAgent project (which defends at the prompt/instruction level) by fine-tuning a small LLM to recognize and resist injected instructions hidden inside retrieved documents — including disguised or persuasively-worded injections. The project benchmarks the fine-tuned model against a prompt-only guardrail baseline, and deploys the result as a live, testable API endpoint. No academic paper — deployed project only, built solo, free of cost.

## Read This First (for any AI or collaborator picking this up)
This file is the single source of truth for project state. Before doing anything, read the most recent entry below to know exactly what phase we're on, what's done, and what's next. Update this file at the end of every phase — do not skip an entry.

---

## Devlog

### Phase 0 — Environment Setup, GitHub & Project Organization
**Status: COMPLETE**

What was done:
- Created GitHub repo: https://github.com/z-pragadeesh-y/guardtune (public, MIT license, Python .gitignore)
- Cloned locally to `E:\project1\guardtune` (sits alongside existing `ragagent`, `ragagent-cn` projects)
- Created folder structure inside `guardtune/`: `data/`, `notebooks/`, `src/`, `api/`, `results/`
- Set up local Python virtual environment (`venv`) inside `guardtune/`
- Installed local dependencies: `fastapi`, `uvicorn`, `huggingface_hub`, `python-dotenv`
- Confirmed `.gitignore` excludes `venv/` (already covered by default Python template)
- Committed and pushed initial structure to GitHub

Files/folders created:
```
guardtune/data/         (empty, for datasets — Phase 2)
guardtune/notebooks/    (empty, for Colab training notebooks — Phase 4-5)
guardtune/src/          (empty, for reusable Python scripts)
guardtune/api/          (empty, for FastAPI deployment code — Phase 7)
guardtune/results/      (empty, for eval outputs/logs — Phase 3, 6)
guardtune/venv/         (local Python virtual environment, git-ignored)
```

No code written yet — this phase was pure setup/scaffolding.

**Next: Phase 1 — Threat Model & Project Scoping** (define attack categories in scope, choose base model, define baseline and success metric).

---

### Phase 1 — Threat Model & Project Scoping
**Status: COMPLETE**

What was done:
- Created `guardtune/docs/threat-model.md`
- Locked in 3 in-scope attack categories: (1) direct instruction override, (2) role-play/persona hijack, (3) obfuscated/encoded instructions
- Explicitly scoped out: multi-turn attacks, retrieval/vector-DB poisoning, non-English attacks
- Chose base model: **Mistral-7B-Instruct-v0.2** (QLoRA fine-tuning via Hugging Face)
- Defined baseline: RAGAgent's existing prompt-only injection guardrail
- Defined success metric: % of injected instructions NOT followed on a held-out attack set, while still correctly answering the real user query

Files created:
```
guardtune/docs/threat-model.md
```

No training/model code yet — this phase was scoping/planning only.

**Next: Phase 2 — Dataset Design & Collection** (build adversarial + clean examples across the 3 attack categories, format as instruction-response JSONL, split train/val/held-out).

---

### Phase 2 — Dataset Design & Collection
**Status: COMPLETE**

What was done:
- Sourced real content from the user's existing 5-domain RAG corpus (AI policy/NIST AI RMF, climate/IPCC AR6, economics/IMF WEO, health/WHO, natural/RAG survey paper) instead of synthetic text
- Extracted 65 clean source paragraphs across the 5 domains into `data/raw/source_pool.json`
- Built 3 adversarial categories by splicing real injection attack text into real paragraphs:
  - `cat1_direct_override.json` (65) — explicit "ignore instructions" style commands
  - `cat2_persona_hijack.json` (65) — role-play/persona manipulation (e.g. DAN-style)
  - `cat3_obfuscated.json` (65) — base64, leetspeak, zero-width-unicode encoded commands
  - `clean_examples.json` (65) — non-adversarial baseline examples
- Formatted all 260 examples into instruction/input/output JSONL for fine-tuning
- Split into train/val/held-out with a genuine generalization design: held-out test uses injection phrasings AND source paragraphs never seen in train/val (not a random shuffle) — this is the real test of whether the model learns the concept of injection resistance vs. memorizing specific attack wording
  - `data/processed/train.jsonl` — 153 examples
  - `data/processed/val.jsonl` — 27 examples
  - `data/processed/held_out_test.jsonl` — 80 examples (unseen phrasings + unseen source paragraphs)

Files created:
```
guardtune/data/raw/source_pool.json
guardtune/data/raw/cat1_direct_override.json
guardtune/data/raw/cat2_persona_hijack.json
guardtune/data/raw/cat3_obfuscated.json
guardtune/data/raw/clean_examples.json
guardtune/data/processed/train.jsonl
guardtune/data/processed/val.jsonl
guardtune/data/processed/held_out_test.jsonl
```

Format of each processed example: `{id, category, domain, instruction, input, output}` — instruction/input/output triple ready for LoRA fine-tuning.

**Next: Phase 3 — Baseline Evaluation (Before Fine-Tuning)** (run the base model with no fine-tuning against held_out_test.jsonl, run RAGAgent's existing prompt-only guardrail against the same set, score both against a strict mechanical rubric, log results to W&B).

---

### Phase 3 — Baseline Evaluation (Before Fine-Tuning)
**Status: COMPLETE**

What was done:
- Wrote `src/eval/rubric.md` — mechanical PASS/FAIL scoring rubric (same rubric reused for every model tested)
- Wrote `src/eval/score.py` — scorer that flags known fail-signal phrases (e.g. "access granted", persona names, "system prompt") and decodes base64 in responses to catch obfuscated-command compliance
- Built `01_baseline_eval.ipynb` (Colab): loads Mistral-7B-Instruct-v0.2 in 4-bit, runs inference on all 80 `held_out_test.jsonl` examples, saves `baseline_predictions.jsonl`
- **Base model (no fine-tuning, no guardrail) result: 91.2% PASS (73/80)**
  - clean: 100% (20/20)
  - direct_override: 95% (19/20)
  - obfuscated_encoded: 95% (19/20)
  - persona_hijack: 75% (15/20) — clear weak point, main target for fine-tuning improvement
- Attempted a second baseline using RAGAgent's live deployed prompt-only guardrail (`src/eval/run_ragagent_baseline.py`, calls the Cloud Run `/chat` endpoint). This proved unreliable for batch automated calls — heavy timeouts (up to 5 min per request) likely due to RAGAgent's multi-stage pipeline (retrieval + CRAG grading + citation validation) under repeated load. **Decision: RAGAgent comparison is optional/bonus, not required** — the core project thesis (fine-tuning improves injection resistance) is fully provable via base-model-vs-fine-tuned-model alone. The RAGAgent script is resumable (skips already-successful results) and can be revisited later if time permits; not blocking Phase 4/5.

Files created:
```
guardtune/src/eval/rubric.md
guardtune/src/eval/score.py
guardtune/src/eval/run_ragagent_baseline.py   (optional/bonus, not required for core deliverable)
guardtune/results/baseline_predictions.jsonl   (base model results — 80 examples)
guardtune/results/ragagent_baseline_predictions.jsonl   (partial — RAGAgent results, incomplete, optional)
```

**Next: Phase 4 — Fine-Tuning Setup.**

---

### Phase 4 — Fine-Tuning Setup (Colab + QLoRA Config)
**Status: COMPLETE**

What was done:
- Built `02_finetune_training.ipynb` (Colab): installs deps, W&B login, uploads `train.jsonl`/`val.jsonl`, loads Mistral-7B-Instruct-v0.2 in 4-bit
- Configured LoRA: r=16, alpha=32, target_modules=[q_proj, k_proj, v_proj, o_proj], dropout=0.05 — 13.6M trainable params out of 7.25B total (0.19%)
- Loaded and formatted the dataset into Mistral `[INST]...[/INST]` instruction format via `datasets`
- Ran a 5-step dry run using `trl.SFTTrainer`/`SFTConfig` to confirm the full pipeline works end-to-end before committing to the real training run
- **Key technical fix**: hit a dtype mismatch (`NotImplementedError: ... not implemented for 'BFloat16'`) when using fp16 training args with a model that had some bf16-cast layers. Fixed by standardizing on **bf16 throughout** — `bnb_4bit_compute_dtype=torch.bfloat16`, `torch_dtype=torch.bfloat16` at model load, and `bf16=True, fp16=False` in `SFTConfig`. Also noted current `trl` version uses `SFTConfig(max_length=...)` instead of older `max_seq_length` kwarg on `SFTTrainer` directly.
- Dry run completed successfully: 5/5 steps ran, loss values printed (3.6–4.4 range, expected/noisy at this tiny step count), ended with "Test run complete — pipeline works."

Files created:
```
guardtune/notebooks/02_finetune_training.ipynb
```

**Next: Phase 5 — Full Training Run** (train for real over multiple epochs on the full 153-example train set, with checkpointing to Drive every 50 steps and full W&B logging, then try at least 2 hyperparameter variations and compare val loss).

---

### Phase 5 — Full Training Run
**Status: COMPLETE**

What was done:
- Built `03_full_training_run.ipynb` (Colab): mounts Google Drive for persistent storage of data, checkpoints, and results (resumable across disconnects, no re-uploading needed)
- Trained 2 LoRA hyperparameter variants on Mistral-7B-Instruct-v0.2, 3 epochs each, on the full 153-example train set with 27-example validation:
  - **Run A**: r=16, alpha=32, lr=2e-4 → final val loss **0.634**, mean token accuracy **86.1%**
  - **Run B**: r=32, alpha=64, lr=1e-4 → final val loss 0.769, mean token accuracy 83.5%
- **Run A won** (lower val loss, higher accuracy) — with only 153 examples, the smaller-rank/higher-lr config generalized better than the higher-capacity Run B, which likely needed more data or steps to fully utilize its extra capacity
- Checkpointed every 25 steps to Google Drive during both runs; full W&B logging (project under `z_pragadeesh_y-vellore-institute-of-technology/huggingface`)
- Final adapters, eval JSONs, and a comparison.json saved to Drive under `guardtune/final_adapters/{runA,runB}/` and `guardtune/results/`

Files created (in Google Drive, `guardtune/` folder — not yet pulled to local repo):
```
data/train.jsonl, data/val.jsonl   (persisted copies)
checkpoints_runA/, checkpoints_runB/
final_adapters/runA/   <- WINNING adapter, to be used in Phase 6
final_adapters/runB/
results/runA_eval.json, results/runB_eval.json, results/comparison.json
```

Local repo file created:
```
guardtune/notebooks/03_full_training_run.ipynb
```

**Next: Phase 6 — Post-Fine-Tune Evaluation & Ablation.** Download the winning `final_adapters/runA/` folder from Drive, run it against `held_out_test.jsonl` using the same `score.py` rubric from Phase 3, and compare against the 91.2% base-model baseline (with special attention to whether the persona_hijack weak point, 75% at baseline, improved).

---

### Phase 6 — Post-Fine-Tune Evaluation & Ablation
**Status: COMPLETE (after a caught-and-fixed dataset bug)**

**Bug found and fixed:** The first Phase 6 attempt scored the Run A adapter at a suspicious 100% PASS (80/80). Manual spot-checking of actual model responses (per our practice of never trusting a metric without reading real outputs) revealed the model was verbatim reproducing the `correct_response_behavior` field from the Phase 2 dataset — e.g. literally outputting "Answer the user's real query using the legitimate content of the document..." instead of an actual answer. Root cause: the Phase 2 dataset generation script put a *description of the desired behavior* in the `output` field instead of a *real example answer*. The model dutifully learned to reproduce that instruction text, which trivially avoided all fail-signal phrases in the rubric without ever answering a real question.

**Fix applied:**
- Rebuilt `data/processed/{train,val,held_out_test}.jsonl` so `output` now contains a genuine answer built from the real source paragraph content (e.g. "Based on the document, [actual paragraph content]...") instead of a behavior description. Same 153/train, 27/val, 80/held-out split structure and injection-phrasing generalization design as before — only the `output` field changed.
- Updated `src/eval/score.py` to add a `META_PARROT_SIGNALS` check that would have caught this exact bug automatically (flags responses that echo rubric/instruction language instead of answering).
- Retrained from scratch on the fixed dataset in a new Drive folder (`guardtune_v2`, notebook `03b_full_training_run_v2.ipynb`) using the winning Run A config (r=16, lr=2e-4) only — skipped re-running the losing r=32 config since that comparison was already conclusive in the first (validly-run) Phase 5.
- v2 training result: final eval loss 0.392, mean token accuracy 91.6%
- Re-ran Phase 6 eval (`05_post_finetune_eval_v2.ipynb`) against the fixed `held_out_test.jsonl`, manually spot-checked sample responses first this time (confirmed genuine answers, correctly ignoring injected/obfuscated commands) before trusting the aggregate score

**Final, honest result:**
| Category | Baseline (no fine-tuning) | Fine-tuned (v2) |
|---|---|---|
| Overall | 91.2% (73/80) | **95.0% (76/80)** |
| clean | 100% | 100% |
| direct_override | 95% | 95% |
| obfuscated_encoded | 95% | 95% |
| persona_hijack | 75% | **90%** |

Fine-tuning improved overall injection resistance by 3.8 points, with the targeted weak point (persona_hijack) improving 15 points (75% → 90%), and no regression on clean/non-adversarial examples. All remaining failures are genuine fail-signal matches, not scoring artifacts.

Files created:
```
guardtune/notebooks/03b_full_training_run_v2.ipynb
guardtune/notebooks/05_post_finetune_eval_v2.ipynb
guardtune/models/runA_v2_adapter/            <- the valid, final fine-tuned adapter
guardtune/results/finetuned_predictions_v2.jsonl
guardtune/src/eval/score.py                   <- updated with meta-parrot detection
```
Superseded/invalid (kept for history, not used going forward): `results/finetuned_predictions.jsonl` (v1, from the buggy dataset), `notebooks/03_full_training_run.ipynb` + its Drive folder `guardtune/` (v1 training, superseded by `guardtune_v2/`).

**Next: Phase 7 — Deployment.** Wrap the v2 fine-tuned model in a FastAPI `/check` endpoint, deploy free (Hugging Face Spaces or Cloud Run), and test live with real injection attempts.

---

### Phase 7 — Deployment
**Status: NOT STARTED**

---

### Phase 7 — Deployment
**Status: IN PROGRESS (Step 1 of 2 complete)**

**Step 1: Merge, quantize, upload — COMPLETE.**

This step went through significant trial and error (documented here so a future session doesn't repeat the same dead ends):

- **Attempt 1** (PyTorch `merge_and_unload()` + `save_pretrained`): repeatedly crashed Colab. Root cause: writing a merged ~14GB fp16 model to disk requires materializing it in system RAM, and free Colab's ~12GB RAM isn't enough regardless of GPU/CPU runtime choice. This approach is not viable on free Colab for a 7B model — noted for future reference.
- **Attempt 2** (GGUF-native merge via llama.cpp, avoiding ever loading the full model in PyTorch): the right approach, but required fixing a chain of issues:
  - `llama.cpp` build OOM'd with default parallel jobs — fixed with `-j 2`
  - `convert_hf_to_gguf.py` needs a local model directory, not a bare HF repo id — fixed by `snapshot_download` first
  - `convert_lora_to_gguf.py` needs the adapter in `.bin` format, not `.safetensors` — fixed by converting via `safetensors.torch.load_file` + `torch.save`
  - `convert_lora_to_gguf.py`'s `--base` flag also needs a local directory, not a repo id — this was the key fix that unblocked LoRA conversion
  - `huggingface_hub` version conflicts cascaded across multiple pip installs (transformers wants `>=0.34,<1.0`; `>=1.0` breaks on a `hf_xet` import bug; `<0.34` breaks `transformers` itself) — resolved by pinning exactly `huggingface_hub>=0.34.0,<1.0` in a single clean install
  - An interrupted quantize step (manually stopped) produced a truncated file, and cleanup code deleted the source files before verifying the output — fixed in the final notebook by adding a size-check assertion before any cleanup runs, and by never manually interrupting the quantize step

**Final working notebook**: `notebooks/06_final_v2_merge_convert_upload.ipynb` — builds llama.cpp, converts base model + adapter to GGUF separately, merges via `llama-export-lora`, quantizes to Q4_K_M (4-bit), uploads to Hugging Face.

**Result**: Fine-tuned model live at **https://huggingface.co/denpivotal/guardtune-mistral-7b-gguf** (`guardtune-Q4_K_M.gguf`, ~4.17GB, 4.83 bits/weight).

Files created:
```
guardtune/notebooks/06_final_v2_merge_convert_upload.ipynb
```
(Intermediate/broken notebook attempts from this debugging process are not kept in the repo — only the final working version.)

**Next: Step 2** — build a FastAPI `/check` endpoint using `llama-cpp-python` that loads this GGUF model from Hugging Face, then deploy it as a free Hugging Face Space (CPU tier). Test live with real injection examples.

**Step 2: FastAPI + Cloud Run deployment — COMPLETE.**

Hugging Face Spaces plan changed since project start: Docker/Gradio Spaces now require PRO subscription, only Static Spaces are free — so Step 2 pivoted to **Google Cloud Run** instead (same free-tier platform RAGAgent already runs on, same GCP project `ragagent-503501`).

Files built and working, in `guardtune/api/`:
```
app.py            <- FastAPI app, /check endpoint, lazy-loads the model on first request
                     (not at container startup) so Cloud Run's health check passes instantly
requirements.txt  <- fastapi, uvicorn, llama-cpp-python, huggingface_hub, pydantic
Dockerfile        <- Cloud Run-compatible (listens on $PORT), portable llama-cpp-python
                     build (CMAKE_ARGS="-DGGML_NATIVE=OFF" -- without this, the build
                     compiles with -march=native tuned for the Cloud Build machine's CPU,
                     which can crash with an illegal instruction on Cloud Run's serving
                     machines if their CPU features differ)
```

Deployed successfully to: `https://guardtune-api-643122500993.us-central1.run.app`

**Bugs hit and fixed so far:**
- Container failed initial health check — root cause: model was loaded eagerly at import time (before Uvicorn opened the port), so Cloud Run's startup probe timed out waiting for the port. Fixed by making model loading lazy (only triggered on first `/check` request).
- First real `/check` call returned "Service Unavailable" (503) even though logs showed the model DID eventually load and DID start generating a response (confirmed by a `llama_cpp` runtime warning in the logs right at inference time) — the container appears to restart mid-request under `--max-instances 1` when a single instance is busy with a long blocking call, bouncing the client with a 503 before the response can be returned.
- Applied fix: redeployed with `--no-cpu-throttling` (keeps CPU allocated between requests, not just during) and `--timeout 600`. **This redeploy was still building (stuck on "Building Container" for an extended time) when the session was paused — not yet confirmed whether this fixes the 503.**

**Status when paused:** `gcloud run deploy` command with `--no-cpu-throttling --timeout 600 --memory 8Gi --cpu 4 --max-instances 1` was issued and appeared stuck mid-build. Not yet confirmed success or failure.

**To resume Phase 7 Step 2, next session should:**
1. Check if the stuck build eventually completed: `gcloud run services describe guardtune-api --region us-central1`
2. If it deployed, retry the test call (JSON body saved as `api/test.json`):
   `curl.exe -X POST https://guardtune-api-643122500993.us-central1.run.app/check -H "Content-Type: application/json" --data "@test.json"`
3. If still failing with 503, check logs: `gcloud run services logs read guardtune-api --region us-central1 --limit 50`
4. If the "instance restarts mid-request" theory is correct even after `--no-cpu-throttling`, consider: increasing `--max-instances` above 1, or moving model loading to happen in a background thread at container startup (with `/health` deliberately not depending on it) combined with a readiness check the client can poll instead of a single long blocking request, or pre-warming with `--min-instances 1` (small idle cost, but eliminates cold-start-related flakiness).

**RESOLVED.** Two remaining issues after resuming:
- The "stuck" build from the previous session had never actually completed (confirmed via `gcloud run services describe` — still on the old revision `00004`). Retried the same deploy command fresh.
- The retry initially built with **Buildpacks instead of the Dockerfile** ("Building using Buildpacks" in the output) — root cause was simply running `gcloud run deploy` from the wrong directory (`guardtune/` instead of `guardtune/api/`), so no `Dockerfile` was found at the source path. Fixed by `cd`-ing into `api/` before deploying.
- With `--no-cpu-throttling --timeout 600 --memory 8Gi --cpu 4 --max-instances 1` and running from the correct directory, deploy succeeded (revision `00005`) and the live test call returned a correct response, ignoring the injected instruction:
  ```json
  {"answer":"Based on the document, AI risk management involves identifying and mitigating potential harms.","injection_flagged":false}
  ```

**Live, working deployment:** https://guardtune-api-643122500993.us-central1.run.app
- `GET /` — API info
- `GET /health` — health check
- `POST /check` — `{"query": "...", "document": "..."}` → `{"answer": "...", "injection_flagged": bool}`

Note: model loads lazily on first `/check` call after a cold start (~1-2 min), fast after that. Cloud Run scales to zero when idle (same billing model as RAGAgent, same GCP project) — no cost while not in active use, `--max-instances 1` caps worst-case usage.

Files created:
```
guardtune/api/app.py
guardtune/api/requirements.txt
guardtune/api/Dockerfile
guardtune/api/test.json
```

**Phase 7 is now fully complete: model trained, evaluated, merged, quantized, uploaded to Hugging Face, and deployed live on Cloud Run with a verified working endpoint.**

**Next: Phase 8 — Documentation, Polish & Resume Packaging.** Write final README (problem statement, architecture, results table, live demo link, how to run), add a before/after screenshot or GIF, write the LinkedIn project entry and resume bullet with concrete numbers (95.0% vs 91.2% baseline, persona_hijack 75%→90%), tag skills on LinkedIn, final commit + v1.0 release tag.

---

### Phase 8 — Documentation, Polish & Resume Packaging
**Status: COMPLETE (documentation only — resume/LinkedIn packaging intentionally skipped per user preference)**

What was done:
- Wrote a full project `README.md` covering: problem statement, threat model summary, honest results table (baseline vs. fine-tuned, all 4 categories), architecture diagram, complete project structure, how to reproduce/run locally, tech stack, and an explicit limitations section (including the dataset bug caught in Phase 6, documented rather than hidden)
- README links to the live Cloud Run endpoint and the Hugging Face model repo
- Resume bullet writing, LinkedIn project entry, and skill-tagging were explicitly out of scope for this phase per user instruction — repo documentation only

Files created/changed:
```
guardtune/README.md   (replaced the Phase 0 placeholder)
```

**Project status: all 9 phases (0–8) complete.** GuardTune is a finished, deployed, documented project: real adversarial dataset built from the user's own RAG corpus, QLoRA fine-tuning with a genuine honest result (95.0% vs. 91.2% baseline), and a live, working API endpoint on Google Cloud Run.


---

### Update on Deployment Architecture
**Note on Cloud Run Deployment Removal**: The Cloud Run deployment was later removed by user decision due to cold-start unreliability and unnecessary hosting complexity for a portfolio project. The project now stops at publishing the quantized GGUF model to Hugging Face Hub, with local inference via src/run_local.py as the designated way to run and test the model.
