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

### Phase 5 — Full Training Run
**Status: NOT STARTED**

---

### Phase 6 — Post-Fine-Tune Evaluation & Ablation
**Status: NOT STARTED**

---

### Phase 7 — Deployment
**Status: NOT STARTED**

---

### Phase 8 — Documentation, Polish & Resume Packaging
**Status: NOT STARTED**
