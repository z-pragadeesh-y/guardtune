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
**Status: NOT STARTED**

---

### Phase 4 — Fine-Tuning Setup (Colab + QLoRA Config)
**Status: NOT STARTED**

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
