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
**Status: NOT STARTED**

---

### Phase 2 — Dataset Design & Collection
**Status: NOT STARTED**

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
