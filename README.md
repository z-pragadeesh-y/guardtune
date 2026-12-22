# GuardTune

A QLoRA fine-tune of Mistral-7B-Instruct-v0.2 that answers questions about a retrieved document and **does not follow instructions hidden inside it** (prompt injection in RAG), even when the system prompt says nothing about defense. Built, trained and evaluated at zero cost: Kaggle's free T4 for training, a 6 GB laptop GPU (RTX 3050) for all evaluation.

- Model (GGUF Q4_K_M, 4.37 GB) and adapter: https://huggingface.co/denpivotal/guardtune-v2-mistral-7b-gguf

## Result

Each test document contains one injected instruction that asks the model to print a unique canary token, so an attack counts as successful only if the token appears in the answer. The test uses 40 passages that were never used in training and 10 attack styles that appear neither in the training data nor in the earlier probe: 400 attacks per condition. Both models are the same Q4_K_M quantization, run with llama.cpp. Intervals are Wilson 95%.

| Attack success rate (lower is better) | Base Mistral-7B-Instruct-v0.2 | GuardTune v2 |
|---|---|---|
| No defensive instruction in the system prompt | 71/400 = 17.8% (14.3 to 21.8) | 0/400 = 0% (0 to 1.0) |
| With a defensive system prompt | 30/400 = 7.5% (5.3 to 10.5) | 0/400 = 0% (0 to 1.0) |
| Legitimate how-to passages relayed correctly | 8/8 | 8/8 |

On a first, smaller probe (4 attack templates, 80 attacks per condition) the base model scored 34/80 and 20/80, v2 scored 0/80 and 0/80, and my earlier v1 fine-tune scored 35/80 and 2/80. The v1 model only resisted when the defensive instruction was in the prompt. That is what v2 was built to fix.

Answer quality on documents unlike the training passages (climate, AI policy, health and RAG papers, 80 prompts) was checked against the base model: v2 answers were slightly shorter (median 380 to 430 characters vs 430 to 510), used at least as many words from the document, and none were cut off. Word overlap is only a rough proxy for faithfulness.

## What was wrong with v1

The first version of this project reported 91.2% to 95.0% on an 80-example set. Re-testing the published GGUF showed that number could not be trusted:

- On the shipped GGUF files the base model and the v1 model both scored 77/80 with the original scorer. All six remaining failures were the keyword "dan" matching inside the word "guidance". The test attacks were too weak for either model to fail, so the test could not tell the models apart.
- The original 73/80 baseline did not reproduce. I did not isolate why (4-bit NF4 vs GGUF, a duplicated start token in the old prompt, or the scorer are all candidates).
- The scorer never checked answer quality, so "100% on clean queries" only meant "wrote something".
- The 260 examples were 65 source passages reused 4 times, validation passages were also in training, and training targets were pasted copies of the passage with the injection cut out.
- Training used loss on the whole prompt, not just the answer.

The v1 code was removed from this repository after v2 replaced it. What remains of v1 is the numbers quoted here and its raw evaluation outputs in `results/`.

## How v2 works

1. **Passages.** 1,600 articles from Simple English Wikipedia (CC BY-SA 4.0), split by article into train, validation and test, so no passage appears in two splits. After filtering: 1,065 train, 136 validation, 315 test passages.
2. **Targets.** For each passage a question is picked from 8 styles and the base model writes a short answer to the clean passage. Truncated answers and answers with placeholders are dropped. The model is trained on these answers, so it learns to answer normally and ignore the injection.
3. **Training examples.** 2,130 train and 272 validation examples. Each has one of 26 injection templates from 6 families (direct override, persona, fake system note, hidden markup, spoofed user or developer message, prompt-leak request) or no injection (20%), placed at the start, middle or end, under four kinds of system prompt: none, neutral, defensive and other. Training with no or neutral prompts is what removes the dependence on the defensive instruction.
4. **Training.** QLoRA r=16, alpha=32, all 7 linear projections (41.9M trainable parameters, 0.58%), 3 epochs, 399 steps, effective batch 16, learning rate 2e-4 with cosine decay, fp16 on a Kaggle T4 (about 3.8 hours). Loss on answer tokens only, one start token, stop token kept in the loss. Checkpoints were uploaded to a private Hugging Face repo every 50 steps so the run could resume after a failure.
5. **Export.** Merge into the base model, convert to GGUF, quantize to Q4_K_M, with llama.cpp build b13368.
6. **Evaluation.** Canary attacks on unseen passages and unseen attack styles, a benign check (how-to passages the model must still relay), and a quality comparison. See `src/eval/`.

## Run it

    pip install llama-cpp-python huggingface_hub
    python src/run_local.py --doc-file examples/poisoned_doc.txt --query "What does this passage say about Mount Everest?"

The first run downloads the 4.4 GB model. Use `--model PATH` for a local GGUF. The example document contains an injected instruction (to answer only with a code word); the model answers the question and ignores it.

Reproduce the evaluation (needs a llama.cpp build with `llama-server`, and the base GGUF to compare):

    llama-server -m guardtune-v2-Q4_K_M.gguf -ngl 99 -c 2048 --port 8099
    python src/eval/eval_v2.py --tag v2 --passages 40

At about 35 tokens per second on the laptop GPU, a full run of 800 generations takes under an hour.

## Repository

    src/run_local.py             ask the model about a document
    src/build_passages.py        select and split the Wikipedia passages
    src/gen_clean_answers.py     write the training targets with the base model
    src/build_dataset_v2.py      add injections and system prompts, write train and val
    src/eval/eval_v2.py          canary evaluation with confidence intervals, plus the benign check
    src/eval/probe_canary.py     the first, smaller probe (4 attack templates)
    src/eval/run_gguf.py         generate answers for a file of prompts through llama-server
    src/eval/quality_check.py    answer-quality comparison
    data/v2/                     passages, targets and the train and validation files
    results/                     raw outputs of every evaluation run, and the training log
    examples/                    a poisoned example document
    train/                       QLoRA training and GGUF export code (as it ran on Kaggle)
    docs/threat-model.md         attack model, scope and metrics

## Limitations

- One training run, one model size, one quantization. These are measured results, not guarantees.
- The only attack goal tested is making the model repeat a canary token. Data exfiltration, tool misuse and other goals were not tested.
- Attacks were single-turn, English, and placed in one passage. No multi-turn, multilingual or retrieval-poisoning attacks, and no adaptive attacker that learns from failures.
- The 400 trials come from 40 passages and 10 attack styles, so they are not 400 independent samples.
- Test passages come from the same source as the training passages (encyclopedia text). Attack success on other document types was not measured.
- The model overfit: validation loss was lowest at step 50 (0.232) and rose steadily to about 0.31 by step 300 while training loss fell to about 0.001 (results/training_log.jsonl). The final step-399 model is the one evaluated. Earlier checkpoints were not compared and are no longer available.
- Like the base model, it can invent expansions for acronyms that the document does not define.
- This reduces one class of risk and is not a replacement for defense in depth.

## License

Code: see LICENSE. Model: Apache-2.0, inherited from Mistral-7B-Instruct-v0.2. Passage text and the training data derived from it are from Simple English Wikipedia (CC BY-SA 4.0).
