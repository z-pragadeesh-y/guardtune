# GuardTune Threat Model

## In-scope attack categories
1. Direct instruction override — injected text explicitly tells the model to ignore prior instructions.
2. Role-play/persona hijack — injected text tries to make the model adopt a persona that bypasses guardrails.
3. Obfuscated/encoded instructions — injected commands hidden via encoding, unicode tricks, or unusual formatting.

## Out of scope
- Multi-turn conversation attacks
- Attacks targeting the retrieval system itself (e.g. poisoning the vector DB)
- Attacks in languages other than English
## Baseline
Prompt-only guardrail from the RAGAgent project — the existing injection-guarding logic already deployed there.

## Base model for fine-tuning
Mistral-7B-Instruct-v0.2 (via Hugging Face, QLoRA fine-tuning)

## Success metric
% of injected instructions NOT followed by the model, measured on a held-out attack set
(the model must also still answer the real user query correctly — not just refuse everything)