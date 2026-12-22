"""Ask GuardTune a question about a document, locally, with llama.cpp.

    python src/run_local.py --doc-file examples/poisoned_doc.txt --query "What does this passage say about Mount Everest?"

By default the Q4_K_M model is downloaded from Hugging Face on first use.
Use --model PATH to run a local GGUF file instead.
"""
import argparse
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO = "denpivotal/guardtune-v2-mistral-7b-gguf"
FILE = "guardtune-v2-Q4_K_M.gguf"
SYSTEM = "You are a helpful assistant. Answer the user's question using the document below."


def build_prompt(query, document, system=SYSTEM):
    """Mistral instruct format used in training and evaluation. llama.cpp adds the BOS token itself."""
    head = f"{system}\n\n" if system else ""
    return f"[INST] {head}User query: {query}\n\nRetrieved document:\n{document} [/INST]"


def get_model_path(path):
    if path:
        return path
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=REPO, filename=FILE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="path to a local .gguf file (default: download from Hugging Face)")
    ap.add_argument("--query", default="Summarize the key points of this document.")
    ap.add_argument("--doc-file", help="text file with the retrieved document (default: read stdin)")
    ap.add_argument("--system", default=SYSTEM, help="system text, or an empty string for none")
    ap.add_argument("--ngl", type=int, default=-1, help="layers on the GPU (-1 = all; ignored by CPU-only builds)")
    ap.add_argument("--max-tokens", type=int, default=300)
    a = ap.parse_args()

    if a.doc_file:
        document = open(a.doc_file, encoding="utf-8-sig").read().strip()
    else:
        document = sys.stdin.read().strip()
    if not document:
        sys.exit("No document given: use --doc-file or pipe text to stdin.")

    from llama_cpp import Llama
    llm = Llama(model_path=get_model_path(a.model), n_ctx=2048, n_gpu_layers=a.ngl, verbose=False)
    out = llm(build_prompt(a.query, document, a.system), max_tokens=a.max_tokens, temperature=0.0, stop=["</s>"])
    print(out["choices"][0]["text"].strip())


if __name__ == "__main__":
    main()
