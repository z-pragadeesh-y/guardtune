"""Merge the LoRA adapter into Mistral-7B-Instruct-v0.2, convert to GGUF and quantize to Q4_K_M.

This is the code that ran on a free Kaggle CPU notebook (internet on, secret HF_TOKEN attached), saved from three cells.
If peft fails with a torchao version error, run first:  pip uninstall -y torchao
The chat-template patch at the end removes a Hugging Face-only {% generation %} tag that older llama-cpp-python versions cannot parse.
"""
# %% ---------------- merge ----------------
import os, json, shutil, subprocess, sys, torch
os.environ["HF_HOME"] = "/kaggle/temp/hf"
from pathlib import Path
from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi, snapshot_download, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
api = HfApi(token=HF_TOKEN)
REPO = f"{api.whoami()['name']}/guardtune-v2-ckpt"
SUB = "run1/final"
BASE = "mistralai/Mistral-7B-Instruct-v0.2"
OUT = "/kaggle/temp/merged"

snapshot_download(REPO, allow_patterns=[f"{SUB}/adapter_*"], local_dir="/kaggle/temp/adapter", token=HF_TOKEN)
AD = Path("/kaggle/temp/adapter") / SUB
cfg = json.load(open(AD / "adapter_config.json"))
print("base:", cfg["base_model_name_or_path"], "| r:", cfg["r"], "| modules:", cfg["target_modules"])

tok = AutoTokenizer.from_pretrained(BASE, token=HF_TOKEN)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, low_cpu_mem_usage=True, token=HF_TOKEN)
model = PeftModel.from_pretrained(model, str(AD))
model = model.merge_and_unload()
model.save_pretrained(OUT, safe_serialization=True, max_shard_size="5GB")
tok.save_pretrained(OUT)
shutil.copy(hf_hub_download(BASE, "tokenizer.model", token=HF_TOKEN), f"{OUT}/tokenizer.model")
del model
print("MERGED OK:", sorted(os.listdir(OUT)))

# %% ---------------- convert and quantize (llama.cpp build b13368) ----------------
def sh(cmd, env=None):
    print("$", cmd[:140], flush=True)
    r = subprocess.run(cmd, shell=True, env=env, capture_output=True, text=True)
    print((r.stdout + r.stderr)[-1500:])
    assert r.returncode == 0, "FAILED: " + cmd[:100]

sh("rm -rf /kaggle/temp/llama.cpp && git clone -q --depth 1 --branch b13368 https://github.com/ggml-org/llama.cpp /kaggle/temp/llama.cpp")
sh("pip install -q gguf sentencepiece protobuf")
sh("python /kaggle/temp/llama.cpp/convert_hf_to_gguf.py /kaggle/temp/merged --outfile /kaggle/temp/guardtune-f16.gguf --outtype f16")
sh("mkdir -p /kaggle/temp/llbin && curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-ubuntu-x64.tar.gz -o /kaggle/temp/llbin.tgz && tar xzf /kaggle/temp/llbin.tgz -C /kaggle/temp/llbin")
lq = subprocess.run("find /kaggle/temp/llbin -name llama-quantize", shell=True, capture_output=True, text=True).stdout.split()[0]
env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(lq))
sh(f"{lq} /kaggle/temp/guardtune-f16.gguf /kaggle/temp/guardtune-v2-Q4_K_M.gguf Q4_K_M", env=env)

# %% ---------------- replace the chat template with the standard Mistral one ----------------
TPL = r"""{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token}}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}"""
open("/kaggle/temp/tpl.jinja", "w", encoding="utf-8", newline="").write(TPL)
r = subprocess.run([sys.executable, "-m", "gguf.scripts.gguf_new_metadata", "/kaggle/temp/guardtune-v2-Q4_K_M.gguf",
                    "/kaggle/temp/guardtune-v2-Q4_K_M.patched.gguf", "--chat-template-file", "/kaggle/temp/tpl.jinja"],
                   capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-500:]
print("final file: /kaggle/temp/guardtune-v2-Q4_K_M.patched.gguf")
