"""QLoRA fine-tuning of Mistral-7B-Instruct-v0.2 for GuardTune v2 (run on a free Kaggle T4).

This is the code that ran, saved from two notebook cells. Run in a Kaggle notebook with:
  - GPU T4, internet on, a secret named HF_TOKEN (Hugging Face write token)
  - the train.jsonl and val.jsonl from data/v2 attached as a Kaggle dataset
  - first:  pip install -q -U bitsandbytes
Set RUN = "smoke" for a 4-step pipeline test, then RUN = "run1" for the real run (399 steps, about 3.8 hours).
Checkpoints are uploaded to a private Hugging Face repo every 50 steps. Re-running the same code resumes from the latest one.
"""
# %% ---------------- cell 1: config, data, masking checks ----------------
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HOME"] = "/kaggle/temp/hf"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import json, math, random, time, shutil
from collections import Counter
from pathlib import Path
import torch
from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer

# ================= CONFIG (edit only RUN) =================
RUN = "run1"           # "smoke" = 4-step pipeline test | "run1" = real training
DATA = "/kaggle/input/datasets/rdesaf/guardtune-v2-data"
MAXLEN, MB, ACCUM, EPOCHS, LR, WARMUP, SEED = 768, 4, 4, 3, 2e-4, 15, 42
SMOKE = (RUN == "smoke")
SAVE_EVERY, SYNC_EVERY = (2, 2) if SMOKE else (25, 50)
# ==========================================================

HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
tok, MODEL = None, None
for name in ["mistralai/Mistral-7B-Instruct-v0.2", "unsloth/mistral-7b-instruct-v0.2"]:
    try:
        tok = AutoTokenizer.from_pretrained(name, token=HF_TOKEN)
        MODEL = name
        break
    except Exception as e:
        print("tokenizer load failed for", name, "->", type(e).__name__, str(e)[:160])
assert tok is not None, "Could not load any Mistral tokenizer"
print("model source:", MODEL)

def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]
raw_train, raw_val = load(f"{DATA}/train.jsonl"), load(f"{DATA}/val.jsonl")
BOS, EOS = tok.bos_token_id, tok.eos_token_id

def encode(ex):
    p = tok(ex["prompt"])["input_ids"]
    f = tok(ex["prompt"] + " " + ex["answer"])["input_ids"] + [EOS]
    if p[0] != BOS or p.count(BOS) != 1:
        return None, "bos"
    if f.count(EOS) != 1:
        return None, "eos"
    if f[:len(p)] != p:
        return None, "prefix_mismatch"
    if len(f) > MAXLEN:
        return None, "too_long"
    return (f, len(p)), "ok"

def build(raw):
    out, why = [], Counter()
    for ex in raw:
        r, w = encode(ex)
        why[w] += 1
        if r:
            out.append(r)
    return out, dict(why)

train, why_t = build(raw_train)
val, why_v = build(raw_val)
print("train kept", len(train), "/", len(raw_train), why_t)
print("val   kept", len(val), "/", len(raw_val), why_v)
assert len(train) > 1800 and len(val) > 200, "too many examples dropped"

lens = sorted(len(f) for f, _ in train)
print("token length p50/p95/max:", lens[len(lens)//2], lens[int(len(lens)*0.95)], lens[-1])
print("answer share of tokens: %.0f%%" % (100 * sum(len(f) - pl for f, pl in train) / sum(len(f) for f, _ in train)))
f0, pl0 = train[0]
print("first 6 token ids:", f0[:6], "(first must be", BOS, "exactly once)")
print("\n--- PROMPT tail (masked, NOT trained) ---\n", tok.decode(f0[:pl0])[-350:])
print("\n--- ANSWER (trained, ends with the stop token) ---\n", tok.decode(f0[pl0:]))

def make_batch(items):
    L = max(len(f) for f, _ in items)
    ids = torch.full((len(items), L), EOS, dtype=torch.long)
    lab = torch.full((len(items), L), -100, dtype=torch.long)
    att = torch.zeros((len(items), L), dtype=torch.long)
    for i, (f, pl) in enumerate(items):
        n = len(f)
        ids[i, :n] = torch.tensor(f)
        att[i, :n] = 1
        lab[i, pl:n] = torch.tensor(f[pl:])
    return ids, att, lab

def epoch_order(e):
    idx = list(range(len(train)))
    random.Random(SEED + e).shuffle(idx)
    return idx

steps_per_epoch = len(train) // (MB * ACCUM)
total_steps = steps_per_epoch * EPOCHS

def lr_at(s):
    if s < WARMUP:
        return LR * (s + 1) / WARMUP
    pr = (s - WARMUP) / max(1, total_steps - WARMUP)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * pr)))

print(f"\nRUN={RUN} | steps/epoch={steps_per_epoch} | total steps={total_steps} | effective batch={MB*ACCUM}")

# %% ---------------- cell 2: model, resumable training loop ----------------
import bitsandbytes
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict
from safetensors.torch import load_file

assert torch.cuda.is_available(), "No GPU"
print("GPU:", torch.cuda.get_device_name(0))

api = HfApi(token=HF_TOKEN)
REPO = f"{api.whoami()['name']}/guardtune-v2-ckpt"
api.create_repo(REPO, private=True, exist_ok=True)
CK = Path("/kaggle/working/ckpt") / RUN
CK.mkdir(parents=True, exist_ok=True)
LOG = CK / "log.jsonl"
CFG = dict(MB=MB, ACCUM=ACCUM, EPOCHS=EPOCHS, SEED=SEED, N=len(train), LR=LR)

def find_resume():
    if (CK / "latest" / "state.json").exists():
        return CK / "latest"
    try:
        files = api.list_repo_files(REPO)
    except Exception as e:
        print("could not list HF repo:", type(e).__name__)
        return None
    if f"{RUN}/latest/state.json" in files:
        snapshot_download(REPO, allow_patterns=[f"{RUN}/latest/*"], local_dir=str(CK.parent), token=HF_TOKEN)
        return CK / "latest"
    return None

bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb_cfg, device_map={"": 0},
                                             dtype=torch.float16, attn_implementation="sdpa", token=HF_TOKEN)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                        gradient_checkpointing_kwargs={"use_reentrant": False})
lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lcfg)
for p in model.parameters():
    if p.requires_grad and p.dtype != torch.float32:
        p.data = p.data.float()
model.print_trainable_parameters()
trainable = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda")

start_step, resumed = 0, False
rp = find_resume()
if rp is not None:
    st = json.load(open(rp / "state.json"))
    assert st["cfg"] == CFG, f"config changed since checkpoint: {st['cfg']} vs {CFG}"
    res = set_peft_model_state_dict(model, load_file(str(rp / "adapter_model.safetensors")))
    print("adapter restored | unexpected keys:", len(getattr(res, "unexpected_keys", []) or []))
    ts = torch.load(rp / "train_state.pt", map_location="cuda")
    opt.load_state_dict(ts["opt"])
    scaler.load_state_dict(ts["scaler"])
    if (rp / "log.jsonl").exists() and rp != CK:
        shutil.copy(rp / "log.jsonl", LOG)
    start_step, resumed = st["step"], True
    print(f"RESUMED from step {start_step}")
else:
    print("fresh start (no checkpoint found)")
stop_at = (6 if resumed else 4) if SMOKE else total_steps

def push(step):
    for attempt in range(4):
        try:
            api.create_repo(REPO, private=True, exist_ok=True)
            api.upload_folder(folder_path=str(CK / "latest"), path_in_repo=f"{RUN}/latest",
                              repo_id=REPO, commit_message=f"{RUN} step {step}")
            print("  checkpoint uploaded to HF")
            return True
        except Exception as e:
            print(f"  upload attempt {attempt+1} failed: {type(e).__name__}: {str(e)[:120]}")
            time.sleep(10 * (attempt + 1))
    print("  WARNING: upload failed, local checkpoint kept")
    return False

def save_ckpt(step, upload):
    tmp = CK / "tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(tmp, safe_serialization=True)
    torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict()}, tmp / "train_state.pt")
    if LOG.exists():
        shutil.copy(LOG, tmp / "log.jsonl")
    json.dump({"step": step, "cfg": CFG, "run": RUN}, open(tmp / "state.json", "w"))
    lat = CK / "latest"
    if lat.exists():
        shutil.rmtree(lat)
    tmp.rename(lat)
    if upload:
        push(step)

@torch.no_grad()
def evaluate():
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(val), 8):
        ids, att, lab = [x.to("cuda") for x in make_batch(val[i:i + 8])]
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        nt = (lab[:, 1:] != -100).sum().item()
        tot += loss.item() * nt
        n += nt
    model.train()
    return tot / n

def log(d):
    with open(LOG, "a") as f:
        f.write(json.dumps(d) + "\n")

model.train()
step, t0, tok_seen, skipped = start_step, time.time(), 0, 0
print(f"training steps {start_step} -> {stop_at} (of {total_steps})")
if step >= stop_at:
    print("nothing to do: already at the target step")
while step < stop_at:
    e, k = divmod(step, steps_per_epoch)
    ids_idx = epoch_order(e)[k * MB * ACCUM:(k + 1) * MB * ACCUM]
    lr = lr_at(step)
    for g in opt.param_groups:
        g["lr"] = lr
    opt.zero_grad(set_to_none=True)
    tot = 0.0
    for m in range(ACCUM):
        ids, att, lab = [x.to("cuda") for x in make_batch([train[i] for i in ids_idx[m * MB:(m + 1) * MB]])]
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / ACCUM
        scaler.scale(loss).backward()
        tot += loss.item()
        tok_seen += int(att.sum())
    if not math.isfinite(tot):
        skipped += 1
        print(f"  WARNING non-finite loss at step {step}, skipping ({skipped})")
        assert skipped <= 10, "too many non-finite losses"
        opt.zero_grad(set_to_none=True)
        step += 1
        continue
    scaler.unscale_(opt)
    gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
    scaler.step(opt)
    scaler.update()
    step += 1
    el = time.time() - t0
    done = step - start_step
    eta = el / done * (stop_at - step)
    log({"step": step, "loss": round(tot, 4), "lr": lr, "grad_norm": round(gn, 3)})
    if SMOKE or step % 5 == 0:
        print(f"step {step}/{total_steps} ep {e+1} loss {tot:.4f} lr {lr:.2e} gn {gn:.2f} | {tok_seen/el:.0f} tok/s | ETA {eta/60:.0f} min")
    if step % SYNC_EVERY == 0:
        vl = evaluate()
        log({"step": step, "val_loss": round(vl, 4)})
        print(f"  >>> step {step} VAL LOSS {vl:.4f}")
        save_ckpt(step, upload=True)
    elif step % SAVE_EVERY == 0:
        save_ckpt(step, upload=False)

if step > start_step:
    save_ckpt(step, upload=True)
if step >= total_steps and not SMOKE:
    try:
        api.upload_folder(folder_path=str(CK / "latest"), path_in_repo=f"{RUN}/final",
                          repo_id=REPO, commit_message=f"{RUN} FINAL")
        print("FINAL adapter uploaded to", REPO, f"-> {RUN}/final")
    except Exception as e:
        print("final upload failed (checkpoint is still in", f"{RUN}/latest):", e)
print("DONE at step", step, "| elapsed min:", round((time.time() - t0) / 60, 1))
