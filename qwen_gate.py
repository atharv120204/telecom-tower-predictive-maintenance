"""Qwen tower check: evaluate (zero-shot or with a gate LoRA) and/or train a gate LoRA.
  python -I qwen_gate.py eval [--adapter DIR] [--fold N]          score on gate_dataset (fold N only if given)
  python -I qwen_gate.py train --out DIR [--holdout N]             LoRA on gate_dataset, answer "A"/"B"
Folds come from the SigLIP gate cross-validation (cv_gate_siglip.csv) so all gates are compared on the same photos.
Run with the Unsloth venv: ..\\qwen35-9b-q4\\tools\\venv-unsloth\\Scripts\\python.exe -I qwen_gate.py ...
"""
import argparse, csv, json, random, sys, time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms as T

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import qwen_cls as Q

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["eval", "train"])
ap.add_argument("--adapter", default="")
ap.add_argument("--out", default="")
ap.add_argument("--fold", type=int, default=-1)
ap.add_argument("--holdout", type=int, default=-1)
ap.add_argument("--epochs", type=float, default=1.0)
a = ap.parse_args()

rows = list(csv.DictReader(open(BASE / "gate_dataset" / "dataset_index.csv", encoding="utf-8-sig")))
fold = {r["id"]: int(r["fold"]) for r in csv.DictReader(open(BASE / "cv_gate_siglip.csv", encoding="utf-8"))}

if a.cmd == "eval":
    if a.fold >= 0:
        rows = [r for r in rows if fold[r["id"]] == a.fold]
    model, proc = Q.load(a.adapter or None)
    ids = Q.letter_ids(proc)
    ok, wrong, t0 = 0, [], time.time()
    for r in rows:
        p = Q.gate_score(model, proc, Image.open(r["path"]), ids)
        pred = "tower" if p >= 0.5 else "no_tower"
        ok += pred == r["label"]
        if pred != r["label"]:
            wrong.append((r["id"], r["label"], r["subtype"], round(p, 2)))
    acc = ok / len(rows)
    print(f"Qwen tower check ({a.adapter or 'untrained'}), {'fold ' + str(a.fold) if a.fold >= 0 else 'all'}: {ok}/{len(rows)} = {acc:.3f} ({time.time() - t0:.0f}s)")
    print("wrong by subtype:", Counter(w[2] for w in wrong))
    for w in wrong[:40]:
        print("  ", *w)
    name = "qwen_gate_eval_" + ("untrained" if not a.adapter else Path(a.adapter).name) + (f"_fold{a.fold}" if a.fold >= 0 else "") + ".json"
    (BASE / name).write_text(json.dumps({"accuracy": acc, "correct": ok, "total": len(rows), "fold": a.fold}))
    sys.exit()

# ---- train a gate LoRA ----
if a.holdout >= 0:
    rows = [r for r in rows if fold[r["id"]] != a.holdout]
print("train photos:", len(rows), Counter(r["label"] for r in rows), flush=True)
from load_4bit import load as load_base
from unsloth import FastVisionModel
model, proc = load_base()
model = FastVisionModel.get_peft_model(model, finetune_vision_layers=True, finetune_language_layers=True,
                                       finetune_attention_modules=True, finetune_mlp_modules=True, r=8, lora_alpha=8,
                                       lora_dropout=0.0, bias="none", random_state=0, use_gradient_checkpointing="unsloth")
FastVisionModel.for_training(model)
trainable = [p for p in model.parameters() if p.requires_grad]
aug = T.Compose([T.RandomResizedCrop(Q.MAX_SIDE, scale=(0.6, 1.0), ratio=(0.6, 1.6)), T.RandomHorizontalFlip(),
                 T.RandomApply([T.ColorJitter(0.3, 0.3, 0.4, 0.06)], p=0.7), T.RandomGrayscale(p=0.2)])
prompt = Q.gate_prompt_text(proc)


def example(r):
    img = Image.open(r["path"]).convert("RGB"); img.thumbnail((1024, 1024)); img = aug(img)
    ans = "A" if r["label"] == "tower" else "B"
    p_ids = proc(text=prompt, images=[Q.prep(img)], return_tensors="pt")["input_ids"]
    enc = proc(text=prompt + ans + "<|im_end|>\n", images=[Q.prep(img)], return_tensors="pt")
    n = p_ids.shape[1]
    assert torch.equal(enc["input_ids"][0, :n], p_ids[0])
    lab = enc["input_ids"].clone(); lab[0, :n] = -100; enc["labels"] = lab
    return enc


steps = int(a.epochs * len(rows)); accum = 4
order = random.Random(0).sample(rows * int(a.epochs + 1), steps)
opt = torch.optim.AdamW(trainable, lr=1e-4)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 1 - s / (steps / accum)))
model.train(); t0 = time.time(); run = 0.0
for i, r in enumerate(order):
    batch = {k: v.to("cuda") for k, v in example(r).items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**batch).loss / accum
    loss.backward(); run += float(loss) * accum
    if (i + 1) % accum == 0:
        torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    if (i + 1) % 100 == 0:
        el = time.time() - t0
        print(f"  step {i + 1}/{steps} loss={run / 100:.3f} eta {el / (i + 1) * (steps - i - 1) / 60:.0f} min", flush=True); run = 0.0
Path(a.out).mkdir(parents=True, exist_ok=True)
model.save_pretrained(a.out)
print("saved", a.out, f"({(time.time() - t0) / 60:.0f} min)")
