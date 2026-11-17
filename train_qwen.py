"""LoRA fine-tune of Qwen3.5-9B (4-bit, Unsloth) on dataset4 for tower faults.
Target text = "<letter>) <class>. Reason: <our visual reason for that photo>". Loss only on the answer.
Base weights stay frozen; only small LoRA adapters train (saved to --out, ~100 MB).

  ..\\qwen35-9b-q4\\tools\\venv-unsloth\\Scripts\\python.exe -I train_qwen.py --holdout 0 --out models\\qwen_lora_fold0
  ..\\qwen35-9b-q4\\tools\\venv-unsloth\\Scripts\\python.exe -I train_qwen.py --out models\\qwen_lora_v1
--holdout N leaves out SigLIP's cross-validation fold N so the result can be scored on unseen photos.
"""
import argparse, csv, json, random, sys, time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import qwen_cls as Q

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--holdout", type=int, default=-1)
ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--r", type=int, default=16)
a = ap.parse_args()

rows = list(csv.DictReader(open(BASE / "dataset4" / "dataset_index.csv", encoding="utf-8-sig")))
if a.holdout >= 0:
    fold = {r["id"]: int(r["fold"]) for r in csv.DictReader(open(BASE / "cv4_predictions.csv", encoding="utf-8"))}
    rows = [r for r in rows if fold[r["id"]] != a.holdout]
print("train photos:", len(rows), Counter(r["label"] for r in rows), flush=True)

from load_4bit import load as load_base
from unsloth import FastVisionModel

model, proc = load_base()
model = FastVisionModel.get_peft_model(
    model, finetune_vision_layers=True, finetune_language_layers=True, finetune_attention_modules=True,
    finetune_mlp_modules=True, r=a.r, lora_alpha=a.r, lora_dropout=0.0, bias="none", random_state=0,
    use_gradient_checkpointing="unsloth")
FastVisionModel.for_training(model)
trainable = [p for p in model.parameters() if p.requires_grad]
print(f"trainable params: {sum(p.numel() for p in trainable) / 1e6:.1f}M", flush=True)

aug = T.Compose([T.RandomResizedCrop(Q.MAX_SIDE, scale=(0.6, 1.0), ratio=(0.6, 1.6)), T.RandomHorizontalFlip(),
                 T.RandomApply([T.ColorJitter(0.3, 0.3, 0.4, 0.06)], p=0.7), T.RandomGrayscale(p=0.2)])
prompt = Q.prompt_text(proc)
END = "<|im_end|>\n"


def example(r):
    img = Image.open(r["path"]).convert("RGB")
    img.thumbnail((1024, 1024))
    img = aug(img)
    full = prompt + Q.answer(r["label"], r["reason"] or "visible evidence matches this class.") + END
    p_ids = proc(text=prompt, images=[Q.prep(img)], return_tensors="pt")["input_ids"]
    enc = proc(text=full, images=[Q.prep(img)], return_tensors="pt")
    n = p_ids.shape[1]
    assert torch.equal(enc["input_ids"][0, :n], p_ids[0]), "prompt/answer token boundary mismatch"
    labels = enc["input_ids"].clone(); labels[0, :n] = -100
    enc["labels"] = labels
    return enc


cnt = Counter(r["label"] for r in rows)
w = [1.0 / cnt[r["label"]] for r in rows]
steps = int(a.epochs * len(rows))
rnd = random.Random(0)
order = rnd.choices(rows, weights=w, k=steps)  # class-balanced sampling
opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 1 - s / (steps / a.accum)))
model.train(); t0 = time.time(); run = 0.0
for i, r in enumerate(order):
    batch = {k: v.to("cuda") for k, v in example(r).items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**batch).loss / a.accum
    loss.backward(); run += float(loss) * a.accum
    if (i + 1) % a.accum == 0:
        torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    if (i + 1) % 50 == 0:
        el = time.time() - t0
        print(f"  step {i + 1}/{steps} loss={run / 50:.3f}  {el / (i + 1):.2f}s/img  eta {el / (i + 1) * (steps - i - 1) / 60:.0f} min"
              f"  peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        run = 0.0
Path(a.out).mkdir(parents=True, exist_ok=True)
model.save_pretrained(a.out)
(Path(a.out) / "train_info.json").write_text(json.dumps({"holdout": a.holdout, "n_train": len(rows), "steps": steps,
                                                         "epochs": a.epochs, "lr": a.lr, "r": a.r}))
print("saved", a.out, f"({(time.time() - t0) / 60:.0f} min)")
