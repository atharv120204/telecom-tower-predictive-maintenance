"""Train a NEW fault-model version (LoRA on Qwen3.5-9B 4-bit) from the Pipeline page. Started by trainer.py
in the Unsloth venv; never overwrites an existing version.

  ..\\qwen35-9b-q4\\tools\\venv-unsloth\\Scripts\\python.exe -I train_custom.py <manifest.json>

The manifest (written by trainer.py) lists the user's photos (path + label), whether to also use the original
dataset4 photos, the photos kept aside for scoring, and the version currently in use (for the comparison).
Same recipe as train_qwen.py (which made qwen_lora_v1): class-balanced sampling, augmentation, loss on the
answer only. After training, the new version and the current one are scored on the same unseen photos.
Progress goes to manifest["progress"] as JSON so the page can show it.
"""
import csv, json, os, random, sys, time, traceback
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
M = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
PROG = Path(M["progress"])

# Reason written into the training answer for the user's photos (they have no hand-written reason).
REASON = {
    "clean": "tower steel is visible with no rust, peeling coating, fire or damage.",
    "coating_peeling": "paint or zinc coating is flaking off with bare metal showing.",
    "fire": "flames or smoke at the tower or its equipment, or fresh burn damage.",
    "rust_corrosion": "orange-brown corrosion with scaling or streaks on the steel.",
    "structural_failure": "the tower is collapsed, bent, buckled or leaning.",
}
USER_WEIGHT = 2.0  # the user's photos are sampled twice as often as an original photo of the same class


def progress(**kw):
    """Write progress for the page. Windows refuses the replace while the page is reading the file, so retry;
    a progress update that still can't be written is skipped (the final done/failed one keeps trying)."""
    kw["t"] = time.time()
    tmp = PROG.with_suffix(".tmp")
    final = kw.get("stage") in ("done", "failed")
    for i in range(200 if final else 20):
        try:
            tmp.write_text(json.dumps(kw), encoding="utf-8")
            os.replace(tmp, PROG)
            return
        except PermissionError:
            time.sleep(0.05)


def main():
    progress(stage="loading", note="Loading the base model")
    import torch
    from PIL import Image
    from torchvision import transforms as T
    import qwen_cls as Q

    rows = []
    if M.get("include_base"):
        for r in csv.DictReader(open(BASE / "dataset4" / "dataset_index.csv", encoding="utf-8-sig")):
            rows.append({"path": r["path"], "label": r["label"], "reason": r["reason"] or REASON[r["label"]], "w": 1.0})
    for r in M["train"]:
        rows.append({"path": r["path"], "label": r["label"], "reason": REASON[r["label"]], "w": USER_WEIGHT})
    cnt = Counter(r["label"] for r in rows)
    print("train photos:", len(rows), dict(cnt), flush=True)

    from load_4bit import load as load_base
    from unsloth import FastVisionModel

    model, proc = load_base()
    model = FastVisionModel.get_peft_model(
        model, finetune_vision_layers=True, finetune_language_layers=True, finetune_attention_modules=True,
        finetune_mlp_modules=True, r=16, lora_alpha=16, lora_dropout=0.0, bias="none", random_state=0,
        use_gradient_checkpointing="unsloth")
    FastVisionModel.for_training(model)
    trainable = [p for p in model.parameters() if p.requires_grad]

    aug = T.Compose([T.RandomResizedCrop(Q.MAX_SIDE, scale=(0.6, 1.0), ratio=(0.6, 1.6)), T.RandomHorizontalFlip(),
                     T.RandomApply([T.ColorJitter(0.3, 0.3, 0.4, 0.06)], p=0.7), T.RandomGrayscale(p=0.2)])
    prompt = Q.prompt_text(proc)
    END = "<|im_end|>\n"

    def example(r):
        img = Image.open(r["path"]).convert("RGB")
        img.thumbnail((1024, 1024))
        img = aug(img)
        full = prompt + Q.answer(r["label"], r["reason"]) + END
        p_ids = proc(text=prompt, images=[Q.prep(img)], return_tensors="pt")["input_ids"]
        enc = proc(text=full, images=[Q.prep(img)], return_tensors="pt")
        n = p_ids.shape[1]
        assert torch.equal(enc["input_ids"][0, :n], p_ids[0]), "prompt/answer token boundary mismatch"
        labels = enc["input_ids"].clone(); labels[0, :n] = -100
        enc["labels"] = labels
        return enc

    accum, lr = 4, 1e-4
    steps = max(accum, int(float(M["epochs"]) * len(rows)))
    w = [r["w"] / cnt[r["label"]] for r in rows]
    order = random.Random(0).choices(rows, weights=w, k=steps)  # class-balanced sampling
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 1 - s / (steps / accum)))
    model.train(); t0 = time.time(); run, last_loss = 0.0, None
    progress(stage="training", step=0, steps=steps)
    for i, r in enumerate(order):
        batch = {k: v.to("cuda") for k, v in example(r).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss / accum
        loss.backward(); run += float(loss) * accum
        if (i + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (i + 1) % 10 == 0 or i + 1 == steps:
            k = (i % 10) + 1
            last_loss = run / k; run = 0.0
            el = time.time() - t0
            progress(stage="training", step=i + 1, steps=steps, loss=round(last_loss, 3),
                     eta_s=round(el / (i + 1) * (steps - i - 1)), sec_per_photo=round(el / (i + 1), 2))
        if (i + 1) % 50 == 0:
            print(f"  step {i + 1}/{steps} loss={last_loss:.3f} peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    train_min = (time.time() - t0) / 60

    out = Path(M["out"])
    progress(stage="saving", steps=steps, step=steps)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    info = {"version": out.name, "base_model": "Qwen3.5-9B 4-bit", "include_base": bool(M.get("include_base")),
            "n_train": len(rows), "n_user_train": len(M["train"]), "class_counts": dict(cnt),
            "user_class_counts": dict(Counter(r["label"] for r in M["train"])), "epochs": M["epochs"],
            "steps": steps, "lr": lr, "r": 16, "train_minutes": round(train_min, 1), "final_loss": last_loss,
            "source_folder": M.get("source_folder"), "created": M.get("created"), "created_by": M.get("created_by")}
    (out / "train_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("saved", out, flush=True)

    # ---- score the new version and the one in use on the same unseen photos ----
    FastVisionModel.for_inference(model); model.eval()
    ids = Q.letter_ids(proc)
    sets = {"check": M.get("eval_check", []), "user": M.get("eval_user", [])}
    total = sum(len(v) for v in sets.values()) * (2 if M.get("compare") else 1)
    done = 0
    res = {k: {"n": len(v), "new": 0, "old": None, "photos": []} for k, v in sets.items()}

    def score_all(tag):
        nonlocal done
        for k, items in sets.items():
            right = 0
            for j, r in enumerate(items):
                img = Image.open(r["path"]).convert("RGB")
                probs = Q.score(model, proc, img, ids)
                pred = max(probs, key=lambda x: x[1])[0]
                right += pred == r["label"]
                if tag == "new":
                    res[k]["photos"].append({"file": Path(r["path"]).name, "label": r["label"], "new": pred})
                else:
                    res[k]["photos"][j]["old"] = pred
                done += 1
                progress(stage="evaluating", done=done, total=total, which=tag)
            res[k][tag] = right

    progress(stage="evaluating", done=0, total=total, which="new")
    score_all("new")
    if M.get("compare"):
        model.load_adapter(M["compare"], adapter_name="old")
        model.set_adapter("old")
        score_all("old")
        res["compared_with"] = Path(M["compare"]).name
    (out / "eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    progress(stage="done", minutes=round((time.time() - t0) / 60, 1))
    print("done", json.dumps({k: {x: v[x] for x in ("n", "new", "old")} for k, v in res.items() if isinstance(v, dict)}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        traceback.print_exc()
        progress(stage="failed", error=f"{type(e).__name__}: {e}"[:500])
        sys.exit(1)
