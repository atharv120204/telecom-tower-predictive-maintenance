"""Fine-tune a large pretrained backbone (SigLIP/CLIP) for tower faults, LP-FT style.

Stage 1 (first LP_EPOCHS): backbone frozen, only the new head learns (linear probe).
Stage 2: whole network fine-tuned with a small learning rate. Starting from a good head keeps the
pretrained features (which already separate flames / rust / clouds) from being distorted.
Colour jitter, hue shifts and random grayscale stop the model from leaning on colour alone.

  venv\\Scripts\\python.exe -I train_ft.py --index dataset4\\dataset_index.csv --cv
  venv\\Scripts\\python.exe -I train_ft.py --index dataset4\\dataset_index.csv --final models\\tower_fault_v4.pt
"""
import argparse, csv, math, random, sys, time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
import timm
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

BASE = Path(__file__).resolve().parent
BACKBONES = {
    "siglip_b16_384": "vit_base_patch16_siglip_384.webli",
    "clip_b16": "vit_base_patch16_clip_224.openai",
    "clip_l14": "vit_large_patch14_clip_224.openai",
}
ap = argparse.ArgumentParser()
ap.add_argument("--index", required=True)
ap.add_argument("--backbone", default="siglip_b16_384", choices=BACKBONES)
ap.add_argument("--epochs", type=int, default=14)
ap.add_argument("--lp_epochs", type=int, default=3)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--cv", action="store_true")
ap.add_argument("--final", default="")
ap.add_argument("--tests", default=str(BASE / "user_tests"))
ap.add_argument("--pred_csv", default="")
ap.add_argument("--k", type=int, default=4)
args = ap.parse_args()

rows = list(csv.DictReader(open(args.index, encoding="utf-8-sig")))
CLASSES = sorted({r["label"] for r in rows})
cidx = {c: i for i, c in enumerate(CLASSES)}
print("classes:", {c: sum(r["label"] == c for r in rows) for c in CLASSES}, flush=True)
dev = "cuda"
NAME = BACKBONES[args.backbone]
_probe = timm.create_model(NAME, pretrained=True, num_classes=0)
cfg = timm.data.resolve_data_config({}, model=_probe)
del _probe
SIZE = cfg["input_size"][1]
norm = T.Normalize(cfg["mean"], cfg["std"])


def pad_square(im):
    w, h = im.size; s = max(w, h)
    out = Image.new("RGB", (s, s), (124, 116, 104)); out.paste(im, ((s - w) // 2, (s - h) // 2)); return out


train_tf = T.Compose([
    T.RandomApply([T.Lambda(pad_square)], p=0.5),
    T.RandomResizedCrop(SIZE, scale=(0.35, 1.0), ratio=(0.7, 1.4), interpolation=T.InterpolationMode.BICUBIC),
    T.RandomHorizontalFlip(),
    T.RandomApply([T.ColorJitter(0.4, 0.4, 0.5, 0.08)], p=0.8),
    T.RandomGrayscale(p=0.25),
    T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.15),
    T.ToTensor(), norm, T.RandomErasing(p=0.2, scale=(0.02, 0.12))])
eval_pad = T.Compose([T.Lambda(pad_square), T.Resize((SIZE, SIZE), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), norm])
eval_ctr = T.Compose([T.Resize(SIZE, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(SIZE), T.ToTensor(), norm])


class DS(Dataset):
    def __init__(self, items):
        self.items = items
        self.cache = {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        if r["path"] not in self.cache:
            im = Image.open(r["path"]).convert("RGB")
            im.thumbnail((1024, 1024))
            self.cache[r["path"]] = im
        return train_tf(self.cache[r["path"]]), cidx[r["label"]]


def tta_views(im):
    return torch.stack([eval_pad(im), eval_pad(ImageOps.mirror(im)), eval_ctr(im)])


@torch.no_grad()
def predict_paths(model, paths):
    model.eval(); out = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tta_views(im).to(dev))
        out.append(F.softmax(logits.float(), -1).mean(0).cpu())
    return out


def train(items, tag=""):
    model = timm.create_model(NAME, pretrained=True, num_classes=len(CLASSES), drop_path_rate=0.1).to(dev)
    if hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    head_params = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body_params, "lr": args.lr, "weight_decay": 0.05},
                             {"params": head_params, "lr": 1e-3, "weight_decay": 1e-4}])
    cnt = defaultdict(int)
    for r in items:
        cnt[r["label"]] += 1
    weights = [1.0 / cnt[r["label"]] for r in items]
    sampler = WeightedRandomSampler(weights, num_samples=len(items), replacement=True)
    dl = DataLoader(DS(items), batch_size=args.bs, sampler=sampler, num_workers=0, drop_last=True)
    steps = args.epochs * len(dl); lp_steps = args.lp_epochs * len(dl); step = 0
    base_lrs = [g["lr"] for g in opt.param_groups]
    for ep in range(args.epochs):
        model.train(); frozen = ep < args.lp_epochs
        for p in body_params:
            p.requires_grad_(not frozen)
        tot, n, t0 = 0.0, 0, time.time()
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            # cosine schedule for the fine-tune stage, constant during linear-probe stage
            if not frozen:
                ft = (step - lp_steps) / max(1, steps - lp_steps)
                warm = min(1.0, (step - lp_steps + 1) / max(1, len(dl)))
                scale = warm * 0.5 * (1 + math.cos(math.pi * ft))
                opt.param_groups[0]["lr"] = base_lrs[0] * scale
                opt.param_groups[1]["lr"] = base_lrs[1] * max(scale, 0.05)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x).float(), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += float(loss) * len(y); n += len(y); step += 1
        print(f"  {tag} epoch {ep + 1}/{args.epochs} {'[head only]' if frozen else ''} loss={tot / n:.3f} ({time.time() - t0:.0f}s)", flush=True)
    return model


def assign_folds(K):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    tot = {c: sum(1 for r in rows if r["label"] == c) for c in CLASSES}
    cur = {(k, c): 0 for k in range(K) for c in CLASSES}
    rnd = random.Random(42)
    order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), rnd.random()))
    fold_of = {}
    for g, members in order:
        gc = {c: sum(1 for r in members if r["label"] == c) for c in CLASSES}
        best, best_score = 0, float("-inf")
        for k in range(K):
            score = sum(((tot[c] / K) - cur[(k, c)]) / max(1, tot[c]) * gc[c] for c in CLASSES)
            if score > best_score:
                best, best_score = k, score
        fold_of[g] = best
        for c in CLASSES:
            cur[(best, c)] += gc[c]
    return fold_of


def report(sub, title):
    correct = sum(p["true"] == p["pred"] for p in sub)
    print(f"\n== {title}: {correct}/{len(sub)} = {correct / max(1, len(sub)):.3f}")
    cm = defaultdict(int)
    for p in sub:
        cm[(p["true"], p["pred"])] += 1
    print("confusion (rows=true, cols=pred):", [c[:10] for c in CLASSES])
    for t in CLASSES:
        n = sum(cm[(t, q)] for q in CLASSES)
        if n:
            print(f"  {t:20s}", [cm[(t, q)] for q in CLASSES], f"recall={cm[(t, t)] / n:.2f}")


tests = []
tdir = Path(args.tests)
if (tdir / "labels.csv").exists():
    tests = list(csv.DictReader(open(tdir / "labels.csv", encoding="utf-8-sig")))


def show_tests(model, tag):
    if not tests:
        return
    probs = predict_paths(model, [tdir / t["file"] for t in tests])
    ok = 0
    print(f"\n== your examples ({tag})")
    for t, p in zip(tests, probs):
        top = p.argsort(descending=True)[:2].tolist()
        ok += CLASSES[top[0]] == t["label"]
        print(f"  {t['file']:34s} true={t['label']:18s} -> " + ", ".join(f"{CLASSES[i]} {p[i] * 100:.0f}%" for i in top))
    print(f"  {ok}/{len(tests)} correct", flush=True)


if args.cv:
    fold_of = assign_folds(args.k)
    preds = []
    for k in range(args.k):
        tr = [r for r in rows if fold_of[r["group"]] != k]
        va = [r for r in rows if fold_of[r["group"]] == k]
        m = train(tr, f"fold{k}")
        for r, p in zip(va, predict_paths(m, [r["path"] for r in va])):
            j = int(p.argmax())
            preds.append({"id": r["id"], "fold": k, "true": r["label"], "pred": CLASSES[j], "conf": round(float(p[j]), 3),
                          "domain": r["domain"], "sky": r.get("sky", "")})
        show_tests(m, f"fold{k} model")
        del m; torch.cuda.empty_cache()
    report(preds, f"ALL (grouped {args.k}-fold CV)")
    for dom in sorted({r["domain"] for r in rows}):
        report([p for p in preds if p["domain"] == dom], f"{dom.upper()} only")
    nf = [p for p in preds if p["true"] != "fire"]
    print(f"\n== non-fire images called fire: {sum(p['pred'] == 'fire' for p in nf)}/{len(nf)}")
    if args.pred_csv:
        with open(args.pred_csv, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(preds[0].keys())); wr.writeheader(); wr.writerows(preds)
    sys.stdout.flush()

if args.final:
    m = train(rows, "final")
    show_tests(m, "final model")
    torch.save({"backbone": NAME, "classes": CLASSES, "state_dict": m.state_dict(), "size": SIZE,
                "mean": cfg["mean"], "std": cfg["std"], "n_train": len(rows)}, args.final)
    print("saved", args.final)
