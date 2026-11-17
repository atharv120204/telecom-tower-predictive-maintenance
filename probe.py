"""Frozen pretrained backbone + linear head ("linear probe") for tower faults.

Why: a small CNN fine-tuned on a few hundred photos grabs the easiest cue (colour, photo style).
A large backbone pretrained on hundreds of millions of images already separates "flames" from
"rust texture" from "clouds"; we only train a linear layer on top, so there is far less room to
memorise shortcuts. Training views get colour jitter, hue shifts and random grayscale so the head
cannot rely on colour alone.

Usage:
  venv\\Scripts\\python.exe -I probe.py --index dataset3\\dataset_index.csv --backbone clip_l14 --cv
  venv\\Scripts\\python.exe -I probe.py --index dataset4\\dataset_index.csv --backbone clip_l14 --cv --final models\\tower_fault_v4.pt
"""
import argparse, csv, random, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image, ImageOps
from torchvision import transforms as T

BASE = Path(__file__).resolve().parent
BACKBONES = {
    "clip_l14": "vit_large_patch14_clip_224.openai",
    "dinov2_b14": "vit_base_patch14_dinov2.lvd142m",
    "siglip_so400m": "vit_so400m_patch14_siglip_384.webli",
}
N_AUG = 10   # augmented views per training image
K = 4

ap = argparse.ArgumentParser()
ap.add_argument("--index", required=True)
ap.add_argument("--backbone", default="clip_l14", choices=BACKBONES)
ap.add_argument("--cv", action="store_true")
ap.add_argument("--final", default="")
ap.add_argument("--wd", type=float, default=1e-3)
ap.add_argument("--tests", default=str(BASE / "user_tests"))
ap.add_argument("--pred_csv", default="")
ap.add_argument("--tiles", action="store_true", help="also embed zoomed-in tiles (fine texture)")
ap.add_argument("--weight", default="class", choices=["class", "domain", "none"],
                help="class: each class equal total weight; domain: also equalise domains within a class")
args = ap.parse_args()

rows = list(csv.DictReader(open(args.index, encoding="utf-8-sig")))
CLASSES = sorted({r["label"] for r in rows})
print("classes:", {c: sum(r["label"] == c for r in rows) for c in CLASSES}, flush=True)

dev = "cuda"
model = timm.create_model(BACKBONES[args.backbone], pretrained=True, num_classes=0).to(dev).eval().half()
cfg = timm.data.resolve_data_config({}, model=model)
size = cfg["input_size"][1]
norm = T.Normalize(cfg["mean"], cfg["std"])
eval_tf = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size), T.ToTensor(), norm])
# Whole-image view without cropping (padding to square) so tall towers / edge details are not cut off.
def pad_square(im):
    w, h = im.size; s = max(w, h)
    out = Image.new("RGB", (s, s), (124, 116, 104)); out.paste(im, ((s - w) // 2, (s - h) // 2)); return out
pad_tf = T.Compose([T.Lambda(pad_square), T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), norm])
aug_tf = T.Compose([
    T.RandomResizedCrop(size, scale=(0.45, 1.0), ratio=(0.7, 1.4), interpolation=T.InterpolationMode.BICUBIC),
    T.RandomHorizontalFlip(),
    T.RandomApply([T.ColorJitter(0.4, 0.4, 0.5, 0.08)], p=0.8),
    T.RandomGrayscale(p=0.25),
    T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.2),
    T.ToTensor(), norm])


@torch.no_grad()
def embed(batch):
    x = torch.stack(batch).to(dev).half()
    f = model(x).float()
    return F.normalize(f, dim=-1).cpu()


def eval_views(im):
    return [eval_tf(im), eval_tf(ImageOps.mirror(im)), pad_tf(im)]


tile_aug = T.Compose([
    T.RandomResizedCrop(size, scale=(0.12, 0.35), ratio=(0.75, 1.33), interpolation=T.InterpolationMode.BICUBIC),
    T.RandomHorizontalFlip(),
    T.RandomApply([T.ColorJitter(0.4, 0.4, 0.5, 0.08)], p=0.8),
    T.RandomGrayscale(p=0.25),
    T.ToTensor(), norm])


def grid_tiles(im):
    """2x2 grid plus centre crop, each half the image size: lets the backbone see fine texture."""
    w, h = im.size
    boxes = [(0, 0, w // 2, h // 2), (w // 2, 0, w, h // 2), (0, h // 2, w // 2, h), (w // 2, h // 2, w, h),
             (w // 4, h // 4, 3 * w // 4, 3 * h // 4)]
    return [eval_tf(im.crop(b)) for b in boxes]


@torch.no_grad()
def feats_for(path, n_aug):
    im = Image.open(path).convert("RGB")
    ev = embed(eval_views(im))
    au = embed([aug_tf(im) for _ in range(n_aug)]) if n_aug else None
    if args.tiles:
        t = F.normalize(embed(grid_tiles(im)).mean(0, keepdim=True), dim=-1)
        ev = torch.cat([ev, t.expand(ev.shape[0], -1)], 1)
        if n_aug:
            ta = torch.stack([F.normalize(embed([tile_aug(im) for _ in range(4)]).mean(0), dim=-1) for _ in range(n_aug)])
            au = torch.cat([au, ta], 1)
    return ev, au


torch.manual_seed(0)
cache = BASE / "feat_cache" / f"{args.backbone}{'_tiles' if args.tiles else ''}_{Path(args.index).parent.name}.pt"
cache.parent.mkdir(exist_ok=True)
if cache.exists():
    store = torch.load(cache)
else:
    store = {}
need = [r for r in rows if r["id"] not in store]
for i, r in enumerate(need):
    store[r["id"]] = feats_for(r["path"], N_AUG)
    if (i + 1) % 50 == 0:
        print(f"  embedded {i + 1}/{len(need)}", flush=True)
if need:
    torch.save(store, cache)

cidx = {c: i for i, c in enumerate(CLASSES)}


def fit(train_rows, wd=args.wd, epochs=300):
    X = torch.cat([torch.cat([store[r["id"]][0], store[r["id"]][1]]) for r in train_rows])
    y = torch.cat([torch.full((3 + N_AUG,), cidx[r["label"]]) for r in train_rows])
    # balance classes AND domains: each (class, domain) cell gets weight ~ 1/count, then classes equalised
    cell = defaultdict(int)
    for r in train_rows:
        cell[(r["label"], r["domain"])] += 1
    ccount = defaultdict(int)
    for r in train_rows:
        ccount[r["label"]] += 1
    w_img = []
    for r in train_rows:
        if args.weight == "domain":
            n_dom = sum(1 for (c, d) in cell if c == r["label"])
            w_img.append(1.0 / (cell[(r["label"], r["domain"])] * n_dom))
        elif args.weight == "class":
            w_img.append(1.0 / ccount[r["label"]])
        else:
            w_img.append(1.0)
    w_img = torch.tensor(w_img)
    w_img = w_img / w_img.mean()
    w = w_img.repeat_interleave(3 + N_AUG)
    X, y, w = X.to(dev), y.to(dev), w.to(dev)
    lin = torch.nn.Linear(X.shape[1], len(CLASSES)).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=0.0)
    for _ in range(epochs):
        opt.zero_grad()
        logits = lin(X) * 1.0
        loss = (F.cross_entropy(logits, y, reduction="none", label_smoothing=0.1) * w).mean() + wd * (lin.weight ** 2).sum()
        loss.backward(); opt.step()
    return lin.cpu()


@torch.no_grad()
def predict(lin, ev):
    return F.softmax(lin(ev), dim=-1).mean(0)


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


def assign_folds():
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


test_rows = []
tdir = Path(args.tests)
if (tdir / "labels.csv").exists():
    for t in csv.DictReader(open(tdir / "labels.csv", encoding="utf-8-sig")):
        ev, _ = feats_for(tdir / t["file"], 0)
        test_rows.append((t["file"], t["label"], ev))


def show_tests(lin, tag):
    if not test_rows:
        return
    ok = 0
    print(f"\n== your examples ({tag})")
    for f, lab, ev in test_rows:
        p = predict(lin, ev)
        top = p.argsort(descending=True)[:2].tolist()
        ok += CLASSES[top[0]] == lab
        print(f"  {f:34s} true={lab:18s} -> " + ", ".join(f"{CLASSES[i]} {p[i] * 100:.0f}%" for i in top))
    print(f"  {ok}/{len(test_rows)} correct")


if args.cv:
    fold_of = assign_folds()
    preds = []
    for k in range(K):
        tr = [r for r in rows if fold_of[r["group"]] != k]
        va = [r for r in rows if fold_of[r["group"]] == k]
        lin = fit(tr)
        for r in va:
            p = predict(lin, store[r["id"]][0])
            j = int(p.argmax())
            preds.append({"id": r["id"], "fold": k, "true": r["label"], "pred": CLASSES[j], "conf": float(p[j]),
                          "domain": r["domain"], "sky": r.get("sky", "")})
    report(preds, "ALL (grouped 4-fold CV)")
    for dom in sorted({r["domain"] for r in rows}):
        report([p for p in preds if p["domain"] == dom], f"{dom.upper()} only")
    nf = [p for p in preds if p["true"] != "fire"]
    print(f"\n== non-fire images called fire: {sum(p['pred'] == 'fire' for p in nf)}/{len(nf)}")
    if args.pred_csv:
        with open(args.pred_csv, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(preds[0].keys())); wr.writeheader(); wr.writerows(preds)

lin = fit(rows)
show_tests(lin, "head trained on all data")
if args.final:
    torch.save({"backbone": BACKBONES[args.backbone], "classes": CLASSES, "state_dict": lin.state_dict(),
                "tiles": args.tiles, "n_train": len(rows)}, args.final)
    print("saved", args.final)
