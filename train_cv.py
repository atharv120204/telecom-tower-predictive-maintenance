"""Grouped 4-fold cross-validation + final training for the tower fault classifier.

Reads dataset/dataset_index.csv (id, label, group). Frames from the same drone burst share a
group, so a group never appears in both train and validation of a fold (no near-duplicate leakage).
Run with:  venv\\Scripts\\python.exe -I train_cv.py
"""
import csv, json, random, shutil, sys
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
IDX = BASE / "dataset" / "dataset_index.csv"
IMGS = BASE / "review"
WORK = BASE / "cv"
RUNS = BASE / "runs"
MODELS = BASE / "models"
K = 4
EPOCHS = 40
IMGSZ = 640
CLASSES = ["clean", "coating_peeling", "rust_corrosion"]

rows = list(csv.DictReader(open(IDX, encoding="utf-8-sig")))
groups = defaultdict(list)
for r in rows:
    groups[r["group"]].append(r)

# Greedy stratified group assignment: biggest groups first, to the fold with the largest class deficit.
tot = {c: sum(1 for r in rows if r["label"] == c) for c in CLASSES}
cur = {(k, c): 0 for k in range(K) for c in CLASSES}
rnd = random.Random(42)
order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), rnd.random()))
fold_of = {}
for g, members in order:
    gc = {c: sum(1 for r in members if r["label"] == c) for c in CLASSES}
    best, best_score = None, float("-inf")
    for k in range(K):
        score = sum(((tot[c] / K) - cur[(k, c)]) / max(1, tot[c]) * gc[c] for c in CLASSES)
        if score > best_score:
            best, best_score = k, score
    fold_of[g] = best
    for c in CLASSES:
        cur[(best, c)] += gc[c]

for k in range(K):
    print(f"fold {k}: " + ", ".join(f"{c}={cur[(k, c)]}" for c in CLASSES))
sys.stdout.flush()


def make_dir(path: Path, items):
    if path.exists():
        shutil.rmtree(path)
    for r in items:
        d = path / r["label"]
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(IMGS / f"{r['id']}.jpg", d / f"{r['id']}.jpg")


def train(data_dir: Path, name: str):
    model = YOLO("yolov8s-cls.pt")
    model.train(data=str(data_dir), epochs=EPOCHS, imgsz=IMGSZ, batch=16, device=0, workers=0,
                patience=15, project=str(RUNS), name=name, exist_ok=True, plots=False, verbose=False, seed=0)
    return RUNS / name / "weights" / "best.pt"


preds = []
for k in range(K):
    tr = [r for r in rows if fold_of[r["group"]] != k]
    va = [r for r in rows if fold_of[r["group"]] == k]
    d = WORK / f"fold{k}"
    make_dir(d / "train", tr)
    make_dir(d / "val", va)
    best = train(d, f"cv{k}")
    m = YOLO(str(best))
    for r in va:
        res = m.predict(str(IMGS / f"{r['id']}.jpg"), imgsz=IMGSZ, device=0, verbose=False)[0]
        probs = res.probs.data.cpu().tolist()
        pred = res.names[int(res.probs.top1)]
        preds.append({"id": r["id"], "fold": k, "true": r["label"], "pred": pred, "conf": round(max(probs), 3)})
    shutil.rmtree(d, ignore_errors=True)

# Aggregate
correct = sum(p["true"] == p["pred"] for p in preds)
print(f"\nCV accuracy: {correct}/{len(preds)} = {correct / len(preds):.3f}")
cm = defaultdict(int)
for p in preds:
    cm[(p["true"], p["pred"])] += 1
print("confusion (rows=true, cols=pred):", CLASSES)
for t in CLASSES:
    print(f"{t:18s}", [cm[(t, q)] for q in CLASSES])
for c in CLASSES:
    tp = cm[(c, c)]
    fn = sum(cm[(c, q)] for q in CLASSES) - tp
    fp = sum(cm[(t, c)] for t in CLASSES) - tp
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    print(f"{c:18s} precision={prec:.2f} recall={rec:.2f} (n={tp + fn})")
(BASE / "cv_predictions.csv").write_text(
    "id,fold,true,pred,conf\n" + "\n".join(f"{p['id']},{p['fold']},{p['true']},{p['pred']},{p['conf']}" for p in preds),
    encoding="utf-8")
sys.stdout.flush()

# Final model on all data (val folder = same images; its metrics are not meaningful, CV above is the estimate)
final = WORK / "final"
make_dir(final / "train", rows)
make_dir(final / "val", rows)
best = train(final, "final")
MODELS.mkdir(exist_ok=True)
shutil.copy(best, MODELS / "tower_fault_cls.pt")
shutil.rmtree(WORK, ignore_errors=True)
print("saved", MODELS / "tower_fault_cls.pt")
