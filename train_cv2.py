"""Grouped K-fold CV + final training for the 5-class tower fault classifier.

Reads dataset2/dataset_index.csv (id, path, label, subtype, group, domain, view, reason).
Frames/photos in the same group (same drone burst, or same web host) never straddle train/val.
Run:  venv\\Scripts\\python.exe -I train_cv2.py
"""
import csv, random, shutil, sys
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
IDX = BASE / "dataset2" / "dataset_index.csv"
WORK = BASE / "cv2"
RUNS = BASE / "runs2"
MODELS = BASE / "models"
K = 4
EPOCHS = 40
IMGSZ = 640

rows = list(csv.DictReader(open(IDX, encoding="utf-8-sig")))
CLASSES = sorted({r["label"] for r in rows})
print("classes:", CLASSES, {c: sum(r["label"] == c for r in rows) for c in CLASSES})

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
for k in range(K):
    print(f"fold {k}: " + ", ".join(f"{c}={cur[(k, c)]}" for c in CLASSES))
sys.stdout.flush()


def make_dir(path: Path, items):
    if path.exists():
        shutil.rmtree(path)
    for r in items:
        d = path / r["label"]
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(r["path"], d / f"{r['id']}.jpg")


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
    m = YOLO(str(train(d, f"cv{k}")))
    for r in va:
        res = m.predict(r["path"], imgsz=IMGSZ, device=0, verbose=False)[0]
        preds.append({"id": r["id"], "fold": k, "true": r["label"], "pred": res.names[int(res.probs.top1)],
                      "conf": round(float(res.probs.top1conf), 3), "domain": r["domain"], "subtype": r["subtype"]})
    shutil.rmtree(d, ignore_errors=True)


def report(sub, title):
    correct = sum(p["true"] == p["pred"] for p in sub)
    print(f"\n== {title}: {correct}/{len(sub)} = {correct / max(1, len(sub)):.3f}")
    cm = defaultdict(int)
    for p in sub:
        cm[(p["true"], p["pred"])] += 1
    print("confusion (rows=true, cols=pred):", CLASSES)
    for t in CLASSES:
        print(f"{t:20s}", [cm[(t, q)] for q in CLASSES])
    for c in CLASSES:
        tp = cm[(c, c)]
        fn = sum(cm[(c, q)] for q in CLASSES) - tp
        fp = sum(cm[(t, c)] for t in CLASSES) - tp
        pr = tp / (tp + fp) if tp + fp else float("nan")
        rc = tp / (tp + fn) if tp + fn else float("nan")
        print(f"{c:20s} precision={pr:.2f} recall={rc:.2f} (n={tp + fn})")


report(preds, "ALL")
report([p for p in preds if p["domain"] == "web"], "WEB images only")
report([p for p in preds if p["domain"] == "drone"], "DRONE images only")
(BASE / "cv2_predictions.csv").write_text(
    "id,fold,true,pred,conf,domain,subtype\n" + "\n".join(
        f"{p['id']},{p['fold']},{p['true']},{p['pred']},{p['conf']},{p['domain']},{p['subtype']}" for p in preds),
    encoding="utf-8")
sys.stdout.flush()

final = WORK / "final"
make_dir(final / "train", rows)
make_dir(final / "val", rows)
best = train(final, "final")
MODELS.mkdir(exist_ok=True)
shutil.copy(best, MODELS / "tower_fault_cls_v2.pt")
shutil.rmtree(WORK, ignore_errors=True)
print("saved", MODELS / "tower_fault_cls_v2.pt")
