"""YOLOv8s-cls tower check (tower / no_tower): grouped 4-fold CV + final model.
Run:  venv\\Scripts\\python.exe -I train_gate_yolo.py   -> models\\tower_gate_yolo.pt
"""
import csv, random, shutil, sys
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
IDX = BASE / "gate_dataset" / "dataset_index.csv"
WORK, RUNS = BASE / "cv_gate", BASE / "runs_gate"
K, EPOCHS, IMGSZ = 4, 30, 448

rows = list(csv.DictReader(open(IDX, encoding="utf-8-sig")))
CLASSES = sorted({r["label"] for r in rows})
print("classes:", {c: sum(r["label"] == c for r in rows) for c in CLASSES}, flush=True)

groups = defaultdict(list)
for r in rows:
    groups[r["group"]].append(r)
tot = {c: sum(r["label"] == c for r in rows) for c in CLASSES}
cur = {(k, c): 0 for k in range(K) for c in CLASSES}
rnd = random.Random(42)
fold_of = {}
for g, members in sorted(groups.items(), key=lambda kv: (-len(kv[1]), rnd.random())):
    gc = {c: sum(r["label"] == c for r in members) for c in CLASSES}
    best = max(range(K), key=lambda k: sum(((tot[c] / K) - cur[(k, c)]) / max(1, tot[c]) * gc[c] for c in CLASSES))
    fold_of[g] = best
    for c in CLASSES:
        cur[(best, c)] += gc[c]


def make_dir(path, items):
    if path.exists():
        shutil.rmtree(path)
    for r in items:
        d = path / r["label"]; d.mkdir(parents=True, exist_ok=True)
        shutil.copy(r["path"], d / f"{r['id']}.jpg")


def train(d, name):
    m = YOLO("yolov8s-cls.pt")
    m.train(data=str(d), epochs=EPOCHS, imgsz=IMGSZ, batch=16, device=0, workers=0, patience=10, project=str(RUNS), name=name,
            exist_ok=True, plots=False, verbose=False, seed=0, hsv_h=0.03, hsv_s=0.7, hsv_v=0.5, degrees=10, scale=0.6, erasing=0.3)
    return RUNS / name / "weights" / "best.pt"


ok, n, wrong = 0, 0, []
for k in range(K):
    tr = [r for r in rows if fold_of[r["group"]] != k]
    va = [r for r in rows if fold_of[r["group"]] == k]
    make_dir(WORK / f"fold{k}" / "train", tr); make_dir(WORK / f"fold{k}" / "val", va)
    m = YOLO(str(train(WORK / f"fold{k}", f"cv{k}")))
    for r in va:
        res = m.predict(r["path"], imgsz=IMGSZ, device=0, verbose=False)[0]
        pred = res.names[int(res.probs.top1)]
        ok += pred == r["label"]; n += 1
        if pred != r["label"]:
            wrong.append((r["id"], r["label"], pred, r.get("subtype", "")))
print(f"\n== YOLO tower check, grouped 4-fold CV: {ok}/{n} = {ok / n:.3f}")
for w in wrong:
    print("  wrong:", *w)
sys.stdout.flush()
make_dir(WORK / "final" / "train", rows); make_dir(WORK / "final" / "val", rows)
shutil.copy(train(WORK / "final", "final"), BASE / "models" / "tower_gate_yolo.pt")
(BASE / "models" / "tower_gate_yolo.json").write_text(f'{{"cv_accuracy": {ok / n:.4f}, "n": {n}}}')
shutil.rmtree(WORK, ignore_errors=True)
print("saved models\\tower_gate_yolo.pt")
