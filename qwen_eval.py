"""Score Qwen (untrained, or with a LoRA adapter) on dataset4 photos.
  ..\\qwen35-9b-q4\\tools\\venv-unsloth\\Scripts\\python.exe -I qwen_eval.py --out qwen_untrained_eval.json
  ... qwen_eval.py --adapter models\\qwen_lora_fold0 --fold 0 --out qwen_lora_fold0_eval.json
--fold N restricts to the photos in SigLIP's cross-validation fold N (cv4_predictions.csv), so a LoRA
trained on the other folds is scored only on photos it never saw, on the same photos as SigLIP."""
import argparse, csv, json, sys, time
from collections import Counter
from pathlib import Path
from PIL import Image

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import qwen_cls as Q

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default="")
ap.add_argument("--fold", type=int, default=-1)
ap.add_argument("--out", required=True)
a = ap.parse_args()

rows = list(csv.DictReader(open(BASE / "dataset4" / "dataset_index.csv", encoding="utf-8-sig")))
fold = {r["id"]: int(r["fold"]) for r in csv.DictReader(open(BASE / "cv4_predictions.csv", encoding="utf-8"))}
siglip = {r["id"]: r["pred"] for r in csv.DictReader(open(BASE / "cv4_predictions.csv", encoding="utf-8"))}
if a.fold >= 0:
    rows = [r for r in rows if fold.get(r["id"]) == a.fold]
model, proc = Q.load(a.adapter or None)
ids = Q.letter_ids(proc)
preds, cm, t0 = [], Counter(), time.time()
for i, r in enumerate(rows):
    probs = Q.score(model, proc, Image.open(r["path"]), ids)
    pred = max(probs, key=lambda x: x[1])[0]
    cm[(r["label"], pred)] += 1
    preds.append({"id": r["id"], "true": r["label"], "pred": pred, "p": max(p for _, p in probs), "domain": r["domain"],
                  "siglip_cv_pred": siglip.get(r["id"])})
    if (i + 1) % 100 == 0:
        print(f"  {i + 1}/{len(rows)}", flush=True)
ok = sum(p["true"] == p["pred"] for p in preds)
print(f"\n{'LoRA ' + a.adapter if a.adapter else 'UNTRAINED Qwen'}: {ok}/{len(rows)} = {ok / len(rows):.3f}  ({time.time() - t0:.0f}s)")
for t in Q.CLASSES:
    n = sum(cm[(t, q)] for q in Q.CLASSES)
    if n:
        print(f"  {t:20s}", [cm[(t, q)] for q in Q.CLASSES], f"recall={cm[(t, t)] / n:.2f}")
for d in sorted({p["domain"] for p in preds}):
    s = [p for p in preds if p["domain"] == d]
    print(f"  {d:8s} {sum(p['true'] == p['pred'] for p in s)}/{len(s)}")
sg = [p for p in preds if p["siglip_cv_pred"]]
print(f"  same photos, SigLIP v4 cross-validation: {sum(p['true'] == p['siglip_cv_pred'] for p in sg)}/{len(sg)}")
Path(a.out).write_text(json.dumps({"accuracy": ok / len(rows), "correct": ok, "total": len(rows), "fold": a.fold,
                                   "adapter": a.adapter, "preds": preds}), encoding="utf-8")
