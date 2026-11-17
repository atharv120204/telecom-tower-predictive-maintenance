"""Accuracy of the UNTRAINED SigLIP base (zero-shot text matching) on every dataset4 photo.
It was never trained on any of them, so all 525 are fair test photos. Writes zeroshot_accuracy.json."""
import csv, json, sys
from collections import Counter
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import predict, CLASSES5
BASE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(BASE / "dataset4" / "dataset_index.csv", encoding="utf-8-sig")))
ok, cm = 0, Counter()
for r in rows:
    p = predict("base", Image.open(r["path"]).convert("RGB"))[0]["cls"]
    ok += p == r["label"]; cm[(r["label"], p)] += 1
acc = ok / len(rows)
print(f"untrained SigLIP zero-shot: {ok}/{len(rows)} = {acc:.3f}")
for t in CLASSES5:
    n = sum(cm[(t, q)] for q in CLASSES5)
    print(f"  {t:20s}", [cm[(t, q)] for q in CLASSES5], f"recall={cm[(t, t)] / n:.2f}")
(BASE / "zeroshot_accuracy.json").write_text(json.dumps({"accuracy": acc, "correct": ok, "total": len(rows)}))
