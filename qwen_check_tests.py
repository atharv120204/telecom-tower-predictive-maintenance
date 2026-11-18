"""Score a Qwen adapter (or untrained) on user_tests/labels.csv, with its written reasons."""
import csv, sys
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_cls as Q
adapter = sys.argv[1] if len(sys.argv) > 1 else None
m, p = Q.load(adapter); ids = Q.letter_ids(p); ok = 0
tests = list(csv.DictReader(open("user_tests/labels.csv", encoding="utf-8-sig")))
for t in tests:
    img = Image.open("user_tests/" + t["file"])
    s = sorted(Q.score(m, p, img, ids), key=lambda x: -x[1]); ok += s[0][0] == t["label"]
    print(f"{t['file']}: true={t['label']} -> {s[0][0]} {s[0][1]:.2f}\n   {Q.explain(m, p, img, Q.LETTERS[Q.CLASSES.index(s[0][0])])}", flush=True)
print(f"{ok}/{len(tests)} correct")
