"""Classify new telecom-tower images with the v4 model (fine-tuned SigLIP).
Usage:  venv\\Scripts\\python.exe -I predict.py <image-or-folder> [more paths...]
Prints the predicted class, confidence, runner-up and the typical reasons for that class.
Low-confidence results (< 0.60) are flagged REVIEW: look at them yourself.
"""
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import REASONS, classify  # loads models/tower_fault_v4.pt

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
files = []
for a in sys.argv[1:]:
    p = Path(a)
    files += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXT) if p.is_dir() else [p]
if not files:
    sys.exit(__doc__)

for f in files:
    probs = classify(Image.open(f).convert("RGB"))
    top, second = probs[0], probs[1]
    flag = "" if top["p"] >= 0.60 else "  [REVIEW: low confidence]"
    print(f"{f.name}: {top['cls']} ({top['p']:.2f}), next: {second['cls']} ({second['p']:.2f}){flag}")
    print(f"    why: {REASONS[top['cls']]}")
