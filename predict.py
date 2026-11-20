"""Classify new telecom-tower images with the Sandbox model (Qwen3.5-9B: tower check, then fine-tuned fault model).
Usage:  venv\\Scripts\\python.exe -I predict.py <image-or-folder> [more paths...]
Prints the result, confidence, runner-up and the typical reasons for that class.
Low-confidence results (< 0.60) are flagged REVIEW: look at them yourself.
The older SigLIP v4 version of this script is kept in meta\\predict_multi_model.py.
"""
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app import REASONS, classify  # starts the Qwen worker on first use

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
files = []
for a in sys.argv[1:]:
    p = Path(a)
    files += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXT) if p.is_dir() else [p]
if not files:
    sys.exit(__doc__)

for f in files:
    probs = classify(Image.open(f).convert("RGB"))
    top = probs[0]
    nxt = f", next: {probs[1]['cls']} ({probs[1]['p']:.2f})" if len(probs) > 1 else ""
    flag = "" if top["p"] >= 0.60 else "  [REVIEW: low confidence]"
    print(f"{f.name}: {top['cls']} ({top['p']:.2f}){nxt}{flag}")
    print(f"    why: {REASONS[top['cls']]}")
