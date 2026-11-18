"""Untrained Qwen describes what structure each photo shows (screening aid only; I verify by eye).
  ..\\qwen35-9b-q4\\tools\\venv-unsloth\\Scripts\\python.exe -I qwen_scene_scan.py <index.csv or folder> <out.json>"""
import csv, json, sys
from pathlib import Path
import torch
from PIL import Image

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import qwen_cls as Q

SCENE_Q = (
    "Look only at this photo. Which ONE option describes it best?\n"
    "A) a telecom, radio or TV tower, mast or monopole, or rooftop antennas (whole or partly visible, intact or damaged)\n"
    "B) an electricity transmission pylon or power-line tower (with insulators or power cables)\n"
    "C) a close-up of steel parts, bolts, plates, pipes or equipment, with no whole structure visible\n"
    "D) none of these: no tower and no tower parts\n"
    "Answer with the letter only."
)
SCENES = ["telecom", "pylon", "closeup", "none"]


def scene_probs(model, proc, img, ids):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": SCENE_Q}]}]
    text = proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = proc(text=text, images=[Q.prep(img)], return_tensors="pt").to("cuda")
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1].float()
    return dict(zip(SCENES, torch.softmax(logits[ids[:4]], -1).cpu().tolist()))


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), sys.argv[2]
    if src.suffix == ".csv":
        items = [(r["id"], r["path"]) for r in csv.DictReader(open(src, encoding="utf-8-sig"))]
    else:
        items = [(p.stem, str(p)) for p in sorted(src.glob("*.jpg"))]
    model, proc = Q.load()
    ids = Q.letter_ids(proc)
    res = {}
    for i, (iid, path) in enumerate(items):
        res[iid] = scene_probs(model, proc, Image.open(path), ids)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(items)}", flush=True)
    Path(out).write_text(json.dumps(res), encoding="utf-8")
    from collections import Counter
    print(Counter(max(v, key=v.get) for v in res.values()))
