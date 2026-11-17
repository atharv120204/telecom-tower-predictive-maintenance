"""Auto-crop photos to the tower before classifying (no manual cropping).

Uses YOLO-World, an open-vocabulary detector: you give it words ("telecom tower", "lattice tower", ...)
and it finds boxes for them, no training needed. We crop to the detected structure (+ padding) so the
fault classifier sees mostly tower, not sky. If nothing is found, the photo is flagged "no tower found".

Needs (one time): pip install git+https://github.com/ultralytics/CLIP.git
and the yolov8s-worldv2.pt weights (Ultralytics downloads them automatically on first run).

Usage:
  venv\\Scripts\\python.exe -I autocrop.py <image or folder> [--out crops_dir] [--classify models\\tower_fault_cls_v3.pt]
"""
import argparse
from pathlib import Path
from PIL import Image
from ultralytics import YOLO, YOLOWorld

PROMPTS = ["telecom tower", "lattice tower", "radio mast", "cell tower", "transmission tower",
           "antenna", "steel pole", "concrete tower", "monopole"]
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--out", default="crops")
ap.add_argument("--conf", type=float, default=0.05)
ap.add_argument("--pad", type=float, default=0.10)
ap.add_argument("--classify", default="")
a = ap.parse_args()

det = YOLOWorld("yolov8s-worldv2.pt")
det.set_classes(PROMPTS)
cls = YOLO(a.classify) if a.classify else None
src = Path(a.src)
files = [p for p in (src.iterdir() if src.is_dir() else [src]) if p.suffix.lower() in EXTS]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

for f in files:
    im = Image.open(f).convert("RGB"); W, H = im.size
    r = det.predict(str(f), conf=a.conf, verbose=False)[0]
    boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else []
    if len(boxes) == 0:
        print(f"{f.name}: no tower found -> not classified (check manually)")
        continue
    # union of all detected structure boxes, padded
    x0, y0 = boxes[:, 0].min(), boxes[:, 1].min(); x1, y1 = boxes[:, 2].max(), boxes[:, 3].max()
    px, py = (x1 - x0) * a.pad, (y1 - y0) * a.pad
    box = (max(0, int(x0 - px)), max(0, int(y0 - py)), min(W, int(x1 + px)), min(H, int(y1 + py)))
    crop = im.crop(box); crop.save(out / f"{f.stem}_crop.png")
    msg = f"{f.name}: {len(boxes)} box(es), crop {box} = {100 * crop.width * crop.height / (W * H):.0f}% of photo"
    if cls:
        p = cls.predict(crop, imgsz=640, verbose=False)[0].probs
        msg += f" -> {cls.names[p.top1]} {float(p.top1conf) * 100:.0f}%"
    print(msg)
