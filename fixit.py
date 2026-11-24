"""TRIAL FEATURE ("Fix it"), added 2026-11-24. Remove it with: venv\\Scripts\\python.exe -I revert_fixit.py

When the user corrects a Sandbox verdict, the photo is saved under corrections\\<verdict folder>\\ (the same
layout the Pipeline page trains from) and remembered by its look (a DINOv2 image fingerprint, on the CPU).
Every later photo, in the Sandbox and in deployments, is compared with the corrected ones:
  - 90% alike or more (the same photo again, a crop, a resize, a near-identical shot): the fix is used as the verdict.
  - 75-90% alike (e.g. the same tower from another angle, or a very similar scene): the page only points it out.
The model itself only learns the fixes when a new version is trained from the corrections folder (Pipeline page).
Measured on this project's photos: edited copies of a photo score 0.81-1.0; different photos of the same tower
0.50-0.82; unrelated photos top out near 0.92 for two near-identical clean blue-sky shots, 0.89 otherwise.
"""
import io, json, os, threading, time, uuid
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the fingerprint model is already downloaded; never go online for it

BASE = Path(__file__).resolve().parent
DIR = Path(os.environ.get("SANDBOX_FIX_DIR") or BASE / "corrections")  # env override is for testing
INDEX = DIR / "fixes.json"
APPLY = 0.90  # use the fix as the verdict
NEAR = 0.75   # only mention the fix
FOLDER = {"fire": "Fire", "structural_failure": "Structural failure", "rust_corrosion": "Rust and corrosion",
          "coating_peeling": "Coating peeling", "clean": "Clean", "no_tower": "No telecom tower"}
NICE = {"fire": "Fire", "structural_failure": "Structural failure", "rust_corrosion": "Rust / corrosion",
        "coating_peeling": "Coating peeling", "clean": "Clean", "no_tower": "No telecom tower"}

_lock = threading.Lock()
_model = None
_fixes = None  # list of records; each has "emb" (list of floats) in memory


def _net():
    global _model
    if _model is None:
        import timm, torch
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
        m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).eval()
        cfg = timm.data.resolve_data_config({"input_size": (3, 224, 224)}, model=m)
        _model = (m, timm.data.create_transform(**cfg))
    return _model


def embed(img):
    import torch
    with _lock:
        m, tf = _net()
        with torch.no_grad():
            e = m(tf(img.convert("RGB")).unsqueeze(0))[0]
    e = torch.nn.functional.normalize(e.float(), dim=0)
    return [round(float(x), 5) for x in e]


def _load():
    global _fixes
    if _fixes is None:
        try:
            _fixes = json.loads(INDEX.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _fixes = []
    return _fixes


def _save():
    DIR.mkdir(parents=True, exist_ok=True)
    tmp = INDEX.with_suffix(".tmp")
    tmp.write_text(json.dumps(_fixes), encoding="utf-8")
    for _ in range(40):
        try:
            os.replace(tmp, INDEX); return
        except PermissionError:
            time.sleep(0.05)
    raise OSError("could not save the fixes list")


def _sim(a, b):
    return sum(x * y for x, y in zip(a, b))


def public(r, sim=None):
    d = {k: r[k] for k in ("id", "label", "name", "model_said", "by", "at")}
    d["label_name"] = NICE[r["label"]]
    d["model_said_name"] = NICE.get(r.get("model_said"), r.get("model_said") or "")
    if sim is not None:
        d["sim"] = round(sim, 3)
        d["applied"] = sim >= APPLY
    return d


def best(emb):
    """-> (record, similarity) of the most alike corrected photo, or (None, 0)."""
    with _lock:
        fx = list(_load())
    top, s = None, 0.0
    for r in fx:
        v = _sim(emb, r["emb"])
        if v > s:
            top, s = r, v
    return top, s


def match(img):
    """-> public record with "sim" and "applied" for the most alike fix if at least NEAR alike, else None."""
    if not count():
        return None
    r, s = best(embed(img))
    return public(r, s) if r is not None and s >= NEAR else None


def add(img, label, model_said, user, name):
    """Remember a correction. The same photo fixed again replaces its earlier fix."""
    if label not in FOLDER:
        raise ValueError("Unknown verdict")
    emb = embed(img)
    r, s = best(emb)
    if r is not None and s >= 0.985:
        remove(r["id"])
    fid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    folder = DIR / FOLDER[label]
    folder.mkdir(parents=True, exist_ok=True)
    im = img.convert("RGB"); im.thumbnail((1024, 1024))
    path = folder / (fid + ".jpg")
    im.save(path, "JPEG", quality=92)
    rec = {"id": fid, "label": label, "name": str(name or "")[:120], "model_said": str(model_said or "")[:40],
           "by": user, "at": time.strftime("%Y-%m-%d %H:%M"), "file": str(path.relative_to(DIR)), "emb": emb}
    with _lock:
        _load().append(rec); _save()
    return public(rec)


def remove(fid):
    with _lock:
        fx = _load()
        r = next((x for x in fx if x["id"] == fid), None)
        if r is None:
            raise ValueError("That fix no longer exists")
        (DIR / r["file"]).unlink(missing_ok=True)
        fx.remove(r); _save()


def count():
    with _lock:
        return len(_load())


def summary():
    with _lock:
        fx = list(_load())
    by = {}
    for r in fx:
        by[r["label"]] = by.get(r["label"], 0) + 1
    n_sp, n_crops = spot_count()
    return {"folder": str(DIR), "total": len(fx), "by_class": by, "apply": APPLY, "near": NEAR,
            "spots": n_sp, "spot_photos": n_crops, "recent": [public(r) for r in fx[-8:][::-1]]}


# ---- Drawn fault spots (2026-11-24) ----
# When the outline is wrong or missing, the user draws boxes around the fault. The photo's fingerprint and the boxes
# are kept in spots.json: that photo (and near-identical ones, APPLY alike or more) get the user's outline straight
# away. Each box is also cut out and saved into the verdict folder (e.g. corrections\Fire\<id>_spot1.jpg), so the
# next version trained from the corrections folder on the Pipeline page learns what the fault looks like close up.
SPOTS = DIR / "spots.json"
FAULTS = ("fire", "structural_failure", "rust_corrosion", "coating_peeling")
_spots = None


def _load_spots():
    global _spots
    if _spots is None:
        try:
            _spots = json.loads(SPOTS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _spots = []
    return _spots


def _save_spots():
    DIR.mkdir(parents=True, exist_ok=True)
    tmp = SPOTS.with_suffix(".tmp")
    tmp.write_text(json.dumps(_spots), encoding="utf-8")
    for _ in range(40):
        try:
            os.replace(tmp, SPOTS); return
        except PermissionError:
            time.sleep(0.05)
    raise OSError("could not save the outlines list")


def _clean_boxes(boxes):
    if not isinstance(boxes, list) or not 1 <= len(boxes) <= 4:
        raise ValueError("Draw between 1 and 4 boxes")
    out = []
    for b in boxes:
        if not (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)):
            raise ValueError("Bad box")
        x1, y1, x2, y2 = (min(1000, max(0, round(v))) for v in b)
        x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
        if x2 - x1 < 15 or y2 - y1 < 15:
            raise ValueError("A box is too small; drag a bigger one")
        out.append([x1, y1, x2, y2])
    return out


def _best_spot(emb, cls):
    with _lock:
        sp = [r for r in _load_spots() if r["label"] == cls]
    top, s = None, 0.0
    for r in sp:
        v = _sim(emb, r["emb"])
        if v > s:
            top, s = r, v
    return top, s


def spot_public(r, sim=None):
    d = {k: r[k] for k in ("id", "label", "boxes", "name", "by", "at")}
    if sim is not None:
        d["sim"] = round(sim, 3)
    return d


def spot_match(img, cls):
    """-> the user's drawn outline for this photo (or a near-identical one) and this fault, else None."""
    with _lock:
        if not any(r["label"] == cls for r in _load_spots()):
            return None
    r, s = _best_spot(embed(img), cls)
    return spot_public(r, s) if r is not None and s >= APPLY else None


def add_spot(img, cls, boxes, user, name):
    if cls not in FAULTS:
        raise ValueError("Outlines can only be drawn for a fault")
    boxes = _clean_boxes(boxes)
    im = img.convert("RGB")
    emb = embed(im)
    r, s = _best_spot(emb, cls)
    if r is not None and s >= 0.985:  # the same photo outlined again replaces its earlier outline
        remove_spot(r["id"])
    fid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    folder = DIR / FOLDER[cls]
    folder.mkdir(parents=True, exist_ok=True)
    W, H = im.size
    files = []
    for i, b in enumerate(boxes, 1):
        x1, y1, x2, y2 = b[0] / 1000 * W, b[1] / 1000 * H, b[2] / 1000 * W, b[3] / 1000 * H
        px, py = (x2 - x1) * 0.1, (y2 - y1) * 0.1
        c = im.crop((max(0, x1 - px), max(0, y1 - py), min(W, x2 + px), min(H, y2 + py)))
        c.thumbnail((1024, 1024))
        p = folder / f"{fid}_spot{i}.jpg"
        c.save(p, "JPEG", quality=92)
        files.append(str(p.relative_to(DIR)))
    rec = {"id": fid, "label": cls, "boxes": boxes, "name": str(name or "")[:120], "by": user,
           "at": time.strftime("%Y-%m-%d %H:%M"), "files": files, "emb": emb}
    with _lock:
        _load_spots().append(rec); _save_spots()
    return spot_public(rec)


def remove_spot(fid):
    with _lock:
        sp = _load_spots()
        r = next((x for x in sp if x["id"] == fid), None)
        if r is None:
            raise ValueError("That outline no longer exists")
        for f in r.get("files", []):
            (DIR / f).unlink(missing_ok=True)
        sp.remove(r); _save_spots()


def spot_count():
    with _lock:
        sp = list(_load_spots())
    return len(sp), sum(len(r.get("files", [])) for r in sp)


def thumb(fid):
    with _lock:
        r = next((x for x in _load() if x["id"] == fid), None)
    if r is None:
        raise ValueError("not found")
    from PIL import Image
    with Image.open(DIR / r["file"]) as im:
        im = im.convert("RGB"); im.thumbnail((360, 360))
        b = io.BytesIO(); im.save(b, "JPEG", quality=85)
    return b.getvalue()
