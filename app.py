"""Local test page for the tower fault classifier. Binds to 127.0.0.1 only.
Run:  venv\\Scripts\\python.exe -I app.py     then open http://127.0.0.1:8765

Pick any model version from the sidebar (v1-v4, or the untrained SigLIP base), compare all of them
side by side, or score every model on the photos in user_tests\\ (labels.csv) for a fair benchmark.
"""
import csv, io, json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms as T

BASE = Path(__file__).resolve().parent
MODELS_DIR = BASE / "models"
TESTS = BASE / "user_tests"
MAX_BYTES = 30 * 1024 * 1024
CLASSES5 = ["clean", "coating_peeling", "fire", "rust_corrosion", "structural_failure"]
REASONS = {
    "clean": "No visible fault at this resolution. Fine rust or peeling may not show in distant photos.",
    "coating_peeling": "Paint or galvanizing flaking or chipped with bare metal showing. Caused by weathering, UV and moisture; often a precursor to rust.",
    "rust_corrosion": "Orange-brown rust on steel or hardware. Caused by moisture or salt exposure, a failed coating, or rusting fasteners.",
    "fire": "Flames, smoke or fresh burn damage on the tower, antennas or equipment. Causes include electrical faults, battery or generator fires, lightning, wildfire, arson.",
    "no_tower": "No telecom tower found in this photo, so no fault check was run. Power pylons, utility poles, cranes and other structures do not count.",
    "structural_failure": "Tower collapsed, bent, leaning or buckled. Causes include storm or tornado winds, ice loading, overload, foundation or corrosion failure.",
}

# Model registry, grouped by family. "acc" is measured on photos that model never saw; "acc_note"
# says which photos. Datasets differ between versions, so compare with care.
REGISTRY = {
    "v4": {"family": "SigLIP", "version": "v4 · fine-tuned (current)", "label": "SigLIP v4 fine-tuned", "kind": "timm",
           "file": "tower_fault_v4.pt", "arch": "SigLIP ViT-B/16-384 (86M), fine-tuned",
           "data": "525 photos (dataset4): drone + web + Wikimedia", "acc": 0.914,
           "acc_note": "4-fold cross-validation on dataset4 (each photo scored by a model that never saw it)", "classes": CLASSES5},
    "base": {"family": "SigLIP", "version": "Untrained (zero-shot)", "label": "SigLIP untrained", "kind": "zeroshot",
             "arch": "SigLIP ViT-B/16-384, no fine-tuning",
             "data": "None. Same starting model as v4, classifying by matching the photo to text descriptions of each class.",
             "acc": None, "acc_note": "all 525 dataset4 photos (never trained, so all are unseen)", "classes": CLASSES5,
             "note": "Baseline: shows what fine-tuning added."},
    "qwen_tuned": {"family": "Qwen3.5-9B", "version": "LoRA fine-tuned", "label": "Qwen3.5 fine-tuned", "kind": "qwen", "mode": "tuned",
                   "arch": "Qwen3.5-9B vision-language model, 4-bit, LoRA adapter (51M trained params)",
                   "data": "525 photos (dataset4); answer = class + our one-line visual reason", "acc": None,
                   "acc_note": "held-out quarter of dataset4 (fold 0), from a copy trained without those photos", "classes": CLASSES5,
                   "note": "Writes its own one-line reason. About 1-3 s per photo."},
    "qwen_base": {"family": "Qwen3.5-9B", "version": "Untrained (zero-shot)", "label": "Qwen3.5 untrained", "kind": "qwen", "mode": "untrained",
                  "arch": "Qwen3.5-9B vision-language model, 4-bit, no fine-tuning",
                  "data": "None. Reads the photo and answers a multiple-choice question about the 5 classes.", "acc": None,
                  "acc_note": "all 525 dataset4 photos (never trained, so all are unseen)", "classes": CLASSES5,
                  "note": "Baseline: shows what fine-tuning Qwen added."},
    "v3": {"family": "YOLO", "version": "v3", "label": "YOLO v3", "kind": "yolo", "file": "tower_fault_cls_v3.pt", "arch": "YOLOv8s-cls (5M)",
           "data": "267 photos (dataset3)", "acc": 0.910, "acc_note": "4-fold cross-validation on dataset3", "classes": CLASSES5},
    "v2": {"family": "YOLO", "version": "v2", "label": "YOLO v2", "kind": "yolo", "file": "tower_fault_cls_v2.pt", "arch": "YOLOv8s-cls (5M)",
           "data": "214 photos (dataset2)", "acc": 0.888, "acc_note": "4-fold cross-validation on dataset2", "classes": CLASSES5},
    "v1": {"family": "YOLO", "version": "v1 (3 classes)", "label": "YOLO v1", "kind": "yolo", "file": "tower_fault_cls.pt", "arch": "YOLOv8s-cls (5M)",
           "data": "119 drone close-ups only", "acc": 0.840, "acc_note": "4-fold cross-validation (drone photos only)",
           "classes": ["clean", "coating_peeling", "rust_corrosion"], "note": "Cannot detect fire or structural failure."},
}
if not (BASE / "models" / "qwen_lora_v1" / "adapter_config.json").exists():
    REGISTRY["qwen_tuned"].update(
        version="LoRA fine-tuned (75% of photos)",
        data="392 photos (dataset4 minus fold 0); answer = class + our one-line visual reason",
        acc_note="the other 133 dataset4 photos (fold 0), which this exact model never saw")
for key, fname in (("base", "zeroshot_accuracy.json"), ("qwen_base", "qwen_untrained_eval.json"), ("qwen_tuned", "qwen_lora_fold0_eval.json")):
    f = BASE / fname
    if f.exists():
        REGISTRY[key]["acc"] = json.loads(f.read_text(encoding="utf-8"))["accuracy"]

# ---- Tower check ("gate"): new versions that first decide whether a telecom tower is in the photo. ----
# Rules: power pylons / utility poles count as NO tower; close-ups of tower steel parts count as tower.
GATES = {
    "gate_siglip": {"kind": "timm", "file": "tower_gate_siglip.pt", "hidden": True},
    "gate_yolo": {"kind": "yolo", "file": "tower_gate_yolo.pt", "imgsz": 448, "hidden": True},
    "gate_qwen": {"kind": "qwen_gate", "hidden": True},
}


def _gate_acc():
    out = {}
    f = BASE / "cv_gate_siglip.csv"
    if f.exists():
        r = list(csv.DictReader(open(f, encoding="utf-8")))
        out["gate_siglip"] = sum(x["true"] == x["pred"] for x in r) / len(r)
    f = MODELS_DIR / "tower_gate_yolo.json"
    if f.exists():
        out["gate_yolo"] = json.loads(f.read_text())["cv_accuracy"]
    f = BASE / "qwen_gate_eval_qwen_gate_fold0_fold0.json"
    if f.exists():
        out["gate_qwen"] = json.loads(f.read_text())["accuracy"]
    return out


GATE_ACC = _gate_acc()
GATE_NOTE = "998 photos (505 with towers, 493 without, incl. pylons); measured on photos the check never saw"
GATED = {
    "v5": {"family": "SigLIP", "version": "v5 · tower check + v4 (new)", "label": "SigLIP v5 (tower check)", "kind": "gated",
           "gate": "gate_siglip", "inner": "v4", "arch": "SigLIP tower check (fine-tuned) -> SigLIP v4 fault model"},
    "qwen_gated": {"family": "Qwen3.5-9B", "version": "Tower check + LoRA fine-tuned (new)", "label": "Qwen3.5 tower check + fine-tuned",
                   "kind": "gated", "gate": "gate_qwen", "inner": "qwen_tuned", "arch": "Qwen tower-check LoRA -> Qwen fault LoRA (same 4-bit base)"},
    "yolo_v4": {"family": "YOLO", "version": "v4 · tower check + v3 (new)", "label": "YOLO v4 (tower check)", "kind": "gated",
                "gate": "gate_yolo", "inner": "v3", "arch": "YOLOv8s-cls tower check -> YOLO v3 fault model"},
}
for k, g in GATED.items():
    inner = REGISTRY[g["inner"]]
    g.update(data="Tower check: " + GATE_NOTE + ". Fault model: " + inner["data"], acc=inner.get("acc"),
             acc_note="fault model: " + inner["acc_note"], gate_acc=GATE_ACC.get(g["gate"]), classes=inner["classes"],
             note="Says 'No telecom tower found' when the tower check fails (power pylons count as no tower).")
order = ["v5", "v4", "base", "qwen_gated", "qwen_tuned", "qwen_base", "yolo_v4", "v3", "v2", "v1"]
REGISTRY = {k: (GATED.get(k) or REGISTRY[k]) for k in order}
REGISTRY.update(GATES)

QWEN_URL = "http://127.0.0.1:8766"
QWEN_PY = BASE.parent / "qwen35-9b-q4" / "tools" / "venv-unsloth" / "Scripts" / "python.exe"
_qwen_proc = None
_qwen_lock = threading.Lock()


def ensure_qwen():
    """Start the Qwen worker (separate Unsloth venv) if it is not already running."""
    global _qwen_proc
    import subprocess, urllib.request
    with _qwen_lock:
        try:
            urllib.request.urlopen(QWEN_URL + "/health", timeout=2); return
        except Exception:
            pass
        if _qwen_proc is None or _qwen_proc.poll() is not None:
            log = open(BASE / "qwen_worker.log", "w", encoding="utf-8")
            _qwen_proc = subprocess.Popen([str(QWEN_PY), "-I", str(BASE / "qwen_worker.py")], cwd=str(BASE),
                                          stdout=log, stderr=subprocess.STDOUT)
        for _ in range(240):
            try:
                urllib.request.urlopen(QWEN_URL + "/health", timeout=2); return
            except Exception:
                if _qwen_proc.poll() is not None:
                    raise RuntimeError("Qwen worker failed to start; see qwen_worker.log")
                time.sleep(1)
        raise RuntimeError("Qwen worker did not start in 4 minutes")


def qwen_predict(mode, img, want_reason):
    import urllib.request, urllib.error
    ensure_qwen()
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=92)
    req = urllib.request.Request(f"{QWEN_URL}/predict?mode={mode}&reason={int(want_reason)}", data=buf.getvalue(), method="POST")
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=180).read())
    except urllib.error.HTTPError as e:
        d = json.loads(e.read())
    if "error" in d:
        raise RuntimeError(d["error"])
    return d


PROMPTS = {
    "clean": ["a photo of an intact, undamaged telecom tower", "a photo of a cell tower in good condition",
              "a close-up photo of clean galvanized steel tower members"],
    "coating_peeling": ["a close-up photo of peeling, flaking paint on steel", "a photo of chipped paint exposing bare grey metal on a tower"],
    "fire": ["a photo of a telecom tower on fire with flames and smoke", "a photo of a burnt, charred cell tower after a fire"],
    "rust_corrosion": ["a close-up photo of rusty, corroded steel", "a photo of a rusted tower with orange-brown corrosion"],
    "structural_failure": ["a photo of a collapsed telecom tower", "a photo of a bent, buckled or fallen lattice tower",
                           "a photo of a destroyed, broken tower"],
}

_lock = threading.Lock()
_loaded = {}


def _pad_square(im):
    w, h = im.size; s = max(w, h)
    out = Image.new("RGB", (s, s), (124, 116, 104)); out.paste(im, ((s - w) // 2, (s - h) // 2)); return out


def _load(key):
    with _lock:
        if key in _loaded:
            return _loaded[key]
        m = REGISTRY[key]
        t0 = time.time()
        if m["kind"] == "yolo":
            from ultralytics import YOLO
            obj = {"model": YOLO(str(MODELS_DIR / m["file"]))}
        elif m["kind"] == "timm":
            import timm
            ck = torch.load(MODELS_DIR / m["file"], map_location="cpu")
            net = timm.create_model(ck["backbone"], pretrained=False, num_classes=len(ck["classes"]))
            net.load_state_dict(ck["state_dict"]); net = net.cuda().eval()
            norm = T.Normalize(ck["mean"], ck["std"]); size = ck["size"]
            obj = {"model": net, "classes": ck["classes"],
                   "pad": T.Compose([T.Lambda(_pad_square), T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), norm]),
                   "ctr": T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size), T.ToTensor(), norm])}
        else:
            import open_clip
            net, _, pre = open_clip.create_model_and_transforms("ViT-B-16-SigLIP-384", pretrained="webli")
            net = net.cuda().eval(); tok = open_clip.get_tokenizer("ViT-B-16-SigLIP-384")
            with torch.no_grad():
                txt = []
                for c in CLASSES5:
                    e = F.normalize(net.encode_text(tok(PROMPTS[c]).cuda()).float(), dim=-1).mean(0)
                    txt.append(F.normalize(e, dim=-1))
            obj = {"model": net, "pre": pre, "text": torch.stack(txt)}
        print(f"loaded {key} in {time.time() - t0:.1f}s", flush=True)
        _loaded[key] = obj
        return obj


def tower_prob(gate_key, img):
    m = REGISTRY[gate_key]
    if m["kind"] == "qwen_gate":
        return qwen_predict("gate", img, False)["tower_p"]
    probs = predict_raw(gate_key, img)[0]
    return next(x["p"] for x in probs if x["cls"] == "tower")


def predict(key, img, want_reason=False):
    """Returns (probs sorted high to low [{"cls", "p"}], model-written reason or "", tower probability or None).
    Gated versions return probs=[{"cls": "no_tower", ...}] when the tower check says there is no telecom tower."""
    m = REGISTRY[key]
    if m["kind"] != "gated":
        probs, why = predict_raw(key, img, want_reason)
        return probs, why, None
    tp = tower_prob(m["gate"], img)
    if tp < 0.5:
        return [{"cls": "no_tower", "p": 1 - tp}], "", tp
    probs, why = predict_raw(m["inner"], img, want_reason)
    return probs, why, tp


@torch.no_grad()
def predict_raw(key, img, want_reason=False):
    """Returns (probs sorted high to low [{"cls", "p"}], model-written reason or "")."""
    m = REGISTRY[key]
    if m["kind"] == "qwen":
        d = qwen_predict(m["mode"], img, want_reason)
        return d["probs"], d.get("reason", "")
    o = _load(key)
    with _lock:
        if m["kind"] == "yolo":
            res = o["model"].predict(img, imgsz=m.get("imgsz", 640), device=0, verbose=False)[0]
            pairs = [(res.names[i], float(p)) for i, p in enumerate(res.probs.data.cpu().tolist())]
        elif m["kind"] == "timm":
            x = torch.stack([o["pad"](img), o["pad"](ImageOps.mirror(img)), o["ctr"](img)]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = F.softmax(o["model"](x).float(), -1).mean(0).cpu().tolist()
            pairs = list(zip(o["classes"], p))
        else:
            x = torch.stack([o["pre"](img), o["pre"](_pad_square(img))]).cuda()
            f = F.normalize(o["model"].encode_image(x).float(), dim=-1)
            logits = f @ o["text"].T * o["model"].logit_scale.exp().float()
            p = F.softmax(logits, -1).mean(0).cpu().tolist()
            pairs = list(zip(CLASSES5, p))
    return sorted(({"cls": c, "p": float(v)} for c, v in pairs), key=lambda d: -d["p"]), ""


def classify(img):  # used by predict.py: newest trained SigLIP model
    return predict("v5", img)[0]


def model_list():
    return [{"key": k, **{f: m.get(f) for f in ("family", "version", "label", "arch", "data", "acc", "acc_note", "gate_acc", "classes", "note")}}
            for k, m in REGISTRY.items() if not m.get("hidden")]


def evaluate(keys):
    """Score models on user_tests/labels.csv: photos none of the models were trained on."""
    if not (TESTS / "labels.csv").exists():
        return {"error": "user_tests\\labels.csv not found"}
    tests = list(csv.DictReader(open(TESTS / "labels.csv", encoding="utf-8-sig")))
    imgs = {t["file"]: Image.open(TESTS / t["file"]).convert("RGB") for t in tests}
    rows = []
    for k in keys:
        gated = REGISTRY[k]["kind"] == "gated"
        # Versions without a tower check cannot answer "no tower", so they are scored on tower photos only.
        mine = [t for t in tests if gated or t.get("tower", "yes") != "no"]
        per, ok, err = [], 0, None
        for t in mine:
            try:
                top = predict(k, imgs[t["file"]])[0][0]
            except Exception as e:
                err = str(e)[:120]; break
            want = "no_tower" if t.get("tower", "yes") == "no" else t["label"]
            hit = top["cls"] == want; ok += hit
            per.append({"file": t["file"], "true": want, "pred": top["cls"], "p": top["p"], "ok": hit})
        rows.append({"key": k, "label": REGISTRY[k]["label"], "correct": ok, "total": len(mine), "items": per, "error": err})
    return {"models": rows, "n": len(tests)}


def visible_keys():
    return [k for k, m in REGISTRY.items() if not m.get("hidden")]


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tower Fault Check</title>
<style>
:root{--bg:#f4f5f7;--panel:#fff;--sunk:#eef0f3;--text:#15171c;--muted:#5d6572;--line:#dde1e7;--accent:#2457e6;--accent-soft:#e7edff;
--ok:#0f7a4a;--bad:#b42318;--warn:#a15c07;--warn-soft:#fdf1df;--radius:12px}
@media (prefers-color-scheme:dark){:root{--bg:#0e1014;--panel:#161a21;--sunk:#1d222b;--text:#e8ebf0;--muted:#98a1b0;--line:#2a303b;
--accent:#7aa2ff;--accent-soft:#1d2945;--ok:#5ad19a;--bad:#ff8a7e;--warn:#f0a35a;--warn-soft:#33240f}}
*{box-sizing:border-box}html,body{margin:0}body{background:var(--bg);color:var(--text);font:15px/1.45 system-ui,"Segoe UI",sans-serif}
code{font-size:12.5px}
.app{display:grid;grid-template-columns:300px minmax(0,1fr);min-height:100vh}
aside{background:var(--panel);border-right:1px solid var(--line);padding:22px 18px;position:sticky;top:0;height:100vh;overflow:auto}
main{padding:26px 28px 60px;max-width:980px;width:100%}
h1{font-size:20px;margin:0 0 2px}.sub{color:var(--muted);margin:0 0 20px;font-size:14px}
.lbl{display:block;font-size:12px;font-weight:600;letter-spacing:.04em;text-transform:uppercase;color:var(--muted);margin:0 0 6px}
select{width:100%;font:inherit;color:var(--text);background:var(--sunk);border:1px solid var(--line);border-radius:8px;padding:9px 10px}
select:focus-visible,button:focus-visible,.drop:focus-within{outline:2px solid var(--accent);outline-offset:2px}
.minfo{margin:12px 0 18px;padding:12px;border-radius:10px;background:var(--sunk);font-size:13px}
.minfo dt{color:var(--muted);font-size:12px;margin-top:8px}.minfo dt:first-child{margin-top:0}.minfo dd{margin:1px 0 0}
.minfo .note{margin-top:10px;color:var(--warn)}
.big{font-size:22px;font-weight:650}
.toggle{display:flex;align-items:center;gap:10px;padding:10px 12px;border:1px solid var(--line);border-radius:10px;cursor:pointer;margin-bottom:22px}
.toggle input{width:16px;height:16px;accent-color:var(--accent)}
hr{border:0;border-top:1px solid var(--line);margin:4px 0 18px}
button{font:inherit;cursor:pointer;border-radius:8px;border:1px solid var(--line);background:var(--sunk);color:var(--text);padding:8px 12px}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
@media (prefers-color-scheme:dark){button.primary{color:#0e1014}}
button:disabled{opacity:.6;cursor:progress}
.bench{margin-top:10px;font-size:13px}.bench table{width:100%;border-collapse:collapse}
.bench td{padding:5px 2px;border-bottom:1px solid var(--line)}.bench td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.muted{color:var(--muted)}
.drop{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;text-align:center;
border:2px dashed var(--line);border-radius:var(--radius);background:var(--panel);padding:34px 16px;cursor:pointer;transition:border-color .15s,background .15s}
.drop:hover,.drop.over{border-color:var(--accent);background:var(--accent-soft)}
.drop strong{color:var(--accent);font-size:16px}.drop span{color:var(--muted);font-size:13px}
.bar-row{display:flex;justify-content:space-between;align-items:center;margin:18px 0 6px;gap:12px;min-height:34px}
.bar-row .muted{font-size:13px}
.card{display:grid;grid-template-columns:200px minmax(0,1fr);gap:18px;background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:14px;margin-top:12px}
.card img{width:200px;height:160px;object-fit:cover;border-radius:8px;background:var(--sunk)}
.name{color:var(--muted);font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.verdict{font-size:20px;font-weight:650;margin:2px 0 4px}.v-clean{color:var(--ok)}.v-fault{color:var(--bad)}
.chip{display:inline-block;font-size:12px;font-weight:500;padding:2px 8px;border-radius:99px;margin-left:8px;vertical-align:3px}
.chip.warn{color:var(--warn);background:var(--warn-soft)}.chip.model{color:var(--muted);background:var(--sunk)}
.why{color:var(--muted);font-size:14px;margin:2px 0 10px}
.seen{font-size:14px;margin:4px 0 6px;padding:8px 10px;border-radius:8px;background:var(--accent-soft)}
.bars{display:grid;grid-template-columns:130px minmax(0,1fr) 42px;gap:4px 10px;align-items:center;font-size:12.5px;color:var(--muted)}
.track{height:8px;background:var(--sunk);border-radius:4px;overflow:hidden}.fill{height:100%;background:var(--accent);border-radius:4px}
.cmp{width:100%;border-collapse:collapse;font-size:13.5px}.cmp th{text-align:left;font-weight:600;color:var(--muted);font-size:12px;padding:0 6px 6px}
.cmp td{padding:7px 6px;border-top:1px solid var(--line);vertical-align:middle}.cmp td.p{font-variant-numeric:tabular-nums;text-align:right;width:56px}
.tag{font-weight:600}.tag.clean{color:var(--ok)}.tag.fault{color:var(--bad)}.tag.none{color:var(--muted)}
.v-none{color:var(--muted)}.gate{font-size:13px;color:var(--ok);margin:0 0 4px}
.agree{font-size:12.5px;margin-top:8px;color:var(--muted)}
.err{color:var(--bad)}
.empty{color:var(--muted);text-align:center;padding:30px 0;font-size:14px}
@media (max-width:820px){.app{grid-template-columns:1fr}aside{position:static;height:auto;border-right:0;border-bottom:1px solid var(--line)}
main{padding:20px 16px 48px}.card{grid-template-columns:1fr}.card img{width:100%;height:220px}}
</style></head><body><div class="app">
<aside>
 <h1>Tower fault check</h1><p class="sub">Runs on this computer. Nothing is uploaded.</p>
 <label class="lbl" for="family">Model</label>
 <select id="family"></select>
 <label class="lbl" for="model" style="margin-top:12px">Version</label>
 <select id="model"></select>
 <dl class="minfo" id="minfo"></dl>
 <label class="toggle"><input type="checkbox" id="cmp"> Compare all models side by side</label>
 <hr>
 <span class="lbl">Fair benchmark</span>
 <p class="muted" style="font-size:13px;margin:0 0 10px">Scores every model on the photos in <code>user_tests\</code>, which no model was trained on.</p>
 <button class="primary" id="bench">Run benchmark</button>
 <div class="bench" id="benchout"></div>
</aside>
<main>
 <label class="drop" id="drop"><input id="file" type="file" accept="image/*" multiple hidden>
  <strong>Choose images</strong><span>or drag and drop them here &middot; JPG, PNG, WebP</span></label>
 <div class="bar-row"><span class="muted" id="count"></span><button id="clear" hidden>Clear results</button></div>
 <div id="out"><p class="empty">Results appear here. Change the model in the sidebar and existing photos are re-checked.</p></div>
</main></div>
<script>
const $=id=>document.getElementById(id);
const NICE={no_tower:'No telecom tower found',clean:'Clean',coating_peeling:'Coating peeling',rust_corrosion:'Rust / corrosion',fire:'Fire',structural_failure:'Structural failure'};
let MODELS=[],items=[];
const pct=p=>Math.round(p*100)+'%';
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function init(){
 MODELS=await (await fetch('/api/models')).json();
 const fams=[...new Set(MODELS.map(m=>m.family))];
 $('family').innerHTML=fams.map(f=>'<option>'+esc(f)+'</option>').join('');
 let saved=null;try{saved=localStorage.getItem('tf_model')}catch(e){}
 const sm=MODELS.find(m=>m.key===saved)||MODELS[0];
 $('family').value=sm.family;fillVersions(sm.key);showInfo();
}
function fillVersions(sel){const f=$('family').value;
 $('model').innerHTML=MODELS.filter(m=>m.family===f).map(m=>'<option value="'+m.key+'">'+esc(m.version)+'</option>').join('');
 if(sel&&MODELS.some(m=>m.key===sel&&m.family===f))$('model').value=sel}
function cur(){return MODELS.find(m=>m.key===$('model').value)}
function showInfo(){const m=cur();
 const acc=m.acc!=null?'<dd class="big">'+pct(m.acc)+'</dd><dd class="muted">'+esc(m.acc_note)+'</dd>':'<dd class="muted">not measured yet</dd>';
 $('minfo').innerHTML='<dt>Accuracy</dt>'+acc+'<dt>Model</dt><dd>'+esc(m.arch)+'</dd><dt>Trained on</dt><dd>'+esc(m.data)+'</dd>'
  +(m.gate_acc!=null?'<dt>Tower check accuracy</dt><dd class="big">'+pct(m.gate_acc)+'</dd><dd class="muted">telecom tower vs no tower, on photos the check never saw</dd>':'')
  +'<dt>Classes</dt><dd>'+m.classes.map(c=>NICE[c]).join(', ')+'</dd>'+(m.note?'<dd class="note">'+esc(m.note)+'</dd>':'');
}
function picked(){try{localStorage.setItem('tf_model',$('model').value)}catch(e){};showInfo();rerun()}
$('family').onchange=()=>{fillVersions();picked()};
$('model').onchange=picked;
$('cmp').onchange=rerun;
const inp=$('file'),drop=$('drop');
inp.onchange=()=>{add(inp.files);inp.value=''};
['dragover','dragenter'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.add('over')}));
['dragleave','drop'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.remove('over')}));
drop.addEventListener('drop',ev=>add(ev.dataTransfer.files));
$('clear').onclick=()=>{items=[];$('out').innerHTML='<p class="empty">Results appear here.</p>';count()};
function count(){$('count').textContent=items.length?items.length+' photo'+(items.length>1?'s':''):'';$('clear').hidden=!items.length}
function add(files){const fresh=[...files].filter(f=>f.type.startsWith('image/'));if(!fresh.length)return;
 if(!items.length)$('out').innerHTML='';
 for(const f of fresh){const it={file:f,url:URL.createObjectURL(f),el:document.createElement('div')};it.el.className='card';items.unshift(it);$('out').prepend(it.el);run(it)}
 count()}
function rerun(){items.forEach(run)}
async function run(it){const key=$('cmp').checked?'all':$('model').value;
 it.el.innerHTML='<img src="'+it.url+'" alt=""><div><div class="name"></div><div class="verdict muted">Checking...</div></div>';
 it.el.querySelector('.name').textContent=it.file.name;
 try{const r=await fetch('/api/predict?model='+key,{method:'POST',body:it.file});const d=await r.json();if(d.error)throw new Error(d.error);
  const body=key==='all'?compareHTML(d.results):singleHTML(d.results[0]);
  it.el.innerHTML='<img src="'+it.url+'" alt=""><div><div class="name"></div>'+body+'</div>';
  it.el.querySelector('.name').textContent=it.file.name;
 }catch(e){it.el.querySelector('.verdict').innerHTML='<span class="err">Could not read this image: '+esc(e.message)+'</span>'}}
function singleHTML(r){if(r.error)return '<div class="verdict err">'+esc(r.label)+': '+esc(r.error)+'</div>';
 const top=r.probs[0],clean=top.cls==='clean';
 if(top.cls==='no_tower')return '<div class="verdict v-none">No telecom tower found<span class="chip model">'+esc(r.label)+'</span></div>'
  +'<div class="why">'+esc(r.reason)+'</div><div class="seen">Tower check: '+pct(r.tower_p)+' chance of a telecom tower (needs 50%).</div>';
 const gate=r.tower_p!=null?'<div class="gate">&#10003; Telecom tower found ('+pct(r.tower_p)+')</div>':'';
 return '<div class="verdict '+(clean?'v-clean':'v-fault')+'">'+NICE[top.cls]+' '+pct(top.p)
  +(top.p<0.6?'<span class="chip warn">low confidence, check manually</span>':'')+'<span class="chip model">'+esc(r.label)+'</span></div>'
  +gate+(r.model_reason?'<div class="seen"><b>What the model sees:</b> '+esc(r.model_reason)+'</div>':'')
  +'<div class="why">'+esc(r.reason)+'</div><div class="bars">'
  +r.probs.map(x=>'<span>'+NICE[x.cls]+'</span><div class="track"><div class="fill" style="width:'+(x.p*100).toFixed(1)+'%"></div></div><span>'+pct(x.p)+'</span>').join('')+'</div>'}
function compareHTML(rs){const okr=rs.filter(r=>!r.error);const counts={};okr.forEach(r=>{const t=r.probs[0].cls;counts[t]=(counts[t]||0)+1});
 const best=Object.entries(counts).sort((a,b)=>b[1]-a[1])[0]||['clean',0];
 return '<table class="cmp"><thead><tr><th>Model</th><th>Says</th><th style="text-align:right">Conf.</th></tr></thead><tbody>'
  +rs.map(r=>{if(r.error)return '<tr><td>'+esc(r.label)+'</td><td colspan="2" class="muted">'+esc(r.error)+'</td></tr>';
  const t=r.probs[0];return '<tr><td>'+esc(r.label)+'</td><td><span class="tag '+(t.cls==='clean'?'clean':(t.cls==='no_tower'?'none':'fault'))+'">'+NICE[t.cls]+'</span>'
  +(t.p<0.6?' <span class="chip warn">low</span>':'')+'</td><td class="p">'+pct(t.p)+'</td></tr>'}).join('')
  +'</tbody></table><div class="agree">'+best[1]+' of '+okr.length+' models say '+NICE[best[0]]+'.</div>'}
$('bench').onclick=async()=>{const b=$('bench');b.disabled=true;b.textContent='Running...';$('benchout').innerHTML='';
 try{const d=await (await fetch('/api/evaluate',{method:'POST'})).json();if(d.error)throw new Error(d.error);
  $('benchout').innerHTML='<p class="muted" style="margin:10px 0 4px">'+d.n+' test photos</p><table>'
   +d.models.map(m=>'<tr><td>'+esc(m.label)+'</td><td class="n">'+(m.error?'<span class="muted" title="'+esc(m.error)+'">n/a</span>':'<b>'+m.correct+'/'+m.total+'</b>')+'</td></tr>').join('')+'</table>'
   +'<details style="margin-top:8px"><summary class="muted">Per photo</summary>'+d.models.map(m=>'<p style="margin:8px 0 2px"><b>'+esc(m.label)+'</b></p>'
   +m.items.map(i=>'<div class="muted">'+(i.ok?'&#10003; ':'&#10007; ')+esc(i.file)+': '+NICE[i.pred]+' '+pct(i.p)+(i.ok?'':' (true: '+NICE[i.true]+')')+'</div>').join('')).join('')+'</details>';
 }catch(e){$('benchout').innerHTML='<p class="err">'+esc(e.message)+'</p>'}
 b.disabled=false;b.textContent='Run benchmark'};
init();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif u.path == "/api/models":
            self._send(200, json.dumps(model_list()))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        u = urlparse(self.path)
        try:
            if u.path == "/api/evaluate":
                return self._send(200, json.dumps(evaluate(visible_keys())))
            if u.path not in ("/api/predict", "/predict"):
                return self._send(404, json.dumps({"error": "not found"}))
            key = parse_qs(u.query).get("model", ["v4"])[0]
            keys = visible_keys() if key == "all" else [key]
            if any(k not in REGISTRY or REGISTRY[k].get("hidden") for k in keys):
                return self._send(400, json.dumps({"error": "unknown model"}))
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BYTES:
                return self._send(413, json.dumps({"error": "file empty or over 30 MB"}))
            img = Image.open(io.BytesIO(self.rfile.read(n))).convert("RGB")
            results = []
            for k in keys:
                try:
                    probs, why, tp = predict(k, img, want_reason=len(keys) == 1)
                except Exception as e:
                    results.append({"key": k, "label": REGISTRY[k]["label"], "error": str(e)[:160]}); continue
                results.append({"key": k, "label": REGISTRY[k]["label"], "probs": probs, "tower_p": tp,
                                "reason": REASONS[probs[0]["cls"]], "model_reason": why})
            self._send(200, json.dumps({"results": results}))
        except Exception as e:
            self._send(400, json.dumps({"error": str(e)[:200]}))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    _load("v4")  # newest model ready immediately; the others load on first use
    print("Tower fault check running at http://127.0.0.1:8765  (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
