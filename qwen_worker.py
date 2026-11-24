"""Qwen3.5-9B worker for the test page. Runs in the Unsloth venv, bound to 127.0.0.1:8766 only.
app.py starts it automatically; to run by hand:
  ..\\qwen35-9b-q4\\tools\\venv-unsloth\\Scripts\\python.exe -I qwen_worker.py
One 4-bit base model is loaded; the fine-tuned LoRA adapter is switched off for "untrained" mode,
so both modes share the same GPU memory.
POST /predict?mode=tuned|untrained&reason=0|1  (body = image bytes) -> {"probs": [...], "reason": str}
"""
import io, json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import qwen_cls as Q

# The version chosen on the Pipeline page (models\active.json); otherwise the adapter trained on all
# photos, then the held-out (fold 0) one.
def _active():
    try:
        n = json.loads((BASE / "models" / "active.json").read_text(encoding="utf-8")).get("fault", "")
        return [n] if n and "/" not in n and "\\" not in n else []
    except (OSError, ValueError):
        return []


ADAPTER = next((BASE / "models" / n for n in _active() + ["qwen_lora_v1", "qwen_lora_fold0"]
                if (BASE / "models" / n / "adapter_config.json").exists()), BASE / "models" / "qwen_lora_v1")
has_adapter = (ADAPTER / "adapter_config.json").exists()
model, proc = Q.load(str(ADAPTER) if has_adapter else None)
IDS = Q.letter_ids(proc)
lock = threading.Lock()
# Tower-check (gate) adapter: prefer the one trained on all photos, else the held-out one.
GATE = next((BASE / "models" / n for n in ("qwen_gate_v1", "qwen_gate_fold0")
             if (BASE / "models" / n / "adapter_config.json").exists()), None)
if GATE and has_adapter:
    model.load_adapter(str(GATE), adapter_name="gate")
    model.set_adapter("tuned")


def run_gate(img):
    with lock:
        if not (GATE and has_adapter):
            raise RuntimeError("Qwen tower-check adapter not trained yet")
        model.set_adapter("gate")
        try:
            p = Q.gate_score(model, proc, img, IDS)
        finally:
            model.set_adapter("tuned")
    return {"tower_p": p}


def run(img, mode, want_reason):
    import contextlib
    ctx = model.disable_adapter() if (has_adapter and mode == "untrained") else contextlib.nullcontext()
    with lock, ctx:
        probs = sorted(({"cls": c, "p": float(p)} for c, p in Q.score(model, proc, img, IDS)), key=lambda d: -d["p"])
        reason = Q.explain(model, proc, img, Q.LETTERS[Q.CLASSES.index(probs[0]["cls"])]) if want_reason else ""
    return {"probs": probs, "reason": reason}


# TRIAL FEATURE (fault boxes), added 2026-11-24; revert_fixit.py restores the file without it.
# The untrained base model draws the boxes: in tests it outlined the fault, while the fine-tuned adapter
# (taught only to answer a letter) often boxed the whole photo. Boxes are 0-1000 relative coordinates.
WHAT = {"rust_corrosion": "rust or corrosion", "fire": "fire, flames, smoke or burn damage",
        "structural_failure": "the collapsed, bent or broken part of the tower",
        "coating_peeling": "peeling or flaking paint or coating"}


def run_locate(img, cls):
    import re, contextlib, torch
    if cls not in WHAT:
        raise ValueError("no fault to locate")
    q = (f"This photo shows a telecom tower with {WHAT[cls]}. Locate every area in the photo that shows {WHAT[cls]}. "
         'Output a JSON list like [{"bbox_2d": [x1, y1, x2, y2], "label": "rust"}]. At most 4 boxes.')
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    text = proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    im = img.convert("RGB"); im.thumbnail((768, 768))
    ctx = model.disable_adapter() if has_adapter else contextlib.nullcontext()
    with lock, ctx:
        inp = proc(text=text, images=[im], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=200, do_sample=False)
    s = proc.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    boxes = []
    for b in re.findall(r"\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]", s):
        x1, y1, x2, y2 = (min(1000.0, max(0.0, float(v))) for v in b)
        x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
        bx = [round(x1), round(y1), round(x2), round(y2)]
        if x2 - x1 >= 8 and y2 - y1 >= 8 and bx not in boxes:
            boxes.append(bx)
    boxes = boxes[:4]
    if not has_adapter:
        return {"boxes": boxes, "dropped": 0, "source": "model"}
    # Box check (2026-11-24): the base model sometimes boxes intact parts (e.g. straight white legs under a crumpled
    # top). Each box is cut out and shown to the fine-tuned model on its own; a box is kept only if that model's top
    # answer for the cut-out is the fault being outlined. In tests the intact legs scored "clean" and every box around
    # a real fault in 11 fault photos passed.
    with lock:
        kept = [b for b in boxes if _fault_p(img, b, cls, 0.15)[0]]
        if kept:
            return {"boxes": kept, "dropped": len(boxes) - len(kept), "source": "model"}
        found = _search(img, cls)
    return {"boxes": found, "dropped": len(boxes), "source": "search" if found else "none"}


def _crop(img, b, pad):
    W, H = img.size
    x1, y1, x2, y2 = b[0] / 1000 * W, b[1] / 1000 * H, b[2] / 1000 * W, b[3] / 1000 * H
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    return img.crop((max(0, x1 - px), max(0, y1 - py), min(W, x2 + px), min(H, y2 + py))).convert("RGB")


def _fault_p(img, b, cls, pad=0.0):
    """-> (is the fine-tuned model's top answer for this part of the photo the fault?, its chance of the fault)."""
    p = dict(Q.score(model, proc, _crop(img, b, pad), IDS))
    return max(p, key=p.get) == cls, float(p[cls])


def _grid(n=4, frac=0.4):
    """n x n overlapping windows over the photo, each `frac` of its width and height (0-1000 coordinates)."""
    w = 1000 * frac
    s = (1000 - w) / (n - 1)
    return [[round(i * s), round(j * s), round(i * s + w), round(j * s + w)] for j in range(n) for i in range(n)]


def _merge(bs):
    """Join overlapping windows into one box each."""
    out = []
    for b in bs:
        b = list(b)
        hit = True
        while hit:
            hit = False
            for o in out:
                if b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3]:
                    out.remove(o); b = [min(b[0], o[0]), min(b[1], o[1]), max(b[2], o[2]), max(b[3], o[3])]; hit = True
                    break
        out.append(b)
    return out


def _search(img, cls):
    """Fallback (2026-11-24) when no box from the base model passes the check: the fine-tuned model looks at 16
    overlapping parts of the photo (4 x 4 windows, each 40% of the width and height, ~0.3 s each) and the parts it
    calls the fault are joined into outlines. On the user's collapsed tower this boxed the crumpled top and left out
    the intact legs; 3 x 3 half-size windows were too coarse, smaller ones too small to show a collapse. Caller holds
    the lock."""
    hits = [b for b in _grid() if _fault_p(img, b, cls)[0]]
    if len(hits) >= 12:  # nearly every part shows it: the fault covers most of the photo
        return [[0, 0, 1000, 1000]]
    merged = sorted(_merge(hits), key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    return merged[:3]


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        if urlparse(self.path).path == "/health":
            return self._send(200, {"ok": True, "tuned_available": has_adapter, "adapter": ADAPTER.name if has_adapter else None,
                                    "gate": GATE.name if GATE else None})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/predict":
            return self._send(404, {"error": "not found"})
        q = parse_qs(u.query)
        mode = q.get("mode", ["tuned"])[0]
        if mode == "tuned" and not has_adapter:
            return self._send(400, {"error": "fine-tuned Qwen adapter not trained yet"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            img = Image.open(io.BytesIO(self.rfile.read(n))).convert("RGB")
            if mode == "gate":
                return self._send(200, run_gate(img))
            if mode == "locate":
                return self._send(200, run_locate(img, q.get("cls", [""])[0]))
            self._send(200, run(img, mode, q.get("reason", ["0"])[0] == "1"))
        except Exception as e:
            self._send(400, {"error": str(e)[:200]})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"Qwen worker ready on 127.0.0.1:8766 (fine-tuned adapter: {ADAPTER.name if has_adapter else 'none'}, "
          f"tower check: {GATE.name if GATE else 'none'})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8766), H).serve_forever()
