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
            self._send(200, run(img, mode, q.get("reason", ["0"])[0] == "1"))
        except Exception as e:
            self._send(400, {"error": str(e)[:200]})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"Qwen worker ready on 127.0.0.1:8766 (fine-tuned adapter: {ADAPTER.name if has_adapter else 'none'}, "
          f"tower check: {GATE.name if GATE else 'none'})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8766), H).serve_forever()
