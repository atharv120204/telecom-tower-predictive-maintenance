"""Sandbox: telecom tower fault check with Qwen3.5-9B (tower check + fine-tuned). Binds to 127.0.0.1 only.
Run:  venv\\Scripts\\python.exe -I app.py     then open http://127.0.0.1:8765
Sign-in is required. The first visit from this computer creates the first account; manage accounts with
manage_users.py. Put the company logo at static\\minfy_logo.svg (or .png / .jpg / .webp).
The older multi-model page (SigLIP, YOLO, untrained versions, benchmark) is kept in meta\\app_multi_model.py.
"""
import io, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))  # python -I leaves the script folder off the path
import auth
import deploy
import trainer
import pipeline_page
import fixit  # TRIAL FEATURE "Fix it" + fault boxes (2026-11-24); revert_fixit.py removes it
STATIC = BASE / "static"
MAX_BYTES = 30 * 1024 * 1024
LOGO_TYPES = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
REASONS = {
    "clean": "No visible fault at this resolution. Fine rust or peeling may not show in distant photos.",
    "coating_peeling": "Paint or galvanizing flaking or chipped with bare metal showing. Caused by weathering, UV and moisture; often a precursor to rust.",
    "rust_corrosion": "Orange-brown rust on steel or hardware. Caused by moisture or salt exposure, a failed coating, or rusting fasteners.",
    "fire": "Flames, smoke or fresh burn damage on the tower, antennas or equipment. Causes include electrical faults, battery or generator fires, lightning, wildfire, arson.",
    "no_tower": "No telecom tower found in this photo, so no fault check was run. Power pylons, utility poles, cranes and other structures do not count.",
    "structural_failure": "Tower collapsed, bent, leaning or buckled. Causes include storm or tornado winds, ice loading, overload, foundation or corrosion failure.",
}


def _acc(name):
    f = BASE / name
    return json.loads(f.read_text(encoding="utf-8"))["accuracy"] if f.exists() else None


# Both measured on photos the scoring model never saw (fold 0 held out).
MODEL = {"name": "Qwen3.5-9B, tower check + fine-tuned",
         "fault_acc": _acc("qwen_lora_fold0_eval.json"),
         "gate_acc": _acc("qwen_gate_eval_qwen_gate_fold0_fold0.json")}

def _csv_counts(rel):
    import csv
    from collections import Counter
    f = BASE / rel
    return dict(Counter(r["label"] for r in csv.DictReader(open(f, encoding="utf-8-sig")))) if f.exists() else {}


FAULT_DATA = _csv_counts("dataset4/dataset_index.csv")   # photos per class behind qwen_lora_v1
GATE_DATA = _csv_counts("gate_dataset/dataset_index.csv")  # tower / no_tower photos behind the tower check


def model_info():
    """What the page shows about the model in use. v1's fault score is the fold-0 held-out estimate;
    a version trained on the Pipeline page shows its score on the fixed check photos."""
    act = trainer.active_name()
    m = dict(MODEL, version=act, version_label=("v" + act.rsplit("_v", 1)[1]) if act and "_v" in act else act,
             fault_note="5 classes, unseen photos", training=trainer.running())
    if act and act != "qwen_lora_v1":
        ev = ((trainer._read(trainer.MODELS / act / "eval.json") or {}).get("check")) or {}
        m["fault_acc"] = ev["new"] / ev["n"] if ev.get("n") else None
        m["fault_note"] = f"5 classes, {ev.get('n', 0)} check photos"
    return m


QWEN_URL = "http://127.0.0.1:8766"
QWEN_PY = BASE.parent / "qwen35-9b-q4" / "tools" / "venv-unsloth" / "Scripts" / "python.exe"
_qwen_proc = None
_qwen_lock = threading.Lock()


def qwen_ready():
    import urllib.request
    try:
        urllib.request.urlopen(QWEN_URL + "/health", timeout=1)
        return True
    except Exception:
        return False


def ensure_qwen():
    """Start the Qwen worker (separate Unsloth venv) if it is not already running."""
    global _qwen_proc
    import subprocess
    with _qwen_lock:
        if qwen_ready():
            return
        if _qwen_proc is None or _qwen_proc.poll() is not None:
            log = open(BASE / "qwen_worker.log", "w", encoding="utf-8")
            _qwen_proc = subprocess.Popen([str(QWEN_PY), "-I", str(BASE / "qwen_worker.py")], cwd=str(BASE),
                                          stdout=log, stderr=subprocess.STDOUT)
        for _ in range(240):
            if qwen_ready():
                return
            if _qwen_proc.poll() is not None:
                raise RuntimeError("Qwen worker failed to start; see qwen_worker.log")
            time.sleep(1)
        raise RuntimeError("Qwen worker did not start in 4 minutes")


def stop_qwen():
    """Stop the model worker (frees the GPU for training, or to load another version)."""
    global _qwen_proc
    import subprocess
    with _qwen_lock:
        if _qwen_proc is not None and _qwen_proc.poll() is None:
            _qwen_proc.terminate()
            try:
                _qwen_proc.wait(30)
            except subprocess.TimeoutExpired:
                _qwen_proc.kill(); _qwen_proc.wait(10)
        _qwen_proc = None
        if qwen_ready():  # a worker this server did not start (e.g. left over): stop it by its port
            out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True).stdout
            for ln in out.splitlines():
                f = ln.split()
                if len(f) >= 5 and f[1] == "127.0.0.1:8766" and f[3] == "LISTENING":
                    subprocess.run(["taskkill", "/PID", f[4], "/F"], capture_output=True)
        for _ in range(30):
            if not qwen_ready():
                break
            time.sleep(1)
        time.sleep(2)  # let the GPU memory be released


def start_qwen_bg():
    def go():
        try:
            ensure_qwen()
        except Exception as e:
            print("Qwen worker problem:", e, flush=True)
    threading.Thread(target=go, daemon=True).start()


def qwen_predict(mode, img, want_reason, cls=""):
    import urllib.request, urllib.error
    from urllib.parse import quote
    if trainer.running():
        raise RuntimeError("A new model version is training, so photos can't be checked right now. "
                           "Follow its progress on the Pipeline page.")
    ensure_qwen()
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=92)
    req = urllib.request.Request(f"{QWEN_URL}/predict?mode={mode}&reason={int(want_reason)}&cls={quote(cls)}",
                                 data=buf.getvalue(), method="POST")
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=180).read())
    except urllib.error.HTTPError as e:
        d = json.loads(e.read())
    if "error" in d:
        raise RuntimeError(d["error"])
    return d


def model_predict(img, want_reason=False):
    """Tower check first, then the fault model.
    Returns (probs sorted high to low [{"cls", "p"}], model-written reason or "", tower probability).
    probs is [{"cls": "no_tower", ...}] when the tower check says there is no telecom tower."""
    tp = qwen_predict("gate", img, False)["tower_p"]
    if tp < 0.5:
        return [{"cls": "no_tower", "p": 1 - tp}], "", tp
    d = qwen_predict("tuned", img, want_reason)
    return d["probs"], d.get("reason", ""), tp


def check(img, want_reason=False):
    """The model's verdict plus the most alike photo the user corrected ("fix", TRIAL FEATURE).
    "final" is the verdict to show: the fix when the photo is at least fixit.APPLY alike, else the model's."""
    probs, why, tp = model_predict(img, want_reason)
    out = {"probs": probs, "tower_p": tp, "model_reason": why, "final": probs[0]["cls"]}
    try:
        fx = fixit.match(img)
    except Exception as e:  # the fix memory must never stop a photo from being checked
        print("fix memory problem:", e, flush=True); fx = None
    if fx:
        out["fix"] = fx
        if fx["applied"]:
            out["final"] = fx["label"]
    return out


def predict(img, want_reason=False):
    """Used by deployments and predict.py: same shape as model_predict, with a matching fix taking over."""
    d = check(img, want_reason)
    fx = d.get("fix")
    if not (fx and fx["applied"]):
        return d["probs"], d["model_reason"], d["tower_p"]
    note = (f"Set by a fix: this photo matches \"{fx['name']}\" that {fx['by']} corrected to {fx['label_name']} "
            f"({round(fx['sim'] * 100)}% alike). The model said {fixit.NICE.get(d['probs'][0]['cls'], '')} "
            f"{round(d['probs'][0]['p'] * 100)}%.")
    return [{"cls": fx["label"], "p": 1.0}], note, d["tower_p"]


def locate(img, cls):
    """Boxes around the fault (0-1000 coordinates), TRIAL FEATURE. An outline the user drew for this photo (or a
    near-identical one) wins; otherwise the model's boxes ("model"), or its part-by-part search ("search")."""
    try:
        sp = fixit.spot_match(img, cls)
    except Exception as e:  # the outline memory must never stop the model from outlining
        print("outline memory problem:", e, flush=True); sp = None
    if sp:
        return {"boxes": sp["boxes"], "dropped": 0, "source": "yours", "spot": sp}
    d = qwen_predict("locate", img, False, cls)
    return {"boxes": d["boxes"], "dropped": d.get("dropped", 0), "source": d.get("source", "model")}


def classify(img):  # used by predict.py
    return predict(img)[0]


def list_dir(path):
    """Folder browser for the Deploy wizard: sub-folders of path (or drives and common places when empty)."""
    if not path:
        home = Path.home()
        places = [("Desktop", home / "Desktop"), ("Documents", home / "Documents"), ("Pictures", home / "Pictures"),
                  ("Downloads", home / "Downloads"), ("OneDrive", home / "OneDrive")]
        return {"path": "", "parent": None, "images": 0,
                "dirs": [{"name": n, "path": str(p), "place": True} for n, p in places if p.is_dir()]
                        + [{"name": d.rstrip("\\"), "path": d, "drive": True} for d in os.listdrives()]}
    p = Path(path)
    if not p.is_absolute() or not p.is_dir():
        raise ValueError("Folder not found: " + path)
    dirs, images = [], 0
    try:
        for c in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if c.name.startswith((".", "$")) or c.name in ("System Volume Information",):
                continue
            try:
                if c.is_dir():
                    dirs.append({"name": c.name, "path": str(c)})
                elif c.suffix.lower() in deploy.IMG_EXT:
                    images += 1
            except OSError:
                pass
            if len(dirs) >= 1000:
                break
    except PermissionError:
        raise ValueError("No permission to open " + path)
    parent = str(p.parent) if p.parent != p else ""
    return {"path": str(p), "parent": parent, "dirs": dirs, "images": images}


def logo_file():
    return next((STATIC / ("minfy_logo" + e) for e in LOGO_TYPES if (STATIC / ("minfy_logo" + e)).exists()), None)


BASE_CSS = r"""
/* Design (2026-11-27): from the Google Stitch redesign (design\stitch\). Minfy blue #1C55BB, Minfy yellow #FFD403 as the
   highlight only (fault outlines, current step), slate greys, severity red / amber / green / grey. */
:root{--bg:#f8fafc;--panel:#fff;--sunk:#f1f5f9;--text:#0f172a;--text2:#334155;--muted:#64748b;--line:#e2e8f0;--line2:#cbd5e1;
--accent:#1c55bb;--accent-h:#164496;--accent-soft:#eef3fc;--accent-line:#bfd0f0;--hl:#ffd403;
--ok:#15803d;--ok-dot:#16a34a;--ok-soft:#f0fdf4;--ok-line:#bbf7d0;--bad:#b91c1c;--bad-dot:#dc2626;--bad-soft:#fef2f2;--bad-line:#fecaca;
--warn:#b45309;--warn-dot:#d97706;--warn-soft:#fffbeb;--warn-line:#fde68a;--grey-dot:#94a3b8;
--radius:8px;--shadow:0 1px 2px rgba(15,23,42,.05);--shadow-lg:0 12px 32px rgba(15,23,42,.12);
--sans:"Inter","Segoe UI",system-ui,-apple-system,sans-serif;--head:"IBM Plex Sans","Segoe UI",system-ui,sans-serif;--mono:ui-monospace,"Cascadia Mono",Consolas,monospace;color-scheme:light}
/* Theme: follows Windows unless the Light / Dark button picked one (saved in this browser, <html data-theme="light|dark">). */
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){/*DARK*/}}
:root[data-theme=dark]{/*DARK*/}
*{box-sizing:border-box}[hidden]{display:none!important}html,body{margin:0}
body{background:var(--bg);color:var(--text);font:14px/1.5 var(--sans);-webkit-font-smoothing:antialiased}
h1,h2,h3,h4{font-family:var(--head);letter-spacing:-.01em;color:var(--text)}
code{font-family:var(--mono);font-size:.92em}
button{font:inherit;font-size:13.5px;font-weight:500;cursor:pointer;border-radius:6px;border:1px solid var(--line);background:var(--panel);color:var(--text2);padding:7px 12px;transition:background .12s,border-color .12s,color .12s}
button:hover:not(:disabled){background:var(--sunk)}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff;font-weight:600}
button.primary:hover:not(:disabled){background:var(--accent-h);border-color:var(--accent-h)}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]) button.primary{color:#0b1120}}:root[data-theme=dark] button.primary{color:#0b1120}
button.outline{color:var(--accent);border-color:var(--accent-line)}button.outline:hover:not(:disabled){background:var(--accent-soft)}
button:disabled{opacity:.55;cursor:progress}
button.danger{color:var(--bad)}
button:focus-visible,input:focus-visible,select:focus-visible,a:focus-visible,.drop:focus-within{outline:2px solid var(--accent);outline-offset:2px}
.brand{display:flex;align-items:center;min-width:0}.brand img{height:24px;width:auto;display:block}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]) .brand img{background:#fff;padding:4px 8px;border-radius:6px;box-sizing:content-box}}
:root[data-theme=dark] .brand img{background:#fff;padding:4px 8px;border-radius:6px;box-sizing:content-box}
.themebtn{display:inline-flex;align-items:center;gap:6px;white-space:nowrap}.themebtn svg{width:15px;height:15px;flex:none}
@media (max-width:480px){.themebtn span{display:none}}
.wordmark{font-weight:700;font-size:16px;letter-spacing:.01em;white-space:nowrap;color:var(--accent)}
.muted{color:var(--muted)}.err{color:var(--bad)}
/* top bar (Sandbox and Pipeline) */
.top{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:14px;height:56px;padding:0 24px;background:var(--panel);border-bottom:1px solid var(--line)}
.top .sep{width:1px;height:18px;background:var(--line);flex:none}
.top .prod{font:600 14px/1.2 var(--head);color:var(--text);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.top .spacer{flex:1}
.top button,.top a.btn{padding:6px 12px;font-size:13px}
.who{font-size:13px;color:var(--text2);font-weight:500;white-space:nowrap;padding-left:14px;border-left:1px solid var(--line)}
a.btn{font:inherit;font-weight:500;text-decoration:none;border-radius:6px;color:var(--text2);white-space:nowrap}
a.btn:hover{color:var(--text);background:var(--sunk)}
.status{display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:500;padding:3px 10px;border-radius:99px;border:1px solid var(--line);background:var(--sunk);color:var(--muted);white-space:nowrap}
.status.ready{color:var(--ok);background:var(--ok-soft);border-color:var(--ok-line)}
.status.ready::before{content:"";width:6px;height:6px;border-radius:50%;background:var(--ok-dot)}
/* shared bits */
.pill{display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:500;padding:2px 9px;border-radius:99px;border:1px solid var(--line);background:var(--sunk);color:var(--muted);white-space:nowrap}
.pill::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor;opacity:.8}
.pill.on{color:var(--ok);background:var(--ok-soft);border-color:var(--ok-line)}
.pill.run{color:var(--accent);background:var(--accent-soft);border-color:var(--accent-line)}.pill.run::before{display:none}
.pill.done{color:var(--muted)}
.spin{display:inline-block;width:12px;height:12px;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;animation:spin .8s linear infinite;vertical-align:-2px;margin-right:7px;flex:none}
@keyframes spin{to{transform:rotate(360deg)}}
.prog{height:6px;background:var(--sunk);border-radius:99px;overflow:hidden;margin:10px 0}
.prog i{display:block;height:100%;background:var(--accent);border-radius:99px;transition:width .5s}
.prog.ind i{width:35%;animation:ind 1.3s ease-in-out infinite}
@keyframes ind{from{transform:translateX(-100%)}to{transform:translateX(290%)}}
@media (prefers-reduced-motion:reduce){.spin{animation-duration:2.5s}.prog.ind i{animation-duration:3s}}
.toast{position:fixed;left:50%;bottom:24px;transform:translateX(-50%);z-index:60;background:var(--text);color:var(--bg);padding:10px 16px;border-radius:8px;font-size:13.5px;box-shadow:var(--shadow-lg);transition:opacity .4s;max-width:calc(100vw - 32px)}
.toast.out{opacity:0}
@media (max-width:820px){.top{height:auto;min-height:56px;padding:10px 16px;gap:10px;flex-wrap:wrap}.who,.top .sep{display:none}.top .prod{order:5;flex-basis:100%;font-size:13.5px}}
@media (max-width:480px){.top .status{display:none}}
/* Wide screens (2026-11-27): scale the page up so it fills the width instead of leaving wide empty sides. Text, boxes and
   photos all grow together. Only the top bar, the page body and the sign-in block are scaled; pop-ups (photo viewer,
   Deploy wizard, hover previews) are outside these and keep their normal size so their full-screen fitting still works. */
.top,main,.wrap{zoom:var(--z,1)}
@media (min-width:1440px){:root{--z:1.1}}
@media (min-width:1600px){:root{--z:1.2}}
@media (min-width:1900px){:root{--z:1.3}}
@media (min-width:2200px){:root{--z:1.45}}
"""
DARK_VARS = """--bg:#0b1120;--panel:#111827;--sunk:#1e293b;--text:#e2e8f0;--text2:#cbd5e1;--muted:#94a3b8;--line:#1f2a3c;--line2:#334155;
--accent:#7aa2f7;--accent-h:#93b4fa;--accent-soft:#16233f;--accent-line:#2b3f6b;
--ok:#4ade80;--ok-dot:#22c55e;--ok-soft:#0f2a1c;--ok-line:#14532d;--bad:#f87171;--bad-dot:#ef4444;--bad-soft:#2b1215;--bad-line:#7f1d1d;
--warn:#fbbf24;--warn-dot:#f59e0b;--warn-soft:#2a1f0b;--warn-line:#78350f;--grey-dot:#64748b;--shadow:none;--shadow-lg:0 12px 32px rgba(0,0,0,.45);color-scheme:dark"""
BASE_CSS = BASE_CSS.replace("/*DARK*/", DARK_VARS)
LOGO_HTML = ('<span class="brand"><img src="/logo" alt="Minfy Technologies" '
             'onerror="this.hidden=true;this.nextElementSibling.hidden=false"><span class="wordmark" hidden>Minfy Technologies</span></span>')
# Light / Dark switch. THEME_HEAD goes in <head> so the saved choice applies before the page paints; THEME_BTN is the button.
THEME_HEAD = r"""<script>(function(){var d=document.documentElement,K="tf-theme",mq=matchMedia("(prefers-color-scheme: dark)");
try{var s=localStorage.getItem(K);if(s==="light"||s==="dark")d.dataset.theme=s}catch(e){}
function cur(){return d.dataset.theme||(mq.matches?"dark":"light")}
var SUN='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
MOON='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>';
function paint(){var dk=cur()==="dark";document.querySelectorAll(".themebtn").forEach(function(b){
b.innerHTML=(dk?SUN:MOON)+"<span>"+(dk?"Light":"Dark")+"</span>";var t="Switch to "+(dk?"light":"dark")+" theme";b.title=t;b.setAttribute("aria-label",t)})}
window.toggleTheme=function(){var n=cur()==="dark"?"light":"dark";d.dataset.theme=n;try{localStorage.setItem(K,n)}catch(e){}paint()};
document.addEventListener("DOMContentLoaded",paint);mq.addEventListener("change",paint)})()</script>"""
THEME_BTN = '<button type="button" class="themebtn" onclick="toggleTheme()">Theme</button>'

LOGIN_PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tower Fault Detection · Sign in</title>""" + THEME_HEAD + "<style>" + BASE_CSS + r"""
.themefix{position:fixed;top:14px;right:14px;z-index:10}
body{min-height:100vh;display:flex;align-items:center;justify-content:center;padding:40px 24px}
.wrap{width:100%;max-width:1200px;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,440px);gap:72px;align-items:center}
.intro{position:relative}
.intro>*{position:relative}
.tower-art{position:absolute;left:40px;top:-30px;width:240px;height:auto;color:var(--line);opacity:.9;pointer-events:none}
.intro .brand{margin-bottom:32px}
.kicker{display:flex;align-items:center;gap:8px;font:600 12px/1.2 var(--head);letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:0 0 12px}
.kicker::before{content:"";width:6px;height:6px;border-radius:50%;background:var(--hl)}
.intro h1{font-size:44px;line-height:1.1;margin:0 0 18px;letter-spacing:-.025em;font-weight:700}
.lead{font-size:17px;line-height:1.6;color:var(--muted);margin:0 0 30px;max-width:56ch}
.steps{list-style:none;padding:0;margin:0 0 24px;display:grid;gap:12px;max-width:620px}
.steps li{display:grid;grid-template-columns:36px minmax(0,1fr);gap:16px;align-items:start;background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:14px 18px;box-shadow:var(--shadow)}
.steps li.hi{border-left:3px solid var(--hl);padding-left:16px}
.steps .n{width:32px;height:32px;border-radius:6px;display:grid;place-items:center;background:var(--accent-soft);color:var(--accent);font:700 13px/1 var(--head)}
.steps b{display:flex;align-items:center;gap:8px;font:600 15px/1.3 var(--head);margin:1px 0 3px}
.steps li.hi b::after{content:"";width:6px;height:6px;border-radius:50%;background:var(--hl)}
.steps span{color:var(--muted);font-size:13.5px}
.facts{display:flex;flex-wrap:wrap;max-width:620px;background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:16px 0}
.facts div{flex:1 1 140px;padding:2px 22px;font:500 11px/1.4 var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.facts div+div{border-left:1px solid var(--line)}
.facts b{display:block;font:700 26px/1.2 var(--head);letter-spacing:-.02em;text-transform:none;color:var(--text);margin-bottom:2px}
.facts div:last-child b{font-size:18px;line-height:1.85;color:var(--accent)}
.box{width:100%;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:40px 40px 32px;box-shadow:var(--shadow-lg)}
.box h2{font-size:28px;margin:0 0 6px;font-weight:700}.sub{color:var(--muted);margin:0 0 30px;font-size:14px}
label{display:block;font:600 12px/1.3 var(--head);letter-spacing:.06em;text-transform:uppercase;color:var(--text2);margin:0 0 8px}
input{width:100%;font:inherit;font-size:15px;color:var(--text);background:var(--sunk);border:1px solid transparent;border-radius:6px;padding:12px 14px;margin:0 0 20px}
input:hover{border-color:var(--line)}input:focus{background:var(--panel);border-color:var(--accent)}
button.primary{width:100%;padding:13px;margin-top:6px;font-size:15px;border-radius:6px}
#msg{min-height:20px;font-size:13.5px;margin:12px 0 0;color:var(--bad)}
@media (max-width:980px){body{align-items:flex-start}.wrap{grid-template-columns:1fr;gap:32px}.intro h1{font-size:32px}.box{max-width:480px;padding:28px 24px 24px}.tower-art{display:none}}
</style></head><body>""" + THEME_BTN.replace('class="themebtn"', 'class="themebtn themefix"') + r"""<div class="wrap">
<section class="intro">
 <svg class="tower-art" viewBox="0 0 200 300" fill="none" stroke="currentColor" stroke-width="3" aria-hidden="true">
  <circle cx="100" cy="14" r="7" fill="currentColor" stroke="none"/><path d="M100 20 L36 300 M100 20 L164 300 M70 110 H130 M58 170 H142 M44 240 H156 M70 110 L142 170 M130 110 L58 170 M58 170 L156 240 M142 170 L44 240 M44 240 L164 300 M156 240 L36 300"/>
 </svg>
 """ + LOGO_HTML + r"""
 <p class="kicker">AI inspection for telecom towers</p>
 <h1>Telecom Tower Fault Detection</h1>
 <p class="lead">Upload photos of a telecom tower and the model checks it for damage in seconds, then tells you in plain words what it found
 and why, so inspection teams can see which sites need attention first.</p>
 <ol class="steps">
  <li><span class="n">01</span><div><b>Tower check</b><span>Confirms there is a telecom tower in the photo. Power pylons, utility poles and other structures are turned away.</span></div></li>
  <li class="hi"><span class="n">02</span><div><b>Fault detection</b><span>Classifies the tower as clean or as showing rust and corrosion, peeling coating, fire damage or structural failure.</span></div></li>
  <li><span class="n">03</span><div><b>Explanation</b><span>Describes what it sees in the photo, with a confidence score, and flags unsure results for a manual look.</span></div></li>
 </ol>
 <div class="facts"><div><b>__GATE__</b>tower check accuracy</div><div><b>__FAULT__</b>fault accuracy</div><div><b>Qwen3.5-9B</b>fine-tuned vision model</div></div>
</section>
<form class="box" id="f" novalidate>
 <h2 id="ttl">Sign in</h2><p class="sub" id="sub">Sign in to test the solution on your own images.</p>
 <label for="u">Username</label><input id="u" name="username" autocomplete="username" placeholder="Username" required maxlength="40">
 <label for="p">Password</label><input id="p" name="password" type="password" autocomplete="current-password" placeholder="Password" required>
 <div id="setupx" hidden><label for="p2">Repeat password</label><input id="p2" type="password" autocomplete="new-password"></div>
 <button class="primary" id="go" type="submit">Sign in &rarr;</button>
 <p id="msg" role="alert"></p>
</form></div>
<script>
const $=id=>document.getElementById(id);let setup=false;
fetch('/api/auth-state').then(r=>r.json()).then(s=>{
 if(s.setup){setup=true;$('ttl').textContent='Create the first account';$('sub').textContent='No accounts exist yet. Choose a username and a password of 8 or more characters.';
  $('setupx').hidden=false;$('p').autocomplete='new-password';$('go').textContent='Create account and sign in'}
 else if(s.blocked){$('msg').textContent='No accounts exist yet. Create one on the server computer first.'}
 $('u').focus()});
$('f').onsubmit=async e=>{e.preventDefault();const u=$('u').value.trim(),p=$('p').value;$('msg').textContent='';
 if(!u||!p){$('msg').textContent='Enter a username and password.';return}
 if(setup&&p!==$('p2').value){$('msg').textContent='The passwords do not match.';return}
 $('go').disabled=true;
 try{const r=await fetch(setup?'/api/setup':'/api/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username:u,password:p})});
  const d=await r.json();if(!r.ok)throw new Error(d.error||'Sign-in failed');location.replace('/')}
 catch(err){$('msg').textContent=err.message;$('go').disabled=false;$('p').select()}};
</script></body></html>"""
_pct = lambda v: f"{round(v * 100)}%" if v is not None else "n/a"
LOGIN_PAGE = LOGIN_PAGE.replace("__GATE__", _pct(MODEL["gate_acc"])).replace("__FAULT__", _pct(MODEL["fault_acc"]))

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sandbox · Tower Fault Detection</title>""" + THEME_HEAD + "<style>" + BASE_CSS + r"""
main{padding:32px 24px 72px;max-width:1240px;margin:0 auto}
main>h2{font-size:26px;font-weight:700;margin:0 0 6px}
.sub{color:var(--muted);margin:0 0 24px;font-size:14.5px;max-width:84ch}
/* stats */
.stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin:0}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:16px 18px;box-shadow:var(--shadow);min-width:0}
.stat .lbl{display:block;font-size:12.5px;color:var(--muted);margin-bottom:6px}
.stat b{font:700 22px/1.25 var(--head);letter-spacing:-.01em}.stat small{display:block;color:var(--muted);font-size:12px;margin-top:4px}
/* section heads */
.deps{margin:40px 0 0}
.sec-head{display:flex;flex-wrap:wrap;align-items:center;gap:8px 10px;margin:0 0 4px}.sec-head h2{margin:0;font-size:18px;font-weight:600}
.sec-head>*{white-space:nowrap}
.sec-head .spacer{flex:1}
.count{font-size:12px;font-weight:500;padding:2px 8px;border-radius:6px;background:var(--sunk);border:1px solid var(--line);color:var(--muted)}
.count:empty{display:none}
.hint{color:var(--muted);font-size:13.5px;margin:0 0 12px}
/* deployment cards (Stitch option A) */
.dep-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:16px;margin-top:14px}
.dep{position:relative;display:flex;flex-direction:column;gap:10px;background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:18px 18px 14px;box-shadow:var(--shadow);min-width:0}
.dep-top{display:flex;align-items:flex-start;gap:12px}
.dep-ic{width:36px;height:36px;border-radius:6px;background:var(--sunk);border:1px solid var(--line);display:grid;place-items:center;flex:none;color:var(--muted)}
.dep-ic svg{width:18px;height:18px;fill:none;stroke:currentColor;stroke-width:1.8}
.dep-t{flex:1;min-width:0}.dep-t b{display:block;font:600 15px/1.3 var(--head);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dep-t code{display:block;font-size:12px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;margin-top:2px}
.dep-when{font-size:13px;color:var(--muted)}
.dep-run{font-size:13px;color:var(--accent)}
.sbar{display:flex;height:8px;border-radius:99px;overflow:hidden;background:var(--sunk);gap:2px;margin-top:2px}
.sbar i{display:block;height:100%;min-width:3px}
.sbar .urgent{background:var(--bad-dot)}.sbar .attention{background:var(--warn-dot)}.sbar .good{background:var(--ok-dot)}
.sbar .review{background:var(--accent)}.sbar .no_tower,.sbar .error{background:var(--grey-dot)}
.sevs{display:flex;flex-wrap:wrap;gap:4px 14px;margin:0}
.sev{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;font-weight:500;color:var(--muted);background:none;padding:0;border:0;border-radius:0}
.sev::before{content:"";width:7px;height:7px;border-radius:50%;background:var(--grey-dot);flex:none}
.sev.urgent{color:var(--bad)}.sev.urgent::before{background:var(--bad-dot)}
.sev.attention{color:var(--warn)}.sev.attention::before{background:var(--warn-dot)}
.sev.good{color:var(--ok)}.sev.good::before{background:var(--ok-dot)}
.sev.review{color:var(--accent)}.sev.review::before{background:var(--accent)}
.sev.zero{opacity:.55}
button.sev{font:inherit;font-size:12.5px;font-weight:500;cursor:pointer;text-decoration:underline dotted;text-underline-offset:3px}
button.sev:hover:not(:disabled){background:none}
.dep-sum,.dep-meta{font-size:12.5px;color:var(--muted)}.dep-meta{display:grid;gap:2px;min-width:0}
.dep-meta span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.dep-meta code{font-size:12px}
.dep-act{display:flex;align-items:center;gap:8px;margin-top:auto;padding-top:12px;border-top:1px solid var(--line)}
.dep-act .spacer{flex:1}
.kebab{width:32px;height:32px;padding:0;display:grid;place-items:center;border-color:transparent;background:none;font-size:20px;line-height:1;color:var(--muted)}
.menu{position:absolute;right:12px;bottom:54px;z-index:8;min-width:210px;background:var(--panel);border:1px solid var(--line);border-radius:8px;box-shadow:var(--shadow-lg);padding:4px;display:flex;flex-direction:column}
.menu button{border:0;background:none;text-align:left;padding:8px 10px;border-radius:5px;font-size:13.5px}
.dep-new{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;text-align:center;min-height:210px;border:1.5px dashed var(--line2);border-radius:var(--radius);background:transparent;padding:20px;color:var(--muted);cursor:pointer;font:inherit}
.dep-new:hover:not(:disabled){border-color:var(--accent);background:var(--accent-soft)}
.dep-new .plus{width:42px;height:42px;border-radius:50%;border:1px solid var(--line);background:var(--panel);display:grid;place-items:center;font-size:24px;line-height:1;color:var(--text2);margin-bottom:6px}
.dep-new b{font:600 15px/1.3 var(--head);color:var(--text)}.dep-new span{font-size:13px;max-width:30ch}
/* sandbox */
.sandbox{margin:48px 0 14px}
.sandbox h1{font-size:18px;font-weight:600;margin:0 0 2px}.sandbox p{margin:0;color:var(--muted);font-size:13.5px}
.drop{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;text-align:center;border:1.5px dashed var(--line2);border-radius:var(--radius);background:var(--panel);padding:38px 16px;cursor:pointer;transition:border-color .15s,background .15s}
.drop:hover,.drop.over{border-color:var(--accent);background:var(--accent-soft)}
.drop strong{color:var(--accent);font-size:15px;font-weight:600}.drop span{color:var(--muted);font-size:13px}
.bar-row{display:flex;justify-content:space-between;align-items:center;margin:24px 0 2px;gap:12px;min-height:34px}
.bar-row .muted{font:600 14px/1.3 var(--head);color:var(--text)}
/* result cards */
.card{display:grid;grid-template-columns:340px minmax(0,1fr);gap:24px;background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:18px;margin-top:14px;box-shadow:var(--shadow)}
.card img{width:340px;height:255px;object-fit:cover;border-radius:6px;background:var(--sunk);display:block}
.name{font:12.5px/1.4 var(--mono);color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.verdict{font:700 22px/1.25 var(--head);letter-spacing:-.01em;margin:4px 0 6px;display:flex;align-items:center;flex-wrap:wrap;gap:4px 10px}
.verdict.muted{font:400 14px/1.4 var(--sans)}
.v-clean{color:var(--ok)}.v-fault,.v-urgent{color:var(--bad)}.v-attn{color:var(--warn)}.v-none{color:var(--muted)}
.chip{display:inline-flex;align-items:center;font:600 12px/1 var(--sans);letter-spacing:0;padding:4px 8px;border-radius:5px;border:1px solid var(--line);background:var(--sunk);color:var(--muted)}
.chip.fix{color:var(--accent);background:var(--accent-soft);border-color:var(--accent-line)}
.chip.warn{color:var(--warn);background:var(--warn-soft);border-color:var(--warn-line)}
.gate{font-size:13px;color:var(--ok);margin:0 0 10px}
.seen{font-size:13.5px;margin:6px 0 8px;padding:10px 12px;border-radius:6px;background:var(--sunk);border:1px solid var(--line);color:var(--text2)}
.seen b{color:var(--text)}
.fixnote{font-size:13.5px;margin:4px 0 8px;padding:8px 12px;border-radius:6px;border:1px solid var(--accent-line);background:var(--accent-soft);color:var(--accent)}
.nearnote{font-size:13px;margin:4px 0 8px;color:var(--muted)}
.why{color:var(--muted);font-size:13.5px;margin:4px 0 12px}
.bars{display:grid;grid-template-columns:140px minmax(0,1fr) 44px;gap:7px 14px;align-items:center;font-size:13px;color:var(--muted);max-width:660px}
.bars>span:nth-child(3n){text-align:right;font:12px/1 var(--mono)}
.bars .w{color:var(--text);font-weight:600}
.track{height:6px;background:var(--sunk);border-radius:99px;overflow:hidden}.fill{height:100%;background:var(--line2);border-radius:99px}
.fill.f-urgent{background:var(--bad-dot)}.fill.f-attn{background:var(--warn-dot)}.fill.f-clean{background:var(--ok-dot)}
.cfoot{display:flex;flex-wrap:wrap;align-items:center;gap:8px 10px;margin-top:16px;padding-top:12px;border-top:1px solid var(--line)}
.cfoot .area{flex:1 1 240px;margin:0}.cfoot .acts{margin-left:auto}
.area{font-size:12.5px;font-style:italic;color:var(--muted);display:flex;align-items:center;gap:7px}
.area i{display:inline-block;width:14px;height:10px;border:2px solid var(--hl);outline:1px solid #000;flex:none}
.area-acts,.acts{display:flex;flex-wrap:wrap;gap:8px;margin:0}
.acts button,.area-acts button{padding:5px 11px;font-size:12.5px}
.fixbox{margin:12px 0 0;padding:12px 14px;border:1px solid var(--line);border-radius:8px;background:var(--sunk)}
.fixbox b{display:block;font-size:13.5px;margin:0 0 8px}.fixbox .fx-o{display:flex;flex-wrap:wrap;gap:6px}
.fixbox .fx-o button{padding:6px 11px;font-size:13px}
.empty{color:var(--muted);text-align:center;padding:36px 0;font-size:14px}
.shot{padding:0;border:0;background:none;border-radius:6px;cursor:zoom-in;display:block;position:relative;line-height:0;align-self:start;justify-self:start}
.shot:hover:not(:disabled){background:none}
.shot::after{content:"View";position:absolute;right:10px;bottom:10px;font:600 11.5px/1 var(--sans);padding:6px 9px;border-radius:5px;background:rgba(15,23,42,.72);color:#fff;opacity:.85;transition:opacity .15s}
.shot:hover::after,.shot:focus-visible::after{opacity:1}
/* photo viewer + drawing */
dialog.lb{border:0;padding:0;background:transparent;max-width:100vw;max-height:100vh;width:100vw;height:100vh;color:#fff}
dialog.lb::backdrop{background:rgba(8,12,20,.95)}
dialog.lb[open]{display:flex;flex-direction:column}
.lb-top{display:flex;align-items:center;gap:10px;padding:12px 16px}.lb-top button,#lbc{flex:none;white-space:nowrap}
@media (max-width:640px){.lb-top{flex-wrap:wrap;gap:8px}.lb-top .t{flex-basis:100%}}
.lb-top .t{flex:1;min-width:0}.lb-top .t b{display:block;font:600 16px/1.3 var(--head)}.lb-top .t span{display:block;font-size:13px;color:#cbd5e1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.lb button{background:rgba(255,255,255,.1);border-color:rgba(255,255,255,.18);color:#fff}
.lb button:hover:not(:disabled){background:rgba(255,255,255,.18)}
.lb-main{flex:1;min-height:0;display:flex;align-items:center;justify-content:center;gap:10px;padding:0 12px 16px}
.lb-main img{max-width:calc(100vw - 140px);max-height:calc(100vh - 90px);object-fit:contain;border-radius:6px;background:#000}
.lb-nav{font-size:22px;line-height:1;padding:10px 14px;flex:none}
@media (max-width:640px){.lb-main img{max-width:calc(100vw - 24px)}.lb-nav{position:fixed;bottom:16px}.lb-nav.prev{left:16px}.lb-nav.next{right:16px}}
.lb-stage{position:relative;line-height:0;flex:none}
#lbd{position:absolute;inset:0;pointer-events:none}
.lb.drawing #lbd{pointer-events:auto;cursor:crosshair;touch-action:none}
#lbd b{position:absolute;border:3px solid var(--hl);box-shadow:0 0 0 2px rgba(0,0,0,.75);background:rgba(255,212,3,.12)}
.lb .primary{background:var(--hl);border-color:var(--hl);color:#111}.lb .primary:hover:not(:disabled){background:#ffe04d;border-color:#ffe04d}.lb .primary:disabled{opacity:.45;cursor:default}
/* hover previews of sorted photos */
.pv{position:fixed;z-index:50;width:min(390px,calc(100vw - 24px));background:var(--panel);border:1px solid var(--line);border-radius:10px;box-shadow:var(--shadow-lg);padding:10px}
.pv-h{font-size:12.5px;font-weight:600;color:var(--muted);margin:0 0 8px}
.pv-g{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.pv figure{margin:0;min-width:0}.pv img{width:100%;aspect-ratio:4/3;object-fit:cover;border-radius:5px;background:var(--sunk);display:block}
.pv figcaption{font-size:11.5px;margin-top:3px;font-weight:600}
.pv figcaption span{display:block;font-weight:400;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.busy{min-height:220px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;text-align:center}
.busy .spin{width:28px;height:28px;border-width:3px;margin:0 0 6px;color:var(--accent)}.busy span{color:var(--muted);font-size:14px}
button .spin{margin-right:8px}
/* deploy wizard (Stitch "Deploy the model") */
dialog.wiz{zoom:var(--z,1);width:min(820px,calc((100vw - 24px) / var(--z,1)));max-height:calc((100vh - 24px) / var(--z,1));padding:0;border:1px solid var(--line);border-radius:12px;background:var(--panel);color:var(--text);box-shadow:var(--shadow-lg)}
dialog.wiz[open]{display:flex;flex-direction:column}
dialog.wiz::backdrop{background:rgba(15,23,42,.45);backdrop-filter:blur(2px)}
.whead{padding:20px 28px 0}
.whead h2{font-size:20px;font-weight:700;margin:0 0 16px;display:flex;justify-content:space-between;align-items:center}
.wx{border:0;background:none;font-size:24px;line-height:1;padding:2px 8px;color:var(--muted)}
.wsteps{list-style:none;display:flex;align-items:center;gap:12px;margin:0 -28px;padding:14px 28px;background:var(--sunk);border-top:1px solid var(--line);border-bottom:1px solid var(--line);overflow-x:auto}
.wsteps li{display:flex;align-items:center;gap:8px;font-size:13.5px;color:var(--muted);white-space:nowrap;flex:1 1 auto}
.wsteps li:last-child{flex:0 0 auto}
.wsteps li:not(:last-child)::after{content:"";flex:1;height:1px;background:var(--line2);min-width:14px;margin-left:4px}
.wsteps li span{width:24px;height:24px;border-radius:50%;display:grid;place-items:center;border:1px solid var(--line2);background:var(--panel);font-size:12px;font-weight:600;flex:none}
.wsteps li.on{color:var(--text);font-weight:600}.wsteps li.on span{background:var(--hl);border-color:var(--hl);color:#111}
.wsteps li.done{color:var(--text2)}.wsteps li.done span{color:var(--text2)}
.wbody{padding:24px 28px;overflow:auto;flex:1;min-height:200px}
.wbody h3{font-size:16px;font-weight:600;margin:0 0 4px}.wbody h4{font-size:14px;font-weight:600;margin:22px 0 8px}
.opts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.opt{display:flex;gap:10px;align-items:flex-start;border:1px solid var(--line);border-radius:8px;padding:12px 14px;cursor:pointer;background:var(--panel)}
.opt:hover{border-color:var(--line2)}
.opt:has(input:checked){border-color:var(--accent);background:var(--accent-soft)}
.opt>input{margin-top:3px;accent-color:var(--accent);width:16px;height:16px;flex:none}
.opt b{display:block;font-size:14px;font-weight:600}.opt small{display:block;color:var(--muted);font-size:12.5px;margin-top:1px}.opt.wide{grid-column:1/-1}
.tree{display:flex;flex-wrap:wrap;gap:6px}
.fchip{display:inline-flex;align-items:center;gap:6px;font-size:13px;padding:4px 10px;border-radius:6px;background:var(--sunk);border:1px solid var(--line)}
svg.ic{width:15px;height:15px;fill:var(--warn-dot);flex:none}
.lbl2{display:block;font:600 14px/1.3 var(--head);margin:18px 0 8px}
.frow{display:flex;gap:8px}.frow input{flex:1}
.wbody input:not([type=checkbox]):not([type=radio]),.wbody select{font:inherit;font-size:14px;color:var(--text);background:var(--panel);border:1px solid var(--line2);border-radius:6px;padding:9px 12px;min-width:0}
.frow input{font-family:var(--mono)!important;font-size:13.5px!important}
.wbody input:focus-visible,.wbody select:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.chk{display:flex;align-items:center;gap:8px;font-size:14px;margin:12px 0 0;cursor:pointer}.chk input{accent-color:var(--accent);width:16px;height:16px}
.fcheck{margin-top:14px;font-size:13.5px}.fcheck div{margin:3px 0}.fcheck .ok{color:var(--ok)}
.pk{display:flex;flex-direction:column;gap:10px;margin-top:10px}
.pkhead{display:flex;gap:8px}.pkhead input{flex:1}
.pklist{border:1px solid var(--line);border-radius:8px;overflow:auto;height:min(340px,45vh);background:var(--bg)}
.pklist button{display:flex;align-items:center;gap:10px;width:100%;text-align:left;border:0;border-bottom:1px solid var(--line);border-radius:0;background:none;padding:9px 12px;font-size:14px}
.pklist button:hover:not(:disabled){background:var(--accent-soft)}
.pkfoot{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.pkfoot .hint{flex:1;margin:0}
.grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 12px}
.grid2 label{display:flex;flex-direction:column;font-size:13px;font-weight:600;gap:5px;margin-top:8px}
.sub-box{margin:8px 0 4px 26px;padding:4px 0 8px 14px;border-left:2px solid var(--line)}
.rev{display:grid;grid-template-columns:150px minmax(0,1fr);gap:10px 16px;font-size:14px;margin:16px 0 0}.rev dt{color:var(--muted)}.rev dd{margin:0;word-break:break-word}
.wfoot{display:flex;align-items:center;gap:10px;padding:16px 28px;border-top:1px solid var(--line)}.wfoot .err{flex:1;font-size:13.5px}
.wfoot button{padding:8px 18px;font-size:14px}
.tres{font-size:13.5px}
@media (max-width:640px){.opts,.grid2{grid-template-columns:1fr}.rev{grid-template-columns:1fr;gap:2px}.rev dd{margin-bottom:8px}.sub-box{margin-left:0}
.wbody{padding:16px}.whead,.wfoot{padding-left:16px;padding-right:16px}.wsteps{margin:0 -16px;padding:12px 16px}}
@media (max-width:820px){main{padding:20px 16px 48px}.stats{grid-template-columns:1fr}.card{grid-template-columns:1fr}.card img{width:100%;height:220px}
.dep-grid{grid-template-columns:1fr}.bars{grid-template-columns:110px minmax(0,1fr) 40px}}
</style></head><body>
<header class="top">""" + LOGO_HTML + r"""<span class="sep" aria-hidden="true"></span><span class="prod">Telecom Tower Fault Detection</span><span class="spacer"></span>
 <span class="status" id="status"><span class="spin" aria-hidden="true"></span>Loading model...</span><a class="btn" href="/pipeline">Pipeline</a><button class="primary" id="deploy">Deploy</button>""" + THEME_BTN + r"""<span class="who" id="who"></span><button id="logout">Sign out</button></header>
<main>
 <h2>Telecom tower fault check</h2>
 <p class="sub">Each photo is first checked for a telecom tower, then the model looks for faults (rust, peeling coating, fire,
 structural failure) and says what it sees. Runs on this computer; photos are not sent anywhere.</p>
 <div class="stats" id="stats"></div>
 <section class="deps"><div class="sec-head"><h2>Deployments</h2><span class="count" id="depcount"></span><span class="spacer"></span><button type="button" class="outline" id="depnew">+ New deployment</button></div>
  <p class="hint" style="margin:0">Watch a folder of tower photos on a schedule: each photo is sorted into a verdict folder, a report is written and you get a summary.</p>
  <div id="deps"></div></section>
 <section class="sandbox"><h1>Sandbox</h1><p>Add one or more tower photos and see what the model finds.</p></section>
 <label class="drop" id="drop"><input id="file" type="file" accept="image/*" multiple hidden>
  <strong>Choose images</strong><span>or drag and drop them here &middot; JPG, PNG, WebP</span></label>
 <div class="bar-row"><span class="muted" id="count"></span><button id="clear" hidden>Clear results</button></div>
 <div id="out"><p class="empty">Results appear here.</p></div>
</main>
<dialog class="lb" id="lb" aria-label="Photo viewer"><div class="lb-top"><div class="t"><b id="lbv"></b><span id="lbn"></span></div>
 <span id="lbc" style="font-size:13px;color:#c9ced8"></span><button type="button" id="lbo" hidden>Hide outline</button>
 <button type="button" id="lbdr" hidden>Draw the fault area</button><button type="button" id="lbu" hidden>Undo last box</button><button type="button" class="primary" id="lbsv" hidden disabled>Save outline</button>
 <button type="button" id="lbx" aria-label="Close">Close</button></div>
 <div class="lb-main"><button type="button" class="lb-nav prev" id="lbp" aria-label="Previous photo">&#8249;</button><div class="lb-stage"><img id="lbi" alt=""><div id="lbd"></div></div>
 <button type="button" class="lb-nav next" id="lbnx" aria-label="Next photo">&#8250;</button></div></dialog>
<dialog class="wiz" id="wiz" aria-labelledby="wtitle">
 <div class="whead"><h2><span id="wtitle">Deploy the model</span><button class="wx" id="wclose" type="button" aria-label="Close">&times;</button></h2><ol class="wsteps" id="wsteps"></ol></div>
 <div class="wbody" id="wbody"></div>
 <div class="wfoot"><span class="err" id="werr" role="alert"></span><button type="button" id="wback">Back</button><button type="button" class="primary" id="wnext">Next</button></div>
</dialog>
<script>
const $=id=>document.getElementById(id);
const NICE={no_tower:'No telecom tower found',clean:'Clean',coating_peeling:'Coating peeling',rust_corrosion:'Rust / corrosion',fire:'Fire',structural_failure:'Structural failure'};
let items=[];
const REASONS=""" + json.dumps(REASONS) + r""";
const pct=p=>Math.round(p*100)+'%';
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function api(url,opt){const r=await fetch(url,opt);if(r.status===401){location.replace('/login');throw new Error('Signed out')}return r}
async function init(){const d=await (await api('/api/me')).json();$('who').textContent=d.user;
 const m=d.model,stat=(l,v,s)=>'<div class="stat"><span class="lbl">'+l+'</span><b>'+v+'</b>'+(s?'<small>'+s+'</small>':'')+'</div>';
 $('stats').innerHTML=stat('Tower check accuracy',m.gate_acc!=null?pct(m.gate_acc):'n/a','tower vs no tower, unseen photos')
  +stat('Fault accuracy',m.fault_acc!=null?pct(m.fault_acc):'n/a',esc(m.fault_note||''))
  +stat('Model version',esc(m.version_label||'v1'),'Qwen3.5-9B fine-tuned, 4-bit, with tower check');
 poll()}
async function poll(){let wait=3000;try{const d=await (await api('/api/status')).json();
 if(d.training){$('status').innerHTML=SPIN+'Training a new version';$('status').className='status'}
 else if(d.ready){$('status').textContent='Model ready';$('status').className='status ready';wait=15000}
 else{$('status').innerHTML=SPIN+'Loading model...';$('status').className='status'}}catch(e){}
 setTimeout(poll,wait)}
$('logout').onclick=async()=>{await fetch('/api/logout',{method:'POST'});location.replace('/login')};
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
// TRIAL FEATURE (2026-11-24): "Wrong? Fix it" + fault outline. revert_fixit.py restores the page without it.
const FAULTS=['coating_peeling','rust_corrosion','fire','structural_failure'];
const FIX_OPTS=['clean','coating_peeling','rust_corrosion','fire','structural_failure','no_tower'];
const FIXNAME={...NICE,no_tower:'No telecom tower'};
const modelTop=r=>r.probs[0].cls;
const fin=it=>it.myFix?it.myFix.label:it.res.final;
async function run(it){
 it.el.innerHTML=shot(it)+'<div><div class="name"></div><div class="verdict muted">'+SPIN+'Checking...</div></div>';
 it.el.querySelector('.name').textContent=it.file.name;
 try{const r=await api('/api/predict',{method:'POST',body:it.file});const d=await r.json();if(d.error)throw new Error(d.error);
  it.res=d;render(it);area(it);
 }catch(e){it.el.querySelector('.verdict').innerHTML='<span class="err">Could not check this image: '+esc(e.message)+'</span>'}}
function render(it){if(!it.res)return;it.el.innerHTML=shot(it)+'<div><div class="name"></div>'+resultHTML(it)+'</div>';it.el.querySelector('.name').textContent=it.file.name}
const outlined=it=>it.res&&it.box&&it.box.state==='done'&&FAULTS.includes(fin(it));
const shot=it=>'<button type="button" class="shot" aria-label="View '+esc(it.file.name)+' larger"><img src="'+(outlined(it)?it.box.url:it.url)+'" alt=""></button>';
function verdictText(it){const r=it.res;if(!r)return 'Checking...';const f=fin(it);
 if(it.myFix)return FIXNAME[f]+' (your fix)';if(r.fix&&r.fix.applied)return FIXNAME[f]+' (from your fix)';
 const t=r.probs[0];return t.cls==='no_tower'?'No telecom tower found':NICE[t.cls]+' '+pct(t.p)}
let lbAt=0,lbOut=true;
function lbShow(i){if(!items.length)return;drawEnd();lbAt=(i+items.length)%items.length;const it=items[lbAt],ob=outlined(it);
 $('lbdr').hidden=!(it.res&&it.box&&it.box.state!=='loading'&&FAULTS.includes(fin(it)));
 $('lbdr').textContent=it.box&&it.box.source==='yours'?'Redraw outline':it.box&&it.box.state==='done'?'Wrong spot? Draw it':'Draw the fault area';
 $('lbi').src=ob&&lbOut?it.box.url:it.url;$('lbi').alt=it.file.name;$('lbv').textContent=verdictText(it);$('lbn').textContent=it.file.name;
 $('lbo').hidden=!ob;$('lbo').textContent=lbOut?'Hide outline':'Show outline';
 $('lbc').textContent=items.length>1?(lbAt+1)+' of '+items.length:'';$('lbp').hidden=$('lbnx').hidden=items.length<2;
 if(!$('lb').open)$('lb').showModal();lbFit()}
$('lbo').onclick=()=>{lbOut=!lbOut;lbShow(lbAt)};
function outline(url,bx){return new Promise((ok,no)=>{const im=new Image();im.onerror=no;im.onload=()=>{
 const s=Math.min(1,1600/Math.max(im.naturalWidth,im.naturalHeight)),c=document.createElement('canvas');
 c.width=Math.round(im.naturalWidth*s);c.height=Math.round(im.naturalHeight*s);const g=c.getContext('2d');g.drawImage(im,0,0,c.width,c.height);
 const lw=Math.max(3,Math.round(c.width/220));
 for(const b of bx){const x=b[0]/1000*c.width,y=b[1]/1000*c.height,w=(b[2]-b[0])/1000*c.width,h=(b[3]-b[1])/1000*c.height;
  g.lineWidth=lw+3;g.strokeStyle='rgba(0,0,0,.8)';g.strokeRect(x,y,w,h);g.lineWidth=lw;g.strokeStyle='#ffd400';g.strokeRect(x,y,w,h)}
 c.toBlob(bl=>bl?ok(URL.createObjectURL(bl)):no(new Error('could not draw')),'image/jpeg',.9)};im.src=url})}
async function area(it,force){const c=fin(it);
 if(!FAULTS.includes(c)){if(it.box){it.box=null;render(it)}return}
 if(!force&&it.box&&it.box.cls===c)return;
 const b={cls:c,state:'loading'};it.box=b;render(it);
 try{const r=await api('/api/locate?cls='+c,{method:'POST',body:it.file});const d=await r.json();if(d.error)throw new Error(d.error);
  if(it.box!==b)return;
  b.dropped=d.dropped||0;b.source=d.source||'model';b.spot=d.spot||null;
  const all=d.boxes||[],part=b.source==='yours'?all:all.filter(x=>(x[2]-x[0])*(x[3]-x[1])<900000);
  if(!all.length)b.state='none';else if(!part.length)b.state='whole';else{b.boxes=part;b.url=await outline(it.url,part);b.state='done'}
 }catch(e){if(it.box!==b)return;b.state='error';b.err=e.message}
 render(it);if($('lb').open&&items[lbAt]===it&&!drawing)lbShow(lbAt)}
const drawBtn=t=>'<button type="button" data-act="draw">'+t+'</button>';
function areaHTML(it){const b=it.box;if(!b||!FAULTS.includes(fin(it)))return '';
 if(b.state==='loading')return '<div class="area">'+SPIN+'Finding where the fault is...</div>';
 if(b.state==='done'&&b.source==='yours')return '<div class="area"><i></i>Your outline'+(b.spot&&b.spot.name&&b.spot.name!==it.file.name?' (drawn on "'+esc(b.spot.name)+'", which looks the same)':'')
  +'. Photos that look the same get it too, and it is saved for the next training run.</div><div class="area-acts">'+drawBtn('Redraw')+'<button type="button" data-act="unspot">Remove my outline</button></div>';
 const wrong='<div class="area-acts">'+drawBtn('Wrong spot? Draw it')+'</div>';
 if(b.state==='done')return '<div class="area"><i></i>'+(b.source==='search'?'Fault area found by checking the photo part by part':'Fault area outlined on the photo')+' (click the photo to see it larger)</div>'+wrong;
 if(b.state==='whole')return '<div class="area">The fault covers most of the photo, so no outline is drawn.</div>'+wrong;
 if(b.state==='none')return '<div class="area">The model could not find where the fault is. Show it where, and it will remember for this photo and learn from it in the next training run.</div><div class="area-acts">'+drawBtn('Draw the fault area')+'</div>';
 return '<div class="area">Could not find the fault area: '+esc(b.err||'')+'</div><div class="area-acts">'+drawBtn('Draw it yourself')+'</div>'}
// Drawing the fault area by hand (2026-11-24): drag boxes on the photo in the viewer; saved with /api/fix/spot.
let drawing=null;
// Size the viewer photo to fill the free space (small photos are enlarged, so boxes are easy to draw); width and
// height keep the photo's shape, so the drawing layer lines up with the picture exactly.
function lbFit(){const im=$('lbi'),m=document.querySelector('.lb-main');if(!im.naturalWidth||!m)return;
 const navs=[$('lbp'),$('lbnx')].filter(x=>!x.hidden&&getComputedStyle(x).position!=='fixed').reduce((s,x)=>s+x.offsetWidth+10,0);
 const aw=Math.max(100,m.clientWidth-24-navs),ah=Math.max(100,m.clientHeight-16),s=Math.min(aw/im.naturalWidth,ah/im.naturalHeight,4);
 im.style.maxWidth=im.style.maxHeight='none';im.style.width=Math.round(im.naturalWidth*s)+'px';im.style.height=Math.round(im.naturalHeight*s)+'px'}
$('lbi').addEventListener('load',lbFit);addEventListener('resize',()=>{if($('lb').open)lbFit()});
function drawOpen(i){const it=items[i];if(!it||!FAULTS.includes(fin(it)))return;lbAt=i;drawing={it,boxes:[],cur:null};
 $('lb').classList.add('drawing');$('lbi').src=it.url;$('lbi').alt=it.file.name;
 $('lbv').textContent='Draw where the '+NICE[fin(it)].toLowerCase()+' is';
 $('lbn').textContent='Drag a box around each place that shows it (up to 4), then Save outline. '+it.file.name;
 $('lbo').hidden=$('lbdr').hidden=$('lbp').hidden=$('lbnx').hidden=true;$('lbc').textContent='';
 $('lbu').hidden=$('lbsv').hidden=false;$('lbx').textContent='Cancel';drawPaint();if(!$('lb').open)$('lb').showModal();lbFit()}
function drawEnd(){if(!drawing)return;drawing=null;$('lb').classList.remove('drawing');$('lbd').innerHTML='';
 $('lbu').hidden=$('lbsv').hidden=true;$('lbx').textContent='Close'}
function drawPaint(){if(!drawing)return;const all=drawing.boxes.concat(drawing.cur?[drawing.cur]:[]);
 $('lbd').innerHTML=all.map(b=>'<b style="left:'+b[0]/10+'%;top:'+b[1]/10+'%;width:'+(b[2]-b[0])/10+'%;height:'+(b[3]-b[1])/10+'%"></b>').join('');
 $('lbu').disabled=!drawing.boxes.length;$('lbsv').disabled=!drawing.boxes.length}
function drawAt(e){const r=$('lbd').getBoundingClientRect();
 return [Math.round(Math.min(1000,Math.max(0,(e.clientX-r.left)/r.width*1000))),Math.round(Math.min(1000,Math.max(0,(e.clientY-r.top)/r.height*1000)))]}
$('lbd').addEventListener('pointerdown',e=>{if(!drawing||drawing.boxes.length>=4)return;e.preventDefault();$('lbd').setPointerCapture(e.pointerId);
 const [x,y]=drawAt(e);drawing.start=[x,y];drawing.cur=[x,y,x,y];drawPaint()});
$('lbd').addEventListener('pointermove',e=>{if(!drawing||!drawing.cur)return;const [x,y]=drawAt(e),[sx,sy]=drawing.start;
 drawing.cur=[Math.min(sx,x),Math.min(sy,y),Math.max(sx,x),Math.max(sy,y)];drawPaint()});
$('lbd').addEventListener('pointerup',()=>{if(!drawing||!drawing.cur)return;const c=drawing.cur;drawing.cur=null;
 if(c[2]-c[0]>=15&&c[3]-c[1]>=15)drawing.boxes.push(c);else toast('Drag to draw a box around the fault.');
 if(drawing.boxes.length>=4)toast('That is the most boxes for one photo. Save, or undo one.');drawPaint()});
$('lbu').onclick=()=>{if(drawing){drawing.boxes.pop();drawPaint()}};
$('lbdr').onclick=()=>drawOpen(lbAt);
$('lbsv').onclick=async()=>{if(!drawing||!drawing.boxes.length)return;const it=drawing.it,c=fin(it),bx=drawing.boxes.slice();
 $('lbsv').disabled=true;$('lbsv').innerHTML=SPIN+'Saving...';
 try{const r=await api('/api/fix/spot?cls='+c+'&name='+encodeURIComponent(it.file.name)+'&boxes='+encodeURIComponent(JSON.stringify(bx)),{method:'POST',body:it.file});
  const d=await r.json();if(d.error)throw new Error(d.error);
  it.box={cls:c,state:'done',source:'yours',spot:d.spot,boxes:d.spot.boxes,url:await outline(it.url,d.spot.boxes)};
  drawEnd();lbOut=true;render(it);lbShow(items.indexOf(it));
  for(const o of items)if(o!==it&&o.res&&fin(o)===c)area(o,true);
  toast('Outline saved. This photo and ones that look the same will use it, and it is added to the training photos.')
 }catch(err){toast('Could not save the outline: '+err.message)}
 finally{$('lbsv').textContent='Save outline';if(drawing)drawPaint()}};
$('lb').addEventListener('close',drawEnd);
async function rematch(except){let n=0;
 for(const o of items){if(o===except||!o.res||o.myFix)continue;
  try{const d=await (await api('/api/fix/match',{method:'POST',body:o.file})).json();if(d.error)continue;
   const before=o.res.final;o.res.fix=d.fix||undefined;o.res.final=d.fix&&d.fix.applied?d.fix.label:modelTop(o.res);
   if(o.res.final!==before&&o.res.fix&&o.res.fix.applied)n++;render(o);area(o)}catch(e){}}
 return n}
$('out').addEventListener('click',async e=>{const b=e.target.closest('button[data-act]');if(!b)return;const it=items.find(x=>x.el.contains(b));if(!it)return;
 const a=b.dataset.act;
 if(a==='fix'){it.fixing=!it.fixing;render(it);return}
 if(a==='draw'){drawOpen(items.indexOf(it));return}
 if(a==='unspot'){b.disabled=true;const sid=it.box.spot.id;try{const d=await post('/api/fix/spot/undo',{id:sid});if(d.error)throw new Error(d.error);
  toast('Your outline was removed, and its photos were taken out of the training folder.');area(it,true);
  for(const o of items)if(o!==it&&o.box&&o.box.source==='yours'&&o.box.spot&&o.box.spot.id===sid)area(o,true)}
  catch(err){b.disabled=false;toast('Could not remove the outline: '+err.message)}return}
 if(a==='pick'){it.el.querySelectorAll('.fixbox button').forEach(x=>x.disabled=true);b.innerHTML=SPIN+esc(b.textContent);
  try{const r=await api('/api/fix?label='+b.dataset.v+'&model='+encodeURIComponent(modelTop(it.res))+'&name='+encodeURIComponent(it.file.name),{method:'POST',body:it.file});
   const d=await r.json();if(d.error)throw new Error(d.error);
   it.myFix=d.fix;it.fixing=false;render(it);area(it);const n=await rematch(it);
   toast('Fix saved. '+(n?n+' other photo'+(n>1?'s':'')+' here now get'+(n>1?'':'s')+' this verdict too.':'Photos that look like this one will now get '+FIXNAME[d.fix.label]+'.'))
  }catch(err){toast('Could not save the fix: '+err.message);render(it)}return}
 if(a==='undo'){b.disabled=true;try{const d=await post('/api/fix/undo',{id:it.myFix.id});if(d.error)throw new Error(d.error);
  it.myFix=null;await rematch(null);area(it);toast('Fix removed.')}catch(err){b.disabled=false;toast('Could not undo the fix: '+err.message)}}});
$('out').addEventListener('click',e=>{const b=e.target.closest('.shot');if(!b)return;const i=items.findIndex(x=>x.el.contains(b));if(i>=0)lbShow(i)});
$('lbx').onclick=()=>$('lb').close();$('lbp').onclick=()=>lbShow(lbAt-1);$('lbnx').onclick=()=>lbShow(lbAt+1);
$('lb').addEventListener('click',e=>{if(e.target.id==='lb'||e.target.classList.contains('lb-main'))$('lb').close()});
$('lb').addEventListener('keydown',e=>{if(drawing)return;if(e.key==='ArrowLeft')lbShow(lbAt-1);else if(e.key==='ArrowRight')lbShow(lbAt+1)});
function resultHTML(it){const r=it.res,f=fin(it),top=r.probs[0],fx=r.fix,own=it.myFix,byFix=!!(own||(fx&&fx.applied));
 const vc=f==='no_tower'?'v-none':f==='clean'?'v-clean':(f==='fire'||f==='structural_failure')?'v-urgent':'v-attn';
 const said=top.cls==='no_tower'?'no telecom tower':NICE[top.cls]+' '+pct(top.p);
 let h;
 if(own)h='<div class="verdict '+vc+'">'+FIXNAME[f]+'<span class="chip fix">Your fix</span></div>'
  +'<div class="fixnote">You corrected this photo (the model said '+esc(said)+'). Photos that look like this one now get '+esc(FIXNAME[f])+'.</div>';
 else if(byFix)h='<div class="verdict '+vc+'">'+FIXNAME[f]+'<span class="chip fix">From your fix</span></div>'
  +'<div class="fixnote">Matches "'+esc(fx.name)+'", which '+esc(fx.by)+' corrected to '+esc(fx.label_name)+' ('+pct(fx.sim)+' alike). The model on its own said '+esc(said)+'.</div>';
 else if(f==='no_tower')h='<div class="verdict v-none">No telecom tower found</div>';
 else h='<div class="verdict '+vc+'">'+NICE[f]+' '+pct(top.p)+(top.p<0.6?'<span class="chip warn">low confidence, check manually</span>':'')+'</div>';
 if(!own&&fx&&!fx.applied)h+='<div class="nearnote">Looks a bit like "'+esc(fx.name)+'", corrected to '+esc(fx.label_name)+' ('+pct(fx.sim)
  +' alike). Not close enough to change the verdict, so the model\'s answer is shown.</div>';
 h+=top.cls==='no_tower'?'<div class="seen">Tower check: '+pct(r.tower_p)+' chance of a telecom tower (needs 50%).</div>'
  :'<div class="gate">&#10003; Telecom tower found ('+pct(r.tower_p)+')</div>';
 if(r.model_reason)h+='<div class="seen"><b>'+(byFix?'What the model saw on its own:':'What the model sees:')+'</b> '+esc(r.model_reason)+'</div>';
 h+='<div class="why">'+esc(REASONS[f])+'</div>';
 if(top.cls!=='no_tower')h+=(byFix?'<div class="muted" style="font-size:12.5px;margin:0 0 4px">What the model said:</div>':'')+'<div class="bars">'
  +r.probs.map((x,i)=>{const w=i===0&&!byFix?' class="w"':'',fc=i?'':x.cls==='clean'?' f-clean':(x.cls==='fire'||x.cls==='structural_failure')?' f-urgent':' f-attn';
   return '<span'+w+'>'+NICE[x.cls]+'</span><div class="track"><div class="fill'+fc+'" style="width:'+(x.p*100).toFixed(1)+'%"></div></div><span'+w+'>'+pct(x.p)+'</span>'}).join('')+'</div>';
 h+='<div class="cfoot">'+areaHTML(it);
 h+='<div class="acts">'+(own?'<button type="button" data-act="undo">Undo my fix</button>':'<button type="button" data-act="fix">'+(it.fixing?'Cancel':'Wrong? Fix it')+'</button>')+'</div></div>';
 if(it.fixing&&!own)h+='<div class="fixbox"><b>What does this photo really show?</b><div class="fx-o">'
  +FIX_OPTS.filter(k=>k!==f).map(k=>'<button type="button" data-act="pick" data-v="'+k+'">'+FIXNAME[k]+'</button>').join('')+'</div></div>';
 return h}

// ================= Deploy =================
const FOLD='<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M10 4l2 2h8a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z"/></svg>';
const DRIVE='<svg class="ic" viewBox="0 0 24 24" aria-hidden="true" style="fill:var(--muted)"><path d="M4 6h16a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2zm13 5a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3z"/></svg>';
const FMT={xlsx:['Excel (.xlsx)','Summary sheet plus a colour-coded table of every photo'],html:['HTML report','Opens in any browser, with photo thumbnails'],
 csv:['CSV','Plain table that opens in Excel or any other tool'],json:['JSON','For other software to read']};
const STEPS=['Output format','Folders','Schedule','Notifications','Review'];
const SCH=[['once','Run once','Check the photos in the folder one time, right after deploying'],['m15','Every 15 minutes'],['m60','Every hour'],
 ['daily','Once a day'],['custom','Custom interval']];
const SPIN='<span class="spin" aria-hidden="true"></span>';
const WHEN=[['always','After every check that finds new photos'],['problems','Only when a problem is found','Immediate action, attention soon, or photos the model is unsure about'],
 ['urgent','Only when something needs immediate action','Fire or structural failure']];
const HOOKS={teams:['Microsoft Teams','In Teams, open the channel > ... > Workflows > "Post to a channel when a webhook request is received", then paste the link it gives you.'],
 slack:['Slack','In Slack, add the Incoming Webhooks app to a channel, then paste the webhook link.'],
 generic:['Another app (webhook)','Any https link. It receives the full summary as JSON, so other tools (ticketing, SMS gateways, dashboards) can act on it.']};
let W=null,DEPS=[],depT=null;
const post=(u,b)=>api(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})}).then(r=>r.json());
function newW(){return {step:0,formats:['xlsx','html'],input:'',output:'',recursive:true,picking:null,pickPath:'',pkParent:null,sch:'once',daily:'08:00',cn:2,cu:60,run_now:true,
 when:'always',desktop:true,useEmail:false,email:{to:'',attach:true},mailFrom:null,useHook:false,hook:{kind:'teams',url:''},name:''}}
function openWizard(){W=newW();renderW();$('wiz').showModal()}
$('deploy').onclick=openWizard;
$('wclose').onclick=()=>$('wiz').close();
$('wback').onclick=()=>{W.step--;renderW()};
$('wnext').onclick=()=>next();
function renderW(){
 $('wsteps').innerHTML=STEPS.map((s,i)=>'<li class="'+(i===W.step?'on':i<W.step?'done':'')+'"><span>'+(i<W.step?'&#10003;':i+1)+'</span>'+s+'</li>').join('');
 $('werr').textContent='';$('wback').hidden=W.step===0||!!W.picking;$('wnext').hidden=!!W.picking;
 $('wnext').textContent=W.step===STEPS.length-1?'Deploy':'Next';$('wnext').disabled=false;
 [sFormat,sFolders,sSchedule,sNotify,sReview][W.step]();$('wbody').scrollTop=0}
function each(sel,fn){$('wbody').querySelectorAll(sel).forEach(fn)}
function buildCfg(){let s;
 if(W.sch==='once')s={type:'once'};else if(W.sch==='daily')s={type:'daily',time:W.daily};else if(W.sch==='custom')s={type:'interval',minutes:Math.round(+W.cn*+W.cu)};else s={type:'interval',minutes:+W.sch.slice(1)};
 return {name:W.name,formats:W.formats,input:W.input,output:W.output,recursive:W.recursive,schedule:s,run_now:W.run_now,
  notify:{when:W.when,desktop:W.desktop,email:W.useEmail?Object.assign({},W.email):null,webhook:W.useHook?Object.assign({},W.hook):null}}}
function schText(s){if(s.type==='once')return 'Run once';if(s.type==='daily')return 'Every day at '+s.time;const m=s.minutes;
 return m%1440===0?(m===1440?'Every day':'Every '+m/1440+' days'):m%60===0?(m===60?'Every hour':'Every '+m/60+' hours'):'Every '+m+' minutes'}

function sFormat(){
 $('wbody').innerHTML='<h3>What format do you want the results in?</h3><p class="hint">Pick one or more. A new report is written each time a check finds new photos.</p><div class="opts">'
 +Object.entries(FMT).map(([k,v])=>'<label class="opt"><input type="checkbox" value="'+k+'"'+(W.formats.includes(k)?' checked':'')+'><span><b>'+v[0]+'</b><small>'+v[1]+'</small></span></label>').join('')+'</div>';
 each('input[type=checkbox]',c=>c.onchange=()=>{W.formats=[...$('wbody').querySelectorAll('input:checked')].map(x=>x.value)})}

function sFolders(){if(W.picking)return sPicker();
 const row=(k,l)=>'<label class="lbl2" for="f_'+k+'">'+l+'</label><div class="frow"><input id="f_'+k+'" placeholder="Browse, or paste a folder path" spellcheck="false" autocomplete="off"><button type="button" data-browse="'+k+'">Browse...</button></div>';
 $('wbody').innerHTML='<h3>Which folder should it watch?</h3><p class="hint">Photos added to this folder are checked on the schedule you choose next.</p>'+row('input','Folder to watch')
 +'<label class="chk"><input type="checkbox" id="f_rec"'+(W.recursive?' checked':'')+'> Include photos in subfolders</label>'
 +'<h3 style="margin-top:26px">Where should the results go?</h3><p class="hint">Photos are copied here, sorted by verdict, with the reports. The watched folder is left as it is.</p>'+row('output','Output folder')+'<div class="fcheck" id="fcheck"></div>';
 ['input','output'].forEach(k=>{const el=$('f_'+k);el.value=W[k];el.oninput=()=>{W[k]=el.value.trim().replace(/^"|"$/g,'');clearTimeout(W.ft);W.ft=setTimeout(()=>checkF(),400)}});
 $('f_rec').onchange=ev=>{W.recursive=ev.target.checked;checkF()};
 each('[data-browse]',b=>b.onclick=()=>{W.picking=b.dataset.browse;W.pickPath=W[W.picking]||'';renderW()});
 checkF()}
async function checkF(all){if(!$('fcheck'))return null;
 if(!W.input&&!W.output&&!all){$('fcheck').innerHTML='';return null}
 const d=await post('/api/deploy/check',{input:W.input,output:W.output,recursive:W.recursive});if(!$('fcheck'))return d;
 const errs=all?d.errors:d.errors.filter(e=>!/^Choose/.test(e));
 $('fcheck').innerHTML=errs.map(e=>'<div class="err">'+esc(e)+'</div>').join('')
  +(d.images!=null?'<div class="ok">&#10003; '+d.images+' photo'+(d.images===1?'':'s')+' in the watched folder'+(d.images?' will be checked on the first run':'')+'.</div>':'')
  +(W.output&&d.output_exists===false?'<div class="muted">The output folder does not exist yet. It will be created.</div>':'')
  +(d.output_inside_input?'<div class="muted">The output folder is inside the watched folder. It is skipped when looking for new photos.</div>':'');
 return d}
function sPicker(){const k=W.picking;
 $('wbody').innerHTML='<h3>Choose the '+(k==='input'?'folder to watch':'output folder')+'</h3><div class="pk"><div class="pkhead"><button type="button" id="pkup">&#8593; Up</button>'
 +'<input id="pkpath" spellcheck="false" aria-label="Folder path"><button type="button" id="pkgo">Go</button></div><div class="pklist" id="pklist"></div>'
 +'<div class="pkfoot"><span class="hint" id="pkinfo"></span>'+(k==='output'?'<button type="button" id="pknew">New folder</button>':'')
 +'<button type="button" id="pkcancel">Cancel</button><button type="button" class="primary" id="pkok">Use this folder</button></div></div>';
 $('pkup').onclick=()=>pkLoad(W.pkParent==null?'':W.pkParent);
 $('pkgo').onclick=()=>pkLoad($('pkpath').value.trim().replace(/^"|"$/g,''));
 $('pkpath').onkeydown=ev=>{if(ev.key==='Enter'){ev.preventDefault();$('pkgo').click()}};
 $('pkcancel').onclick=()=>{W.picking=null;renderW()};
 $('pkok').onclick=()=>{W[k]=W.pickPath;W.picking=null;renderW()};
 if($('pknew'))$('pknew').onclick=async()=>{const n=prompt('Name of the new folder');if(!n)return;
  const d=await post('/api/fs/mkdir',{path:W.pickPath,name:n.trim()});if(d.error){$('pkinfo').innerHTML='<span class="err">'+esc(d.error)+'</span>';return}pkLoad(d.path)};
 pkLoad(W.pickPath)}
async function pkLoad(p){const d=await (await api('/api/fs?path='+encodeURIComponent(p))).json();
 if(d.error){$('pkinfo').innerHTML='<span class="err">'+esc(d.error)+'</span>';return}
 W.pickPath=d.path;W.pkParent=d.parent;$('pkpath').value=d.path;$('pkup').disabled=d.parent===null;$('pkok').disabled=!d.path;if($('pknew'))$('pknew').disabled=!d.path;
 $('pklist').innerHTML=d.dirs.length?d.dirs.map(x=>'<button type="button" data-p="'+esc(x.path)+'">'+(x.drive?DRIVE:FOLD)+esc(x.name)+(x.drive?' <span class="muted">drive</span>':'')+'</button>').join('')
  :'<p class="empty">No folders in here.</p>';
 $('pklist').querySelectorAll('[data-p]').forEach(b=>b.onclick=()=>pkLoad(b.dataset.p));
 $('pkinfo').textContent=d.path?(d.images+' photo'+(d.images===1?'':'s')+' directly in this folder'):'Pick a place or a drive to start.'}

function sSchedule(){
 $('wbody').innerHTML='<h3>When should it run?</h3><p class="hint">Repeating checks only look at photos that are new or changed since the last check.</p><div class="opts">'
 +SCH.map(([k,l,s])=>'<label class="opt wide"><input type="radio" name="sch" value="'+k+'"'+(W.sch===k?' checked':'')+'><span><b>'+l+'</b>'
  +(s?'<small>'+s+'</small>':'')
  +(k==='daily'?'<small>At <input type="time" id="s_time" value="'+W.daily+'"> every day</small>':'')
  +(k==='custom'?'<small>Every <input type="number" id="s_n" min="1" max="999" value="'+W.cn+'" style="width:80px"> <select id="s_u"><option value="1">minutes</option><option value="60">hours</option><option value="1440">days</option></select> (5 minutes to 7 days)</small>':'')
  +'</span></label>').join('')+'</div><label class="chk" id="s_nowrow" style="margin-top:16px"><input type="checkbox" id="s_now"'+(W.run_now?' checked':'')+'> Also run the first check right after deploying</label>'
 +'<p class="hint" style="margin-top:10px">Checks run while the Sandbox server is running on this computer.</p>';
 const sync=()=>{$('s_nowrow').hidden=W.sch==='once'};
 const pick=k=>{W.sch=k;each('input[name=sch]',r=>{r.checked=r.value===k});sync()};
 each('input[name=sch]',r=>r.onchange=()=>{W.sch=r.value;sync()});sync();
 $('s_time').onfocus=$('s_time').onclick=()=>pick('daily');$('s_time').onchange=$('s_time').oninput=ev=>{W.daily=ev.target.value;pick('daily')};
 $('s_n').onfocus=$('s_u').onfocus=$('s_n').onclick=$('s_u').onclick=()=>pick('custom');
 $('s_n').oninput=ev=>{W.cn=ev.target.value};$('s_u').value=String(W.cu);$('s_u').onchange=ev=>{W.cu=+ev.target.value};
 $('s_now').onchange=ev=>{W.run_now=ev.target.checked}}

function sNotify(){const e=W.email,h=W.hook;
 $('wbody').innerHTML='<h3>When should it notify you?</h3><div class="opts">'
 +WHEN.map(([k,l,s])=>'<label class="opt wide"><input type="radio" name="when" value="'+k+'"'+(W.when===k?' checked':'')+'><span><b>'+l+'</b>'+(s?'<small>'+s+'</small>':'')+'</span></label>').join('')+'</div>'
 +'<h3 style="margin-top:24px">How should it notify you?</h3><p class="hint">Pick any. Every notification gives the crux: how many towers need immediate action, which need attention soon, and how many are good.</p>'
 +'<div class="opts"><label class="opt wide"><input type="checkbox" id="n_desk"'+(W.desktop?' checked':'')+'><span><b>Desktop notification</b><small>Windows pop-up on this computer. Click it to open the report.</small></span></label>'
 +'<label class="opt wide"><input type="checkbox" id="n_mail"'+(W.useEmail?' checked':'')+'><span><b>Email</b><small>Summary email with the report attached.</small></span></label></div>'
 +'<div class="sub-box" id="mailbox"'+(W.useEmail?'':' hidden')+'><label class="lbl2" for="e_to">Send to</label><input id="e_to" type="text" inputmode="email" autocomplete="off" spellcheck="false" placeholder="you@company.com, team@company.com" style="width:100%">'
  +'<label class="chk"><input type="checkbox" id="e_att"'+(e.attach?' checked':'')+'> Attach the report</label>'
  +'<p class="hint" id="e_from" style="margin:8px 0 0"></p></div>'
 +'<div class="opts" style="margin-top:10px"><label class="opt wide"><input type="checkbox" id="n_hook"'+(W.useHook?' checked':'')+'><span><b>Microsoft Teams, Slack or another app</b><small>Posts the summary to a chat channel, or to any app, through a webhook link.</small></span></label></div>'
 +'<div class="sub-box" id="hookbox"'+(W.useHook?'':' hidden')+'><div class="grid2"><label>App<select id="h_kind">'+Object.entries(HOOKS).map(([k,v])=>'<option value="'+k+'">'+v[0]+'</option>').join('')+'</select></label>'
  +'<label>Webhook link<input id="h_url" placeholder="https://..."></label></div><p class="hint" id="h_help" style="margin:8px 0 0"></p></div>'
 +'<div style="margin-top:18px;display:flex;gap:10px;align-items:center;flex-wrap:wrap"><button type="button" id="n_test">Send a test notification</button><span class="tres" id="n_res"></span></div>'
 ;
 each('input[name=when]',r=>r.onchange=()=>{W.when=r.value});
 $('n_desk').onchange=ev=>{W.desktop=ev.target.checked};
 $('n_mail').onchange=ev=>{W.useEmail=ev.target.checked;$('mailbox').hidden=!W.useEmail};
 $('n_hook').onchange=ev=>{W.useHook=ev.target.checked;$('hookbox').hidden=!W.useHook};
 $('e_to').value=e.to;$('e_to').oninput=ev=>{e.to=ev.target.value.trim()};
 $('e_att').onchange=ev=>{e.attach=ev.target.checked};
 api('/api/email-sender').then(r=>r.json()).then(d=>{if(!$('e_from'))return;W.mailFrom=d.address||'';
  $('e_from').innerHTML=d.address?'Sent from '+esc(d.address)+'.':'<span class="err">Email sending is not set up on this server yet.</span> Run <code>set_email_sender.py</code> once to choose the Gmail account emails come from.'}).catch(()=>{});
 const help=()=>{$('h_help').textContent=HOOKS[h.kind][1]};
 $('h_kind').value=h.kind;$('h_kind').onchange=ev=>{h.kind=ev.target.value;help()};help();
 $('h_url').value=h.url;$('h_url').oninput=ev=>{h.url=ev.target.value.trim()};
 $('n_test').onclick=async()=>{const c=buildCfg();
  if(!c.notify.desktop&&!c.notify.email&&!c.notify.webhook){$('n_res').textContent='Pick at least one way to be notified first.';return}
  $('n_test').disabled=true;$('n_res').textContent='Sending...';
  const d=await post('/api/deploy/test-notify',{config:c});$('n_test').disabled=false;
  $('n_res').innerHTML=d.error?'<span class="err">'+esc(d.error)+'</span>':Object.entries(d.results).map(([k,v])=>esc(k)+': '+(v==='sent'?'<span style="color:var(--ok)">sent &#10003;</span>':'<span class="err">'+esc(v)+'</span>')).join(' &middot; ')}}

function sReview(){const c=buildCfg();
 if(!W.name)W.name=(W.input.split(/[\\/]/).filter(Boolean).pop()||'Deployment').replace(/:$/,'');
 const ch=[c.notify.desktop&&'Desktop notification',c.notify.email&&('Email to '+c.notify.email.to),c.notify.webhook&&HOOKS[c.notify.webhook.kind][0]].filter(Boolean);
 $('wbody').innerHTML='<h3>Review and deploy</h3><p class="hint">You can run, pause or delete this deployment later from the Deployments list.</p>'
 +'<label class="lbl2" for="r_name">Deployment name</label><input id="r_name" maxlength="60" style="width:100%">'
 +'<dl class="rev"><dt>Report format</dt><dd>'+c.formats.map(f=>FMT[f][0]).join(', ')+'</dd>'
 +'<dt>Watch</dt><dd>'+esc(c.input)+(c.recursive?' (and subfolders)':'')+'</dd><dt>Results to</dt><dd>'+esc(c.output)+'</dd>'
 +'<dt>When</dt><dd>'+(c.schedule.type==='once'?'Run once, right after deploying':schText(c.schedule)+(c.run_now?', first check right after deploying':''))+'</dd>'
 +'<dt>Notify</dt><dd>'+(ch.length?esc(ch.join(', '))+'<br><span class="muted">'+WHEN.find(w=>w[0]===c.notify.when)[1]+'</span>':'<span class="err">No notifications chosen</span>')+'</dd></dl>';
 $('r_name').value=W.name;$('r_name').oninput=ev=>{W.name=ev.target.value}}

async function next(){const err=t=>{$('werr').textContent=t};
 if(W.step===0&&!W.formats.length)return err('Pick at least one format.');
 if(W.step===1){const b=$('wnext');b.disabled=true;b.innerHTML=SPIN+'Checking folders...';
  let d;try{d=await checkF(true)}finally{b.disabled=false;b.textContent='Next'}
  if(d&&d.errors.length)return err(d.errors[0])}
 if(W.step===2){const s=buildCfg().schedule;
  if(s.type==='interval'&&!(s.minutes>=5&&s.minutes<=10080))return err('Choose a frequency between 5 minutes and 7 days.');
  if(s.type==='daily'&&!s.time)return err('Choose a time of day.')}
 if(W.step===3){if(W.useEmail&&!/^[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+([,;\s]+[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+)*[,;\s]*$/.test(W.email.to))return err('Type the email address to send to.');
  if(W.useEmail&&W.mailFrom==='')return err('Email sending is not set up on this server yet. Turn email off, or run set_email_sender.py first.');
  if(W.useHook&&!/^https:\/\//.test(W.hook.url))return err('Paste a webhook link that starts with https://')}
 if(W.step<STEPS.length-1){W.step++;return renderW()}
 const body=$('wbody').innerHTML;
 $('wnext').disabled=true;$('wback').disabled=true;$('wnext').innerHTML=SPIN+'Deploying...';
 $('wbody').innerHTML='<div class="busy">'+SPIN+'<b>Setting up your deployment</b><span>Creating the output folders and starting the first check...</span></div>';
 let d;try{d=await post('/api/deployments',buildCfg())}catch(e){d={error:e.message}}
 $('wback').disabled=false;
 if(d.error){$('wbody').innerHTML=body;sReview();$('wnext').disabled=false;$('wnext').textContent='Deploy';return err(d.error)}
 $('wiz').close();await loadDeps();
 toast(d.deployment.schedule.type==='once'||W.run_now?'Deployed. The first check is starting now.':'Deployed. First check '+rel(d.deployment.status.next_run)+'.');
 $('deps').scrollIntoView({behavior:'smooth',block:'start'})}
function toast(t){const el=document.createElement('div');el.className='toast';el.setAttribute('role','status');el.textContent=t;document.body.appendChild(el);
 setTimeout(()=>el.classList.add('out'),3800);setTimeout(()=>el.remove(),4300)}

// ---- deployments list ----
async function loadDeps(){clearTimeout(depT);
 try{const d=await (await api('/api/deployments')).json();DEPS=d.deployments;renderDeps()}catch(e){}
 depT=setTimeout(loadDeps,DEPS.some(x=>x.status.running)?2000:20000)}
function rel(ts){const s=ts-Date.now()/1000;if(s<=45)return 'now';if(s<3600)return 'in '+Math.round(s/60)+' min';
 const d=new Date(ts*1000),tm=d.toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
 return (d.toDateString()===new Date().toDateString()?'today':d.toLocaleDateString([],{weekday:'short',day:'numeric',month:'short'}))+' at '+tm}
const ago=ts=>new Date(ts*1000).toLocaleString([],{day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'});
const sev=(d,g,n,l)=>{const s=d.status.last_summary,has=n>0&&s&&(s[g+'_items']||[]).some(i=>i.copied);
 return has?'<button type="button" class="sev '+g+' has" data-dep="'+d.id+'" data-g="'+g+'" aria-label="'+n+' '+l+': show example photos">'+n+' '+l+'</button>'
  :'<span class="sev '+g+(n>0?'':' zero')+'">'+n+' '+l+'</span>'};
function runText(d){const p=d.progress;if(!p)return 'Starting';
 if(p.stage==='Checking'&&p.total)return 'Checking '+p.done+' of '+p.total;
 if(p.stage==='Loading the model')return 'Loading the model (about a minute on the first run)';return p.stage}
function progHTML(d){const p=d.progress;
 return p&&p.stage==='Checking'&&p.total?'<div class="prog"><i style="width:'+Math.max(3,Math.round(100*p.done/p.total))+'%"></i></div>':'<div class="prog ind"><i></i></div>'}
// ---- hover previews of sorted photos ----
let PV=null,pvFor=null;
function hidePV(){if(PV){PV.remove();PV=null;pvFor=null}}
function showPV(chip){if(pvFor===chip)return;hidePV();
 const d=DEPS.find(x=>x.id===chip.dataset.dep),s=d&&d.status.last_summary;if(!s)return;
 const all=(s[chip.dataset.g+'_items']||[]).filter(i=>i.copied),items=all.slice(0,6),total=s[chip.dataset.g]||all.length;if(!items.length)return;
 PV=document.createElement('div');PV.className='pv';PV.setAttribute('role','tooltip');pvFor=chip;
 PV.innerHTML='<div class="pv-h">'+esc(chip.textContent)+(total>items.length?' &middot; '+items.length+' of '+total+' shown':'')+'</div><div class="pv-g">'
  +items.map(i=>'<figure><img src="/api/deployments/thumb?id='+encodeURIComponent(d.id)+'&path='+encodeURIComponent(i.copied)+'" alt=""><figcaption>'
  +esc(i.verdict)+(typeof i.p==='number'?' '+pct(i.p):'')+'<span>'+esc(i.file)+'</span></figcaption></figure>').join('')+'</div>';
 document.body.appendChild(PV);
 const r=chip.getBoundingClientRect(),w=PV.offsetWidth,h=PV.offsetHeight,vw=document.documentElement.clientWidth;
 PV.style.left=Math.max(12,Math.min(r.left,vw-w-12))+'px';
 PV.style.top=(r.bottom+8+h>innerHeight&&r.top-8-h>0?r.top-8-h:r.bottom+8)+'px'}
document.addEventListener('mouseover',e=>{const c=e.target.closest&&e.target.closest('.sev.has');if(c)showPV(c);else if(PV&&!e.target.closest('.pv'))hidePV()});
document.addEventListener('focusin',e=>{const c=e.target.closest&&e.target.closest('.sev.has');if(c)showPV(c);else hidePV()});
document.addEventListener('click',e=>{const c=e.target.closest&&e.target.closest('.sev.has');if(c){pvFor===c?hidePV():showPV(c)}else if(!e.target.closest('.pv'))hidePV()});
document.addEventListener('keydown',e=>{if(e.key==='Escape')hidePV()});
addEventListener('scroll',hidePV,{passive:true});
// Deployment cards (2026-11-27, Stitch design option A): one card per watched folder, a results bar, Run now and a
// "..." menu for the other actions; the last card starts a new deployment.
let MENU=null;  // id of the deployment whose "..." menu is open (kept open across the automatic refresh)
const FOLDER_IC='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>';
function renderDeps(){const el=$('deps'),on=DEPS.filter(d=>d.active).length;
 $('depcount').textContent=DEPS.length?(on?on+' active':DEPS.length+' deployment'+(DEPS.length>1?'s':'')):'';
 if(MENU&&!DEPS.some(d=>d.id===MENU))MENU=null;
 el.innerHTML='<div class="dep-grid">'+DEPS.map(depHTML).join('')+'<button type="button" class="dep-new" id="dep0"><span class="plus" aria-hidden="true">+</span>'
  +'<b>'+(DEPS.length?'Watch another folder':'No deployments yet')+'</b><span>Choose a folder, a schedule and how you want to be told about the results.</span></button></div>';
 $('dep0').onclick=openWizard;
 el.querySelectorAll('[data-act]').forEach(b=>b.onclick=e=>{e.stopPropagation();
  if(b.dataset.act==='menu'){MENU=MENU===b.dataset.id?null:b.dataset.id;renderDeps();return}
  MENU=null;depAct(b.dataset.id,b.dataset.act,b)})}
document.addEventListener('click',e=>{if(MENU&&!e.target.closest('.menu')){MENU=null;renderDeps()}});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&MENU){MENU=null;renderDeps()}});
$('depnew').onclick=()=>openWizard();
function depHTML(d){const st=d.status,s=st.last_summary,n=d.notify,once=d.schedule.type==='once';
 const pill=st.running?'<span class="pill run">'+SPIN+'Checking</span>':once&&st.completed?'<span class="pill done">Completed</span>'
  :d.active&&d.held?'<span class="pill" title="'+esc(d.held)+'">Waiting for training</span>'
  :d.active?'<span class="pill on">Active</span>':'<span class="pill">Paused</span>';
 const ch=[n.desktop&&'desktop',n.email&&'email to '+n.email.to,n.webhook&&(HOOKS[n.webhook.kind]||['webhook'])[0]].filter(Boolean).join(', ')||'none';
 const when=esc(d.schedule_text)+(st.last_run?' &middot; last run '+ago(st.last_run):'')+(d.active&&!st.running&&st.next_run?' &middot; next '+rel(st.next_run):'');
 let res='<div class="dep-sum">No photos checked yet.'+(st.last_run?' The last check found no new photos.':'')+'</div>';
 if(s){const parts=[['urgent',s.urgent],['attention',s.attention],['review',s.review],['good',s.good],['no_tower',s.no_tower],['error',s.error]].filter(p=>p[1]>0),tot=parts.reduce((a,p)=>a+p[1],0)||1;
  res='<div class="sbar" role="img" aria-label="Result mix of the latest run">'+parts.map(p=>'<i class="'+p[0]+'" style="width:'+(100*p[1]/tot).toFixed(1)+'%"></i>').join('')+'</div>'
  +'<div class="sevs">'+sev(d,'urgent',s.urgent,'urgent')+sev(d,'attention',s.attention,'attention')+(s.review?sev(d,'review',s.review,'unsure'):'')+sev(d,'good',s.good,'clean')
  +(s.no_tower?sev(d,'no_tower',s.no_tower,'no tower'):'')+(s.error?sev(d,'error',s.error,'unreadable'):'')+'</div>'
  +'<div class="dep-sum">Latest results: '+esc(s.when)+', '+s.n+' new photo'+(s.n===1?'':'s')+(st.last_run&&st.last_run_new===0?'; the last check found nothing new':'')
  +(Object.keys(s).some(k=>/_items$/.test(k)&&(s[k]||[]).some(i=>i.copied))?'. Hover over a count to see example photos.':'')+'</div>'
  +(st.last_notify?'<div class="dep-sum">Notified: '+Object.entries(st.last_notify).map(([k,v])=>esc(k)+' '+(v==='sent'?'&#10003;':'<span class="err">'+esc(v)+'</span>')).join(' &middot; ')+'</div>':'')}
 const menu=MENU===d.id?'<div class="menu" role="menu">'
  +(once?'':'<button role="menuitem" data-act="'+(d.active?'pause':'resume')+'" data-id="'+d.id+'">'+(d.active?'Pause':'Resume')+'</button>')
  +'<button role="menuitem" data-act="open" data-id="'+d.id+'">Open output folder</button>'
  +(s&&s.reports&&s.reports.length?'<button role="menuitem" data-act="report" data-id="'+d.id+'">Open latest report</button>':'')
  +'<button role="menuitem" class="danger" data-act="delete" data-id="'+d.id+'">Delete</button></div>':'';
 return '<div class="dep"><div class="dep-top"><span class="dep-ic">'+FOLDER_IC+'</span><div class="dep-t"><b title="'+esc(d.name)+'">'+esc(d.name)+'</b><code title="'+esc(d.input)+'">'+esc(d.input)+'</code></div>'+pill+'</div>'
 +'<div class="dep-when">'+when+'</div>'
 +(st.running?'<div class="dep-run">'+esc(runText(d))+'...</div>'+progHTML(d):res)
 +(st.last_error?'<div class="err" style="font-size:13px">'+esc(st.last_error)+'</div>':'')
 +'<div class="dep-meta"><span title="'+esc(d.output)+'">Results in <code>'+esc(d.output)+'</code></span><span>'+d.formats.map(f=>FMT[f][0]).join(', ')+' &middot; notify: '+esc(ch)+'</span></div>'
 +'<div class="dep-act"><button class="outline" data-act="run" data-id="'+d.id+'"'+(st.running?' disabled':'')+'>'+(once&&st.runs?'Check again':'Run now')+'</button><span class="spacer"></span>'
 +'<button class="kebab" data-act="menu" data-id="'+d.id+'" aria-haspopup="menu" aria-expanded="'+(MENU===d.id)+'" aria-label="More actions for '+esc(d.name)+'">&#8942;</button></div>'+menu+'</div>'}
async function depAct(id,act,b){if(act==='delete'&&!confirm('Delete this deployment? Its output folders and reports are kept.'))return;
 b.disabled=true;const d=await post('/api/deployments/action',{id,action:act});if(d.error)alert(d.error);loadDeps()}
init();loadDeps();
</script></body></html>"""

PIPE_PAGE = pipeline_page.page(BASE_CSS, LOGO_HTML, THEME_HEAD, THEME_BTN)
LOCAL = ("127.0.0.1", "::1")


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json", headers=()):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if not ctype.startswith("image/"):
            self.send_header("Cache-Control", "no-store")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code, obj, headers=()):
        self._send(code, json.dumps(obj), headers=headers)

    def _redirect(self, to):
        self.send_response(302); self.send_header("Location", to); self.send_header("Content-Length", "0"); self.end_headers()

    def _user(self):
        return auth.user_for(self.headers.get("Cookie"))

    def _body_json(self):
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0 or n > 4096:
            raise ValueError("bad request")
        d = json.loads(self.rfile.read(n))
        return str(d.get("username", "")).strip(), str(d.get("password", ""))

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/logo":
            f = logo_file()
            if not f:
                return self._json(404, {"error": "no logo"})
            return self._send(200, f.read_bytes(), LOGO_TYPES[f.suffix.lower()],
                              headers=[("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'"),
                                       ("Cache-Control", "max-age=300")])
        if path == "/login":
            return self._redirect("/") if self._user() else self._send(200, LOGIN_PAGE, "text/html; charset=utf-8")
        if path == "/api/auth-state":
            first = not auth.has_users()
            return self._json(200, {"setup": first and self.client_address[0] in LOCAL,
                                    "blocked": first and self.client_address[0] not in LOCAL})
        user = self._user()
        if path in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html; charset=utf-8") if user else self._redirect("/login")
        if path == "/pipeline":
            return self._send(200, PIPE_PAGE, "text/html; charset=utf-8") if user else self._redirect("/login")
        if not user:
            return self._json(401, {"error": "sign in first"})
        if path == "/api/me":
            return self._json(200, {"user": user, "model": model_info()})
        if path == "/api/status":
            return self._json(200, {"ready": qwen_ready(), "training": trainer.running()})
        if path == "/api/pipeline":
            return self._json(200, {"model": model_info(), "versions": trainer.versions(), "fault_data": FAULT_DATA,
                                    "gate_data": GATE_DATA, "low_conf": deploy.LOW_CONF, "check_n": len(trainer._check_set()),
                                    "training": trainer.status(), "classes": trainer.NICE, "fixes": fixit.summary()})
        if path == "/api/train/status":
            return self._json(200, trainer.status())
        if path == "/api/deployments":
            return self._json(200, {"deployments": deploy.list_public(), "now": time.time()})
        if path == "/api/email-sender":
            return self._json(200, {"address": deploy.sender_address()})
        if path == "/api/fixes":  # TRIAL FEATURE
            return self._json(200, fixit.summary())
        if path == "/api/fixes/thumb":
            try:
                data = fixit.thumb(parse_qs(urlparse(self.path).query).get("id", [""])[0])
            except (ValueError, OSError):
                return self._json(404, {"error": "not found"})
            return self._send(200, data, "image/jpeg", headers=[("Cache-Control", "private, max-age=600")])
        if path == "/api/deployments/thumb":
            q = parse_qs(urlparse(self.path).query)
            try:
                data = deploy.thumb(q.get("id", [""])[0], q.get("path", [""])[0])
            except (ValueError, OSError):
                return self._json(404, {"error": "not found"})
            return self._send(200, data, "image/jpeg", headers=[("Cache-Control", "private, max-age=600")])
        if path == "/api/fs":
            try:
                return self._json(200, list_dir(parse_qs(urlparse(self.path).query).get("path", [""])[0]))
            except ValueError as e:
                return self._json(400, {"error": str(e)})
        self._json(404, {"error": "not found"})

    def _jbody(self, limit=65536):
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0 or n > limit:
            raise ValueError("bad request")
        d = json.loads(self.rfile.read(n))
        if not isinstance(d, dict):
            raise ValueError("bad request")
        return d

    def _deploy_post(self, path, user):
        b = self._jbody()
        if path == "/api/fs/mkdir":
            parent, name = Path(str(b.get("path", ""))), str(b.get("name", "")).strip()
            if not parent.is_absolute() or not parent.is_dir():
                raise ValueError("Open a folder first")
            if not name or any(c in name for c in '<>:"/\\|?*') or name in (".", ".."):
                raise ValueError("That folder name is not allowed")
            (parent / name).mkdir(exist_ok=True)
            return self._json(200, {"path": str(parent / name)})
        if path == "/api/deploy/check":
            errs, info = deploy.check_folders(str(b.get("input", "")), str(b.get("output", "")), bool(b.get("recursive", True)))
            return self._json(200, {"errors": errs, **info})
        if path == "/api/deploy/test-notify":
            return self._json(200, {"results": deploy.test_notify(b.get("config") or {}, b.get("id"))})
        if path == "/api/deployments":
            return self._json(200, {"deployment": deploy.create(b, user)})
        if path == "/api/deployments/action":
            dep_id, act = str(b.get("id", "")), b.get("action")
            d = deploy.get(dep_id)
            if not d:
                return self._json(404, {"error": "No such deployment"})
            if act == "run":
                if not d["status"].get("running"):
                    deploy.start_manual(dep_id)
            elif act in ("pause", "resume"):
                deploy.set_active(dep_id, act == "resume")
            elif act == "delete":
                deploy.delete(dep_id)
            elif act in ("open", "report"):  # opens on the computer running the server
                if self.client_address[0] not in LOCAL:
                    raise ValueError("Folders can only be opened on the server computer")
                s = d["status"].get("last_summary") or {}
                target = (s.get("reports") or [None])[0] if act == "report" else d["output"]
                if not target or not Path(target).exists():
                    raise ValueError("Nothing to open yet")
                os.startfile(target)
            else:
                raise ValueError("Unknown action")
            return self._json(200, {"ok": True})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/login":
                name, pw = self._body_json()
                ok, msg = auth.check(name, pw, self.client_address[0])
                if not ok:
                    return self._json(401, {"error": msg})
                return self._json(200, {"ok": True}, headers=[("Set-Cookie", auth.set_cookie(auth.new_session(name)))])
            if path == "/api/setup":  # first account only, and only from this computer
                if auth.has_users() or self.client_address[0] not in LOCAL:
                    return self._json(403, {"error": "Accounts already exist. Sign in instead."})
                name, pw = self._body_json()
                auth.set_user(name, pw)
                return self._json(200, {"ok": True}, headers=[("Set-Cookie", auth.set_cookie(auth.new_session(name)))])
            if path == "/api/logout":
                auth.end_session(self.headers.get("Cookie"))
                return self._json(200, {"ok": True}, headers=[("Set-Cookie", auth.clear_cookie())])
            user = self._user()
            if not user:
                return self._json(401, {"error": "sign in first"})
            if path.startswith(("/api/deploy", "/api/fs")):
                return self._deploy_post(path, user)
            if path.startswith("/api/train/"):
                b = self._jbody()
                if path == "/api/train/scan":
                    sc = trainer.scan(str(b.get("folder", "")))
                    sc["estimate_min"] = {str(e): {str(ib): trainer.estimate_minutes(sc["total"], ib, e) for ib in (True, False)} for e in (1, 2)}
                    return self._json(200, sc)
                if path == "/api/train/start":
                    return self._json(200, trainer.start(str(b.get("folder", "")), bool(b.get("include_base", True)),
                                                         b.get("epochs", 2), user))
                if path == "/api/train/cancel":
                    trainer.cancel(); return self._json(200, {"ok": True})
                if path == "/api/train/activate":
                    trainer.activate(str(b.get("version", ""))); return self._json(200, {"ok": True})
                return self._json(404, {"error": "not found"})
            if path == "/api/fix/undo":  # TRIAL FEATURE
                fixit.remove(str(self._jbody().get("id", "")))
                return self._json(200, {"ok": True, "total": fixit.count()})
            if path == "/api/fix/spot/undo":
                fixit.remove_spot(str(self._jbody().get("id", "")))
                return self._json(200, {"ok": True})
            if path not in ("/api/predict", "/api/fix", "/api/fix/match", "/api/locate", "/api/fix/spot"):
                return self._json(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BYTES:
                return self._json(413, {"error": "file empty or over 30 MB"})
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(self.rfile.read(n)))).convert("RGB")  # match how the browser shows it
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            if path == "/api/fix":
                rec = fixit.add(img, q.get("label", ""), q.get("model", ""), user, q.get("name", ""))
                return self._json(200, {"fix": rec, "total": fixit.count()})
            if path == "/api/fix/match":
                return self._json(200, {"fix": fixit.match(img)})
            if path == "/api/locate":
                return self._json(200, locate(img, q.get("cls", "")))
            if path == "/api/fix/spot":
                try:
                    boxes = json.loads(q.get("boxes", ""))
                except ValueError:
                    raise ValueError("Bad boxes")
                rec = fixit.add_spot(img, q.get("cls", ""), boxes, user, q.get("name", ""))
                return self._json(200, {"spot": rec})
            d = check(img, want_reason=True)
            d["reason"] = REASONS[d["probs"][0]["cls"]]
            self._json(200, d)
        except ValueError as e:
            self._json(400, {"error": str(e)[:600]})
        except Exception as e:
            self._json(500, {"error": str(e)[:200]})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    def warm():
        try:
            ensure_qwen(); print("Qwen model ready", flush=True)
        except Exception as e:
            print("Qwen worker problem:", e, flush=True)
    threading.Thread(target=warm, daemon=True).start()  # load Qwen in the background so the first photo is fast
    trainer.configure(stop_qwen, start_qwen_bg)
    deploy.start(predict, qwen_ready)  # scheduled folder checks
    print("Sandbox running at http://127.0.0.1:8765  (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
