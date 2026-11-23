"""Deployments: watch a folder of tower photos on a schedule, sort each photo into a verdict folder,
write reports and send a short severity summary (desktop notification, email, Teams/Slack webhook).

Started automatically by app.py. To run deployments without the web page:
  venv\\Scripts\\python.exe -I deploy.py
Settings live in deploy\\deployments.json. Emails go out from one sender mailbox set up once for the whole
server (deploy\\email_sender.json, see set_email_sender.py); a deployment only stores who to send to.
The sender's app password and webhook URLs are encrypted with Windows DPAPI, so only this Windows user on
this computer can read them. Each deployment remembers which photos it
has already checked (deploy\\state_<id>.json); a photo is checked again only if the file changes.
Input photos are never moved or changed; they are copied into the output folders.
"""
import base64, csv, html, json, os, re, secrets, shutil, smtplib, ssl, subprocess, sys, threading, time, traceback
import urllib.request
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
DIR = Path(os.environ.get("SANDBOX_DEPLOY_DIR") or BASE / "deploy")
CONF = DIR / "deployments.json"
SENDER = DIR / "email_sender.json"  # the one mailbox all summary emails are sent from
GMAIL = {"host": "smtp.gmail.com", "port": 587, "security": "starttls"}
EMAIL_RE = re.compile(r"[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+")
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
LOW_CONF = 0.60
FORMATS = {"xlsx": "Excel (.xlsx)", "csv": "CSV", "html": "HTML report", "json": "JSON"}

# verdict -> (output folder, severity group)
VERDICTS = {
    "fire": ("Fire", "urgent"),
    "structural_failure": ("Structural failure", "urgent"),
    "rust_corrosion": ("Rust and corrosion", "attention"),
    "coating_peeling": ("Coating peeling", "attention"),
    "clean": ("Clean", "good"),
    "no_tower": ("No telecom tower", "no_tower"),
    "review": ("Needs manual review", "review"),
}
NICE = {"fire": "Fire", "structural_failure": "Structural failure", "rust_corrosion": "Rust / corrosion",
        "coating_peeling": "Coating peeling", "clean": "Clean", "no_tower": "No telecom tower"}
GROUP_TITLE = {"urgent": "Immediate action", "attention": "Attention soon", "good": "Good",
               "review": "Needs a manual look", "no_tower": "No telecom tower", "error": "Could not read"}
CAUSE = {
    "clean": "No visible fault.",
    "coating_peeling": "Paint or galvanizing flaking; precursor to rust.",
    "rust_corrosion": "Rust on steel or hardware from moisture, salt or failed coating.",
    "fire": "Flames, smoke or burn damage on tower or equipment.",
    "structural_failure": "Tower collapsed, bent, leaning or buckled.",
    "no_tower": "No telecom tower in the photo; not checked for faults.",
}

_conf_lock = threading.Lock()
_run_lock = threading.Lock()      # one run at a time: they share the GPU
_progress = {}                    # deployment id -> {"stage": str, "done": n, "total": n}
_predict = None
_ready = None                     # returns True when the model is loaded (used to say "Loading the model")
_wake = threading.Event()         # wakes the scheduler early (new deployment, resume)
_hold = None                      # reason checks are paused (a new model version is training), else None


# ---------------- secrets (Windows DPAPI, current user) ----------------
def _dpapi(data, protect):
    import ctypes
    from ctypes import wintypes as w

    class BLOB(ctypes.Structure):
        _fields_ = [("cbData", w.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    buf = ctypes.create_string_buffer(data, len(data))
    inp = BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    out = BLOB()
    fn = ctypes.windll.crypt32.CryptProtectData if protect else ctypes.windll.crypt32.CryptUnprotectData
    if not fn(ctypes.byref(inp), None, None, None, None, 0x1, ctypes.byref(out)):
        raise OSError("Windows could not encrypt/decrypt the saved secret")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(out.pbData, ctypes.c_void_p))


def seal(text):
    return base64.b64encode(_dpapi(text.encode("utf-8"), True)).decode() if text else ""


def unseal(blob):
    return _dpapi(base64.b64decode(blob), False).decode("utf-8") if blob else ""


# ---------------- email sender (set up once for the server) ----------------
def get_sender():
    """The saved sender mailbox, or None if email has not been set up."""
    try:
        s = json.loads(SENDER.read_text(encoding="utf-8"))
        return s if s.get("user") and s.get("password_enc") else None
    except (OSError, ValueError):
        return None


def sender_address():
    s = get_sender()
    return (s.get("from") or s["user"]) if s else ""


def set_sender(address, app_password):
    """Check that Gmail accepts the address + app password, then save them (password DPAPI-encrypted)."""
    address = address.strip()
    pw = re.sub(r"\s+", "", app_password)  # Google shows app passwords in groups of four
    if not EMAIL_RE.fullmatch(address):
        raise ValueError("That does not look like an email address.")
    if not pw:
        raise ValueError("Enter the app password.")
    srv = smtplib.SMTP(GMAIL["host"], GMAIL["port"], timeout=30)
    with srv:
        srv.starttls(context=ssl.create_default_context())
        try:
            srv.login(address, pw)
        except smtplib.SMTPAuthenticationError:
            raise ValueError("Gmail did not accept that address and app password. Use a 16-letter app password "
                             "from myaccount.google.com/apppasswords (2-Step Verification must be on), "
                             "not your normal Gmail password.")
    DIR.mkdir(exist_ok=True)
    SENDER.write_text(json.dumps({**GMAIL, "user": address, "from": address, "password_enc": seal(pw),
                                  "saved_at": time.time()}, indent=1), encoding="utf-8")


def clear_sender():
    SENDER.unlink(missing_ok=True)


def _recipients(text):
    return [a.strip() for a in re.split(r"[,;\s]+", str(text or "")) if a.strip()]


# ---------------- config ----------------
def _load():
    return json.loads(CONF.read_text(encoding="utf-8")) if CONF.exists() else []


def _save(deps):
    DIR.mkdir(exist_ok=True)
    tmp = CONF.with_suffix(".tmp")
    tmp.write_text(json.dumps(deps, indent=1), encoding="utf-8")
    os.replace(tmp, CONF)


def _update(dep_id, fn):
    with _conf_lock:
        deps = _load()
        for d in deps:
            if d["id"] == dep_id:
                fn(d)
        _save(deps)


def get(dep_id):
    return next((d for d in _load() if d["id"] == dep_id), None)


def public(d):
    """Deployment as shown to the page: no secrets."""
    n = json.loads(json.dumps(d))
    e = n["notify"].get("email")
    if e:
        e["has_password"] = bool(e.pop("password_enc", ""))
    wh = n["notify"].get("webhook")
    if wh:
        url = unseal(wh.pop("url_enc", ""))
        wh["host"] = re.sub(r"^https://([^/]+).*$", r"\1", url)
    n["progress"] = _progress.get(d["id"])
    n["status"]["running"] = bool(n["status"].get("running")) or n["progress"] is not None
    n["schedule_text"] = describe_schedule(d["schedule"])
    n["held"] = _hold  # why checks are paused right now (model training), or None
    return n


def list_public():
    return [public(d) for d in _load()]


def describe_schedule(s):
    if s["type"] == "once":
        return "Run once"
    if s["type"] == "daily":
        return "Every day at " + s["time"]
    m = s["minutes"]
    if m % 1440 == 0:
        return "Every day" if m == 1440 else f"Every {m // 1440} days"
    if m % 60 == 0:
        return "Every hour" if m == 60 else f"Every {m // 60} hours"
    return f"Every {m} minutes"


def next_run_after(s, t):
    """Next run time after t (epoch seconds); None for a one-time deployment."""
    if s["type"] == "once":
        return None
    if s["type"] == "daily":
        hh, mm = map(int, s["time"].split(":"))
        d = datetime.fromtimestamp(t).replace(hour=hh, minute=mm, second=0, microsecond=0)
        if d.timestamp() <= t:
            d += timedelta(days=1)
        return d.timestamp()
    return t + s["minutes"] * 60


def _inside(child, parent):
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def check_folders(inp, out, recursive=True):
    """Returns (errors, info) for the chosen folders."""
    errs, info = [], {}
    pi = Path(inp) if inp else None
    if not inp or not pi.is_absolute():
        errs.append("Choose the folder to watch.")
    elif not pi.is_dir():
        errs.append("The folder to watch does not exist: " + inp)
    else:
        n = sum(1 for _ in _scan(pi, Path(out) if out else None, recursive))
        info["images"] = n
    if not out or not Path(out).is_absolute():
        errs.append("Choose the output folder.")
    elif pi and pi.is_dir():
        po = Path(out)
        if po.resolve() == pi.resolve():
            errs.append("The output folder must be different from the folder being watched.")
        elif _inside(pi, po):
            errs.append("The watched folder cannot be inside the output folder.")
        info["output_exists"] = po.is_dir()
        info["output_inside_input"] = _inside(po, pi)
    return errs, info


def validate(cfg):
    errs, _ = check_folders(cfg.get("input", ""), cfg.get("output", ""), cfg.get("recursive", True))
    fm = [f for f in cfg.get("formats", []) if f in FORMATS]
    if not fm:
        errs.append("Choose at least one report format.")
    s = cfg.get("schedule") or {}
    if s.get("type") == "once":
        pass
    elif s.get("type") == "daily":
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", str(s.get("time", ""))):
            errs.append("Choose a time of day for the daily check.")
    elif s.get("type") == "interval":
        try:
            m = int(s.get("minutes"))
            if not 5 <= m <= 7 * 1440:
                raise ValueError
        except (TypeError, ValueError):
            errs.append("Check frequency must be between 5 minutes and 7 days.")
    else:
        errs.append("Choose how often to check the folder.")
    n = cfg.get("notify") or {}
    e = n.get("email")
    if e:
        to = _recipients(e.get("to"))
        if not to or not all(EMAIL_RE.fullmatch(a) for a in to):
            errs.append("Enter the email address(es) to send to, separated by commas.")
        if not get_sender():
            errs.append("Email sending is not set up on this server yet. Run set_email_sender.py once, "
                        "or turn email off for now.")
    w = n.get("webhook")
    if w and w.get("url") and not str(w["url"]).startswith("https://"):
        errs.append("The webhook link must start with https://")
    if n.get("when") not in ("always", "problems", "urgent"):
        errs.append("Choose when to be notified.")
    return errs


def _clean_cfg(cfg, old=None):
    """Keep only known fields; encrypt secrets (an empty password keeps the old one)."""
    s = cfg["schedule"]
    sched = ({"type": "once"} if s["type"] == "once" else {"type": "daily", "time": s["time"]} if s["type"] == "daily"
             else {"type": "interval", "minutes": int(s["minutes"])})
    n = cfg.get("notify") or {}
    notify = {"when": n.get("when", "always"), "desktop": bool(n.get("desktop"))}
    e = n.get("email")
    if e:  # only who to send to; the sender mailbox is the server-wide one (get_sender)
        notify["email"] = {"to": ", ".join(_recipients(e.get("to"))), "attach": bool(e.get("attach", True))}
    w = n.get("webhook")
    if w and w.get("url"):
        notify["webhook"] = {"kind": w.get("kind", "teams"), "url_enc": seal(w["url"].strip())}
    name = str(cfg.get("name") or "").strip()[:60] or Path(cfg["input"]).name or "Deployment"
    return {"name": name, "input": str(Path(cfg["input"])), "output": str(Path(cfg["output"])),
            "recursive": bool(cfg.get("recursive", True)), "formats": [f for f in FORMATS if f in cfg["formats"]],
            "schedule": sched, "notify": notify}


def create(cfg, user):
    errs = validate(cfg)
    if errs:
        raise ValueError(" ".join(errs))
    d = _clean_cfg(cfg)
    now = time.time()
    d.update(id="d_" + secrets.token_hex(4), created=datetime.now().strftime("%Y-%m-%d %H:%M"), created_by=user, active=True,
             status={"next_run": now if (cfg.get("run_now", True) or d["schedule"]["type"] == "once") else next_run_after(d["schedule"], now),
                     "last_run": None, "runs": 0, "checked": 0, "last_summary": None, "last_error": None, "last_notify": None})
    Path(d["output"]).mkdir(parents=True, exist_ok=True)
    with _conf_lock:
        deps = _load(); deps.append(d); _save(deps)
    if d["status"]["next_run"] and d["status"]["next_run"] <= now and not _hold:
        _progress[d["id"]] = {"stage": "Starting", "done": 0, "total": None}
        _wake.set()  # start the first check now instead of at the scheduler's next tick
    return public(d)


def set_active(dep_id, on):
    def f(d):
        d["active"] = on
        if on:
            d["status"]["completed"] = False
            d["status"]["next_run"] = (time.time() if d["schedule"]["type"] in ("interval", "once")
                                       else next_run_after(d["schedule"], time.time()))
    _update(dep_id, f)
    _wake.set()


def delete(dep_id):
    with _conf_lock:
        _save([d for d in _load() if d["id"] != dep_id])
    (DIR / f"state_{dep_id}.json").unlink(missing_ok=True)


# ---------------- one run ----------------
def _scan(inp, out, recursive):
    it = inp.rglob("*") if recursive else inp.glob("*")
    outr = out.resolve() if out else None
    for f in it:
        if f.suffix.lower() in IMG_EXT and f.is_file():
            if outr and _inside(f, outr):
                continue
            yield f


def _unique(p):
    if not p.exists():
        return p
    for i in range(2, 10000):
        q = p.with_name(f"{p.stem} ({i}){p.suffix}")
        if not q.exists():
            return q
    raise RuntimeError("too many files named " + p.name)


def run(dep_id, why="schedule"):
    with _run_lock:
        d = get(dep_id)
        if not d:
            return None
        t0 = time.time()
        _progress[dep_id] = {"stage": "Starting", "done": 0, "total": None}
        _update(dep_id, lambda x: x["status"].update(running=True, last_error=None))

        def finish(st, x):
            if x["schedule"]["type"] == "once":  # one-time deployment: done after this run
                x["active"] = False
                st.update(next_run=None, completed=True)
            elif why == "schedule":
                st["next_run"] = next_run_after(x["schedule"], t0)
        try:
            summary = _run(d, t0)
            _progress[dep_id] = {"stage": "Sending notifications", "done": summary["n"], "total": summary["n"]}
            note = notify(d, summary) if summary["n"] else None

            def done(x):
                st = x["status"]
                st.update(running=False, last_run=t0, runs=st.get("runs", 0) + 1, checked=st.get("checked", 0) + summary["n"])
                finish(st, x)
                if summary["n"]:
                    st["last_summary"] = summary
                    st["last_notify"] = note
                st["last_run_new"] = summary["n"]
                st["last_error"] = summary.get("model_error")
            _update(dep_id, done)
            return summary
        except Exception as e:
            traceback.print_exc()
            msg = str(e)[:300]

            def fail(x):
                x["status"].update(running=False, last_run=t0, last_error=msg)
                finish(x["status"], x)
            _update(dep_id, fail)
            return None
        finally:
            _progress.pop(dep_id, None)


def _run(d, t0):
    inp, out = Path(d["input"]), Path(d["output"])
    if not inp.is_dir():
        raise RuntimeError("The watched folder is missing: " + d["input"])
    out.mkdir(parents=True, exist_ok=True)
    state_f = DIR / f"state_{d['id']}.json"
    seen = json.loads(state_f.read_text(encoding="utf-8")) if state_f.exists() else {}
    todo = []
    _progress[d["id"]] = {"stage": "Looking for new photos", "done": 0, "total": None}
    for f in _scan(inp, out, d.get("recursive", True)):
        st = f.stat()
        if t0 - st.st_mtime < 10:      # still being copied in; pick it up next time
            continue
        key = str(f.relative_to(inp))
        if (seen.get(key) or [None, None])[:2] != [st.st_size, st.st_mtime_ns]:
            todo.append((f, key, st))
    loading = bool(todo) and _ready is not None and not _ready()
    _progress[d["id"]] = {"stage": "Loading the model" if loading else "Checking", "done": 0, "total": len(todo)}
    rows, model_err = [], None
    for i, (f, key, st) in enumerate(todo):
        row = {"file": key, "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        try:
            with Image.open(f) as im:
                img = ImageOps.exif_transpose(im).convert("RGB")
        except Exception as e:
            img = None
            row.update(verdict="error", verdict_name="Could not read", group="error", confidence="", tower_check="",
                       model_says="", typical_cause="Not a readable image: " + str(e)[:150], copied_to="", second="")
        if img is not None:
            try:
                probs, reason, tp = _predict(img, want_reason=True)
            except Exception as e:
                # The model itself failed: stop here, keep what was done; the rest are retried next run.
                model_err = "Model error, stopped after " + str(i) + " photos: " + str(e)[:200]
                break
            top = probs[0]
            cls = top["cls"]
            unsure = cls != "no_tower" and top["p"] < LOW_CONF
            vkey = "review" if unsure else cls
            folder, group = VERDICTS[vkey]
            prev = seen.get(key) or []
            if len(prev) > 2 and prev[2]:  # the photo changed since last time: replace its earlier copy
                (out / prev[2]).unlink(missing_ok=True)
            dest = _unique(out / folder / f.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            row.update(verdict=cls, verdict_name=NICE[cls], group=group, confidence=round(top["p"], 3),
                       tower_check=round(tp, 3), model_says=reason or "", typical_cause=CAUSE[cls],
                       copied_to=str(dest.relative_to(out)), second=(NICE[probs[1]["cls"]] + f" {probs[1]['p']:.0%}") if len(probs) > 1 else "")
        rows.append(row)
        seen[key] = [st.st_size, st.st_mtime_ns, row.get("copied_to", "")]
        _progress[d["id"]] = {"stage": "Checking", "done": i + 1, "total": len(todo)}
        if (i + 1) % 10 == 0:
            state_f.write_text(json.dumps(seen), encoding="utf-8")
    DIR.mkdir(exist_ok=True)
    state_f.write_text(json.dumps(seen), encoding="utf-8")
    summary = summarize(rows, t0)
    summary["pending"] = len(todo) - len(rows)
    if rows:
        summary["reports"] = write_reports(d, rows, summary, t0)
    summary["model_error"] = model_err
    return summary


def summarize(rows, t0):
    s = {"when": datetime.fromtimestamp(t0).strftime("%Y-%m-%d %H:%M"), "n": len(rows), "reports": []}
    for g in GROUP_TITLE:
        s[g] = sum(r["group"] == g for r in rows)
    s["by_class"] = {}
    for r in rows:
        if r["group"] not in ("error",):
            k = r["verdict"] if r["group"] != "review" else "review:" + r["verdict"]
            s["by_class"][k] = s["by_class"].get(k, 0) + 1

    def items(g, n=50):
        return [{"file": r["file"], "verdict": r["verdict_name"], "p": r["confidence"], "says": r["model_says"], "copied": r["copied_to"]}
                for r in rows if r["group"] == g][:n]
    s["urgent_items"], s["attention_items"], s["review_items"] = items("urgent"), items("attention"), items("review")
    s["good_items"], s["no_tower_items"] = items("good", 8), items("no_tower", 8)  # for the page's hover previews
    s["error_items"] = [{"file": r["file"], "error": r["typical_cause"]} for r in rows if r["group"] == "error"][:20]
    return s


# ---------------- reports ----------------
COLS = [("file", "Photo"), ("verdict_name", "Verdict"), ("group", "Severity"), ("confidence", "Confidence"),
        ("tower_check", "Tower check"), ("model_says", "What the model sees"), ("typical_cause", "Typical cause"),
        ("second", "Runner-up"), ("copied_to", "Copied to"), ("checked_at", "Checked at")]
ORDER = {"urgent": 0, "review": 1, "attention": 2, "error": 3, "no_tower": 4, "good": 5}


def _slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:40] or "deployment"


def write_reports(d, rows, s, t0):
    rep = Path(d["output"]) / "Reports"
    rep.mkdir(parents=True, exist_ok=True)
    stem = f"{_slug(d['name'])}_{datetime.fromtimestamp(t0).strftime('%Y-%m-%d_%H%M%S')}"
    rows = sorted(rows, key=lambda r: (ORDER[r["group"]], r["file"]))
    for r in rows:
        r["severity"] = GROUP_TITLE[r["group"]]
    out = []
    if "xlsx" in d["formats"]:
        out.append(_xlsx(rep / (stem + ".xlsx"), rows, s, d))
    if "csv" in d["formats"]:
        p = rep / (stem + ".csv")
        with open(p, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow([c[1] for c in COLS])
            for r in rows:
                w.writerow([r["severity"] if k == "group" else r.get(k, "") for k, _ in COLS])
        out.append(str(p))
    if "json" in d["formats"]:
        p = rep / (stem + ".json")
        p.write_text(json.dumps({"deployment": d["name"], "summary": {k: v for k, v in s.items() if k != "reports"}, "results": rows},
                                indent=1), encoding="utf-8")
        out.append(str(p))
    if "html" in d["formats"]:
        out.append(_html(rep / (stem + ".html"), rows, s, d))
    return out


FILL = {"urgent": "F8D7D3", "attention": "FCEBD0", "good": "D9F0E3", "review": "E3E8F7", "no_tower": "ECECEC", "error": "ECECEC"}


def _xlsx(p, rows, s, d):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active; ws.title = "Summary"
    ws.append(["Telecom tower fault check"]); ws["A1"].font = Font(bold=True, size=14)
    ws.append(["Deployment", d["name"]]); ws.append(["Checked", s["when"]]); ws.append(["Watched folder", d["input"]])
    ws.append(["New photos checked", s["n"]]); ws.append([])
    ws.append(["Severity", "Photos"]); ws.cell(ws.max_row, 1).font = ws.cell(ws.max_row, 2).font = Font(bold=True)
    for g in ("urgent", "attention", "review", "good", "no_tower", "error"):
        ws.append([GROUP_TITLE[g], s[g]])
        ws.cell(ws.max_row, 1).fill = PatternFill("solid", fgColor=FILL[g])
    ws.column_dimensions["A"].width = 26; ws.column_dimensions["B"].width = 60
    r2 = wb.create_sheet("Results")
    r2.append([c[1] for c in COLS])
    for c in r2[1]:
        c.font = Font(bold=True)
    for r in rows:
        r2.append([r["severity"] if k == "group" else r.get(k, "") for k, _ in COLS])
        fill = PatternFill("solid", fgColor=FILL[r["group"]])
        for col in (2, 3):
            r2.cell(r2.max_row, col).fill = fill
        for col in (4, 5):
            if isinstance(r2.cell(r2.max_row, col).value, float):
                r2.cell(r2.max_row, col).number_format = "0%"
    for col, wdt in zip("ABCDEFGHIJ", (34, 20, 18, 11, 11, 60, 40, 22, 40, 19)):
        r2.column_dimensions[col].width = wdt
    for row in r2.iter_rows(min_row=2):
        row[5].alignment = Alignment(wrap_text=True, vertical="top")
    r2.freeze_panes = "A2"; r2.auto_filter.ref = r2.dimensions
    wb.save(p)
    return str(p)


def _html(p, rows, s, d):
    e = html.escape
    color = {"urgent": "#b42318", "attention": "#a15c07", "good": "#0f7a4a", "review": "#2457e6", "no_tower": "#5d6572", "error": "#5d6572"}
    cards = "".join(f'<div class="c" style="border-top:4px solid {color[g]}"><b>{s[g]}</b>{GROUP_TITLE[g]}</div>'
                    for g in ("urgent", "attention", "review", "good", "no_tower", "error") if s[g] or g in ("urgent", "attention", "good"))
    trs = []
    for r in rows:
        src = quote(os.path.relpath(Path(d["output"]) / r["copied_to"], p.parent).replace("\\", "/")) if r["copied_to"] else ""
        img = f'<a href="{src}"><img src="{src}" loading="lazy" alt=""></a>' if src else ""
        conf = f"{r['confidence']:.0%}" if isinstance(r["confidence"], float) else ""
        trs.append(f'<tr><td>{img}</td><td><div class="f">{e(r["file"])}</div><span class="v" style="color:{color[r["group"]]}">'
                   f'{e(r["verdict_name"])} {conf}</span><div class="g">{e(r["severity"])}</div></td>'
                   f'<td>{e(r["model_says"])}<div class="g">{e(r["typical_cause"])}</div></td></tr>')
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tower check report · {e(d['name'])} · {e(s['when'])}</title><style>
body{{font:14px/1.45 system-ui,"Segoe UI",sans-serif;margin:0;background:#f4f5f7;color:#15171c}}main{{max-width:1000px;margin:0 auto;padding:28px 18px}}
h1{{font-size:22px;margin:0 0 4px}}.m{{color:#5d6572;margin:0 0 18px}}.cs{{display:flex;flex-wrap:wrap;gap:10px;margin:0 0 20px}}
.c{{background:#fff;border:1px solid #dde1e7;border-radius:10px;padding:10px 14px;min-width:130px;color:#5d6572;font-size:13px}}.c b{{display:block;font-size:24px;color:#15171c}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #dde1e7;border-radius:10px;overflow:hidden}}td{{padding:10px;border-top:1px solid #dde1e7;vertical-align:top}}
td:first-child{{width:150px}}img{{width:140px;height:105px;object-fit:cover;border-radius:6px;background:#eef0f3}}.f{{color:#5d6572;font-size:12.5px;word-break:break-all}}
.v{{font-weight:650;font-size:15px}}.g{{color:#5d6572;font-size:12.5px;margin-top:3px}}.m{{overflow-wrap:anywhere}}
@media (max-width:640px){{.c{{flex:1;min-width:120px}}tr{{display:grid;grid-template-columns:112px minmax(0,1fr)}}td{{border-top:0}}
tr+tr{{border-top:1px solid #dde1e7}}td:first-child{{width:auto}}td:last-child{{grid-column:1/-1;padding-top:0}}img{{width:100px;height:76px}}}}
</style></head><body><main><h1>Telecom tower fault check</h1>
<p class="m">{e(d['name'])} · {e(s['when'])} · {s['n']} new photo{'s' if s['n'] != 1 else ''} from {e(d['input'])}</p>
<div class="cs">{cards}</div><table>{''.join(trs)}</table></main></body></html>"""
    p.write_text(page, encoding="utf-8")
    return str(p)


# ---------------- notifications ----------------
def crux(d, s):
    """Short severity summary: (subject, text lines)."""
    subj = (f"Tower check: {s['urgent']} need immediate action, {s['attention']} need attention, {s['good']} good"
            f" ({s['n']} new photo{'s' if s['n'] != 1 else ''})")
    L = [f"{d['name']}: {s['n']} new photo{'s' if s['n'] != 1 else ''} checked on {s['when']}.", ""]

    def block(title, items, extra=""):
        if not items:
            return
        L.append(f"{title}{extra}:")
        for it in items[:15]:
            p = f" {it['p']:.0%}" if isinstance(it.get("p"), float) else ""
            L.append(f"  - {it['verdict']}{p}: {it['file']}" + (f"  ({it['says']})" if it.get("says") else ""))
        if len(items) > 15:
            L.append(f"  ...and {len(items) - 15} more (see the report)")
        L.append("")
    block(f"IMMEDIATE ACTION ({s['urgent']})", s["urgent_items"], " - fire or structural failure")
    block(f"ATTENTION SOON ({s['attention']})", s["attention_items"], " - rust or peeling coating")
    block(f"NEEDS A MANUAL LOOK ({s['review']})", s["review_items"], " - the model was unsure")
    L.append(f"GOOD: {s['good']} clean tower photo{'s' if s['good'] != 1 else ''}.")
    if s["no_tower"]:
        L.append(f"NO TELECOM TOWER: {s['no_tower']} photo{'s' if s['no_tower'] != 1 else ''} (not checked for faults).")
    if s["error"]:
        L.append(f"COULD NOT READ: {s['error']} file{'s' if s['error'] != 1 else ''}.")
    L += ["", "Photos are sorted into folders in " + d["output"]]
    if s.get("reports"):
        L.append("Report: " + s["reports"][0])
    return subj, L


def _crux_html(d, s):
    e = html.escape
    color = {"urgent": "#b42318", "attention": "#a15c07", "review": "#2457e6", "good": "#0f7a4a", "no_tower": "#5d6572"}
    head = "".join(f'<td style="padding:10px 14px;border-top:4px solid {color[g]};background:#f6f7f9"><div style="font-size:22px;font-weight:700">'
                   f'{s[g]}</div><div style="color:#5d6572;font-size:12px">{GROUP_TITLE[g]}</div></td>'
                   for g in ("urgent", "attention", "review", "good", "no_tower"))
    body = []
    for g, key in (("urgent", "urgent_items"), ("attention", "attention_items"), ("review", "review_items")):
        if s[key]:
            body.append(f'<h3 style="color:{color[g]};margin:18px 0 6px;font-size:15px">{GROUP_TITLE[g]} ({s[g]})</h3><ul style="margin:0;padding-left:18px">')
            for it in s[key][:25]:
                p = f" {it['p']:.0%}" if isinstance(it.get("p"), float) else ""
                body.append(f"<li><b>{e(it['verdict'])}{p}</b> &middot; {e(it['file'])}"
                            + (f'<br><span style="color:#5d6572">{e(it["says"])}</span>' if it.get("says") else "") + "</li>")
            body.append("</ul>")
    rep = f'<p style="color:#5d6572">Report: {e(s["reports"][0])}</p>' if s.get("reports") else ""
    return (f'<div style="font:14px/1.45 Segoe UI,Arial,sans-serif;color:#15171c;max-width:680px">'
            f'<h2 style="margin:0 0 4px;font-size:18px">Telecom tower fault check</h2>'
            f'<p style="color:#5d6572;margin:0 0 14px">{e(d["name"])}: {s["n"]} new photos checked on {e(s["when"])}</p>'
            f'<table cellspacing="6"><tr>{head}</tr></table>{"".join(body)}'
            f'<p style="color:#5d6572;margin-top:18px">Photos are sorted into folders in {e(d["output"])}</p>{rep}</div>')


def _should(d, s):
    w = d["notify"].get("when", "always")
    if w == "urgent":
        return s["urgent"] > 0
    if w == "problems":
        return s["urgent"] + s["attention"] + s["review"] > 0
    return True


def notify(d, s, force=False):
    """Send on every enabled channel. Returns {channel: "sent" | "error: ..."}."""
    if not force and not _should(d, s):
        return {"skipped": "no problems found"}
    subj, lines = crux(d, s)
    res = {}
    n = d["notify"]
    if n.get("desktop"):
        res["desktop"] = _try(lambda: _toast(subj, s, d))
    if n.get("email"):
        res["email"] = _try(lambda: _email(n["email"], subj, "\n".join(lines), _crux_html(d, s), s))
    if n.get("webhook"):
        res["webhook"] = _try(lambda: _webhook(n["webhook"], subj, lines, s, d))
    return res


def _try(fn):
    try:
        fn()
        return "sent"
    except Exception as e:
        return "error: " + str(e)[:200]


def _toast(subj, s, d):
    from xml.sax.saxutils import escape, quoteattr
    title = (f"{s['urgent']} need immediate action" if s["urgent"] else
             f"{s['attention']} need attention" if s["attention"] else "All checked towers look good")
    line2 = (f"{s['n']} new photos: {s['urgent']} urgent, {s['attention']} attention, {s['review']} unsure, "
             f"{s['good']} good, {s['no_tower']} no tower")
    first = (s["urgent_items"] or s["attention_items"] or [None])[0]
    line3 = f"{first['verdict']}: {first['file']}" if first else d["name"]
    target = Path(s["reports"][0]).as_uri() if s.get("reports") else Path(d["output"]).as_uri()
    xml = (f'<toast activationType="protocol" launch={quoteattr(target)}><visual><binding template="ToastGeneric">'
           f'<text>{escape("Tower check · " + title)}</text><text>{escape(line2)}</text><text>{escape(line3)}</text>'
           f'</binding></visual><actions><action content="Open report" activationType="protocol" arguments={quoteattr(target)}/></actions></toast>')
    b64 = base64.b64encode(xml.encode("utf-8")).decode()
    ps = ("[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null;"
          "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null;"
          "$x = New-Object Windows.Data.Xml.Dom.XmlDocument;"
          f"$x.LoadXml([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{b64}')));"
          "$t = New-Object Windows.UI.Notifications.ToastNotification $x;"
          "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
          "'{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe').Show($t)")
    enc = base64.b64encode(ps.encode("utf-16-le")).decode()
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                       capture_output=True, text=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "notification failed").strip()[:200])


def _email(e, subj, text, html_body, s):
    # Server-wide sender; a deployment saved before that change may still carry its own SMTP settings.
    srv_cfg = e if e.get("host") else get_sender()
    if not srv_cfg:
        raise RuntimeError("email sending is not set up on this server (run set_email_sender.py)")
    msg = EmailMessage()
    msg["Subject"] = subj
    msg["From"] = srv_cfg.get("from") or srv_cfg.get("user")
    msg["To"] = e["to"]
    msg.set_content(text)
    msg.add_alternative(html_body, subtype="html")
    if e.get("attach", True):
        for r in s.get("reports", []):
            p = Path(r)
            if p.suffix in (".xlsx", ".csv", ".html") and p.exists() and p.stat().st_size < 8 * 1024 * 1024:
                maintype, sub = {".xlsx": ("application", "vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
                                 ".csv": ("text", "csv"), ".html": ("text", "html")}[p.suffix]
                msg.add_attachment(p.read_bytes(), maintype=maintype, subtype=sub, filename=p.name)
                break
    c = srv_cfg
    pw = unseal(c.get("password_enc", ""))
    ctx = ssl.create_default_context()
    if c.get("security") == "ssl":
        srv = smtplib.SMTP_SSL(c["host"], int(c["port"]), context=ctx, timeout=30)
    else:
        srv = smtplib.SMTP(c["host"], int(c["port"]), timeout=30)
        if c.get("security", "starttls") == "starttls":
            srv.starttls(context=ctx)
    with srv:
        if c.get("user"):
            srv.login(c["user"], pw)
        srv.send_message(msg, to_addrs=_recipients(e["to"]))


def _webhook(w, subj, lines, s, d):
    url = unseal(w["url_enc"])
    if not url.startswith("https://"):
        raise RuntimeError("webhook link must start with https://")
    if w.get("kind") == "generic":
        body = {"title": subj, "text": "\n".join(lines), "deployment": d["name"], "summary": {k: v for k, v in s.items()}}
    elif w.get("kind") == "teams":  # Teams Workflows webhook: an Adaptive Card message
        tone = {"IMMEDIATE": "Attention", "ATTENTION": "Warning", "NEEDS": "Accent", "GOOD": "Good"}
        blocks = [{"type": "TextBlock", "text": subj, "weight": "Bolder", "size": "Medium", "wrap": True}]
        for ln in lines:
            if not ln.strip():
                continue
            head = ln.split(" ", 1)[0].rstrip(":")
            b = {"type": "TextBlock", "text": ln.strip(), "wrap": True, "spacing": "Small"}
            if head in tone:
                b.update(weight="Bolder", color=tone[head], spacing="Medium")
            blocks.append(b)
        body = {"type": "message", "attachments": [{"contentType": "application/vnd.microsoft.card.adaptive", "content": {
            "type": "AdaptiveCard", "$schema": "http://adaptivecards.io/schemas/adaptive-card.json", "version": "1.4", "body": blocks}}]}
    else:  # Slack incoming webhook
        body = {"text": f"*{subj}*\n" + "\n".join(lines)}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    urllib.request.urlopen(req, timeout=20).read()


SAMPLE = {"when": "sample", "n": 6, "urgent": 1, "attention": 2, "review": 1, "good": 2, "no_tower": 0, "error": 0, "reports": [],
          "urgent_items": [{"file": "site_12/IMG_0042.jpg", "verdict": "Fire", "p": 0.94, "says": "Sample: smoke and flames at the equipment cabinet."}],
          "attention_items": [{"file": "site_07/IMG_0101.jpg", "verdict": "Rust / corrosion", "p": 0.81, "says": "Sample: rust on the leg joints."},
                              {"file": "site_07/IMG_0102.jpg", "verdict": "Coating peeling", "p": 0.72, "says": ""}],
          "review_items": [{"file": "site_03/IMG_0007.jpg", "verdict": "Rust / corrosion", "p": 0.48, "says": ""}], "error_items": []}


def test_notify(cfg, saved_id=None):
    """Send a sample summary with settings from the wizard (before or after deploying)."""
    old = get(saved_id) if saved_id else None
    n = cfg.get("notify") or {}
    d = {"name": (cfg.get("name") or "Test notification").strip() or "Test notification", "output": cfg.get("output") or str(BASE),
         "notify": _clean_cfg({**cfg, "schedule": {"type": "interval", "minutes": 60}, "formats": ["csv"],
                               "input": cfg.get("input") or str(BASE), "output": cfg.get("output") or str(BASE)}, old)["notify"]}
    d["notify"]["desktop"] = bool(n.get("desktop"))
    s = dict(SAMPLE, when=datetime.now().strftime("%Y-%m-%d %H:%M") + " (TEST - sample results)")
    return notify(d, s, force=True)


# ---------------- scheduler ----------------
def start(predict_fn, ready_fn=None):
    """Run due deployments in the background (one at a time)."""
    global _predict, _ready
    _predict, _ready = predict_fn, ready_fn
    with _conf_lock:  # a run cut off by a restart is not running any more
        deps = _load()
        for d in deps:
            d["status"]["running"] = False
        if deps:
            _save(deps)

    def loop():
        while True:
            try:
                now = time.time()
                for d in _load():
                    nr = d["status"].get("next_run")
                    if _hold:
                        break  # due checks run as soon as the hold is lifted
                    if d.get("active") and not d["status"].get("running") and nr is not None and nr <= now:
                        run(d["id"])
            except Exception:
                traceback.print_exc()
            _wake.wait(15)
            _wake.clear()
    threading.Thread(target=loop, daemon=True, name="deployments").start()


def thumb(dep_id, rel, size=240):
    """Small JPEG of a sorted photo, for the page's hover preview. Only files inside that deployment's output folder."""
    d = get(dep_id)
    if not d or not rel:
        raise ValueError("not found")
    out = Path(d["output"]).resolve()
    p = (out / rel).resolve()
    if not _inside(p, out) or p.suffix.lower() not in IMG_EXT or not p.is_file():
        raise ValueError("not found")
    import io
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def set_hold(reason):
    """Pause scheduled and manual checks (e.g. while the GPU is busy training). None resumes them."""
    global _hold
    _hold = reason
    if reason is None:
        _wake.set()


def busy():
    """True while a deployment check is running."""
    return bool(_progress) or _run_lock.locked()


def start_manual(dep_id):
    if _hold:
        raise ValueError(_hold)
    _progress[dep_id] = {"stage": "Starting", "done": 0, "total": None}
    _update(dep_id, lambda d: d["status"].update(running=True))
    threading.Thread(target=run, args=(dep_id, "manual"), daemon=True).start()


if __name__ == "__main__":
    sys.path.insert(0, str(BASE))
    import app
    start(app.predict)
    print(f"Deployments running ({len(_load())} configured). Ctrl+C to stop.", flush=True)
    while True:
        time.sleep(3600)
