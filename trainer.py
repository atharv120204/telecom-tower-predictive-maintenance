"""Model versions and training for the Pipeline page (runs inside app.py).

Training data = a folder with one subfolder per verdict (Clean, Coating peeling, Fire, Rust and corrosion,
Structural failure; a Deploy output folder already has this layout). The photos are copied into
custom_data\\<version>\\ so every version can be rebuilt, then train_custom.py trains a NEW version
models\\qwen_lora_v<N> in the Unsloth venv. Existing versions are never overwritten or deleted.
The version in use is recorded in models\\active.json and loaded by qwen_worker.py.
Training needs the whole GPU, so the model worker is stopped and deployment checks wait until it ends.
"""
import csv, json, os, random, re, subprocess, threading, time
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"
ACTIVE = MODELS / "active.json"
DATA = BASE / "custom_data"
JOBS = BASE / "training_runs"
QWEN_PY = BASE.parent / "qwen35-9b-q4" / "tools" / "venv-unsloth" / "Scripts" / "python.exe"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
CLASSES = ["clean", "coating_peeling", "fire", "rust_corrosion", "structural_failure"]
NICE = {"clean": "Clean", "coating_peeling": "Coating peeling", "fire": "Fire", "rust_corrosion": "Rust / corrosion",
        "structural_failure": "Structural failure"}
# folder name (lower case, letters only) -> class
FOLDER_CLASS = {"clean": "clean", "good": "clean", "nofault": "clean",
                "coatingpeeling": "coating_peeling", "peeling": "coating_peeling", "coating": "coating_peeling",
                "fire": "fire", "burn": "fire", "burnt": "fire",
                "rustandcorrosion": "rust_corrosion", "rustcorrosion": "rust_corrosion", "rust": "rust_corrosion",
                "corrosion": "rust_corrosion",
                "structuralfailure": "structural_failure", "structural": "structural_failure", "collapse": "structural_failure",
                "collapsed": "structural_failure"}
IGNORED = {"notelecomtower": "the fault model only learns from tower photos", "notower": "the fault model only learns from tower photos",
           "needsmanualreview": "sort these into a verdict folder first", "review": "sort these into a verdict folder first",
           "reports": "reports, not photos"}
BUILT_IN = {"qwen_lora_v1": "Original version: trained on the 525 labelled photos in dataset4."}
SEC_PER_STEP = 1.65  # measured on this laptop's RTX 5070 Ti (train_qwen.py: 1.6 s per photo)
MIN_PHOTOS = 5

_lock = threading.Lock()
_job = None  # the current or last training run (dict)
_hooks = {}  # set by app.py: stop_worker(), start_worker() in background


def configure(stop_worker, start_worker):
    _hooks.update(stop=stop_worker, start=start_worker)


# ---------------- versions ----------------
def _read(p):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def active_name():
    a = (_read(ACTIVE) or {}).get("fault")
    if a and (MODELS / a / "adapter_config.json").exists():
        return a
    return next((n for n in ("qwen_lora_v1", "qwen_lora_fold0") if (MODELS / n / "adapter_config.json").exists()), None)


def _vnum(name):
    m = re.fullmatch(r"qwen_lora_v(\d+)", name)
    return int(m.group(1)) if m else None


def versions():
    out = []
    for p in MODELS.glob("qwen_lora_v*"):
        if _vnum(p.name) is None or not (p / "adapter_config.json").exists():
            continue
        info, ev = _read(p / "train_info.json") or {}, _read(p / "eval.json")
        made = info.get("created") or datetime.fromtimestamp((p / "adapter_config.json").stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        v = {"name": p.name, "label": "v" + str(_vnum(p.name)), "created": made, "created_by": info.get("created_by"),
             "n_train": info.get("n_train"), "n_user_train": info.get("n_user_train", 0),
             "user_class_counts": info.get("user_class_counts"), "include_base": info.get("include_base", True),
             "epochs": info.get("epochs"), "minutes": info.get("train_minutes"), "source_folder": info.get("source_folder"),
             "note": BUILT_IN.get(p.name, ""), "eval": None}
        if ev:
            v["eval"] = {k: {x: ev[k].get(x) for x in ("n", "new", "old")} for k in ("check", "user") if k in ev}
            v["eval"]["compared_with"] = ev.get("compared_with")
        out.append(v)
    out.sort(key=lambda v: _vnum(v["name"]))
    act = active_name()
    for v in out:
        v["active"] = v["name"] == act
    return out


def activate(name):
    if _vnum(name) is None or not (MODELS / name / "adapter_config.json").exists():
        raise ValueError("No such version.")
    if running():
        raise ValueError("Wait for the training run to finish first.")
    tmp = ACTIVE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"fault": name, "since": datetime.now().strftime("%Y-%m-%d %H:%M")}), encoding="utf-8")
    os.replace(tmp, ACTIVE)
    _hooks["stop"]()
    _hooks["start"]()


# ---------------- training data ----------------
def _norm(name):
    return re.sub(r"[^a-z]", "", name.lower())


def _photos(folder):
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT and p.is_file())


def scan(folder):
    """What a training folder contains: photos per verdict, plus subfolders that will be skipped."""
    p = Path(folder or "")
    if not folder or not p.is_absolute() or not p.is_dir():
        raise ValueError("Choose a folder.")
    counts, skipped, unknown = {c: 0 for c in CLASSES}, [], []
    for c in sorted(p.iterdir(), key=lambda x: x.name.lower()):
        if not c.is_dir():
            continue
        k = _norm(c.name)
        if k in FOLDER_CLASS:
            counts[FOLDER_CLASS[k]] += len(_photos(c))
        else:
            n = len(_photos(c))
            if n:
                (skipped if k in IGNORED else unknown).append({"name": c.name, "n": n, "why": IGNORED.get(k, "")})
    loose = sum(1 for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXT)
    total = sum(counts.values())
    errs = []
    if total < MIN_PHOTOS:
        errs.append(f"Found {total} labelled photo{'s' if total != 1 else ''}. Put at least {MIN_PHOTOS} photos into "
                    "subfolders named after their verdict (Clean, Coating peeling, Fire, Rust and corrosion, Structural failure).")
    return {"folder": str(p), "counts": counts, "total": total, "skipped": skipped, "unknown": unknown, "loose": loose, "errors": errs}


def estimate_minutes(n_user, include_base, epochs):
    n = n_user + (525 if include_base else 0)
    return round((max(4, n * epochs) * SEC_PER_STEP + 90 + 64 * 2 * 0.5 + n_user * 0.2) / 60)


def _check_set():
    """Fixed unseen photos (user_tests, tower photos only) used to compare every version the same way."""
    f = BASE / "user_tests" / "labels.csv"
    if not f.exists():
        return []
    return [{"path": str(BASE / "user_tests" / r["file"]), "label": r["label"]}
            for r in csv.DictReader(open(f, encoding="utf-8")) if r.get("tower") == "yes" and r["label"] in CLASSES
            and (BASE / "user_tests" / r["file"]).exists()]


# ---------------- training run ----------------
def running():
    return bool(_job and _job["state"] in ("preparing", "running"))


def start(folder, include_base, epochs, user):
    global _job
    import deploy
    with _lock:
        if running():
            raise ValueError("A training run is already going.")
        if deploy.busy():
            raise ValueError("A deployment check is running. Start training when it has finished.")
        sc = scan(folder)
        if sc["errors"]:
            raise ValueError(sc["errors"][0])
        epochs = 1.0 if float(epochs) <= 1 else 2.0
        nums = [_vnum(p.name) for p in MODELS.glob("qwen_lora_v*") if _vnum(p.name)] + \
               [_vnum(p.name) for p in DATA.glob("qwen_lora_v*") if _vnum(p.name)]
        name = f"qwen_lora_v{max(nums + [1]) + 1}"
        _job = {"state": "preparing", "version": name, "started": time.time(), "user": user, "folder": sc["folder"],
                "include_base": bool(include_base), "epochs": epochs, "n_user": sc["total"], "counts": sc["counts"],
                "estimate_min": estimate_minutes(sc["total"], include_base, epochs), "stage": "Copying your photos",
                "error": None, "proc": None, "cancel": False}
        deploy.set_hold("A new model version is training. Checks start again when it finishes.")
    threading.Thread(target=_run, args=(_job,), daemon=True, name="training").start()
    return status()


def _copy(job):
    """Copy (and shrink) the photos into custom_data\\<version>\\<class>\\, then split off 20% of each
    class that has 5+ photos for scoring. Returns (train, eval_user)."""
    src, dst = Path(job["folder"]), DATA / job["version"]
    train, held = [], []
    rnd = random.Random(0)
    for c in sorted(src.iterdir(), key=lambda x: x.name.lower()):
        if not c.is_dir() or _norm(c.name) not in FOLDER_CLASS:
            continue
        cls = FOLDER_CLASS[_norm(c.name)]
        (dst / cls).mkdir(parents=True, exist_ok=True)
        items = []
        for i, f in enumerate(_photos(c)):
            out = dst / cls / f"{i:04d}_{re.sub(r'[^A-Za-z0-9._-]', '_', f.stem)[:60]}.jpg"
            try:
                im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
                im.thumbnail((1024, 1024))
                im.save(out, "JPEG", quality=92)
            except Exception:
                continue  # unreadable file: skipped
            items.append({"path": str(out), "label": cls, "source": str(f)})
        rnd.shuffle(items)
        k = len(items) // 5 if len(items) >= MIN_PHOTOS else 0
        held += items[:k]
        train += items[k:]
    (dst / "photos.json").write_text(json.dumps({"train": train, "held_out": held}, indent=1), encoding="utf-8")
    return train, held


def _run(job):
    import deploy
    try:
        train, held = _copy(job)
        if job["cancel"]:
            raise InterruptedError
        if not train:
            raise RuntimeError("None of the photos could be read.")
        job.update(n_train_user=len(train), n_held=len(held), stage="Stopping the model so training can use the GPU")
        _hooks["stop"]()
        JOBS.mkdir(exist_ok=True)
        act = active_name()
        man = {"out": str(MODELS / job["version"]), "progress": str(JOBS / (job["version"] + "_progress.json")),
               "include_base": job["include_base"], "epochs": job["epochs"], "train": train, "eval_user": held,
               "eval_check": _check_set(), "compare": str(MODELS / act) if act else None,
               "source_folder": job["folder"], "created": datetime.now().strftime("%Y-%m-%d %H:%M"), "created_by": job["user"]}
        mf = JOBS / (job["version"] + "_manifest.json")
        mf.write_text(json.dumps(man, indent=1), encoding="utf-8")
        Path(man["progress"]).unlink(missing_ok=True)
        job["progress_file"] = man["progress"]
        job["log"] = str(JOBS / (job["version"] + ".log"))
        with open(job["log"], "w", encoding="utf-8") as log:
            job["proc"] = subprocess.Popen([str(QWEN_PY), "-I", str(BASE / "train_custom.py"), str(mf)], cwd=str(BASE),
                                           stdout=log, stderr=subprocess.STDOUT,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            job.update(state="running", stage="Loading the base model")
            rc = job["proc"].wait()
        if job["cancel"]:
            raise InterruptedError
        p = _read(Path(man["progress"])) or {}
        if rc != 0 or p.get("stage") != "done":
            raise RuntimeError(p.get("error") or f"training stopped (exit code {rc}); see {job['log']}")
        job.update(state="done", stage="Finished", finished=time.time())
    except InterruptedError:
        job.update(state="cancelled", stage="Cancelled", finished=time.time())
        _discard(job)
    except Exception as e:
        job.update(state="failed", stage="Failed", error=str(e)[:500], finished=time.time())
        _discard(job)
    finally:
        job["proc"] = None
        deploy.set_hold(None)
        _hooks["start"]()  # bring the model (the version in use) back


def _discard(job):
    """A cancelled or failed run leaves no half-made version behind (the copied photos are kept)."""
    out = MODELS / job["version"]
    if out.exists() and not (out / "eval.json").exists():
        import shutil
        shutil.rmtree(out, ignore_errors=True)


def cancel():
    j = _job
    if not running():
        raise ValueError("No training run is going.")
    j["cancel"] = True
    if j.get("proc"):
        j["proc"].terminate()


def status():
    j = _job
    if not j:
        return {"state": "idle"}
    s = {k: j.get(k) for k in ("state", "version", "started", "finished", "user", "folder", "include_base", "epochs", "n_user",
                               "n_train_user", "n_held", "counts", "estimate_min", "stage", "error")}
    p = _read(Path(j["progress_file"])) if j.get("progress_file") else None
    if p and j["state"] == "running":
        st = p.get("stage")
        if st == "loading":
            s["stage"] = "Loading the base model"
        elif st == "training":
            s.update(stage="Training", step=p.get("step"), steps=p.get("steps"), loss=p.get("loss"), eta_s=p.get("eta_s"))
        elif st == "saving":
            s["stage"] = "Saving the new version"
        elif st == "evaluating":
            s.update(stage="Scoring the new and current versions on unseen photos", done=p.get("done"), total=p.get("total"))
    if j["state"] == "done":
        s["result"] = next((v for v in versions() if v["name"] == j["version"]), None)
    s["now"] = time.time()
    return s
