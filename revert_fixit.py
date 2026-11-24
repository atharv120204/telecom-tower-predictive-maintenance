"""Remove the TRIAL "Fix it" + fault outline feature (added 2026-11-24) and put the app back as it was.

Stop the server first, then run from the tower_faults folder:
    venv\\Scripts\\python.exe -I revert_fixit.py            (keeps your corrected photos)
    venv\\Scripts\\python.exe -I revert_fixit.py --dry-run  (only shows what it would do)
    venv\\Scripts\\python.exe -I revert_fixit.py --delete-fixes  (also deletes the corrections folder)

It restores app.py, qwen_worker.py and pipeline_page.py from backups\\before_fixit_2026-11-24\\, and moves the
trial versions (plus fixit.py and this script) into backups\\fixit_trial_2026-11-24\\ so the trial can be looked
at or put back later. The corrections folder (photos you fixed, sorted into verdict folders) is kept unless
--delete-fixes is given; it can still be used on the Pipeline page as a training folder.
"""
import shutil, socket, sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
BEFORE = BASE / "backups" / "before_fixit_2026-11-24"
TRIAL = BASE / "backups" / "fixit_trial_2026-11-24"
RESTORE = ["app.py", "qwen_worker.py", "pipeline_page.py"]
NEW = ["fixit.py", "revert_fixit.py"]
DRY = "--dry-run" in sys.argv


def running(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def do(msg, fn=None):
    print(("would " if DRY else "") + msg)
    if fn and not DRY:
        fn()


def main():
    if running(8765) or running(8766):
        sys.exit("The Sandbox server (or its model worker) is running. Stop it first, then run this again.")
    missing = [f for f in RESTORE if not (BEFORE / f).exists()]
    if missing:
        sys.exit("Backup files missing in " + str(BEFORE) + ": " + ", ".join(missing))
    if not DRY:
        TRIAL.mkdir(parents=True, exist_ok=True)
    for f in RESTORE:
        do(f"save trial {f} -> {TRIAL.name}\\{f}", lambda f=f: shutil.copy2(BASE / f, TRIAL / f))
        do(f"restore {f} from {BEFORE.name}", lambda f=f: shutil.copy2(BEFORE / f, BASE / f))
    for f in NEW:
        if (BASE / f).exists():
            do(f"move {f} -> {TRIAL.name}\\{f}", lambda f=f: shutil.move(str(BASE / f), str(TRIAL / f)))
    fixes = BASE / "corrections"
    if fixes.exists():
        if "--delete-fixes" in sys.argv:
            do(f"delete {fixes}", lambda: shutil.rmtree(fixes))
        else:
            print(f"kept {fixes} (your corrected photos). Delete it yourself, or rerun with --delete-fixes.")
    print("Done. Start the server again to use the app without the trial feature." if not DRY else "Dry run only: nothing changed.")


if __name__ == "__main__":
    main()
