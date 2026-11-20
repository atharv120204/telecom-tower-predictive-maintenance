"""Manage Sandbox sign-in accounts (stored as password hashes in the data\\sandbox.db database).
  venv\\Scripts\\python.exe -I manage_users.py list
  venv\\Scripts\\python.exe -I manage_users.py add <username>       asks for the password (also changes it)
  venv\\Scripts\\python.exe -I manage_users.py remove <username>
"""
import getpass, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auth

if len(sys.argv) < 2 or sys.argv[1] not in ("list", "add", "remove") or (sys.argv[1] != "list" and len(sys.argv) != 3):
    sys.exit(__doc__)
cmd = sys.argv[1]
if cmd == "list":
    import time
    fmt = lambda t: time.strftime("%Y-%m-%d %H:%M", time.localtime(t)) if t else "never"
    rows = auth.list_users()
    print("\n".join(f"{u['username']:<24} {u['role']:<6} created {fmt(u['created_at'])}  last sign-in {fmt(u['last_login_at'])}"
                    for u in rows) or "(no accounts yet)")
elif cmd == "add":
    pw = getpass.getpass("Password (8+ characters): ")
    if pw != getpass.getpass("Repeat password: "):
        sys.exit("Passwords do not match.")
    try:
        auth.set_user(sys.argv[2], pw)
    except ValueError as e:
        sys.exit(str(e))
    print("Saved account", sys.argv[2])
else:
    print("Removed" if auth.remove_user(sys.argv[2]) else "No such account", sys.argv[2])
