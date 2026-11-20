"""Sign-in for the Sandbox page, backed by a SQLite database (data\\sandbox.db; override with env SANDBOX_DB).
Tables: users (salted PBKDF2-SHA256 password hashes, never plain passwords), sessions (only a SHA-256 of each
session token is stored, so the database alone cannot be used to sign in) and login_events (sign-in history).
Sessions survive a server restart and expire after 12 hours.
"""
import hashlib, hmac, json, os, secrets, sqlite3, threading, time
from contextlib import contextmanager
from http.cookies import SimpleCookie
from pathlib import Path

BASE = Path(__file__).resolve().parent
DB = Path(os.environ.get("SANDBOX_DB") or BASE / "data" / "sandbox.db")
OLD_USERS = BASE / "auth" / "users.json"  # earlier file-based accounts, imported once
ITER = 310_000
SESSION_SECONDS = 12 * 3600
COOKIE = "sandbox_session"
MAX_FAILS, LOCK_SECONDS = 5, 30

_lock = threading.Lock()
_fails = {}  # username -> (failed attempts, locked until)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL UNIQUE COLLATE NOCASE,
  salt TEXT NOT NULL, hash TEXT NOT NULL, iter INTEGER NOT NULL,
  role TEXT NOT NULL DEFAULT 'admin',
  created_at REAL NOT NULL, updated_at REAL NOT NULL, last_login_at REAL);
CREATE TABLE IF NOT EXISTS sessions (
  token_sha256 TEXT PRIMARY KEY,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at REAL NOT NULL, expires_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS login_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL, at REAL NOT NULL, ok INTEGER NOT NULL, ip TEXT);
"""


@contextmanager
def _db():
    """One connection per use: commits on success, rolls back on error, always closes."""
    c = sqlite3.connect(DB, timeout=10)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    try:
        with c:
            yield c
    finally:
        c.close()


def init():
    DB.parent.mkdir(parents=True, exist_ok=True)
    with _lock, _db() as c:
        c.executescript(SCHEMA)
        if OLD_USERS.exists() and not c.execute("SELECT 1 FROM users").fetchone():
            now = time.time()
            for name, u in json.loads(OLD_USERS.read_text(encoding="utf-8")).items():
                c.execute("INSERT OR IGNORE INTO users (username, salt, hash, iter, created_at, updated_at) VALUES (?,?,?,?,?,?)",
                          (name, u["salt"], u["hash"], u.get("iter", ITER), now, now))
            imported = True
        else:
            imported = False
    if imported and not os.environ.get("SANDBOX_DB"):  # the database is now the only place accounts live
        OLD_USERS.replace(OLD_USERS.with_name("users.json.imported"))


def has_users():
    with _db() as c:
        return c.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None


def list_users():
    with _db() as c:
        return [dict(r) for r in c.execute("SELECT username, role, created_at, last_login_at FROM users ORDER BY username")]


def _hash(pw, salt, it=ITER):
    return hashlib.pbkdf2_hmac("sha256", pw.encode("utf-8"), salt, it).hex()


def valid_name(name):
    return 1 <= len(name) <= 40 and all(c.isalnum() or c in "._-@" for c in name)


def set_user(name, pw):
    """Create a user or change their password."""
    if not valid_name(name):
        raise ValueError("Username must be 1-40 letters, digits or . _ - @")
    if len(pw) < 8:
        raise ValueError("Password must be at least 8 characters")
    if len(pw) > 200:
        raise ValueError("Password is too long")
    salt = secrets.token_bytes(16)
    h, now = _hash(pw, salt), time.time()
    with _lock, _db() as c:
        c.execute("""INSERT INTO users (username, salt, hash, iter, created_at, updated_at) VALUES (?,?,?,?,?,?)
                     ON CONFLICT(username) DO UPDATE SET salt=excluded.salt, hash=excluded.hash, iter=excluded.iter,
                     updated_at=excluded.updated_at""", (name, salt.hex(), h, ITER, now, now))


def remove_user(name):
    with _lock, _db() as c:
        return c.execute("DELETE FROM users WHERE username = ?", (name,)).rowcount > 0


def check(name, pw, ip=""):
    """Returns (ok, message). Locks a username for 30 s after 5 wrong passwords. Every attempt is logged."""
    now = time.time()
    with _lock:
        n, until = _fails.get(name.lower(), (0, 0))
        if until > now:
            return False, f"Too many attempts. Try again in {int(until - now) + 1} seconds."
    with _db() as c:
        u = c.execute("SELECT id, salt, hash, iter FROM users WHERE username = ?", (name,)).fetchone()
    if u:
        ok = hmac.compare_digest(_hash(pw, bytes.fromhex(u["salt"]), u["iter"]), u["hash"])
    else:
        _hash(pw, b"\0" * 16)  # take the same time whether or not the user exists
        ok = False
    with _lock:
        if ok:
            _fails.pop(name.lower(), None)
        else:
            n += 1
            _fails[name.lower()] = (0, now + LOCK_SECONDS) if n >= MAX_FAILS else (n, 0)
        with _db() as c:
            c.execute("INSERT INTO login_events (username, at, ok, ip) VALUES (?,?,?,?)", (name[:40], now, int(ok), ip))
            if ok:
                c.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now, u["id"]))
    return ok, "" if ok else "Wrong username or password."


def _sha(token):
    return hashlib.sha256(token.encode()).hexdigest()


def new_session(name):
    token, now = secrets.token_urlsafe(32), time.time()
    with _lock, _db() as c:
        uid = c.execute("SELECT id FROM users WHERE username = ?", (name,)).fetchone()["id"]
        c.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
        c.execute("INSERT INTO sessions (token_sha256, user_id, created_at, expires_at) VALUES (?,?,?,?)",
                  (_sha(token), uid, now, now + SESSION_SECONDS))
    return token


def _token(cookie_header):
    if not cookie_header:
        return None
    c = SimpleCookie()
    try:
        c.load(cookie_header)
    except Exception:
        return None
    return c[COOKIE].value if COOKIE in c else None


def user_for(cookie_header):
    t = _token(cookie_header)
    if not t:
        return None
    with _db() as c:
        r = c.execute("""SELECT u.username FROM sessions s JOIN users u ON u.id = s.user_id
                         WHERE s.token_sha256 = ? AND s.expires_at > ?""", (_sha(t), time.time())).fetchone()
    return r["username"] if r else None


def end_session(cookie_header):
    t = _token(cookie_header)
    if t:
        with _lock, _db() as c:
            c.execute("DELETE FROM sessions WHERE token_sha256 = ?", (_sha(t),))


def set_cookie(token):
    return f"{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={SESSION_SECONDS}"


def clear_cookie():
    return f"{COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"


init()
