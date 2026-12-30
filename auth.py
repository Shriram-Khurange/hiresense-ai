"""Accounts, roles, login lockout and audit log (stored in the local database)."""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import time
from datetime import datetime, timezone

import recruitment_db as rdb

ROLES = {
    "viewer": {"view"},
    "recruiter": {"view", "process_resumes", "manage_candidates", "create_jobs"},
    "admin": {"view", "process_resumes", "manage_candidates", "create_jobs", "delete_data", "manage_users"},
}
MIN_PASSWORD = 10
MAX_FAILURES = 5
LOCK_SECONDS = 15 * 60


def init_auth():
    with rdb.connect() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY, salt BLOB NOT NULL, password_hash BLOB NOT NULL,
            role TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
            failures INTEGER NOT NULL DEFAULT 0, locked_until REAL NOT NULL DEFAULT 0,
            version INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL,
            username TEXT NOT NULL, action TEXT NOT NULL, target TEXT NOT NULL DEFAULT ''
        );
        """)


def log(username, action, target=""):
    with rdb.connect() as con:
        con.execute("INSERT INTO audit_log(at,username,action,target) VALUES(?,?,?,?)",
                    (datetime.now(timezone.utc).isoformat(timespec="seconds"), username, action, str(target)))


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)


def _name(username: str) -> str:
    return str(username or "").strip().lower()


def _check_password(password: str):
    if len(password or "") < MIN_PASSWORD:
        raise ValueError(f"Password must be at least {MIN_PASSWORD} characters.")


def create_user(username: str, password: str, role: str):
    username = _name(username)
    if not re.fullmatch(r"[a-z0-9._-]{3,32}", username):
        raise ValueError("Username: 3-32 letters, digits, dot, dash or underscore.")
    if role not in ROLES:
        raise ValueError("Unknown role.")
    _check_password(password)
    if get_user(username):
        raise ValueError("That username already exists.")
    salt = os.urandom(16)
    with rdb.connect() as con:
        con.execute("INSERT INTO users(username,salt,password_hash,role) VALUES(?,?,?,?)",
                    (username, salt, _hash(password, salt), role))


def get_user(username: str):
    with rdb.connect() as con:
        row = con.execute("SELECT * FROM users WHERE username=?", (_name(username),)).fetchone()
    return dict(row) if row else None


def list_users():
    with rdb.connect() as con:
        return [dict(r) for r in con.execute("SELECT username, role, active FROM users ORDER BY username")]


def has_users() -> bool:
    return bool(list_users())


def authenticate(username: str, password: str, now: float | None = None):
    """Return the user, or None. The caller shows one message for every failure."""
    now = time.time() if now is None else now
    user = get_user(username)
    salt = user["salt"] if user else b"\0" * 16
    supplied = _hash(password or "", salt)  # hash even for unknown names, to even out timing
    if not user or not user["active"] or user["locked_until"] > now:
        log(_name(username)[:32], "login_refused")
        return None
    if not hmac.compare_digest(supplied, user["password_hash"]):
        with rdb.connect() as con:
            con.execute("UPDATE users SET failures=failures+1 WHERE username=?", (user["username"],))
            con.execute("UPDATE users SET locked_until=?, failures=0 WHERE username=? AND failures>=?",
                        (now + LOCK_SECONDS, user["username"], MAX_FAILURES))
        log(user["username"], "login_failed")
        return None
    with rdb.connect() as con:
        con.execute("UPDATE users SET failures=0, locked_until=0 WHERE username=?", (user["username"],))
    log(user["username"], "login")
    return user


def can(user, permission: str) -> bool:
    return bool(user and user["active"] and permission in ROLES.get(user["role"], set()))


def _guard_last_admin(username, role, active):
    current = get_user(username)
    if not current:
        raise ValueError("No such user.")
    if current["role"] == "admin" and current["active"] and (role != "admin" or not active):
        if sum(u["role"] == "admin" and u["active"] for u in list_users()) <= 1:
            raise ValueError("At least one active admin is required.")


def set_access(username: str, role: str, active: bool):
    if role not in ROLES:
        raise ValueError("Unknown role.")
    _guard_last_admin(username, role, active)
    with rdb.connect() as con:
        con.execute("UPDATE users SET role=?, active=? WHERE username=?", (role, int(active), _name(username)))


def set_password(username: str, password: str):
    """Change a password; this also signs out that user's other sessions."""
    _check_password(password)
    salt = os.urandom(16)
    with rdb.connect() as con:
        changed = con.execute(
            "UPDATE users SET salt=?, password_hash=?, failures=0, locked_until=0, version=version+1 "
            "WHERE username=?", (salt, _hash(password, salt), _name(username))).rowcount
    if not changed:
        raise ValueError("No such user.")


def read_log(limit=200):
    with rdb.connect() as con:
        return [dict(r) for r in con.execute(
            "SELECT at, username, action, target FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))]
