"""Data protection helpers: field encryption, keyed hashing and safe exports.

The key comes from the HIRESENSE_KEY environment variable, or from
hiresense.key beside the database. Encryption protects a copied database ONLY
if the key is not copied with it. If the key is lost, encrypted notes are lost.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

PREFIX = "enc:v1:"


def key_path(db_path: Path) -> Path:
    return Path(db_path).parent / "hiresense.key"


def load_key(db_path: Path, create: bool = True) -> bytes:
    env = os.environ.get("HIRESENSE_KEY")
    if env:
        return env.strip().encode()
    path = key_path(db_path)
    if not path.exists():
        if not create:
            raise RuntimeError(f"Encryption key is missing. Restore {path.name} or set HIRESENSE_KEY.")
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass  # another session created it first
        else:
            with os.fdopen(fd, "wb") as handle:
                handle.write(Fernet.generate_key())
    return path.read_bytes().strip()


def encrypt(text: str, db_path: Path) -> str:
    text = str(text or "")
    if not text:
        return ""
    return PREFIX + Fernet(load_key(db_path)).encrypt(text.encode("utf-8")).decode("ascii")


def decrypt(value: str, db_path: Path) -> str:
    if not str(value or "").startswith(PREFIX):
        return value or ""
    try:
        return Fernet(load_key(db_path, create=False)).decrypt(value[len(PREFIX):].encode()).decode("utf-8")
    except InvalidToken as exc:
        raise RuntimeError("The encryption key does not match this database.") from exc


def keyed_hash(text: str, db_path: Path) -> str:
    """Hash that cannot be guessed from an email address without the key."""
    return hmac.new(load_key(db_path), text.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def csv_safe(frame):
    """Stop spreadsheet programs running text from a resume or file name as a formula."""
    def clean(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    safe = frame.apply(lambda column: column.map(clean))
    safe.columns = [clean(c) for c in safe.columns]
    return safe.to_csv(index=False)


def md_safe(text: str) -> str:
    """Show resume text literally, so it cannot add links or remote images."""
    return re.sub(r"([\\`*_{}\[\]<>()#+!|~$])", r"\\\1", str(text))
