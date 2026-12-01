"""Password hashing, signed auth tokens and pre-signed file URLs (HMAC-SHA256)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time

from .config import get_settings

_PBKDF2_ITER = 200_000


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PBKDF2_ITER)
    return f"pbkdf2${_PBKDF2_ITER}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iters, salt_hex, dk_hex = stored.split("$")
    except ValueError:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), int(iters))
    return hmac.compare_digest(dk.hex(), dk_hex)


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def _sign(msg: str) -> str:
    key = get_settings().secret_key.encode()
    return _b64(hmac.new(key, msg.encode(), hashlib.sha256).digest())


def create_token(user_id: str, role: str, ttl_seconds: int | None = None) -> str:
    ttl = ttl_seconds if ttl_seconds is not None else get_settings().token_ttl_hours * 3600
    payload = _b64(json.dumps({"sub": user_id, "role": role, "exp": int(time.time()) + ttl}).encode())
    return f"{payload}.{_sign('tok:' + payload)}"


def decode_token(token: str) -> dict | None:
    try:
        payload, sig = token.split(".")
    except ValueError:
        return None
    if not hmac.compare_digest(sig, _sign("tok:" + payload)):
        return None
    try:
        data = json.loads(_unb64(payload))
    except ValueError:
        return None
    if data.get("exp", 0) < time.time():
        return None
    return data


def sign_file_url(key: str, ttl_seconds: int | None = None) -> str:
    """Short-lived pre-signed URL for an object in storage (usable in <img src>)."""
    ttl = ttl_seconds if ttl_seconds is not None else get_settings().file_url_ttl_seconds
    exp = int(time.time()) + ttl
    sig = _sign(f"file:{key}:{exp}")
    return f"/api/v1/files/{key}?exp={exp}&sig={sig}"


def verify_file_signature(key: str, exp: int, sig: str) -> bool:
    if exp < time.time():
        return False
    return hmac.compare_digest(sig, _sign(f"file:{key}:{exp}"))
