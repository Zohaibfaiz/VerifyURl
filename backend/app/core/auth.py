"""Lightweight signed-token authentication for the VerifyURL Researcher/Admin panel.

Public endpoints (URL prediction, read-only summary/insights) stay open for normal users.
Mutating / administrative endpoints (running the ML pipeline, uploading/deleting datasets,
training custom models, deleting experiments) require a valid Admin Bearer token.

Credentials default to ``admin`` / ``verifyurl2026`` and can be overridden via
``VERIFYURL_ADMIN_USER``, ``VERIFYURL_ADMIN_PASS``, and ``VERIFYURL_AUTH_SECRET``.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

ADMIN_USER = os.getenv("VERIFYURL_ADMIN_USER", "admin")
ADMIN_PASS = os.getenv("VERIFYURL_ADMIN_PASS", "verifyurl2026")
AUTH_SECRET = os.getenv("VERIFYURL_AUTH_SECRET", "verifyurl-local-research-secret-v1").encode("utf-8")
TOKEN_TTL_SECONDS = int(os.getenv("VERIFYURL_TOKEN_TTL", str(60 * 60 * 12)))  # 12 hours

_bearer = HTTPBearer(auto_error=False)


def _sign(payload_b64: str) -> str:
    return hmac.new(AUTH_SECRET, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()


def verify_credentials(username: str, password: str) -> bool:
    return hmac.compare_digest(username.strip(), ADMIN_USER) and hmac.compare_digest(password, ADMIN_PASS)


def create_token(username: str) -> tuple[str, int]:
    exp = int(time.time()) + TOKEN_TTL_SECONDS
    payload = json.dumps({"sub": username, "role": "researcher", "exp": exp}, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    return f"{b64}.{_sign(b64)}", exp


def decode_token(token: str) -> dict | None:
    try:
        b64, sig = token.split(".", 1)
    except ValueError:
        return None
    if not hmac.compare_digest(sig, _sign(b64)):
        return None
    pad = "=" * (-len(b64) % 4)
    try:
        data = json.loads(base64.urlsafe_b64decode(b64 + pad).decode("utf-8"))
    except Exception:
        return None
    if int(data.get("exp", 0)) < int(time.time()):
        return None
    return data


def require_admin(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> dict:
    if creds is None or creds.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Researcher/Admin authentication required.",
        )
    data = decode_token(creds.credentials)
    if data is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired Researcher session. Please sign in again.",
        )
    return data
