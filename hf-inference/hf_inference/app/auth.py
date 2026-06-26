from __future__ import annotations

import os

from fastapi import Header, HTTPException


def verify_bearer_token(authorization: str | None = Header(default=None)) -> str:
    expected = os.environ.get("HF_SECRET_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="HF_SECRET_TOKEN is not configured")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    provided = authorization.split(" ", 1)[1]
    if provided != expected:
        raise HTTPException(status_code=401, detail="Invalid bearer token")
    return provided
