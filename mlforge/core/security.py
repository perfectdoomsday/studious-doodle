from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, Request, status

from mlforge.core.config import settings


def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    """Require a shared API key for application routes; keep the health probe public."""
    if request.url.path.endswith("/health"):
        return
    if settings.api_key and not secrets.compare_digest(x_api_key or "", settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key.",
        )
