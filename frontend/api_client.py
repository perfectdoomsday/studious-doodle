from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
import requests

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "")


def _headers() -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    return headers


def request(method: str, path: str, **kwargs: Any) -> Any:
    timeout = kwargs.pop("timeout", 60)
    headers = {**_headers(), **kwargs.pop("headers", {})}
    response = requests.request(
        method,
        f"{API_BASE_URL}/api/v1{path}",
        headers=headers,
        timeout=timeout,
        **kwargs,
    )
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"API error ({response.status_code}): {detail}")
    if response.status_code == 204:
        return None
    return response.json()



def get_project_tuning(project_id: str) -> dict[str, Any]:
    """Fetch a project's saved hyperparameter tuning configuration."""
    return request("GET", f"/projects/{project_id}/tuning")


def update_project_tuning(project_id: str, tuning: dict[str, Any]) -> dict[str, Any]:
    """Replace a project's hyperparameter tuning configuration."""
    return request("PUT", f"/projects/{project_id}/tuning", json={"tuning": tuning})
