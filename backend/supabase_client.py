"""Lightweight optional Supabase REST client for verification audit logging.

Uses only `requests` so deployment stays minimal and Docker-free.
If `SUPABASE_URL` or `SUPABASE_SERVICE_ROLE_KEY` (or `SUPABASE_ANON_KEY`) is not
configured in the environment, all calls silently no-op.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

try:
    import requests
except ImportError:
    requests = None  # type: ignore[assignment]


class SupabaseLogger:
    """Logs signature verification determinations to Supabase Postgres via REST."""

    def __init__(self) -> None:
        self.url: str = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
        self.key: str = (
            os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
            or os.environ.get("SUPABASE_ANON_KEY", "").strip()
        )
        self.table: str = os.environ.get("SUPABASE_TABLE", "verifications").strip() or "verifications"

    @property
    def enabled(self) -> bool:
        return bool(self.url and self.key and requests is not None)

    def log_verification(
        self,
        result: Dict[str, Any],
        reference_filename: Optional[str] = None,
        query_filename: Optional[str] = None,
    ) -> bool:
        """Insert one verification record into Supabase. Never raises on failure."""
        if not self.enabled:
            return False

        endpoint = f"{self.url}/rest/v1/{self.table}"
        headers = {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
            "Prefer": "return=minimal",
        }
        payload = {
            "reference_filename": reference_filename,
            "query_filename": query_filename,
            "verdict": result.get("verdict"),
            "similarity_percent": result.get("similarity_percent"),
            "euclidean_distance": result.get("euclidean_distance"),
            "threshold_used": result.get("threshold_used"),
            "verifier_mode": result.get("verifier_mode"),
            "detector_mode": result.get("detector_mode"),
            "processing_time_ms": result.get("processing_time_ms"),
        }

        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=6)
            return resp.status_code in (200, 201, 204)
        except Exception:
            return False
