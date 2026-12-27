"""FastAPI server for the Signature Detection & Verification API.

Supports both:
  - Local all-in-one mode (`http://127.0.0.1:8000`) serving API + frontend
  - Split online mode (Frontend on Cloudflare Pages + Backend on Render/Railway
    + optional audit logging to Supabase)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .preprocess import decode_document_bytes
from .supabase_client import SupabaseLogger
from .verify import SignatureVerifier

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(
    title="Signature Detection & Verification API",
    description="Online/local signature detection, OpenCV normalization, and Siamese CNN verification.",
    version="1.1.0",
)

# Configure CORS for Cloudflare Pages / custom domains
_cors_raw = os.environ.get("CORS_ORIGINS", "*").strip()
_allowed_origins = ["*"] if _cors_raw == "*" else [o.strip() for o in _cors_raw.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

verifier = SignatureVerifier()
supabase_logger = SupabaseLogger()

if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _decode_upload(upload: UploadFile, data: bytes, field_name: str):
    """Decode raw uploaded image or PDF bytes into an OpenCV BGR array."""
    if not data:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{field_name}' is empty.")
    try:
        return decode_document_bytes(
            data,
            filename=upload.filename,
            content_type=upload.content_type,
            pdf_dpi=250,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"{field_name}: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _serve_frontend_file(filename: str) -> FileResponse:
    file_path = FRONTEND_DIR / filename
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Frontend asset '{filename}' not found.")
    return FileResponse(str(file_path))


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the main verification web interface."""
    return _serve_frontend_file("index.html")


# Relative asset routes so frontend/index.html works identically on FastAPI & Cloudflare Pages
@app.get("/style.css", include_in_schema=False)
async def serve_css() -> FileResponse:
    return _serve_frontend_file("style.css")


@app.get("/config.js", include_in_schema=False)
async def serve_config() -> FileResponse:
    return _serve_frontend_file("config.js")


@app.get("/script.js", include_in_schema=False)
async def serve_js() -> FileResponse:
    return _serve_frontend_file("script.js")


@app.get("/api/health")
async def health_check() -> Dict[str, str]:
    """Basic health check endpoint for Render/Railway/uptime checks."""
    return {"status": "ok"}


@app.get("/api/status")
async def get_status() -> Dict[str, Any]:
    """Return active verification, detector, and Supabase status for the UI badge."""
    status = verifier.get_status()
    status["supabase_connected"] = supabase_logger.enabled
    return status


@app.post("/api/verify")
async def verify_signatures(
    reference_image: UploadFile = File(...),
    query_image: UploadFile = File(...),
) -> Dict[str, Any]:
    """Detect, clean, and compare signatures from two uploaded document files (image or PDF)."""
    ref_bytes = await reference_image.read()
    query_bytes = await query_image.read()

    ref_img = _decode_upload(reference_image, ref_bytes, "reference_image")
    query_img = _decode_upload(query_image, query_bytes, "query_image")

    try:
        result = verifier.verify(ref_img, query_img)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Verification failed: {exc}") from exc

    # Optional non-blocking Supabase audit log
    result["logged_to_supabase"] = supabase_logger.log_verification(
        result,
        reference_filename=reference_image.filename,
        query_filename=query_image.filename,
    )
    return result
