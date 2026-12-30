"""FastAPI server for the Signature Detection & Verification API.

Supports both:
  - Local all-in-one mode (`http://127.0.0.1:8000`) serving API + frontend
  - Split online mode (Frontend on Cloudflare Pages + Backend on Render/Railway
    + optional audit logging to Supabase)
"""

from __future__ import annotations

import asyncio
import json
import os
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .preprocess import (
    crop_region_from_document_bytes,
    decode_document_bytes,
    encode_image_base64,
    is_pdf_bytes,
)
from .supabase_client import SupabaseLogger
from .verify import SignatureVerifier

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(
    title="Signature Detection & Verification API",
    description="Online/local signature detection, OpenCV normalization, and Siamese CNN verification.",
    version="1.1.0",
)

# Restrict CORS to Cloudflare Pages and local dev by default (override via CORS_ORIGINS env var)
_DEFAULT_CORS_ORIGINS = ["https://signature-verification.pages.dev"]
_DEFAULT_CORS_ORIGIN_REGEX = r"^http://(localhost|127\.0\.0\.1)(:\d+)?$"

_cors_raw = os.environ.get("CORS_ORIGINS", "").strip()
if _cors_raw:
    _allowed_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()]
    _allowed_origin_regex: Optional[str] = None
else:
    _allowed_origins = _DEFAULT_CORS_ORIGINS
    _allowed_origin_regex = _DEFAULT_CORS_ORIGIN_REGEX

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_origin_regex=_allowed_origin_regex,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Per-file upload cap (default 10 MB) to stay safely within Render Free 512 MB RAM
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
_UPLOAD_CHUNK_SIZE = 65536

# Ensure only one verification runs at a time per event loop
_verify_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)


def _get_verify_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _verify_semaphores.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(1)
        _verify_semaphores[loop] = sem
    return sem


async def _read_upload_limited(
    upload: UploadFile,
    field_name: str,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> bytes:
    """Stream an upload in chunks and reject immediately with HTTP 413 if oversized."""
    buf = bytearray()
    max_mb = max(1, max_bytes // (1024 * 1024))
    while True:
        chunk = await upload.read(_UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file '{field_name}' exceeds the {max_mb} MB limit.",
            )
    if not buf:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{field_name}' is empty.")
    return bytes(buf)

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
            pdf_dpi=180,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"{field_name}: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _crop_upload_region(
    upload: UploadFile,
    data: bytes,
    norm_bbox: List[float],
    field_name: str,
):
    """Crop a normalized region directly from the original uploaded bytes."""
    if not data:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{field_name}' is empty.")
    try:
        return crop_region_from_document_bytes(
            data,
            norm_bbox=norm_bbox,
            filename=upload.filename,
            content_type=upload.content_type,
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


@app.get("/viewer.js", include_in_schema=False)
async def serve_viewer_js() -> FileResponse:
    return _serve_frontend_file("viewer.js")


@app.get("/logo-light.png", include_in_schema=False)
async def serve_logo_light() -> FileResponse:
    return _serve_frontend_file("logo-light.png")


@app.get("/logo-dark.png", include_in_schema=False)
async def serve_logo_dark() -> FileResponse:
    return _serve_frontend_file("logo-dark.png")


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


def _parse_bbox(raw: Optional[str]) -> Optional[List[float]]:
    """Parse optional JSON normalized bbox '[x1, y1, x2, y2]'."""
    if not raw:
        return None
    try:
        vals = json.loads(raw)
        if isinstance(vals, list) and len(vals) == 4:
            parsed = [float(v) for v in vals]
            if parsed[2] > parsed[0] and parsed[3] > parsed[1]:
                return parsed
    except Exception:
        pass
    return None


def _run_preview_sync(
    raw: bytes,
    filename: Optional[str],
    content_type: Optional[str],
    parsed_box: Optional[List[float]],
) -> Dict[str, Any]:
    if parsed_box is not None:
        try:
            crop, _ = crop_region_from_document_bytes(
                raw,
                norm_bbox=parsed_box,
                filename=filename,
                content_type=content_type,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"file: {exc}") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "preview_image": encode_image_base64(crop, ".jpg"),
            "width": int(crop.shape[1]),
            "height": int(crop.shape[0]),
            "box": parsed_box,
        }

    try:
        img = decode_document_bytes(
            raw,
            filename=filename,
            content_type=content_type,
            pdf_dpi=180,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"file: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    h, w = img.shape[:2]
    max_side = 900
    if max(h, w) > max_side:
        import cv2

        scale = max_side / float(max(h, w))
        img = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return {
        "preview_image": encode_image_base64(img, ".jpg"),
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
    }


def _run_verify_sync(
    ref_bytes: bytes,
    ref_filename: Optional[str],
    ref_content_type: Optional[str],
    query_bytes: bytes,
    query_filename: Optional[str],
    query_content_type: Optional[str],
    parsed_ref_bbox: Optional[List[float]],
    parsed_query_bbox: Optional[List[float]],
) -> Dict[str, Any]:
    use_locate = os.environ.get("DETECTOR", "").strip().lower() == "locate"
    ref_is_pdf = is_pdf_bytes(ref_bytes, filename=ref_filename, content_type=ref_content_type)
    query_is_pdf = is_pdf_bytes(query_bytes, filename=query_filename, content_type=query_content_type)

    if parsed_ref_bbox is not None:
        try:
            ref_manual_crop = crop_region_from_document_bytes(
                ref_bytes, norm_bbox=parsed_ref_bbox, filename=ref_filename, content_type=ref_content_type
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"reference_image: {exc}") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        ref_img = None
    elif use_locate:
        ref_img = None
        ref_manual_crop = None
    else:
        try:
            ref_img = decode_document_bytes(
                ref_bytes, filename=ref_filename, content_type=ref_content_type, pdf_dpi=180
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"reference_image: {exc}") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        ref_manual_crop = None

    if parsed_query_bbox is not None:
        try:
            query_manual_crop = crop_region_from_document_bytes(
                query_bytes, norm_bbox=parsed_query_bbox, filename=query_filename, content_type=query_content_type
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"query_image: {exc}") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        query_img = None
    elif use_locate:
        query_img = None
        query_manual_crop = None
    else:
        try:
            query_img = decode_document_bytes(
                query_bytes, filename=query_filename, content_type=query_content_type, pdf_dpi=180
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"query_image: {exc}") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        query_manual_crop = None

    try:
        result = verifier.verify(
            ref_img,
            query_img,
            ref_bbox=parsed_ref_bbox,
            query_bbox=parsed_query_bbox,
            ref_manual_crop=ref_manual_crop,
            query_manual_crop=query_manual_crop,
            ref_bytes=ref_bytes if use_locate else None,
            ref_is_pdf=ref_is_pdf,
            query_bytes=query_bytes if use_locate else None,
            query_is_pdf=query_is_pdf,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Verification failed: {exc}") from exc

    # Optional non-blocking Supabase audit log (runs inside worker thread)
    result["logged_to_supabase"] = supabase_logger.log_verification(
        result,
        reference_filename=ref_filename,
        query_filename=query_filename,
    )
    return result


@app.post("/api/preview")
async def preview_document(
    file: UploadFile = File(...),
    box: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    """Render page 1 of a PDF (or resize an image) into a fast JPEG preview data URI.

    When optional normalized `box` ('[x0, y0, x1, y1]') is supplied, re-renders
    ONLY that region from the original file (capped at ~1.5x native scan DPI
    for PDFs) so zoomed PDF previews stay sharp without loading a full high-DPI page.
    """
    raw = await _read_upload_limited(file, "file")
    parsed_box = _parse_bbox(box)
    return await asyncio.to_thread(
        _run_preview_sync,
        raw,
        file.filename,
        file.content_type,
        parsed_box,
    )


@app.post("/api/verify")
async def verify_signatures(
    reference_image: UploadFile = File(...),
    query_image: UploadFile = File(...),
    ref_bbox: Optional[str] = Form(default=None),
    query_bbox: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    """Detect, clean, and compare signatures from two uploaded document files (image or PDF)."""
    ref_bytes = await _read_upload_limited(reference_image, "reference_image")
    query_bytes = await _read_upload_limited(query_image, "query_image")

    parsed_ref_bbox = _parse_bbox(ref_bbox)
    parsed_query_bbox = _parse_bbox(query_bbox)

    async with _get_verify_semaphore():
        return await asyncio.to_thread(
            _run_verify_sync,
            ref_bytes,
            reference_image.filename,
            reference_image.content_type,
            query_bytes,
            query_image.filename,
            query_image.content_type,
            parsed_ref_bbox,
            parsed_query_bbox,
        )
