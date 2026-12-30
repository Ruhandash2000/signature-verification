"""FastAPI server for the Signature Detection & Verification API.

Supports both:
  - Local all-in-one mode (`http://127.0.0.1:8000`) serving API + frontend
  - Split online mode (Frontend on Cloudflare Pages + Backend on Render/Railway
    + optional audit logging to Supabase)
"""

from __future__ import annotations

import json
import os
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
    raw = await file.read()
    parsed_box = _parse_bbox(box)
    if parsed_box is not None:
        crop, _ = _crop_upload_region(file, raw, parsed_box, "file")
        return {
            "preview_image": encode_image_base64(crop, ".jpg"),
            "width": int(crop.shape[1]),
            "height": int(crop.shape[0]),
            "box": parsed_box,
        }

    img = _decode_upload(file, raw, "file")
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


@app.post("/api/verify")
async def verify_signatures(
    reference_image: UploadFile = File(...),
    query_image: UploadFile = File(...),
    ref_bbox: Optional[str] = Form(default=None),
    query_bbox: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    """Detect, clean, and compare signatures from two uploaded document files (image or PDF)."""
    ref_bytes = await reference_image.read()
    query_bytes = await query_image.read()

    parsed_ref_bbox = _parse_bbox(ref_bbox)
    parsed_query_bbox = _parse_bbox(query_bbox)
    use_locate = os.environ.get("DETECTOR", "").strip().lower() == "locate"

    ref_is_pdf = is_pdf_bytes(ref_bytes, filename=reference_image.filename, content_type=reference_image.content_type)
    query_is_pdf = is_pdf_bytes(query_bytes, filename=query_image.filename, content_type=query_image.content_type)

    if parsed_ref_bbox is not None:
        ref_manual_crop = _crop_upload_region(reference_image, ref_bytes, parsed_ref_bbox, "reference_image")
        ref_img = None
    elif use_locate:
        if not ref_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file 'reference_image' is empty.")
        ref_img = None
        ref_manual_crop = None
    else:
        ref_img = _decode_upload(reference_image, ref_bytes, "reference_image")
        ref_manual_crop = None

    if parsed_query_bbox is not None:
        query_manual_crop = _crop_upload_region(query_image, query_bytes, parsed_query_bbox, "query_image")
        query_img = None
    elif use_locate:
        if not query_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file 'query_image' is empty.")
        query_img = None
        query_manual_crop = None
    else:
        query_img = _decode_upload(query_image, query_bytes, "query_image")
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

    # Optional non-blocking Supabase audit log
    result["logged_to_supabase"] = supabase_logger.log_verification(
        result,
        reference_filename=reference_image.filename,
        query_filename=query_image.filename,
    )
    return result
