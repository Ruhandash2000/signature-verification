"""OpenCV preprocessing pipeline for signature verification.

Normalizes raw cropped signature images into clean, deskewed, fixed-size
binary canvases (150x220: height=150, width=220) with background lines,
shadows, watermarks, and isolated speckle noise removed.
"""

from __future__ import annotations

import base64
from typing import Optional, Tuple

import cv2
import numpy as np

# NumPy shape convention: (height, width)
TARGET_HEIGHT: int = 150
TARGET_WIDTH: int = 220
TARGET_SIZE: Tuple[int, int] = (TARGET_HEIGHT, TARGET_WIDTH)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a 2D, BGR, or BGRA image to single-channel uint8 grayscale."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Remove uneven shadows, lighting gradients, and faint watermarks.

    Estimates the smooth background via a Gaussian blur scaled to the crop
    size (odd kernel between 31 and 61) so thick strokes are not hollowed out.
    """
    h, w = gray.shape[:2]
    k = min(61, max(31, (min(h, w) // 2) | 1))
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    bg = np.where(bg < 1, 1, bg).astype(np.uint8)
    normalized = cv2.divide(gray, bg, scale=255)
    return normalized


def remove_ruled_lines(binary: np.ndarray) -> np.ndarray:
    """Remove long horizontal and vertical notebook/form lines and tiny noise.

    Expects white foreground ink (255) on a black background (0).
    """
    h, w = binary.shape[:2]
    cleaned = binary.copy()

    # Detect and subtract long horizontal lines
    horiz_len = max(40, w // 3)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    horiz_lines = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, horiz_kernel)
    cleaned = cv2.subtract(cleaned, horiz_lines)

    # Detect and subtract long vertical lines
    vert_len = max(40, h // 3)
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))
    vert_lines = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, vert_kernel)
    cleaned = cv2.subtract(cleaned, vert_lines)

    # Bridge tiny 1-2 px gaps introduced where strokes crossed removed lines
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel)

    # Remove small isolated speckles using vectorized NumPy lookup
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 12
    keep[0] = False  # background label is always 0
    filtered = np.where(keep[labels], 255, 0).astype(np.uint8)

    return filtered


def deskew_binary(binary: np.ndarray, max_angle: float = 25.0) -> np.ndarray:
    """Deskew a binary signature image (white ink on black) using minAreaRect."""
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) < 20:
        return binary

    rect = cv2.minAreaRect(coords)
    angle = rect[-1]

    # OpenCV minAreaRect angle normalization into [-45, 45]
    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0

    # Skip near-zero or extreme angles to avoid rotating upright signatures sideways
    if abs(angle) < 0.5 or abs(angle) > max_angle:
        return binary

    h, w = binary.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        binary,
        rot_matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return rotated


def crop_and_resize(
    binary: np.ndarray,
    target_size: Tuple[int, int] = TARGET_SIZE,
    padding: int = 8,
) -> np.ndarray:
    """Tightly crop ink, preserve aspect ratio, and center on a (H, W) canvas."""
    target_h, target_w = target_size
    canvas = np.zeros((target_h, target_w), dtype=np.uint8)

    coords = cv2.findNonZero(binary)
    if coords is None:
        return canvas

    x, y, w, h = cv2.boundingRect(coords)
    if w == 0 or h == 0:
        return canvas

    roi = binary[y : y + h, x : x + w]

    avail_w = max(1, target_w - 2 * padding)
    avail_h = max(1, target_h - 2 * padding)
    scale = min(avail_w / float(w), avail_h / float(h))

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    # OpenCV cv2.resize expects (width, height)
    resized = cv2.resize(roi, (new_w, new_h), interpolation=interp)
    _, resized = cv2.threshold(resized, 70, 255, cv2.THRESH_BINARY)

    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized
    return canvas


def preprocess_signature(
    image: np.ndarray,
    target_size: Tuple[int, int] = TARGET_SIZE,
) -> np.ndarray:
    """Run full OpenCV preprocessing pipeline on a signature crop.

    Returns a uint8 binary image of shape `target_size` (default 150x220)
    with white ink (255) on black background (0).
    """
    gray = to_grayscale(image)
    # Scale large high-DPI crops down so stroke widths stay inside the
    # illumination and adaptive-threshold windows (prevents hollow/eroded ink).
    h, w = gray.shape[:2]
    if max(h, w) > 440:
        scale = 440.0 / float(max(h, w))
        gray = cv2.resize(
            gray,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    normalized = normalize_illumination(gray)
    denoised = cv2.GaussianBlur(normalized, (3, 3), 0)

    # Adaptive thresholding isolates ink even under uneven paper lighting
    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=25,
        C=10,
    )
    # Suppress faint colored ID-card guilloche/watermarks while keeping real ink
    ink_guard = (normalized < 225).astype(np.uint8) * 255
    binary = cv2.bitwise_and(binary, ink_guard)

    cleaned = remove_ruled_lines(binary)
    # If line removal erased almost everything (rare thin faint signature), keep original binary
    if cv2.countNonZero(cleaned) < 25 and cv2.countNonZero(binary) >= 25:
        cleaned = binary

    deskewed = deskew_binary(cleaned)
    final_canvas = crop_and_resize(deskewed, target_size=target_size, padding=8)
    return final_canvas


def preprocess_grayscale_ink(
    image: np.ndarray,
    target_size: Tuple[int, int] = TARGET_SIZE,
    padding: int = 8,
) -> Optional[np.ndarray]:
    """Extract non-destructive grayscale ink strokes onto a fixed (H, W) canvas.

    Preserves stroke thickness and pen pressure (no hard binarization or thinning),
    while suppressing faint colored ID-card guilloche patterns and uneven lighting.
    Returns uint8 `(target_h, target_w)` with ink in (0..255] on a black (0)
    background, or `None` if no valid signature ink is present.
    """
    if image is None or image.size == 0 or min(image.shape[:2]) < 8:
        return None

    # Blend LAB L-channel (keeps colored pens) with Red channel (suppresses red/pink guilloche)
    if image.ndim == 2:
        gray = image.astype(np.uint8) if image.dtype == np.uint8 else np.clip(image, 0, 255).astype(np.uint8)
    elif image.ndim == 3 and image.shape[2] >= 3:
        bgr = image[:, :, :3]
        if bgr.dtype != np.uint8:
            bgr = np.clip(bgr, 0, 255).astype(np.uint8)
        lab_l = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
        red = bgr[:, :, 2]
        gray = cv2.addWeighted(lab_l, 0.6, red, 0.4, 0)
    else:
        return None

    h, w = gray.shape[:2]
    if max(h, w) > 440:
        scale = 440.0 / float(max(h, w))
        gray = cv2.resize(
            gray,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    normalized = normalize_illumination(gray)
    ink = (255 - normalized).astype(np.uint8)

    # Otsu threshold on ink strength separates pen strokes from paper/pattern noise
    otsu_t, _ = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    low = max(18, int(round(float(otsu_t) * 0.65)))
    ink_f = ink.astype(np.float32)
    mask = (ink > max(32, low)).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return None
    keep = stats[:, cv2.CC_STAT_AREA] >= 15
    keep[0] = False
    if not np.any(keep):
        return None

    clean_mask = keep[labels]
    ink_f = np.where(ink_f >= low, ink_f - low, 0.0)
    max_val = float(ink_f[clean_mask].max()) if np.any(clean_mask) else 0.0
    if max_val < 1.0:
        return None

    # Smoothly contrast-stretch ink pixels to [0, 255]
    stretched = np.clip((ink_f / max_val) * 255.0, 0.0, 255.0).astype(np.uint8)

    ys, xs = np.where(clean_mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    roi = stretched[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    if rh < 2 or rw < 2:
        return None

    target_h, target_w = target_size
    avail_w = max(1, target_w - 2 * padding)
    avail_h = max(1, target_h - 2 * padding)
    scale = min(avail_w / float(rw), avail_h / float(rh))
    new_w = max(1, int(round(rw * scale)))
    new_h = max(1, int(round(rh * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(roi, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized
    return canvas


def preprocess_for_model(
    image: np.ndarray,
    target_size: Tuple[int, int] = TARGET_SIZE,
) -> np.ndarray:
    """Preprocess an image into a float32 tensor array of shape (1, H, W) in [0, 1]."""
    cleaned = preprocess_signature(image, target_size=target_size)
    return (cleaned.astype(np.float32) / 255.0)[np.newaxis, :, :]


def to_display_image(cleaned_binary: np.ndarray) -> np.ndarray:
    """Invert white-ink-on-black binary image to black-ink-on-white for UI display."""
    return cv2.bitwise_not(cleaned_binary)


def encode_image_base64(image: np.ndarray, ext: str = ".png") -> str:
    """Encode an OpenCV image array as a base64 data URI."""
    success, buffer = cv2.imencode(ext, image)
    if not success:
        raise RuntimeError("Failed to encode image to base64.")
    mime = "image/png" if ext.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def is_pdf_bytes(
    data: bytes,
    filename: str | None = None,
    content_type: str | None = None,
) -> bool:
    """Return True if an uploaded payload is a PDF by extension, MIME type, or header."""
    if filename and filename.lower().endswith(".pdf"):
        return True
    if content_type and "pdf" in content_type.lower():
        return True
    return data[:5] == b"%PDF-"


def _downscale_max_dim(image: np.ndarray, max_dim: int) -> np.ndarray:
    """Proportionally downscale an image so its largest side is at most `max_dim`."""
    h, w = image.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image
    scale = max_dim / float(largest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def render_pdf_first_page(data: bytes, dpi: int = 180, max_dim: int = 1600) -> np.ndarray:
    """Render the first page of a PDF byte stream to an OpenCV BGR image at `dpi`."""
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz  # fallback for older PyMuPDF releases
        except ImportError as exc:
            raise RuntimeError(
                "PDF upload requires PyMuPDF. Install it with: pip install pymupdf"
            ) from exc

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Could not open PDF document: {exc}") from exc

    try:
        if len(doc) == 0:
            raise ValueError("Uploaded PDF contains no pages.")
        page = doc.load_page(0)
        pixmap = page.get_pixmap(dpi=dpi, alpha=False)
        rgb = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
            pixmap.height, pixmap.width, 3
        )
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return _downscale_max_dim(bgr, max_dim=max_dim)
    finally:
        doc.close()


def crop_region_from_document_bytes(
    data: bytes,
    norm_bbox: list[float],
    filename: str | None = None,
    content_type: str | None = None,
    max_long_side: int = 1200,
) -> tuple[np.ndarray, list[int]]:
    """Crop a normalized [x0, y0, x1, y1] region from the ORIGINAL uploaded bytes.

    - For PDFs: re-renders ONLY the clipped region via PyMuPDF, capped at ~1.5x
      the native DPI of any large embedded scan (never rendering the full page
      at high DPI).
    - For images: decodes at full native resolution and slices the region
      before downscaling only if the crop itself exceeds `max_long_side`.
    """
    if not data:
        raise ValueError("Uploaded file is empty.")
    if not norm_bbox or len(norm_bbox) != 4:
        raise ValueError("Bounding box must have 4 normalized coordinates.")

    x0 = max(0.0, min(1.0, float(norm_bbox[0])))
    y0 = max(0.0, min(1.0, float(norm_bbox[1])))
    x1 = max(0.0, min(1.0, float(norm_bbox[2])))
    y1 = max(0.0, min(1.0, float(norm_bbox[3])))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Bounding box must have positive width and height.")

    if is_pdf_bytes(data, filename=filename, content_type=content_type):
        try:
            import pymupdf as fitz
        except ImportError:
            try:
                import fitz  # fallback for older PyMuPDF releases
            except ImportError as exc:
                raise RuntimeError(
                    "PDF upload requires PyMuPDF. Install it with: pip install pymupdf"
                ) from exc

        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise ValueError(f"Could not open PDF document: {exc}") from exc

        try:
            if len(doc) == 0:
                raise ValueError("Uploaded PDF contains no pages.")
            page = doc.load_page(0)
            pw = float(page.rect.width)
            ph = float(page.rect.height)

            best_native_dpi = 0.0
            for info in page.get_image_info():
                ix0, iy0, ix1, iy1 = info["bbox"]
                area = max(0.0, (ix1 - ix0) * (iy1 - iy0))
                if area > 0.25 * pw * ph:
                    img_dpi = (
                        info["width"] * info["height"] / max(1e-6, area / (72.0 ** 2))
                    ) ** 0.5
                    best_native_dpi = max(best_native_dpi, float(img_dpi))

            max_dpi = (
                min(600.0, max(150.0, best_native_dpi * 1.5))
                if best_native_dpi > 0.0
                else 600.0
            )
            clip = fitz.Rect(x0 * pw, y0 * ph, x1 * pw, y1 * ph)
            zoom = min(
                max_long_side / max(clip.width, clip.height, 1e-3),
                max_dpi / 72.0,
            )
            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(zoom, zoom),
                clip=clip,
                colorspace=fitz.csRGB,
                alpha=False,
            )
            rgb = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height, pixmap.width, 3
            )
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
            px_bbox = [
                int(round(x0 * pw * zoom)),
                int(round(y0 * ph * zoom)),
                int(round(x1 * pw * zoom)),
                int(round(y1 * ph * zoom)),
            ]
            fitz.TOOLS.store_shrink(100)
            return bgr, px_bbox
        finally:
            doc.close()

    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("Could not decode file as a valid image (PNG/JPG/WEBP) or PDF.")
    h, w = image.shape[:2]
    px0 = max(0, min(w - 1, int(round(x0 * w))))
    py0 = max(0, min(h - 1, int(round(y0 * h))))
    px1 = max(px0 + 1, min(w, int(round(x1 * w))))
    py1 = max(py0 + 1, min(h, int(round(y1 * h))))
    crop = image[py0:py1, px0:px1].copy()
    del image
    crop = _downscale_max_dim(crop, max_dim=max_long_side)
    return crop, [px0, py0, px1, py1]


def decode_document_bytes(
    data: bytes,
    filename: str | None = None,
    content_type: str | None = None,
    pdf_dpi: int = 180,
    max_dim: int = 1800,
) -> np.ndarray:
    """Decode uploaded image or PDF bytes into an OpenCV BGR image array."""
    if not data:
        raise ValueError("Uploaded file is empty.")

    if is_pdf_bytes(data, filename=filename, content_type=content_type):
        return render_pdf_first_page(data, dpi=pdf_dpi, max_dim=min(max_dim, 1600))

    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("Could not decode file as a valid image (PNG/JPG/WEBP) or PDF.")
    return _downscale_max_dim(image, max_dim=max_dim)
