"""Signature detection & cropping module.

Supports:
  1. Custom YOLOv8 `.pt` weights when available in `backend/weights/`.
  2. Enhanced OpenCV contour detector tuned for:
     - ID Cards / Bangladesh Smart NID inside scanned A4 PDFs (finds the card
       rectangle, then targets the bottom-left under-photo signature zone
       without grabbing printed text or the golden chip).
     - Application / Notebook letters (uses tight horizontal-only dilation so
       adjacent lines like "Contact No.:" never merge vertically into the crop,
       and trims printed label prefixes like "Signature:").
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .preprocess import normalize_illumination, remove_ruled_lines, to_grayscale

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_YOLO_CANDIDATES = (
    WEIGHTS_DIR / "yolo_sig.pt",
    WEIGHTS_DIR / "best.pt",
)


class SignatureDetector:
    """Detects and crops the primary signature region from a document image."""

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        conf_threshold: float = 0.25,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.weights_path: Optional[Path] = self._resolve_weights_path(weights_path)
        self.yolo_model: Any = None
        self.mode: str = "opencv_fallback"

        if self.weights_path is not None and self.weights_path.is_file():
            try:
                from ultralytics import YOLO

                self.yolo_model = YOLO(str(self.weights_path))
                self.mode = "yolov8"
            except Exception:
                self.yolo_model = None
                self.mode = "opencv_fallback"

    @staticmethod
    def _resolve_weights_path(weights_path: Optional[str | Path]) -> Optional[Path]:
        if weights_path is not None:
            path = Path(weights_path)
            return path if path.is_file() else None
        for candidate in DEFAULT_YOLO_CANDIDATES:
            if candidate.is_file():
                return candidate
        return None

    def detect_and_crop(
        self,
        image: np.ndarray,
        doc_type: str = "generic",
    ) -> Dict[str, Any]:
        """Detect a signature in `image` and return crop + bounding box metadata."""
        if image is None or image.size == 0:
            raise ValueError("Cannot detect signature on an empty image.")

        if self.yolo_model is not None:
            yolo_result = self._detect_yolo(image)
            if yolo_result is not None:
                return yolo_result

        if doc_type == "id_card":
            nid_result = self._detect_id_card(image)
            if nid_result is not None:
                return nid_result

        return self._detect_opencv(image, doc_type=doc_type)

    def _detect_yolo(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        """Run custom YOLOv8 inference and return the highest-confidence crop."""
        h, w = image.shape[:2]
        results = self.yolo_model.predict(
            source=image,
            conf=self.conf_threshold,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None

        boxes = results[0].boxes
        best_idx = int(boxes.conf.argmax().item())
        conf = float(boxes.conf[best_idx].item())
        xyxy = boxes.xyxy[best_idx].cpu().numpy().tolist()

        x1, y1, x2, y2 = self._pad_box(
            xyxy[0], xyxy[1], xyxy[2], xyxy[3], w, h, pad_ratio=0.06
        )
        crop = image[y1:y2, x1:x2].copy()
        return {
            "crop": crop,
            "bbox": [x1, y1, x2, y2],
            "confidence": round(conf, 4),
            "detector_mode": "yolov8",
            "fallback_used": False,
        }

    def _find_card_roi(self, image: np.ndarray) -> Tuple[int, int, int, int]:
        """Locate an ID card rectangle inside a scanned A4/document page.

        Returns `(x1, y1, x2, y2)` in original image coordinates. If no clear
        card boundary is found (e.g. already tightly cropped card), returns full image.
        """
        orig_h, orig_w = image.shape[:2]
        img_area = float(orig_h * orig_w)

        # If image already has a typical horizontal ID card aspect ratio, keep it
        full_aspect = orig_w / float(max(1, orig_h))
        if 1.35 <= full_aspect <= 1.85:
            return (0, 0, orig_w, orig_h)

        scale = min(1.0, 900.0 / float(max(orig_h, orig_w)))
        sw = max(1, int(round(orig_w * scale)))
        sh = max(1, int(round(orig_h * scale)))
        small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else image

        gray = to_grayscale(small)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 40, 140)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box: Optional[Tuple[int, int, int, int]] = None
        best_area = 0.0
        small_area = float(sh * sw)

        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area_ratio = (bw * bh) / small_area
            if area_ratio < 0.08 or area_ratio > 0.92:
                continue
            aspect = bw / float(max(1, bh))
            if 1.25 <= aspect <= 2.05:
                if area_ratio > best_area:
                    best_area = area_ratio
                    best_box = (x, y, x + bw, y + bh)

        if best_box is None:
            # Fallback: find non-white content bounds on scanned white A4 PDF
            _, non_white = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
            non_white = cv2.morphologyEx(non_white, cv2.MORPH_CLOSE, k, iterations=2)
            cnts, _ = cv2.findContours(non_white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                x, y, bw, bh = cv2.boundingRect(c)
                area_ratio = (bw * bh) / small_area
                aspect = bw / float(max(1, bh))
                if 0.08 <= area_ratio <= 0.92 and 1.20 <= aspect <= 2.10:
                    if area_ratio > best_area:
                        best_area = area_ratio
                        best_box = (x, y, x + bw, y + bh)

        if best_box is None:
            return (0, 0, orig_w, orig_h)

        inv = 1.0 / scale
        return (
            max(0, int(round(best_box[0] * inv))),
            max(0, int(round(best_box[1] * inv))),
            min(orig_w, int(round(best_box[2] * inv))),
            min(orig_h, int(round(best_box[3] * inv))),
        )

    def _binarize_dark_ink(self, bgr: np.ndarray) -> np.ndarray:
        """Extract dark handwritten ink while rejecting bright pastel card security patterns."""
        gray = to_grayscale(bgr)
        normalized = normalize_illumination(gray)
        blurred = cv2.GaussianBlur(normalized, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=21,
            C=18,
        )
        # Keep only genuinely dark pixels so faint pink/green guilloche lines disappear
        dark_mask = (normalized < 185).astype(np.uint8) * 255
        binary = cv2.bitwise_and(binary, dark_mask)
        return remove_ruled_lines(binary)

    def _detect_id_card(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        """Detect signature on an ID Card / Smart NID (prioritizes bottom-left under photo)."""
        orig_h, orig_w = image.shape[:2]
        cx1, cy1, cx2, cy2 = self._find_card_roi(image)
        card = image[cy1:cy2, cx1:cx2]
        ch, cw = card.shape[:2]
        if ch < 40 or cw < 60:
            return None

        # Standard Smart NID / ID signature zone: bottom-left below portrait photo
        zx1 = int(round(cw * 0.02))
        zx2 = int(round(cw * 0.44))
        zy1 = int(round(ch * 0.68))
        zy2 = int(round(ch * 0.97))

        zone = card[zy1:zy2, zx1:zx2]
        zh, zw = zone.shape[:2]
        if zh >= 20 and zw >= 30:
            ink = self._binarize_dark_ink(zone)
            # Remove tiny speckles; preserve signature strokes
            dil_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
            dilated = cv2.dilate(ink, dil_k, iterations=1)
            cnts, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Group meaningful signature components inside the bottom-left zone
            sig_boxes: List[Tuple[int, int, int, int]] = []
            zone_area = float(zh * zw)
            for c in cnts:
                x, y, bw, bh = cv2.boundingRect(c)
                if bw * bh < 0.008 * zone_area:
                    continue
                # Ignore huge solid border bars along bottom edge of card
                if bw > 0.90 * zw and bh < 0.14 * zh:
                    continue
                sig_boxes.append((x, y, x + bw, y + bh))

            if sig_boxes:
                bx1 = min(b[0] for b in sig_boxes)
                by1 = min(b[1] for b in sig_boxes)
                bx2 = max(b[2] for b in sig_boxes)
                by2 = max(b[3] for b in sig_boxes)
                bw = bx2 - bx1
                bh = by2 - by1
                ink_roi = ink[by1:by2, bx1:bx2]
                density = cv2.countNonZero(ink_roi) / max(1.0, float(bw * bh))

                # Accept if looks like a real handwritten signature inside bottom-left box
                if bw >= 0.18 * zw and bh >= 0.14 * zh and 0.025 <= density <= 0.45:
                    gx1 = cx1 + zx1 + bx1
                    gy1 = cy1 + zy1 + by1
                    gx2 = cx1 + zx1 + bx2
                    gy2 = cy1 + zy1 + by2
                    px1, py1, px2, py2 = self._pad_box(
                        gx1, gy1, gx2, gy2, orig_w, orig_h, pad_ratio=0.14
                    )
                    crop = image[py1:py2, px1:px2].copy()
                    return {
                        "crop": crop,
                        "bbox": [px1, py1, px2, py2],
                        "confidence": 0.86,
                        "detector_mode": "opencv_id_zone",
                        "fallback_used": True,
                    }

        # Secondary check: bottom-half of the card using tight contour scoring
        lower_y = int(round(ch * 0.55))
        lower_card = card[lower_y:ch, 0:cw]
        res = self._detect_opencv(lower_card, doc_type="id_lower")
        if res is not None and res["confidence"] >= 0.55:
            lb = res["bbox"]
            gx1 = cx1 + lb[0]
            gy1 = cy1 + lower_y + lb[1]
            gx2 = cx1 + lb[2]
            gy2 = cy1 + lower_y + lb[3]
            return {
                "crop": image[gy1:gy2, gx1:gx2].copy(),
                "bbox": [gx1, gy1, gx2, gy2],
                "confidence": res["confidence"],
                "detector_mode": "opencv_id_zone",
                "fallback_used": True,
            }

        return None

    @staticmethod
    def _trim_label_prefix(crop: np.ndarray, abs_x1: int, abs_y1: int) -> Tuple[np.ndarray, int]:
        """Trim a printed label prefix like 'Signature:' separated by a horizontal gap."""
        h, w = crop.shape[:2]
        if w < 120 or h < 24:
            return crop, abs_x1

        gray = to_grayscale(crop)
        norm = normalize_illumination(gray)
        _, binary = cv2.threshold(norm, 190, 255, cv2.THRESH_BINARY_INV)
        col_ink = np.sum(binary > 0, axis=0)

        # Look only in the left 45% for a clear vertical whitespace gap after a label
        search_end = int(w * 0.45)
        blank = col_ink[:search_end] <= max(1, int(h * 0.015))
        # Find longest blank run of width >= 6 px that has ink on BOTH sides
        run_start = -1
        best_cut = 0
        for x in range(len(blank)):
            if blank[x]:
                if run_start == -1:
                    run_start = x
            else:
                if run_start != -1:
                    run_len = x - run_start
                    left_ink = int(np.sum(col_ink[:run_start]))
                    right_ink = int(np.sum(col_ink[x:]))
                    if run_len >= 6 and left_ink > 30 and right_ink > left_ink * 1.1:
                        best_cut = x
                    run_start = -1

        if best_cut > 0 and (w - best_cut) >= 60:
            cut_x = max(0, best_cut - 6)
            return crop[:, cut_x:].copy(), abs_x1 + cut_x
        return crop, abs_x1

    def _detect_opencv(
        self,
        image: np.ndarray,
        doc_type: str = "generic",
    ) -> Dict[str, Any]:
        """Fast contour-based signature detector with tight vertical separation."""
        orig_h, orig_w = image.shape[:2]
        max_det_dim = 1000
        largest = max(orig_h, orig_w)
        if largest > max_det_dim:
            det_scale = max_det_dim / float(largest)
            det_w = max(1, int(round(orig_w * det_scale)))
            det_h = max(1, int(round(orig_h * det_scale)))
            work_img = cv2.resize(image, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            det_scale = 1.0
            det_w, det_h = orig_w, orig_h
            work_img = image

        h, w = det_h, det_w
        img_area = float(h * w)

        gray = to_grayscale(work_img)
        normalized = normalize_illumination(gray)
        blurred = cv2.GaussianBlur(normalized, (3, 3), 0)

        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=25,
            C=15,
        )
        cleaned = remove_ruled_lines(binary)

        # Keep vertical dilation tiny (2 px) so lines above (e.g. "Contact No.:") never merge
        kernel_w = max(11, min(22, w // 45))
        kernel_h = 2
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, kernel_h))
        dilated = cv2.dilate(cleaned, dilate_kernel, iterations=1)

        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        best_score = -1.0
        best_box: Optional[List[int]] = None

        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            box_area = float(bw * bh)
            area_ratio = box_area / img_area

            if area_ratio < 0.002 or area_ratio > 0.55:
                continue

            # Reject tall multi-line text blocks
            if bh > 0.28 * h and doc_type != "id_lower":
                continue

            aspect_ratio = bw / float(max(1, bh))
            if aspect_ratio < 1.2 or aspect_ratio > 9.0:
                continue

            roi_ink = cleaned[y : y + bh, x : x + bw]
            ink_density = cv2.countNonZero(roi_ink) / max(1.0, box_area)
            if ink_density < 0.03 or ink_density > 0.42:
                continue

            aspect_score = 1.0 - min(abs(aspect_ratio - 3.2) / 5.5, 1.0)
            density_score = 1.0 - min(abs(ink_density - 0.14) / 0.30, 1.0)
            area_score = min(area_ratio / 0.10, 1.0)
            score = 0.35 * area_score + 0.35 * aspect_score + 0.30 * density_score

            # Prefer bottom half on application letters / notebook pages / ID cards
            cy_norm = (y + bh / 2.0) / float(h)
            if doc_type in ("notebook", "document", "id_card"):
                if cy_norm >= 0.72:
                    score += 0.32
                elif cy_norm >= 0.55:
                    score += 0.15

            if score > best_score:
                best_score = score
                best_box = [x, y, x + bw, y + bh]

        if best_box is None:
            return {
                "crop": image.copy(),
                "bbox": [0, 0, orig_w, orig_h],
                "confidence": 0.50,
                "detector_mode": "opencv_fallback",
                "fallback_used": True,
            }

        inv_scale = 1.0 / det_scale
        x1, y1, x2, y2 = self._pad_box(
            best_box[0] * inv_scale,
            best_box[1] * inv_scale,
            best_box[2] * inv_scale,
            best_box[3] * inv_scale,
            orig_w,
            orig_h,
            pad_ratio=0.10,
        )
        crop = image[y1:y2, x1:x2].copy()

        # Trim printed prefix like "Signature:" when separated by whitespace gap
        if doc_type in ("notebook", "document"):
            crop, x1 = self._trim_label_prefix(crop, x1, y1)

        confidence = float(np.clip(0.35 + best_score * 0.45, 0.35, 0.90))
        return {
            "crop": crop,
            "bbox": [x1, y1, x2, y2],
            "confidence": round(confidence, 4),
            "detector_mode": "opencv_fallback",
            "fallback_used": True,
        }

    @staticmethod
    def _pad_box(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        img_w: int,
        img_h: int,
        pad_ratio: float = 0.08,
    ) -> List[int]:
        """Expand a bounding box by `pad_ratio` and clamp to image bounds."""
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        pad_x = bw * pad_ratio
        pad_y = bh * pad_ratio

        nx1 = max(0, int(np.floor(x1 - pad_x)))
        ny1 = max(0, int(np.floor(y1 - pad_y)))
        nx2 = min(img_w, int(np.ceil(x2 + pad_x)))
        ny2 = min(img_h, int(np.ceil(y2 + pad_y)))

        if nx2 <= nx1:
            nx1, nx2 = 0, img_w
        if ny2 <= ny1:
            ny1, ny2 = 0, img_h
        return [nx1, ny1, nx2, ny2]
