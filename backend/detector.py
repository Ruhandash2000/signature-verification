"""Signature detection & cropping module.

Supports custom YOLOv8 `.pt` weights when available in `backend/weights/`,
and automatically falls back to an OpenCV contour-based detector so the
application runs immediately in MVP Baseline Mode.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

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
                # Lazy import so MVP fallback works without ultralytics installed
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
        """Detect a signature in `image` and return crop + bounding box metadata.

        Returns:
            dict with keys:
              - crop (np.ndarray): cropped BGR/grayscale image region
              - bbox (list[int]): [x1, y1, x2, y2] in original image coordinates
              - confidence (float): detection confidence in [0.0, 1.0]
              - detector_mode (str): "yolov8" or "opencv_fallback"
              - fallback_used (bool): True if OpenCV fallback was executed
        """
        if image is None or image.size == 0:
            raise ValueError("Cannot detect signature on an empty image.")

        if self.yolo_model is not None:
            yolo_result = self._detect_yolo(image)
            if yolo_result is not None:
                return yolo_result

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

    def _detect_opencv(
        self,
        image: np.ndarray,
        doc_type: str = "generic",
    ) -> Dict[str, Any]:
        """Fast contour-based signature detector running on a downscaled working copy."""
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
        blurred = cv2.GaussianBlur(normalized, (5, 5), 0)

        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=25,
            C=14,
        )
        cleaned = remove_ruled_lines(binary)

        # Dilate horizontally to group cursive signature strokes into one blob
        kernel_w = max(11, min(25, w // 45))
        kernel_h = max(3, min(9, h // 90))
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, kernel_h))
        dilated = cv2.dilate(cleaned, dilate_kernel, iterations=2)

        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        best_score = -1.0
        best_box: Optional[List[int]] = None

        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            box_area = float(bw * bh)
            area_ratio = box_area / img_area

            if area_ratio < 0.005 or area_ratio > 0.85:
                continue

            aspect_ratio = bw / float(max(1, bh))
            if aspect_ratio < 1.2 or aspect_ratio > 8.0:
                continue

            roi_ink = cleaned[y : y + bh, x : x + bw]
            ink_density = cv2.countNonZero(roi_ink) / max(1.0, box_area)
            if ink_density < 0.03 or ink_density > 0.45:
                continue

            # Score based on ideal signature geometry & ink density
            aspect_score = 1.0 - min(abs(aspect_ratio - 3.0) / 5.0, 1.0)
            density_score = 1.0 - min(abs(ink_density - 0.14) / 0.31, 1.0)
            area_score = min(area_ratio / 0.15, 1.0)

            score = 0.40 * area_score + 0.35 * aspect_score + 0.25 * density_score

            # Mild lower-half prior for ID cards / formal documents
            if doc_type in ("id_card", "document"):
                cy_norm = (y + bh / 2.0) / float(h)
                if cy_norm >= 0.45:
                    score += 0.12

            if score > best_score:
                best_score = score
                best_box = [x, y, x + bw, y + bh]

        if best_box is None:
            # Assume the user uploaded an already-cropped signature image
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
            pad_ratio=0.08,
        )
        crop = image[y1:y2, x1:x2].copy()
        confidence = float(np.clip(0.35 + best_score * 0.55, 0.35, 0.90))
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
