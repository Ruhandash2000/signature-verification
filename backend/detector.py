"""Multi-scale signature detection & cropping module.

Detection priority:
  1. Pure-ONNX YOLO11n signature detector (`backend/weights/yolo_sig.onnx`)
     with **Grid + Zoom Tiled Scanning (SAHI-style)**:
       - Pass 1: Full-page inference (catches medium/large signatures).
       - Pass 2: Overlapping 2×2 zoomed grid tiles (catches tiny signatures
                 like the holder's signature under an NID portrait photo).
       - Merges all candidates with global IoU NMS so multiple signatures on
         the same document (e.g. NID holder + issuing authority) are ALL kept
         for best-match Siamese comparison.
     Zero PyTorch / Ultralytics required in production (Render Free Tier ready).
  2. Custom YOLOv8/YOLO11 `.pt` weights (optional local fallback).
  3. Enhanced OpenCV contour detector (fallback if no YOLO weights exist or
     YOLO finds zero detections).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .preprocess import normalize_illumination, remove_ruled_lines, to_grayscale

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_YOLO_ONNX = WEIGHTS_DIR / "yolo_sig.onnx"
DEFAULT_YOLO_CANDIDATES = (
    WEIGHTS_DIR / "yolo_sig.pt",
    WEIGHTS_DIR / "best.pt",
)


def _compute_iou(a: List[float], b: List[float]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def _nms_boxes(
    detections: List[Tuple[List[float], float]],
    iou_threshold: float = 0.40,
) -> List[Tuple[List[float], float]]:
    """Run greedy Non-Maximum Suppression on ([x1, y1, x2, y2], conf) detections."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d[1], reverse=True)
    kept: List[Tuple[List[float], float]] = []
    for box, conf in ordered:
        if all(_compute_iou(box, kb) < iou_threshold for kb, _ in kept):
            kept.append((box, conf))
    return kept


class SignatureDetector:
    """Detects and crops one or multiple signatures from any document image/PDF."""

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        onnx_path: Optional[str | Path] = None,
        conf_threshold: float = 0.25,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.input_size = 640
        self.onnx_path: Optional[Path] = (
            Path(onnx_path) if onnx_path is not None else DEFAULT_YOLO_ONNX
        )
        self.weights_path: Optional[Path] = self._resolve_weights_path(weights_path)
        self.onnx_session: Any = None
        self.onnx_input_name: Optional[str] = None
        self.yolo_model: Any = None
        self.mode: str = "opencv_fallback"

        if not self._try_load_yolo_onnx():
            self._try_load_yolo_pt()

    @staticmethod
    def _resolve_weights_path(weights_path: Optional[str | Path]) -> Optional[Path]:
        if weights_path is not None:
            path = Path(weights_path)
            return path if path.is_file() else None
        for candidate in DEFAULT_YOLO_CANDIDATES:
            if candidate.is_file():
                return candidate
        return None

    def _try_load_yolo_onnx(self) -> bool:
        if self.onnx_path is None or not self.onnx_path.is_file():
            return False
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(
                str(self.onnx_path),
                providers=["CPUExecutionProvider"],
            )
            self.onnx_session = session
            self.onnx_input_name = session.get_inputs()[0].name
            self.mode = "yolo_onnx"
            return True
        except Exception:
            self.onnx_session = None
            return False

    def _try_load_yolo_pt(self) -> bool:
        if self.weights_path is None or not self.weights_path.is_file():
            return False
        try:
            from ultralytics import YOLO

            self.yolo_model = YOLO(str(self.weights_path))
            self.mode = "yolov8"
            return True
        except Exception:
            self.yolo_model = None
            return False

    def _letterbox(
        self,
        img: np.ndarray,
        size: int = 640,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Resize keeping aspect ratio and pad onto a square `size x size` canvas."""
        h, w = img.shape[:2]
        scale = min(size / float(h), size / float(w))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        pad_x = (size - nw) // 2
        pad_y = (size - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        return canvas, scale, float(pad_x), float(pad_y)

    def _run_yolo_onnx_single(
        self,
        bgr_img: np.ndarray,
        conf_thr: Optional[float] = None,
    ) -> List[Tuple[List[float], float]]:
        """Run single YOLO11n ONNX forward pass and decode [x1, y1, x2, y2] boxes."""
        thr = self.conf_threshold if conf_thr is None else conf_thr
        h, w = bgr_img.shape[:2]
        padded, scale, pad_x, pad_y = self._letterbox(bgr_img, size=self.input_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, :, :, :]

        out = self.onnx_session.run(None, {self.onnx_input_name: blob})[0]
        # Shape: (1, 5, 8400) -> (8400, 5): [cx, cy, bw, bh, conf]
        preds = out[0].T
        scores = preds[:, 4]
        mask = scores >= thr
        if not np.any(mask):
            return []

        preds = preds[mask]
        scores = scores[mask]

        cx = preds[:, 0] - pad_x
        cy = preds[:, 1] - pad_y
        bw = preds[:, 2]
        bh = preds[:, 3]

        x1 = np.clip((cx - bw / 2.0) / scale, 0.0, float(w))
        y1 = np.clip((cy - bh / 2.0) / scale, 0.0, float(h))
        x2 = np.clip((cx + bw / 2.0) / scale, 0.0, float(w))
        y2 = np.clip((cy + bh / 2.0) / scale, 0.0, float(h))

        dets: List[Tuple[List[float], float]] = []
        for i in range(len(scores)):
            if (x2[i] - x1[i]) >= 8.0 and (y2[i] - y1[i]) >= 6.0:
                dets.append(([float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])], float(scores[i])))

        return _nms_boxes(dets, iou_threshold=0.45)

    def _detect_yolo_onnx_tiled(
        self,
        image: np.ndarray,
        max_candidates: int = 5,
    ) -> List[Dict[str, Any]]:
        """Multi-scale Grid + Zoom tiled detection (full page + overlapping 2×2 zoom)."""
        h, w = image.shape[:2]
        all_dets: List[Tuple[List[float], float]] = []

        # Pass 1: Full-page scan
        all_dets.extend(self._run_yolo_onnx_single(image, conf_thr=self.conf_threshold))

        # Pass 2: Overlapping 2×2 zoomed grid tiles (catches tiny NID holder signatures)
        if max(h, w) >= 480:
            overlap = 0.15
            mid_x = w // 2
            mid_y = h // 2
            ox = int(round(w * overlap * 0.5))
            oy = int(round(h * overlap * 0.5))

            tiles = [
                (0, 0, min(w, mid_x + ox), min(h, mid_y + oy)),
                (max(0, mid_x - ox), 0, w, min(h, mid_y + oy)),
                (0, max(0, mid_y - oy), min(w, mid_x + ox), h),
                (max(0, mid_x - ox), max(0, mid_y - oy), w, h),
            ]
            tile_thr = max(0.22, self.conf_threshold - 0.03)
            for tx1, ty1, tx2, ty2 in tiles:
                tile_img = image[ty1:ty2, tx1:tx2]
                if tile_img.size == 0:
                    continue
                tile_dets = self._run_yolo_onnx_single(tile_img, conf_thr=tile_thr)
                for box, conf in tile_dets:
                    all_dets.append(
                        ([box[0] + tx1, box[1] + ty1, box[2] + tx1, box[3] + ty1], conf)
                    )

        merged = _nms_boxes(all_dets, iou_threshold=0.40)[:max_candidates]
        results: List[Dict[str, Any]] = []
        for box, conf in merged:
            x1, y1, x2, y2 = self._pad_box(box[0], box[1], box[2], box[3], w, h, pad_ratio=0.10)
            results.append(
                {
                    "crop": image[y1:y2, x1:x2].copy(),
                    "bbox": [x1, y1, x2, y2],
                    "confidence": round(conf, 4),
                    "detector_mode": "yolo_onnx",
                    "fallback_used": False,
                }
            )
        return results

    def detect_all(
        self,
        image: np.ndarray,
        doc_type: str = "generic",
        max_candidates: int = 5,
    ) -> List[Dict[str, Any]]:
        """Detect ALL signature candidates in `image`, sorted by confidence."""
        if image is None or image.size == 0:
            raise ValueError("Cannot detect signature on an empty image.")

        # 1. Pure-ONNX YOLO11n Grid+Zoom (primary production detector)
        if self.onnx_session is not None:
            dets = self._detect_yolo_onnx_tiled(image, max_candidates=max_candidates)
            if dets:
                return dets

        # 2. Local PyTorch YOLO weights fallback
        if self.yolo_model is not None:
            pt_res = self._detect_yolo_pt(image)
            if pt_res is not None:
                return [pt_res]

        # 3. Enhanced OpenCV fallback (keeps app working even on unusual/blank docs)
        if doc_type == "id_card":
            nid_res = self._detect_id_card(image)
            if nid_res is not None:
                return [nid_res]

        return [self._detect_opencv(image, doc_type=doc_type)]

    def detect_and_crop(
        self,
        image: np.ndarray,
        doc_type: str = "generic",
    ) -> Dict[str, Any]:
        """Backward-compatible single-signature detection returning top candidate."""
        return self.detect_all(image, doc_type=doc_type, max_candidates=5)[0]

    def _detect_yolo_pt(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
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

        x1, y1, x2, y2 = self._pad_box(xyxy[0], xyxy[1], xyxy[2], xyxy[3], w, h, pad_ratio=0.08)
        return {
            "crop": image[y1:y2, x1:x2].copy(),
            "bbox": [x1, y1, x2, y2],
            "confidence": round(conf, 4),
            "detector_mode": "yolov8",
            "fallback_used": False,
        }

    def _find_card_roi(self, image: np.ndarray) -> Tuple[int, int, int, int]:
        orig_h, orig_w = image.shape[:2]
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
            if 1.25 <= aspect <= 2.05 and area_ratio > best_area:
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
        gray = to_grayscale(bgr)
        normalized = normalize_illumination(gray)
        blurred = cv2.GaussianBlur(normalized, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 18
        )
        dark_mask = (normalized < 185).astype(np.uint8) * 255
        return remove_ruled_lines(cv2.bitwise_and(binary, dark_mask))

    def _detect_id_card(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        orig_h, orig_w = image.shape[:2]
        cx1, cy1, cx2, cy2 = self._find_card_roi(image)
        card = image[cy1:cy2, cx1:cx2]
        ch, cw = card.shape[:2]
        if ch < 40 or cw < 60:
            return None

        zx1, zx2 = int(round(cw * 0.02)), int(round(cw * 0.44))
        zy1, zy2 = int(round(ch * 0.68)), int(round(ch * 0.97))
        zone = card[zy1:zy2, zx1:zx2]
        zh, zw = zone.shape[:2]
        if zh >= 20 and zw >= 30:
            ink = self._binarize_dark_ink(zone)
            dil_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
            dilated = cv2.dilate(ink, dil_k, iterations=1)
            cnts, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            sig_boxes = []
            zone_area = float(zh * zw)
            for c in cnts:
                x, y, bw, bh = cv2.boundingRect(c)
                if bw * bh < 0.008 * zone_area:
                    continue
                if bw > 0.90 * zw and bh < 0.14 * zh:
                    continue
                sig_boxes.append((x, y, x + bw, y + bh))
            if sig_boxes:
                bx1 = min(b[0] for b in sig_boxes)
                by1 = min(b[1] for b in sig_boxes)
                bx2 = max(b[2] for b in sig_boxes)
                by2 = max(b[3] for b in sig_boxes)
                bw, bh = bx2 - bx1, by2 - by1
                density = cv2.countNonZero(ink[by1:by2, bx1:bx2]) / max(1.0, float(bw * bh))
                if bw >= 0.18 * zw and bh >= 0.14 * zh and 0.025 <= density <= 0.45:
                    px1, py1, px2, py2 = self._pad_box(
                        cx1 + zx1 + bx1, cy1 + zy1 + by1, cx1 + zx1 + bx2, cy1 + zy1 + by2,
                        orig_w, orig_h, pad_ratio=0.14,
                    )
                    return {
                        "crop": image[py1:py2, px1:px2].copy(),
                        "bbox": [px1, py1, px2, py2],
                        "confidence": 0.72,
                        "detector_mode": "opencv_id_zone",
                        "fallback_used": True,
                    }
        return None

    def _detect_opencv(self, image: np.ndarray, doc_type: str = "generic") -> Dict[str, Any]:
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
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 15
        )
        cleaned = remove_ruled_lines(binary)

        kernel_w = max(11, min(22, w // 45))
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 2))
        dilated = cv2.dilate(cleaned, dilate_kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_score = -1.0
        best_box: Optional[List[int]] = None

        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            box_area = float(bw * bh)
            area_ratio = box_area / img_area
            if area_ratio < 0.002 or area_ratio > 0.55 or bh > 0.28 * h:
                continue
            aspect_ratio = bw / float(max(1, bh))
            if aspect_ratio < 1.2 or aspect_ratio > 9.0:
                continue
            ink_density = cv2.countNonZero(cleaned[y : y + bh, x : x + bw]) / max(1.0, box_area)
            if ink_density < 0.03 or ink_density > 0.42:
                continue

            aspect_score = 1.0 - min(abs(aspect_ratio - 3.2) / 5.5, 1.0)
            density_score = 1.0 - min(abs(ink_density - 0.14) / 0.30, 1.0)
            area_score = min(area_ratio / 0.10, 1.0)
            score = 0.35 * area_score + 0.35 * aspect_score + 0.30 * density_score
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
        confidence = float(np.clip(0.35 + best_score * 0.45, 0.35, 0.90))
        return {
            "crop": image[y1:y2, x1:x2].copy(),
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
        pad_ratio: float = 0.10,
    ) -> List[int]:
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

    def detect_all_from_bytes(
        self,
        data: bytes,
        is_pdf: bool,
        max_candidates: int = 5,
        conf_thr: float = 0.2,
    ) -> List[Dict[str, Any]]:
        """Find candidate boxes using backend/locate.py (no select(); Step 2 rules live in verify.py)."""
        if self.onnx_session is None:
            from .preprocess import decode_document_bytes

            decoded = decode_document_bytes(
                data,
                filename="doc.pdf" if is_pdf else "doc.png",
                pdf_dpi=180,
            )
            return self.detect_all(decoded, max_candidates=max_candidates)

        from . import locate

        run_yolo = lambda im: [(*b, c) for b, c in self._run_yolo_onnx_single(im, conf_thr=conf_thr)]
        with locate.Source(data, is_pdf) as src:
            raw_cands = locate.locate(src, run_yolo, conf_min=conf_thr)
            if not raw_cands:
                return [
                    {
                        "crop": src.render((0.0, 0.0, 1.0, 1.0), 800),
                        "bbox": [0, 0, int(src.w), int(src.h)],
                        "confidence": 0.0,
                        "detector_mode": "opencv_fallback",
                        "fallback_used": True,
                    }
                ]

            ranked = sorted(raw_cands, key=lambda c: float(c["conf"]), reverse=True)[:max_candidates]
            results: List[Dict[str, Any]] = []
            for c in ranked:
                norm_box = [round(float(v), 4) for v in c["box"]]
                px_box = [
                    int(round(norm_box[0] * src.w)),
                    int(round(norm_box[1] * src.h)),
                    int(round(norm_box[2] * src.w)),
                    int(round(norm_box[3] * src.h)),
                ]
                crop = src.render(locate.pad(c["box"], frac=0.08), 600)
                results.append(
                    {
                        "crop": crop,
                        "bbox": px_box,
                        "norm_bbox": norm_box,
                        "confidence": round(float(c["conf"]), 4),
                        "detector_mode": "locate_yolo_onnx",
                        "fallback_used": False,
                    }
                )
            return results
