"""End-to-end offline signature verification inference pipeline.

Takes two document images (Reference/ID Card and Application/Notebook Page):
  1. Detects & crops both signatures (YOLOv8 or OpenCV fallback).
  2. Preprocesses both crops with OpenCV into 150x220 binary images.
  3. Compares them with the trained PyTorch Siamese CNN (`weights/siamese_sig.pth`),
     or automatically falls back to OpenCV SSIM + ORB + soft ink-overlap matching
     when trained weights are not yet present.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

from .detector import SignatureDetector
from .preprocess import (
    TARGET_SIZE,
    encode_image_base64,
    preprocess_signature,
    to_display_image,
    to_grayscale,
)

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_SIAMESE_WEIGHTS = WEIGHTS_DIR / "siamese_sig.pth"
DEFAULT_ONNX_WEIGHTS = WEIGHTS_DIR / "siamese_sig.onnx"
DEFAULT_ONNX_META = WEIGHTS_DIR / "siamese_sig_onnx.json"


def _compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute Gaussian-windowed SSIM in [0.0, 1.0] using pure OpenCV/NumPy."""
    a = img1.astype(np.float64)
    b = img2.astype(np.float64)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / np.where(denominator == 0, 1e-12, denominator)
    score = float(np.mean(ssim_map))
    return float(np.clip(score, 0.0, 1.0))


def _compute_orb_similarity(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute ORB keypoint similarity in [0.0, 1.0] using Lowe's ratio test."""
    g1 = to_grayscale(img1)
    g2 = to_grayscale(img2)

    orb = cv2.ORB_create(nfeatures=500, fastThreshold=10)
    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)

    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return 0.0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn_matches = matcher.knnMatch(des1, des2, k=2)

    good = 0
    for pair in knn_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.78 * n.distance:
                good += 1

    denom = max(1, min(len(kp1), len(kp2)))
    # Scale moderately because genuine handwritten crops rarely match >50% of ORB points
    ratio = good / float(denom)
    return float(np.clip(ratio * 2.2, 0.0, 1.0))


def _compute_soft_ink_overlap(clean1: np.ndarray, clean2: np.ndarray) -> float:
    """Cosine similarity of Gaussian-blurred binary ink maps (tolerant to shifts)."""
    b1 = cv2.GaussianBlur(clean1.astype(np.float32) / 255.0, (9, 9), 2.5).ravel()
    b2 = cv2.GaussianBlur(clean2.astype(np.float32) / 255.0, (9, 9), 2.5).ravel()

    norm1 = float(np.linalg.norm(b1))
    norm2 = float(np.linalg.norm(b2))
    if norm1 < 1e-6 or norm2 < 1e-6:
        return 0.0
    cosine = float(np.dot(b1, b2) / (norm1 * norm2))
    return float(np.clip(cosine, 0.0, 1.0))


def _has_sufficient_ink(
    clean_binary: np.ndarray,
    min_ink_pixels: int = 80,
    min_ink_ratio: float = 0.0025,
) -> bool:
    """Return True only when the 150x220 cleaned binary image has enough ink pixels."""
    if clean_binary is None or clean_binary.size == 0:
        return False
    ink_pixels = int(np.count_nonzero(clean_binary > 127))
    ink_ratio = ink_pixels / float(clean_binary.size)
    return ink_pixels >= min_ink_pixels and ink_ratio >= min_ink_ratio


def _use_locate_detector() -> bool:
    """Return True when DETECTOR=locate is enabled in the environment."""
    return os.environ.get("DETECTOR", "").strip().lower() == "locate"


def _is_detected_signature(cand: Dict[str, Any]) -> bool:
    """Reject contour/zone fallback crops from being treated as detected signatures."""
    detector_mode = cand.get("detector_mode")
    if cand.get("fallback_used", False) or detector_mode in ("opencv_fallback", "opencv_id_zone"):
        return False
    return detector_mode == "manual_crop" or detector_mode in ("yolo_onnx", "locate_yolo_onnx", "yolov8")


def _normalize_bbox(bbox: list[int], width: int, height: int) -> list[float]:
    """Normalize pixel [x1, y1, x2, y2] bbox into [0, 1] floats."""
    w = float(max(1, width))
    h = float(max(1, height))
    return [
        round(max(0.0, min(1.0, bbox[0] / w)), 4),
        round(max(0.0, min(1.0, bbox[1] / h)), 4),
        round(max(0.0, min(1.0, bbox[2] / w)), 4),
        round(max(0.0, min(1.0, bbox[3] / h)), 4),
    ]


def _serialize_candidates(
    candidates: list[Dict[str, Any]],
    width: int,
    height: int,
) -> list[Dict[str, Any]]:
    """Serialize candidate boxes for frontend selection (no similarity scores)."""
    return [
        {
            "index": idx,
            "bbox": c["bbox"],
            "norm_bbox": (
                [round(float(v), 4) for v in c["norm_bbox"]]
                if isinstance(c.get("norm_bbox"), list) and len(c["norm_bbox"]) == 4
                else _normalize_bbox(c["bbox"], width, height)
            ),
            "confidence": round(float(c.get("confidence", 0.0)), 4),
            "detector_mode": c.get("detector_mode", "unknown"),
        }
        for idx, c in enumerate(candidates)
    ]


def _select_document_candidate(
    candidates: list[Dict[str, Any]],
    img_shape: tuple[int, ...],
    is_id_doc: bool,
    margin: float = 0.15,
) -> tuple[Optional[Dict[str, Any]], bool, list[Dict[str, Any]]]:
    """Pick ONE signature candidate per document by detector confidence only.

    For ID documents with >= 2 detected signatures, always mark ambiguous so
    the user chooses (issuing-authority signature may outscore the holder's).
    """
    h, w = img_shape[:2]
    valid = [c for c in candidates if _is_detected_signature(c)]
    if not valid:
        return None, False, []

    if len(valid) == 1 and valid[0].get("detector_mode") == "manual_crop":
        return valid[0], False, _serialize_candidates(valid, w, h)

    ranked = sorted(valid, key=lambda c: float(c.get("confidence", 0.0)), reverse=True)
    if is_id_doc and len(ranked) >= 2:
        ambiguous = True
    elif len(ranked) >= 2 and float(ranked[1].get("confidence", 0.0)) >= float(
        ranked[0].get("confidence", 0.0)
    ) * (1.0 - margin):
        ambiguous = True
    else:
        ambiguous = False

    return ranked[0], ambiguous, _serialize_candidates(ranked, w, h)


def _verdict_from_similarity(
    similarity_percent: Optional[float],
    allow_auto_match: bool = False,
) -> str:
    """Map calibrated similarity percentage [0, 100] to a verification verdict."""
    if similarity_percent is None:
        return "MANUAL REVIEW"
    if allow_auto_match and similarity_percent >= 75.0:
        return "MATCHED"
    if similarity_percent >= 50.0:
        return "MANUAL REVIEW"
    return "MISMATCHED"


class SignatureVerifier:
    """Coordinates detection, preprocessing, verification, and JSON serialization."""

    def __init__(
        self,
        siamese_weights: Optional[str | Path] = None,
        yolo_weights: Optional[str | Path] = None,
    ) -> None:
        self.detector = SignatureDetector(weights_path=yolo_weights)
        self.siamese_weights_path = (
            Path(siamese_weights) if siamese_weights is not None else DEFAULT_SIAMESE_WEIGHTS
        )
        self.onnx_weights_path = DEFAULT_ONNX_WEIGHTS
        self.onnx_meta_path = DEFAULT_ONNX_META

        self.model: Any = None
        self.onnx_session: Any = None
        self.onnx_input_name: Optional[str] = None
        self.runtime_backend: str = "opencv_fallback"
        self.torch: Any = None
        self.device: Any = None
        self.threshold: float = 0.65
        self.margin: float = 1.0
        self.verifier_mode: str = "mvp_fallback"
        self.status_badge: str = "MVP Baseline Mode"
        self.load_error: Optional[str] = None

        # Prefer low-RAM ONNX Runtime in production; fall back to PyTorch locally
        if not self._try_load_onnx():
            self._try_load_siamese()

    def _try_load_onnx(self) -> bool:
        """Load lightweight ONNX Siamese encoder if present (~120 MB RAM)."""
        if not self.onnx_weights_path.is_file():
            return False

        try:
            import onnxruntime as ort

            session = ort.InferenceSession(
                str(self.onnx_weights_path),
                providers=["CPUExecutionProvider"],
            )
            if self.onnx_meta_path.is_file():
                meta = json.loads(self.onnx_meta_path.read_text(encoding="utf-8"))
                self.threshold = float(meta.get("best_threshold", 0.65))
                self.margin = float(meta.get("margin", 1.0))

            self.onnx_session = session
            self.onnx_input_name = session.get_inputs()[0].name
            self.runtime_backend = "onnxruntime"
            self.verifier_mode = "siamese_cnn"
            self.status_badge = "Custom Siamese CNN Active"
            self.load_error = None
            return True
        except Exception as exc:
            self.onnx_session = None
            self.load_error = str(exc)
            return False

    def _try_load_siamese(self) -> None:
        """Lazily load PyTorch and trained Siamese weights if present on disk."""
        if not self.siamese_weights_path.is_file():
            return

        try:
            import torch

            from .model import SiameseNetwork

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            checkpoint = torch.load(
                self.siamese_weights_path,
                map_location=device,
                weights_only=True,
            )

            embedding_dim = int(checkpoint.get("embedding_dim", 128))
            model = SiameseNetwork(embedding_dim=embedding_dim).to(device)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()

            self.torch = torch
            self.device = device
            self.model = model
            self.runtime_backend = "pytorch"
            self.threshold = float(checkpoint.get("best_threshold", 0.65))
            self.margin = float(checkpoint.get("margin", 1.0))
            self.verifier_mode = "siamese_cnn"
            self.status_badge = "Custom Siamese CNN Active"
            self.load_error = None
        except Exception as exc:
            self.model = None
            self.verifier_mode = "mvp_fallback"
            self.status_badge = "MVP Baseline Mode"
            self.load_error = str(exc)

    def get_status(self) -> Dict[str, Any]:
        """Return runtime status metadata for the UI status badge."""
        det_mode = (
            "locate_yolo_onnx"
            if (_use_locate_detector() and self.detector.mode == "yolo_onnx")
            else self.detector.mode
        )
        return {
            "status_badge": self.status_badge,
            "verifier_mode": self.verifier_mode,
            "runtime_backend": self.runtime_backend,
            "detector_mode": det_mode,
            "siamese_weights_present": self.siamese_weights_path.is_file(),
            "onnx_weights_present": self.onnx_weights_path.is_file(),
            "yolo_weights_present": self.detector.weights_path is not None,
            "threshold": round(self.threshold, 4),
            "load_error": self.load_error,
        }

    def _compare_onnx(
        self,
        ref_clean: np.ndarray,
        query_clean: np.ndarray,
    ) -> Dict[str, Any]:
        """Run Siamese CNN inference via lightweight ONNX Runtime (no PyTorch)."""
        t1 = (ref_clean.astype(np.float32) / 255.0)[np.newaxis, np.newaxis, :, :]
        t2 = (query_clean.astype(np.float32) / 255.0)[np.newaxis, np.newaxis, :, :]
        batch = np.concatenate([t1, t2], axis=0)
        embeddings = self.onnx_session.run(None, {self.onnx_input_name: batch})[0]
        distance = float(np.linalg.norm(embeddings[0] - embeddings[1]))

        scale = 5.5
        raw_prob = 1.0 / (1.0 + math.exp(scale * (distance - self.threshold)))
        similarity_percent = round(float(np.clip(raw_prob * 100.0, 0.0, 100.0)), 2)

        return {
            "similarity_percent": similarity_percent,
            "euclidean_distance": round(distance, 4),
            "threshold_used": round(self.threshold, 4),
            "threshold_display": f"Distance ≤ {self.threshold:.4f} (Match ≥ 75%)",
            "metrics": {
                "method": "siamese_cnn_onnx",
                "threshold": round(self.threshold, 4),
                "margin": round(self.margin, 4),
            },
        }

    def _compare_siamese(
        self,
        ref_clean: np.ndarray,
        query_clean: np.ndarray,
    ) -> Dict[str, Any]:
        """Run Siamese CNN inference and calibrate Euclidean distance to [0, 100]%."""
        t1 = (ref_clean.astype(np.float32) / 255.0)[np.newaxis, np.newaxis, :, :]
        t2 = (query_clean.astype(np.float32) / 255.0)[np.newaxis, np.newaxis, :, :]

        with self.torch.no_grad():
            x1 = self.torch.from_numpy(t1).to(self.device)
            x2 = self.torch.from_numpy(t2).to(self.device)
            emb1, emb2 = self.model(x1, x2)
            distance = float(self.model.compute_distance(emb1, emb2).item())

        # Smooth logistic calibration centered near the learned threshold:
        #   dist == threshold  -> ~50%
        #   dist << threshold  -> approaches 100%
        #   dist >> threshold  -> approaches 0%
        scale = 5.5
        raw_prob = 1.0 / (1.0 + math.exp(scale * (distance - self.threshold)))
        similarity_percent = round(float(np.clip(raw_prob * 100.0, 0.0, 100.0)), 2)

        return {
            "similarity_percent": similarity_percent,
            "euclidean_distance": round(distance, 4),
            "threshold_used": round(self.threshold, 4),
            "threshold_display": f"Distance ≤ {self.threshold:.4f} (Match ≥ 75%)",
            "metrics": {
                "method": "siamese_cnn",
                "threshold": round(self.threshold, 4),
                "margin": round(self.margin, 4),
            },
        }

    def _compare_opencv_fallback(
        self,
        ref_clean: np.ndarray,
        query_clean: np.ndarray,
        ref_crop: np.ndarray,
        query_crop: np.ndarray,
    ) -> Dict[str, Any]:
        """Baseline offline comparison combining SSIM, ORB matching, and soft ink overlap."""
        ssim_score = _compute_ssim(ref_clean, query_clean)
        orb_clean = _compute_orb_similarity(
            to_display_image(ref_clean), to_display_image(query_clean)
        )
        orb_raw = _compute_orb_similarity(ref_crop, query_crop)
        orb_score = max(orb_clean, orb_raw)
        ink_overlap = _compute_soft_ink_overlap(ref_clean, query_clean)

        combined = 0.35 * ssim_score + 0.25 * orb_score + 0.40 * ink_overlap
        similarity_percent = round(float(np.clip(combined * 100.0, 0.0, 100.0)), 2)
        pseudo_distance = round(float((1.0 - similarity_percent / 100.0) * 1.5), 4)

        return {
            "similarity_percent": similarity_percent,
            "euclidean_distance": pseudo_distance,
            "threshold_used": 0.375,
            "threshold_display": "Similarity ≥ 75.0% (Dist ≤ 0.3750)",
            "metrics": {
                "method": "opencv_baseline",
                "ssim": round(ssim_score, 4),
                "orb_match": round(orb_score, 4),
                "ink_overlap": round(ink_overlap, 4),
            },
        }

    @staticmethod
    def _crop_manual_bbox(
        image: np.ndarray,
        norm_bbox: list[float],
    ) -> Dict[str, Any]:
        """Crop directly from user-drawn normalized [x1, y1, x2, y2] coordinates in 0..1."""
        h, w = image.shape[:2]
        x1 = max(0, min(w - 1, int(round(norm_bbox[0] * w))))
        y1 = max(0, min(h - 1, int(round(norm_bbox[1] * h))))
        x2 = max(x1 + 1, min(w, int(round(norm_bbox[2] * w))))
        y2 = max(y1 + 1, min(h, int(round(norm_bbox[3] * h))))
        return {
            "crop": image[y1:y2, x1:x2].copy(),
            "bbox": [x1, y1, x2, y2],
            "confidence": 1.0,
            "detector_mode": "manual_crop",
            "fallback_used": False,
        }

    def verify(
        self,
        ref_image: Optional[np.ndarray],
        query_image: Optional[np.ndarray],
        ref_bbox: Optional[list[float]] = None,
        query_bbox: Optional[list[float]] = None,
        ref_manual_crop: Optional[tuple[np.ndarray, list[int]]] = None,
        query_manual_crop: Optional[tuple[np.ndarray, list[int]]] = None,
        ref_bytes: Optional[bytes] = None,
        ref_is_pdf: bool = False,
        query_bytes: Optional[bytes] = None,
        query_is_pdf: bool = False,
    ) -> Dict[str, Any]:
        """Select ONE signature per document (never by similarity), then compare once."""
        start_time = time.perf_counter()
        use_locate = _use_locate_detector()

        # 1. Detect signature candidates on each document (or use manual/full-res crop)
        if ref_manual_crop is not None:
            crop_img, px_bbox = ref_manual_crop
            ref_candidates = [
                {
                    "crop": crop_img,
                    "bbox": px_bbox,
                    "confidence": 1.0,
                    "detector_mode": "manual_crop",
                    "fallback_used": False,
                    "norm_bbox": ref_bbox,
                }
            ]
        elif ref_bbox and len(ref_bbox) == 4:
            if ref_image is None:
                raise ValueError("ref_image is required when ref_manual_crop is not provided.")
            ref_candidates = [self._crop_manual_bbox(ref_image, ref_bbox)]
        elif use_locate and ref_bytes is not None:
            ref_candidates = self.detector.detect_all_from_bytes(
                ref_bytes, is_pdf=ref_is_pdf, max_candidates=5
            )
        else:
            if ref_image is None:
                raise ValueError("ref_image is required for automatic signature detection.")
            ref_candidates = self.detector.detect_all(ref_image, doc_type="id_card", max_candidates=5)

        if query_manual_crop is not None:
            crop_img, px_bbox = query_manual_crop
            query_candidates = [
                {
                    "crop": crop_img,
                    "bbox": px_bbox,
                    "confidence": 1.0,
                    "detector_mode": "manual_crop",
                    "fallback_used": False,
                    "norm_bbox": query_bbox,
                }
            ]
        elif query_bbox and len(query_bbox) == 4:
            if query_image is None:
                raise ValueError("query_image is required when query_manual_crop is not provided.")
            query_candidates = [self._crop_manual_bbox(query_image, query_bbox)]
        elif use_locate and query_bytes is not None:
            query_candidates = self.detector.detect_all_from_bytes(
                query_bytes, is_pdf=query_is_pdf, max_candidates=5
            )
        else:
            if query_image is None:
                raise ValueError("query_image is required for automatic signature detection.")
            query_candidates = self.detector.detect_all(query_image, doc_type="notebook", max_candidates=5)

        # 2. Choose ONE candidate per document by detector confidence only
        ref_shape = ref_image.shape if ref_image is not None else ref_candidates[0]["crop"].shape
        query_shape = query_image.shape if query_image is not None else query_candidates[0]["crop"].shape
        ref_choice, ref_ambiguous, ref_boxes = _select_document_candidate(
            ref_candidates, ref_shape, is_id_doc=True
        )
        query_choice, query_ambiguous, query_boxes = _select_document_candidate(
            query_candidates, query_shape, is_id_doc=False
        )
        if ref_manual_crop is not None and ref_bbox and len(ref_bbox) == 4 and ref_boxes:
            ref_boxes[0]["norm_bbox"] = [round(float(v), 4) for v in ref_bbox]
        if query_manual_crop is not None and query_bbox and len(query_bbox) == 4 and query_boxes:
            query_boxes[0]["norm_bbox"] = [round(float(v), 4) for v in query_bbox]

        # Branch 1: No valid detected signature on one or both documents (Step 1 rule)
        if ref_choice is None or query_choice is None:
            missing_docs: list[str] = []
            if ref_choice is None:
                missing_docs.append("reference")
            if query_choice is None:
                missing_docs.append("query")
            ref_det = ref_choice if ref_choice is not None else ref_candidates[0]
            query_det = query_choice if query_choice is not None else query_candidates[0]
            ref_clean = preprocess_signature(ref_det["crop"], target_size=TARGET_SIZE)
            query_clean = preprocess_signature(query_det["crop"], target_size=TARGET_SIZE)
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            active_detector = (
                "manual_crop"
                if (ref_det["detector_mode"] == "manual_crop" or query_det["detector_mode"] == "manual_crop")
                else ref_det["detector_mode"]
            )
            return {
                "verdict": "MANUAL REVIEW",
                "message": "no signature found",
                "missing_documents": missing_docs,
                "selection_required": False,
                "similarity_percent": None,
                "euclidean_distance": None,
                "threshold_used": round(self.threshold, 4),
                "threshold_display": f"Distance ≤ {self.threshold:.4f} (Match ≥ 75%)",
                "processing_time_ms": elapsed_ms,
                "status_badge": self.status_badge,
                "verifier_mode": self.verifier_mode,
                "detector_mode": active_detector,
                "reference": {
                    "bbox": ref_det["bbox"],
                    "confidence": ref_det["confidence"],
                    "fallback_used": ref_det["fallback_used"],
                    "cropped_image": encode_image_base64(ref_det["crop"], ".png"),
                    "cleaned_image": encode_image_base64(to_display_image(ref_clean), ".png"),
                },
                "query": {
                    "bbox": query_det["bbox"],
                    "confidence": query_det["confidence"],
                    "fallback_used": query_det["fallback_used"],
                    "cropped_image": encode_image_base64(query_det["crop"], ".png"),
                    "cleaned_image": encode_image_base64(to_display_image(query_clean), ".png"),
                },
                "candidates": {
                    "reference": ref_boxes,
                    "query": query_boxes,
                    "reference_ambiguous": False,
                    "query_ambiguous": False,
                },
                "metrics": {"method": "no_signature_found"},
            }

        # Branch 2: Multiple/ambiguous candidates — ask user to pick before running Siamese
        if ref_ambiguous or query_ambiguous:
            ref_clean = preprocess_signature(ref_choice["crop"], target_size=TARGET_SIZE)
            query_clean = preprocess_signature(query_choice["crop"], target_size=TARGET_SIZE)
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            active_detector = (
                "manual_crop"
                if (ref_choice["detector_mode"] == "manual_crop" or query_choice["detector_mode"] == "manual_crop")
                else ref_choice["detector_mode"]
            )
            return {
                "verdict": "MANUAL REVIEW",
                "message": (
                    "Multiple signatures detected — click the correct signature box "
                    "on the highlighted document(s) to select and re-verify."
                ),
                "selection_required": True,
                "similarity_percent": None,
                "euclidean_distance": None,
                "threshold_used": round(self.threshold, 4),
                "threshold_display": f"Distance ≤ {self.threshold:.4f} (Match ≥ 75%)",
                "processing_time_ms": elapsed_ms,
                "status_badge": self.status_badge,
                "verifier_mode": self.verifier_mode,
                "detector_mode": active_detector,
                "reference": {
                    "bbox": ref_choice["bbox"],
                    "confidence": ref_choice["confidence"],
                    "fallback_used": ref_choice["fallback_used"],
                    "cropped_image": encode_image_base64(ref_choice["crop"], ".png"),
                    "cleaned_image": encode_image_base64(to_display_image(ref_clean), ".png"),
                },
                "query": {
                    "bbox": query_choice["bbox"],
                    "confidence": query_choice["confidence"],
                    "fallback_used": query_choice["fallback_used"],
                    "cropped_image": encode_image_base64(query_choice["crop"], ".png"),
                    "cleaned_image": encode_image_base64(to_display_image(query_clean), ".png"),
                },
                "candidates": {
                    "reference": ref_boxes,
                    "query": query_boxes,
                    "reference_ambiguous": ref_ambiguous,
                    "query_ambiguous": query_ambiguous,
                },
                "metrics": {"method": "selection_required"},
            }

        # Branch 3: Single clear signature on each document — preprocess & compare ONCE
        ref_det = ref_choice
        query_det = query_choice
        ref_clean = preprocess_signature(ref_det["crop"], target_size=TARGET_SIZE)
        query_clean = preprocess_signature(query_det["crop"], target_size=TARGET_SIZE)

        active_detector = (
            "manual_crop"
            if (ref_det["detector_mode"] == "manual_crop" or query_det["detector_mode"] == "manual_crop")
            else ref_det["detector_mode"]
        )

        if not (_has_sufficient_ink(ref_clean) and _has_sufficient_ink(query_clean)):
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            return {
                "verdict": "MANUAL REVIEW",
                "message": "no signature found",
                "selection_required": False,
                "similarity_percent": None,
                "euclidean_distance": None,
                "threshold_used": round(self.threshold, 4),
                "threshold_display": f"Distance ≤ {self.threshold:.4f} (Match ≥ 75%)",
                "processing_time_ms": elapsed_ms,
                "status_badge": self.status_badge,
                "verifier_mode": self.verifier_mode,
                "detector_mode": active_detector,
                "reference": {
                    "bbox": ref_det["bbox"],
                    "confidence": ref_det["confidence"],
                    "fallback_used": ref_det["fallback_used"],
                    "cropped_image": encode_image_base64(ref_det["crop"], ".png"),
                    "cleaned_image": encode_image_base64(to_display_image(ref_clean), ".png"),
                },
                "query": {
                    "bbox": query_det["bbox"],
                    "confidence": query_det["confidence"],
                    "fallback_used": query_det["fallback_used"],
                    "cropped_image": encode_image_base64(query_det["crop"], ".png"),
                    "cleaned_image": encode_image_base64(to_display_image(query_clean), ".png"),
                },
                "candidates": {
                    "reference": ref_boxes,
                    "query": query_boxes,
                    "reference_ambiguous": False,
                    "query_ambiguous": False,
                },
                "metrics": {"method": "no_signature_found"},
            }

        if self.onnx_session is not None and self.verifier_mode == "siamese_cnn":
            comparison = self._compare_onnx(ref_clean, query_clean)
        elif self.model is not None and self.verifier_mode == "siamese_cnn":
            comparison = self._compare_siamese(ref_clean, query_clean)
        else:
            comparison = self._compare_opencv_fallback(
                ref_clean, query_clean, ref_det["crop"], query_det["crop"]
            )

        similarity_percent: float = comparison["similarity_percent"]
        euclidean_distance: float = comparison["euclidean_distance"]
        verdict = _verdict_from_similarity(similarity_percent, allow_auto_match=False)
        message: Optional[str] = (
            "Uncalibrated model — manual review required (automatic MATCHED disabled)."
            if similarity_percent >= 75.0
            else None
        )
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        return {
            "verdict": verdict,
            "message": message,
            "selection_required": False,
            "similarity_percent": similarity_percent,
            "euclidean_distance": euclidean_distance,
            "threshold_used": comparison["threshold_used"],
            "threshold_display": comparison["threshold_display"],
            "processing_time_ms": elapsed_ms,
            "status_badge": self.status_badge,
            "verifier_mode": self.verifier_mode,
            "detector_mode": active_detector,
            "reference": {
                "bbox": ref_det["bbox"],
                "confidence": ref_det["confidence"],
                "fallback_used": ref_det["fallback_used"],
                "cropped_image": encode_image_base64(ref_det["crop"], ".png"),
                "cleaned_image": encode_image_base64(to_display_image(ref_clean), ".png"),
            },
            "query": {
                "bbox": query_det["bbox"],
                "confidence": query_det["confidence"],
                "fallback_used": query_det["fallback_used"],
                "cropped_image": encode_image_base64(query_det["crop"], ".png"),
                "cleaned_image": encode_image_base64(to_display_image(query_clean), ".png"),
            },
            "candidates": {
                "reference": ref_boxes,
                "query": query_boxes,
                "reference_ambiguous": False,
                "query_ambiguous": False,
            },
            "metrics": comparison["metrics"],
        }
