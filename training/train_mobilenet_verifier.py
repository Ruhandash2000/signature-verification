"""Google Colab / GPU trainer for the MobileNetV3-Large Signature Verifier.

Trains a 1-channel MobileNetV3-Large embedder using:
  - Shared `backend/ink.py` (`canonical()`) preprocessing for BOTH training and inference
  - Realistic ID-card degradation (`degrade_as_id_card`) on one side of each pair
  - ArcFace loss over writer IDs + hard-negative triplet margin loss on skilled forgeries
  - Stratified writer-level split (train / calibration / test — zero writer leakage)
  - Platt scaling calibration (for `backend/decide.py`) on cross-domain pairs
  - Single-file ONNX export (`siamese_sig.onnx`) + metadata + calibration JSON

Usage (Colab T4 GPU):
  python -m training.train_mobilenet_verifier \\
      --data-dir data/real_signatures \\
      --output-dir exported_weights \\
      --epochs 20 --batch-size 32 --samples-per-epoch 6000

Quick local end-to-end check:
  .\\.venv\\Scripts\\python.exe -m training.train_mobilenet_verifier \\
      --smoke-test --output-dir .tmp_smoke
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
import torchvision

try:
    from backend.ink import canonical as ink_canonical
except Exception as exc:  # pragma: no cover - import guard
    raise ImportError(
        "Failed to import `backend.ink.canonical`. "
        "Ensure you run from the repo root with `opencv-contrib-python-headless` installed."
    ) from exc

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
TARGET_SIZE: Tuple[int, int] = (150, 220)  # (H, W)


def _check_ximgproc() -> bool:
    """Return True if cv2.ximgproc.thinning is available (requires opencv-contrib)."""
    return hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning")


def canonical_preprocess(bgr: np.ndarray, size: Tuple[int, int] = TARGET_SIZE) -> Optional[np.ndarray]:
    """Run shared `backend.ink.canonical` preprocessing (H, W) uint8 in {0, 255}."""
    if bgr is None or bgr.size == 0 or min(bgr.shape[:2]) < 8:
        return None
    if not _check_ximgproc():
        raise RuntimeError(
            "cv2.ximgproc.thinning is required by backend/ink.py. "
            "Install `opencv-contrib-python-headless` (e.g. `pip install opencv-contrib-python-headless`)."
        )
    return ink_canonical(bgr, size=size, stroke=3)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Augmentations & ID-card Domain Degradation
# ---------------------------------------------------------------------------

def degrade_as_id_card(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate a small, faint, guilloche-backed ID card signature scan.

    Applied BEFORE `ink.canonical()` so the model learns invariance to
    ID-card-to-paper domain shift.
    """
    h, w = bgr.shape[:2]
    if h < 12 or w < 12:
        return bgr

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg_level = float(rng.uniform(210.0, 240.0))
    bg = np.full((h, w, 3), bg_level, dtype=np.float32)
    for _ in range(3):
        freq = float(rng.uniform(0.08, 0.28))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        amp = float(rng.uniform(4.0, 8.0))
        wave = np.sin(freq * yy + amp * np.sin(freq * 0.3 * xx + phase)) > 0.85
        bg[wave] = rng.uniform(150.0, 215.0, size=3)

    alpha = np.clip((255.0 - bgr.astype(np.float32)) / 255.0, 0.0, 1.0)
    alpha *= float(rng.uniform(0.55, 1.0))
    out = np.clip(bg * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)

    # Simulate lower scan DPI on ID card signature crop
    nw = int(rng.integers(75, 185))
    nh = max(16, int(round(h * nw / float(max(1, w)))))
    out = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_AREA)

    sigma = float(rng.uniform(0.2, 1.0))
    out = cv2.GaussianBlur(out, (3, 3), sigma)

    quality = int(rng.integers(38, 88))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if decoded is not None:
            out = decoded

    # Mild brightness/contrast shift
    gain = float(rng.uniform(0.88, 1.12))
    bias = float(rng.uniform(-12.0, 12.0))
    out = np.clip(out.astype(np.float32) * gain + bias, 0.0, 255.0).astype(np.uint8)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)


def augment_geometric(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mild natural rotation, scale, and shift jitter on white paper."""
    h, w = bgr.shape[:2]
    angle = float(rng.uniform(-6.0, 6.0))
    scale = float(rng.uniform(0.93, 1.07))
    tx = float(rng.uniform(-0.03, 0.03)) * w
    ty = float(rng.uniform(-0.03, 0.03)) * h
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    return cv2.warpAffine(
        bgr,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def _read_bgr(path: Path) -> Optional[np.ndarray]:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------------
# Dataset Discovery & Writer-Level Split
# ---------------------------------------------------------------------------

def _collect_images(folder: Path) -> List[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def discover_writers(data_dir: Path) -> List[Dict[str, object]]:
    """Discover writers with genuine and forged images under `data_dir`.

    Supports both:
      - `<data_dir>/<lang>/<writer_id>/genuine/*` and `forged/*`
      - `<data_dir>/<writer_id>/real_*` and `forged_*`
    """
    if not data_dir.is_dir():
        return []

    writers: List[Dict[str, object]] = []
    seen_dirs = set()

    for candidate in sorted(p for p in data_dir.rglob("*") if p.is_dir()):
        if candidate in seen_dirs:
            continue
        genuine: List[Path] = []
        forged: List[Path] = []

        gen_dir = candidate / "genuine"
        frg_dir = candidate / "forged"
        if gen_dir.is_dir() and frg_dir.is_dir():
            genuine = _collect_images(gen_dir)
            forged = _collect_images(frg_dir)
            seen_dirs.add(gen_dir)
            seen_dirs.add(frg_dir)
        else:
            imgs = _collect_images(candidate)
            for img_path in imgs:
                low = img_path.name.lower()
                if low.startswith(("real", "gen", "genuine")):
                    genuine.append(img_path)
                elif low.startswith(("forg", "forged", "fake")):
                    forged.append(img_path)

        if len(genuine) >= 2 and len(forged) >= 1:
            rel = candidate.relative_to(data_dir)
            parts = rel.parts
            group = parts[0] if len(parts) > 1 else "default"
            writers.append(
                {
                    "id": str(rel).replace("\\", "/"),
                    "group": group,
                    "genuine": genuine,
                    "forged": forged,
                }
            )
            seen_dirs.add(candidate)

    return writers


def split_writers(
    writers: Sequence[Dict[str, object]],
    seed: int = 42,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    """Stratified writer-level split: ~75% train, ~12.5% calibration, ~12.5% test."""
    rng = random.Random(seed)
    by_group: Dict[str, List[Dict[str, object]]] = {}
    for w in writers:
        by_group.setdefault(str(w["group"]), []).append(dict(w))

    train_w: List[Dict[str, object]] = []
    cal_w: List[Dict[str, object]] = []
    test_w: List[Dict[str, object]] = []

    for group_name in sorted(by_group.keys()):
        items = by_group[group_name]
        rng.shuffle(items)
        n = len(items)
        if n < 4:
            train_w.extend(items)
            continue
        n_cal = max(1, int(round(n * 0.125)))
        n_test = max(1, int(round(n * 0.125)))
        if n - n_cal - n_test < 2:
            n_cal = 1
            n_test = 1
        cal_w.extend(items[:n_cal])
        test_w.extend(items[n_cal : n_cal + n_test])
        train_w.extend(items[n_cal + n_test :])

    if not cal_w or not test_w:
        all_items = list(writers)
        rng.shuffle(all_items)
        n = len(all_items)
        k = max(1, n // 8)
        cal_w = all_items[:k]
        test_w = all_items[k : 2 * k]
        train_w = all_items[2 * k :]

    return train_w, cal_w, test_w


def _create_synthetic_writers(base_dir: Path, n_writers: int = 12, seed: int = 42) -> List[Dict[str, object]]:
    """Generate small synthetic writer folders purely for `--smoke-test`."""
    rng = np.random.default_rng(seed)
    base_dir.mkdir(parents=True, exist_ok=True)
    for w_idx in range(n_writers):
        wdir = base_dir / "synthetic" / f"writer_{w_idx:03d}"
        (wdir / "genuine").mkdir(parents=True, exist_ok=True)
        (wdir / "forged").mkdir(parents=True, exist_ok=True)

        # Unique writer curve profile
        n_pts = 7
        xs = np.linspace(25, 255, n_pts)
        ys = rng.uniform(35, 115, size=n_pts)

        for s_idx in range(4):
            canvas = np.full((150, 280, 3), 255, dtype=np.uint8)
            j_pts = np.stack([xs + rng.normal(0, 2.5, n_pts), ys + rng.normal(0, 3.0, n_pts)], axis=1).astype(np.int32)
            cv2.polylines(canvas, [j_pts], False, (20, 22, 26), int(rng.integers(2, 4)), cv2.LINE_AA)
            cv2.imwrite(str(wdir / "genuine" / f"real_{s_idx}.png"), canvas)

        for f_idx in range(3):
            canvas = np.full((150, 280, 3), 255, dtype=np.uint8)
            f_pts = np.stack([xs + rng.normal(0, 14.0, n_pts), rng.uniform(25, 125, size=n_pts)], axis=1).astype(np.int32)
            cv2.polylines(canvas, [f_pts], False, (20, 22, 26), int(rng.integers(2, 4)), cv2.LINE_AA)
            cv2.imwrite(str(wdir / "forged" / f"forged_{f_idx}.png"), canvas)

    return discover_writers(base_dir)


# ---------------------------------------------------------------------------
# PyTorch Dataset, Model, and Loss
# ---------------------------------------------------------------------------

def _to_tensor(gray_mask: np.ndarray) -> torch.Tensor:
    return torch.from_numpy((gray_mask.astype(np.float32) / 255.0)[None, :, :])


def _prepare_sample(
    path: Path,
    rng: np.random.Generator,
    degrade: bool,
    augment: bool,
) -> Optional[torch.Tensor]:
    bgr = _read_bgr(path)
    if bgr is None:
        return None
    if augment:
        bgr = augment_geometric(bgr, rng)
    if degrade:
        bgr = degrade_as_id_card(bgr, rng)
    canon = canonical_preprocess(bgr, size=TARGET_SIZE)
    if canon is None:
        return None
    return _to_tensor(canon)


class SignatureTripletDataset(Dataset):
    """Yields `(anchor, positive, forgery, writer_idx)` for ArcFace + Triplet training."""

    def __init__(
        self,
        writers: Sequence[Dict[str, object]],
        samples_per_epoch: int,
        id_degrade_prob: float = 0.65,
        seed: int = 42,
    ) -> None:
        self.writers = list(writers)
        self.samples_per_epoch = int(samples_per_epoch)
        self.id_degrade_prob = float(id_degrade_prob)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        rng = np.random.default_rng(self.seed + idx * 9973 + random.randint(0, 100000))
        blank = torch.zeros((1, TARGET_SIZE[0], TARGET_SIZE[1]), dtype=torch.float32)

        for _ in range(6):
            w_idx = int(rng.integers(0, len(self.writers)))
            writer = self.writers[w_idx]
            gen_list: List[Path] = writer["genuine"]  # type: ignore[assignment]
            frg_list: List[Path] = writer["forged"]  # type: ignore[assignment]

            a_idx, p_idx = rng.choice(len(gen_list), size=2, replace=False)
            f_idx = int(rng.integers(0, len(frg_list)))

            # Randomly degrade one side as an ID card for cross-domain robustness
            degrade_a = False
            degrade_p = False
            if rng.random() < self.id_degrade_prob:
                if rng.random() < 0.5:
                    degrade_a = True
                else:
                    degrade_p = True
            degrade_f = degrade_p

            anc = _prepare_sample(gen_list[int(a_idx)], rng, degrade=degrade_a, augment=True)
            pos = _prepare_sample(gen_list[int(p_idx)], rng, degrade=degrade_p, augment=True)
            frg = _prepare_sample(frg_list[f_idx], rng, degrade=degrade_f, augment=True)

            if anc is not None and pos is not None and frg is not None:
                return anc, pos, frg, w_idx

        return blank, blank, blank, 0


class Embedder(nn.Module):
    """Pretrained MobileNetV3-Large adapted for 1-channel (150x220) signature crops."""

    def __init__(self, dim: int = 128, pretrained: bool = True) -> None:
        super().__init__()
        weights = "IMAGENET1K_V2" if pretrained else None
        m = torchvision.models.mobilenet_v3_large(weights=weights)
        old = m.features[0][0]
        conv = nn.Conv2d(1, old.out_channels, kernel_size=3, stride=2, padding=1, bias=False)
        with torch.no_grad():
            conv.weight.copy_(old.weight.sum(dim=1, keepdim=True))
        m.features[0][0] = conv
        self.features = m.features
        self.head = nn.Sequential(nn.Linear(960, dim), nn.BatchNorm1d(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x).mean(dim=(2, 3))
        return F.normalize(self.head(feat), dim=1)


class ArcFaceWithForgeries(nn.Module):
    """ArcFace loss on writer IDs + hard-negative triplet margin loss on skilled forgeries."""

    def __init__(
        self,
        n_writers: int,
        dim: int = 128,
        s: float = 30.0,
        m: float = 0.30,
        triplet_margin: float = 0.25,
    ) -> None:
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_writers, dim) * 0.02)
        self.s = float(s)
        self.m = float(m)
        self.triplet_margin = float(triplet_margin)

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        forgery: torch.Tensor,
        writer: torch.Tensor,
    ) -> torch.Tensor:
        emb = torch.cat([anchor, positive], dim=0)
        y = torch.cat([writer, writer], dim=0)

        w_norm = F.normalize(self.W, dim=1)
        cos = torch.clamp(emb @ w_norm.T, -1.0 + 1e-6, 1.0 - 1e-6)
        one_hot = F.one_hot(y, num_classes=cos.shape[1]).to(cos.dtype)
        theta = torch.acos(cos)
        target_cos = torch.cos(torch.clamp(theta + self.m, max=math.pi))
        logits = self.s * torch.where(one_hot > 0.5, target_cos, cos)
        arc = F.cross_entropy(logits, y)

        pos_sim = (anchor * positive).sum(dim=1)
        neg_sim = (anchor * forgery).sum(dim=1)
        hard = F.relu(neg_sim - pos_sim + self.triplet_margin).mean()
        return arc + hard


# ---------------------------------------------------------------------------
# Cross-Domain Evaluation & Platt Calibration
# ---------------------------------------------------------------------------

def _build_eval_pairs(
    writers: Sequence[Dict[str, object]],
    max_pairs_per_writer: int = 6,
    seed: int = 123,
) -> List[Tuple[Path, Path, int, bool]]:
    """Build balanced cross-domain (one side ID-degraded) evaluation pairs.

    Returns list of `(path_a, path_b, same_label, degrade_a)`.
    """
    rng = random.Random(seed)
    pairs: List[Tuple[Path, Path, int, bool]] = []
    n_w = len(writers)
    if n_w == 0:
        return pairs

    for idx, w in enumerate(writers):
        gen: List[Path] = w["genuine"]  # type: ignore[assignment]
        frg: List[Path] = w["forged"]  # type: ignore[assignment]

        # Genuine pairs
        g_pairs = [(gen[i], gen[j]) for i in range(len(gen)) for j in range(i + 1, len(gen))]
        rng.shuffle(g_pairs)
        for p1, p2 in g_pairs[:max_pairs_per_writer]:
            pairs.append((p1, p2, 1, rng.random() < 0.5))

        # Skilled forgery pairs (hardest negatives)
        f_pairs = [(gen[i % len(gen)], frg[i % len(frg)]) for i in range(min(max_pairs_per_writer, max(len(frg), 1)))]
        for p1, p2 in f_pairs:
            pairs.append((p1, p2, 0, rng.random() < 0.5))

        # Random forgery pairs (if multiple writers exist)
        if n_w > 1:
            other_idx = (idx + rng.randint(1, n_w - 1)) % n_w
            other_gen: List[Path] = writers[other_idx]["genuine"]  # type: ignore[assignment]
            pairs.append((gen[0], other_gen[0], 0, rng.random() < 0.5))

    return pairs


@torch.no_grad()
def _score_pairs(
    model: nn.Module,
    pairs: Sequence[Tuple[Path, Path, int, bool]],
    device: torch.device,
    seed: int = 321,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    rng = np.random.default_rng(seed)
    cos_scores: List[float] = []
    labels: List[int] = []

    tensors_a: List[torch.Tensor] = []
    tensors_b: List[torch.Tensor] = []
    pair_labels: List[int] = []

    for p_a, p_b, label, degrade_a in pairs:
        ta = _prepare_sample(p_a, rng, degrade=degrade_a, augment=False)
        tb = _prepare_sample(p_b, rng, degrade=not degrade_a, augment=False)
        if ta is None or tb is None:
            continue
        tensors_a.append(ta)
        tensors_b.append(tb)
        pair_labels.append(label)

    batch_size = 64
    for start in range(0, len(tensors_a), batch_size):
        ba = torch.stack(tensors_a[start : start + batch_size]).to(device)
        bb = torch.stack(tensors_b[start : start + batch_size]).to(device)
        ea = model(ba)
        eb = model(bb)
        sim = (ea * eb).sum(dim=1).cpu().numpy()
        cos_scores.extend(sim.tolist())
        labels.extend(pair_labels[start : start + batch_size])

    return np.asarray(cos_scores, dtype=np.float64), np.asarray(labels, dtype=np.int32)


def compute_eer(cos: np.ndarray, same: np.ndarray) -> Tuple[float, float]:
    """Return `(eer, roc_auc)`."""
    if len(np.unique(same)) < 2:
        return 0.5, 0.5
    fpr, tpr, _ = roc_curve(same, cos)
    fnr = 1.0 - tpr
    i = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[i] + fnr[i]) / 2.0)
    auc = float(roc_auc_score(same, cos))
    return eer, auc


def fit_calibration(
    cos: np.ndarray,
    same: np.ndarray,
    far: float = 0.01,
    frr: float = 0.02,
) -> Dict[str, float]:
    """Fit Platt scaling calibration compatible with `backend/decide.py`."""
    cos = np.asarray(cos, dtype=np.float64)
    same = np.asarray(same, dtype=np.int32)
    lr = LogisticRegression(C=1e6, class_weight="balanced")
    lr.fit(cos[:, None], same)

    eer, auc = compute_eer(cos, same)
    neg = cos[same == 0]
    pos = cos[same == 1]
    t_match = float(np.quantile(neg, 1.0 - far)) if len(neg) else 0.7
    t_mismatch = float(np.quantile(pos, frr)) if len(pos) else 0.3
    frr_at_far = float((pos < t_match).mean()) if len(pos) else 1.0

    return {
        "a": float(lr.coef_[0, 0]),
        "b": float(lr.intercept_[0]),
        "t_match": round(t_match, 6),
        "t_mismatch": round(t_mismatch, 6),
        "eer": round(eer, 6),
        "frr_at_far": round(frr_at_far, 6),
        "roc_auc": round(auc, 6),
        "target_far": float(far),
        "target_frr": float(frr),
    }


# ---------------------------------------------------------------------------
# ONNX Export & Parity Check
# ---------------------------------------------------------------------------

def export_and_verify_onnx(
    model: nn.Module,
    output_dir: Path,
    cal_dict: Dict[str, float],
    test_metrics: Dict[str, float],
    embedding_dim: int = 128,
) -> Tuple[Path, Path, Path]:
    import onnxruntime as ort

    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "siamese_sig.onnx"
    meta_path = output_dir / "siamese_sig_onnx.json"
    cal_path = output_dir / "siamese_sig_calibration.json"

    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 1, TARGET_SIZE[0], TARGET_SIZE[1], dtype=torch.float32)

    export_kwargs = {
        "opset_version": 17,
        "input_names": ["input"],
        "output_names": ["embedding"],
        "dynamic_axes": {"input": {0: "batch"}, "embedding": {0: "batch"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model_cpu, dummy, str(onnx_path), **export_kwargs)

    # Parity verification against ONNX Runtime
    with torch.no_grad():
        pt_out = model_cpu(dummy).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"ONNX parity check passed: max_abs_diff = {max_diff:.6e}")
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX output mismatch (max_abs_diff={max_diff:.6e} > 1e-3)")

    # Save calibration JSON for backend/decide.py
    cal_path.write_text(json.dumps(cal_dict, indent=2), encoding="utf-8")

    # Save metadata JSON for backend/verify.py
    meta = {
        "pipeline": "ink_mobilenetv3",
        "embedding_dim": int(embedding_dim),
        "input_size": [TARGET_SIZE[0], TARGET_SIZE[1]],
        "calibration_file": cal_path.name,
        "best_threshold": cal_dict["t_match"],
        "margin": 1.0,
        "val_accuracy": round(1.0 - cal_dict["eer"], 4),
        "cal_eer": cal_dict["eer"],
        "cal_roc_auc": cal_dict["roc_auc"],
        "test_eer": test_metrics["eer"],
        "test_roc_auc": test_metrics["roc_auc"],
        "test_frr_at_far": test_metrics["frr_at_far"],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return onnx_path, meta_path, cal_path


# ---------------------------------------------------------------------------
# Main Training Entrypoint
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke_test else "cpu")
    print(f"Device: {device}")

    if args.smoke_test:
        tmp_dir = Path(tempfile.mkdtemp(prefix="sv_smoke_"))
        writers = _create_synthetic_writers(tmp_dir, n_writers=12, seed=args.seed)
        epochs = 1
        batch_size = 4
        samples_per_epoch = 16
        pretrained = False
        num_workers = 0
    else:
        data_dir = Path(args.data_dir)
        writers = discover_writers(data_dir)
        if len(writers) < 6:
            raise RuntimeError(
                f"Found only {len(writers)} valid writers under '{data_dir}'. "
                "Run `python download_datasets.py --source public` first."
            )
        epochs = args.epochs
        batch_size = args.batch_size
        samples_per_epoch = args.samples_per_epoch
        pretrained = True
        num_workers = args.num_workers

    train_w, cal_w, test_w = split_writers(writers, seed=args.seed)
    print(f"Writers split -> train: {len(train_w)}, cal: {len(cal_w)}, test: {len(test_w)}")

    dataset = SignatureTripletDataset(
        train_w,
        samples_per_epoch=samples_per_epoch,
        id_degrade_prob=0.65,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=len(dataset) >= batch_size,
    )

    model = Embedder(dim=128, pretrained=pretrained).to(device)
    criterion = ArcFaceWithForgeries(n_writers=len(train_w), dim=128, s=30.0, m=0.30, triplet_margin=0.25).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": 1e-4, "weight_decay": 1e-4},
            {"params": model.head.parameters(), "lr": 1e-3, "weight_decay": 1e-4},
            {"params": criterion.parameters(), "lr": 1e-3, "weight_decay": 0.0},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    cal_pairs = _build_eval_pairs(cal_w, max_pairs_per_writer=6, seed=args.seed + 1)
    test_pairs = _build_eval_pairs(test_w, max_pairs_per_writer=8, seed=args.seed + 2)
    print(f"Eval pairs -> cal: {len(cal_pairs)}, test: {len(test_pairs)}")

    best_eer = 1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        criterion.train()
        running_loss = 0.0
        steps = 0

        for anc, pos, frg, w_idx in loader:
            anc = anc.to(device, non_blocking=True)
            pos = pos.to(device, non_blocking=True)
            frg = frg.to(device, non_blocking=True)
            w_idx = w_idx.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                emb_a = model(anc)
                emb_p = model(pos)
                emb_f = model(frg)
                loss = criterion(emb_a, emb_p, emb_f, w_idx)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = running_loss / max(1, steps)

        cal_cos, cal_same = _score_pairs(model, cal_pairs, device=device, seed=args.seed + epoch)
        val_eer, val_auc = compute_eer(cal_cos, cal_same)
        elapsed = time.perf_counter() - t0
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | loss={avg_loss:.4f} | "
            f"cal_eer={val_eer * 100:.2f}% | cal_auc={val_auc:.4f} | {elapsed:.1f}s"
        )

        if val_eer <= best_eer or best_state is None:
            best_eer = val_eer
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final calibration on calibration split
    cal_cos, cal_same = _score_pairs(model, cal_pairs, device=device, seed=args.seed + 900)
    cal_dict = fit_calibration(cal_cos, cal_same, far=0.01, frr=0.02)
    print(f"Calibration metrics: {json.dumps(cal_dict, indent=2)}")

    # Unbiased evaluation on held-out test split
    test_cos, test_same = _score_pairs(model, test_pairs, device=device, seed=args.seed + 901)
    test_eer, test_auc = compute_eer(test_cos, test_same)
    test_pos = test_cos[test_same == 1]
    test_frr_at_far = float((test_pos < cal_dict["t_match"]).mean()) if len(test_pos) else 1.0
    test_metrics = {
        "eer": round(test_eer, 6),
        "roc_auc": round(test_auc, 6),
        "frr_at_far": round(test_frr_at_far, 6),
    }
    print(f"Held-out Test metrics: {json.dumps(test_metrics, indent=2)}")

    output_dir = Path(args.output_dir)
    onnx_path, meta_path, cal_path = export_and_verify_onnx(
        model, output_dir, cal_dict, test_metrics, embedding_dim=128
    )
    print("\nExported files:")
    print(f"  - {onnx_path} ({onnx_path.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"  - {meta_path}")
    print(f"  - {cal_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MobileNetV3-Large Signature Verifier")
    parser.add_argument("--data-dir", type=str, default="data/real_signatures")
    parser.add_argument("--output-dir", type=str, default="exported_weights")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--samples-per-epoch", type=int, default=4000)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true", help="Fast 1-epoch CPU synthetic test")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
