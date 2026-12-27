"""Offline training script for the custom PyTorch Siamese CNN verifier.

Supports:
  1. Legacy static pair training (`SignaturePairDataset`, used by `prepare_and_test.py`).
  2. Scalable **on-the-fly** pair generation (`OnTheFlySignaturePairDataset`) up to
     1,000,000+ genuine/forged signature pairs with O(1) disk space and flat RAM.
  3. Heavy realistic augmentations on both real images and procedural Bezier
     signatures: rotation, affine slant/shear, elastic distortion, varying pen
     thickness, paper noise, shadows, and blur.
  4. Safe per-epoch checkpointing to `backend/weights/siamese_sig.pth` (clean
     inference weights) and `backend/weights/siamese_resume.pt` (optimizer,
     scheduler, and epoch state) for pause/resume anytime with `--resume`.

Usage (fast 20K test):
  .\\.venv\\Scripts\\python.exe -m backend.train_verifier --data-dir data/train --pairs 20000 --epochs 10 --batch-size 32

Usage (full 1M pairs, resumable):
  .\\.venv\\Scripts\\python.exe -m backend.train_verifier --data-dir data/train --pairs 1000000 --epochs 50 --batch-size 64
  .\\.venv\\Scripts\\python.exe -m backend.train_verifier --data-dir data/train --pairs 1000000 --epochs 50 --batch-size 64 --resume
"""

from __future__ import annotations

import argparse
import ctypes
import itertools
import random
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Support running both as `python -m backend.train_verifier` and `python backend/train_verifier.py`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from backend.model import ContrastiveLoss, SiameseNetwork
    from backend.preprocess import TARGET_HEIGHT, TARGET_SIZE, TARGET_WIDTH, preprocess_for_model
else:
    from .model import ContrastiveLoss, SiameseNetwork
    from .preprocess import TARGET_HEIGHT, TARGET_SIZE, TARGET_WIDTH, preprocess_for_model

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from generate_dataset import _sample_strokes, build_person_template, render_signature_image
except ImportError:
    _sample_strokes = None
    build_person_template = None
    render_signature_image = None

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
GENUINE_TOKENS = ("real", "genuine", "orig", "-g-", "_g_")
FORGED_TOKENS = ("forged", "forg", "fake", "-f-", "_f_")


def _get_process_memory_mb() -> float:
    """Return current process RSS memory in MB (Windows ctypes or tracemalloc fallback)."""
    if sys.platform == "win32":
        try:
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                fn = ctypes.windll.psapi.GetProcessMemoryInfo
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
            fn.restype = ctypes.c_int
            if fn(handle, ctypes.byref(counters), counters.cb):
                return counters.WorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            pass
    if tracemalloc.is_tracing():
        current, _ = tracemalloc.get_traced_memory()
        return current / (1024.0 * 1024.0)
    return 0.0


def _classify_file(path: Path) -> Optional[str]:
    """Classify a signature file as 'genuine', 'forged', or None from its name/path."""
    parent_name = path.parent.name.lower()
    stem = path.stem.lower()

    if parent_name in ("genuine", "real", "original", "orig"):
        return "genuine"
    if parent_name in ("forged", "forg", "fake", "forgeries"):
        return "forged"

    if any(tok in stem for tok in FORGED_TOKENS):
        return "forged"
    if any(tok in stem for tok in GENUINE_TOKENS):
        return "genuine"
    return None


def discover_person_signatures(root_dir: Path) -> Dict[str, Dict[str, List[Path]]]:
    """Scan `root_dir` and group signature image paths by writer/person ID.

    Supports both:
      1. Flat writer folders: `data/train/person_01/{real_*,forged_*}.png`
      2. Nested language folders: `data/real_signatures/{english,bengali,hindi}/<writer>/{genuine,forged}/*.png`
    """
    if not root_dir.is_dir():
        return {}

    people: Dict[str, Dict[str, List[Path]]] = {}
    label_subfolders = {"genuine", "real", "original", "orig", "forged", "forg", "fake", "forgeries"}

    def _scan_writer_dir(writer_dir: Path, key: str) -> None:
        genuine: List[Path] = []
        forged: List[Path] = []
        for img_path in sorted(writer_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label = _classify_file(img_path)
            if label == "genuine":
                genuine.append(img_path)
            elif label == "forged":
                forged.append(img_path)
        if len(genuine) >= 2:
            people[key] = {"genuine": genuine, "forged": forged}

    for child_dir in sorted(p for p in root_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        subdirs = [d for d in child_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
        has_direct_images = any(
            f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS for f in child_dir.iterdir()
        )
        has_label_subdirs = any(d.name.lower() in label_subfolders for d in subdirs)

        if has_direct_images or has_label_subdirs or not subdirs:
            _scan_writer_dir(child_dir, child_dir.name)
        else:
            # Language / category grouping folder (e.g. english/, bengali/, hindi/)
            for writer_dir in sorted(subdirs):
                _scan_writer_dir(writer_dir, f"{child_dir.name}/{writer_dir.name}")

    return people


def apply_elastic_distortion(
    img: np.ndarray,
    rng: np.random.Generator,
    alpha: float = 12.0,
    sigma: float = 4.0,
) -> np.ndarray:
    """Apply smooth elastic deformation via Gaussian-filtered displacement fields."""
    h, w = img.shape[:2]
    # Generate at 1/4 resolution for fast CPU throughput, then upsample smoothly
    sh, sw = max(8, h // 4), max(8, w // 4)
    dx_low = rng.uniform(-1.0, 1.0, (sh, sw)).astype(np.float32)
    dy_low = rng.uniform(-1.0, 1.0, (sh, sw)).astype(np.float32)
    ksize = max(3, int(sigma * 2) | 1)
    dx_low = cv2.GaussianBlur(dx_low, (ksize, ksize), sigma) * alpha
    dy_low = cv2.GaussianBlur(dy_low, (ksize, ksize), sigma) * alpha

    dx = cv2.resize(dx_low, (w, h), interpolation=cv2.INTER_LINEAR)
    dy = cv2.resize(dy_low, (w, h), interpolation=cv2.INTER_LINEAR)

    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    border_val = 0 if img.ndim == 2 and float(img.mean()) < 127 else 255
    return cv2.remap(
        img,
        grid_x + dx,
        grid_y + dy,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def apply_shadow_and_noise(
    img: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add realistic uneven paper shadow gradient, sensor grain, and mild blur."""
    out = img.astype(np.float32)
    h, w = out.shape[:2]

    # Random directional lighting / shadow gradient
    if rng.random() < 0.7:
        if rng.random() < 0.5:
            grad = np.linspace(
                rng.uniform(0.72, 1.0),
                rng.uniform(0.95, 1.05),
                w,
                dtype=np.float32,
            )[None, :]
        else:
            grad = np.linspace(
                rng.uniform(0.75, 1.0),
                rng.uniform(0.92, 1.05),
                h,
                dtype=np.float32,
            )[:, None]
        if out.ndim == 3:
            grad = grad[:, :, None]
        out = out * grad

    # Subtle paper background grain noise
    if rng.random() < 0.8:
        sigma_noise = float(rng.uniform(2.0, 8.0))
        out = out + rng.normal(0.0, sigma_noise, size=out.shape).astype(np.float32)

    out = np.clip(out, 0, 255).astype(np.uint8)

    # Occasional mild camera/scanner blur
    if rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.4, 0.9)))
    return out


def augment_signature_bgr(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Heavy augmentation directly on a raw BGR/grayscale document signature crop."""
    img = img_bgr
    h, w = img.shape[:2]

    # Random affine: rotation (±8°), horizontal slant/shear, scale, translation
    angle = float(rng.uniform(-8.0, 8.0))
    scale = float(rng.uniform(0.90, 1.10))
    shear = float(rng.uniform(-0.18, 0.18))
    tx = float(rng.uniform(-0.06, 0.06) * w)
    ty = float(rng.uniform(-0.06, 0.06) * h)

    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    rot_mat[0, 1] += shear
    rot_mat[0, 2] += tx
    rot_mat[1, 2] += ty
    border_val = (248, 248, 248) if img.ndim == 3 else 248
    img = cv2.warpAffine(
        img,
        rot_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )

    # Vary pen stroke thickness (on white paper, erode thickens dark ink, dilate thins it)
    if rng.random() < 0.65:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        if rng.random() < 0.5:
            img = cv2.erode(img, k, iterations=1)
        else:
            img = cv2.dilate(img, k, iterations=1)

    if rng.random() < 0.55:
        img = apply_elastic_distortion(img, rng, alpha=float(rng.uniform(4.0, 11.0)), sigma=4.0)

    img = apply_shadow_and_noise(img, rng)
    return img


def augment_binary_tensor(
    binary_hw: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fast heavy augmentation on a preprocessed (150, 220) float32 [0, 1] tensor (white ink)."""
    img = binary_hw
    h, w = img.shape

    # Rotation, shear/slant, scale, translation
    angle = float(rng.uniform(-8.0, 8.0))
    scale = float(rng.uniform(0.90, 1.10))
    shear = float(rng.uniform(-0.18, 0.18))
    tx = float(rng.uniform(-0.06, 0.06) * w)
    ty = float(rng.uniform(-0.06, 0.06) * h)

    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 1] += shear
    mat[0, 2] += tx
    mat[1, 2] += ty
    img = cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    # Stroke thickness jitter (white ink on black: dilate thickens, erode thins)
    if rng.random() < 0.60:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        if rng.random() < 0.55:
            img = cv2.dilate(img, kernel, iterations=1)
        else:
            img = cv2.erode(img, kernel, iterations=1)

    # Smooth elastic distortion
    if rng.random() < 0.55:
        img = apply_elastic_distortion(
            img, rng, alpha=float(rng.uniform(3.0, 10.0)), sigma=3.5
        )

    # Simulate residual scanner noise / faint shadow speckle & mild blur
    if rng.random() < 0.5:
        img = np.clip(img + rng.normal(0.0, 0.025, size=img.shape).astype(np.float32), 0.0, 1.0)
    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (3, 3), 0.55)

    return np.clip(img, 0.0, 1.0).astype(np.float32)


def _random_affine(tensor_chw: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply subtle random rotation (±5°) and translation (±5%) for static dataset."""
    img = tensor_chw[0]
    h, w = img.shape
    angle = rng.uniform(-5.0, 5.0)
    tx = rng.uniform(-0.05, 0.05) * w
    ty = rng.uniform(-0.05, 0.05) * h

    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    mat[0, 2] += tx
    mat[1, 2] += ty
    augmented = cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return augmented[np.newaxis, :, :].astype(np.float32)


class SignaturePairDataset(Dataset):
    """Static balanced signature pair dataset (preserved for `prepare_and_test.py`)."""

    def __init__(
        self,
        people_map: Dict[str, Dict[str, List[Path]]],
        pairs_per_person: int = 40,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.people_map = people_map
        self.augment = augment
        self.rng = random.Random(seed)
        self.pairs: List[Tuple[Path, Path, float]] = self._build_pairs(pairs_per_person)
        self._cache: Dict[Path, np.ndarray] = {}

    def _build_pairs(self, pairs_per_person: int) -> List[Tuple[Path, Path, float]]:
        pairs: List[Tuple[Path, Path, float]] = []
        person_ids = sorted(self.people_map.keys())
        max_per_side = max(1, pairs_per_person // 2)

        for pid in person_ids:
            genuine = self.people_map[pid]["genuine"]
            forged = self.people_map[pid]["forged"]

            pos_candidates = list(itertools.combinations(genuine, 2))
            self.rng.shuffle(pos_candidates)
            selected_pos = pos_candidates[:max_per_side]
            for p1, p2 in selected_pos:
                pairs.append((p1, p2, 1.0))

            target_neg = len(selected_pos)
            neg_pairs: List[Tuple[Path, Path, float]] = []
            if forged:
                forg_candidates = [(g, f) for g in genuine for f in forged]
                self.rng.shuffle(forg_candidates)
                for g, f in forg_candidates[:target_neg]:
                    neg_pairs.append((g, f, 0.0))

            other_pids = [op for op in person_ids if op != pid]
            while len(neg_pairs) < target_neg and other_pids:
                g = self.rng.choice(genuine)
                other_pid = self.rng.choice(other_pids)
                other_g = self.rng.choice(self.people_map[other_pid]["genuine"])
                neg_pairs.append((g, other_g, 0.0))

            pairs.extend(neg_pairs)

        self.rng.shuffle(pairs)
        return pairs

    def _load_tensor(self, path: Path) -> np.ndarray:
        if path not in self._cache:
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise IOError(f"Failed to read image: {path}")
            self._cache[path] = preprocess_for_model(raw, target_size=TARGET_SIZE)
        tensor_arr = self._cache[path]
        if self.augment:
            tensor_arr = _random_affine(tensor_arr, self.rng)
        return tensor_arr

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(
        self,
        index: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p1, p2, label = self.pairs[index]
        x1 = torch.from_numpy(self._load_tensor(p1))
        x2 = torch.from_numpy(self._load_tensor(p2))
        y = torch.tensor(label, dtype=torch.float32)
        return x1, x2, y


class OnTheFlySignaturePairDataset(Dataset):
    """Dynamic on-the-fly pair generator scaling to 1,000,000+ pairs in O(1) disk space.

    Mixes real images from `data/train/` (or `data/raw/`) with procedurally
    generated cursive Bezier signatures, applying heavy realistic augmentations
    to every single pair in memory without writing generated files to disk.
    """

    def __init__(
        self,
        real_people: Dict[str, Dict[str, List[Path]]],
        num_pairs: int = 50000,
        synthetic_ratio: float = 0.5,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.real_people = real_people
        self.person_ids = sorted(real_people.keys())
        self.num_pairs = int(num_pairs)
        self.augment = augment
        self.base_seed = int(seed)
        self.epoch = 0

        can_synth = build_person_template is not None and _sample_strokes is not None
        if not self.person_ids:
            if not can_synth:
                raise RuntimeError("No real images found and `generate_dataset.py` is unavailable.")
            self.synthetic_ratio = 1.0
        elif not can_synth:
            self.synthetic_ratio = 0.0
        else:
            self.synthetic_ratio = float(np.clip(synthetic_ratio, 0.0, 1.0))

        # Pre-cache preprocessed (150, 220) float32 arrays of real signatures so
        # CPU throughput stays fast while keeping RAM tiny (a few MB for 600 imgs).
        self._real_cache: Dict[Path, np.ndarray] = {}
        self._raw_cache_paths: List[Path] = []
        for pid in self.person_ids:
            for group in ("genuine", "forged"):
                for p in real_people[pid][group]:
                    self._raw_cache_paths.append(p)

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch seed so every epoch yields fresh, non-repeating pairs."""
        self.epoch = int(epoch)

    def _get_real_tensor(self, path: Path, rng: np.random.Generator) -> np.ndarray:
        if path not in self._real_cache:
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise IOError(f"Failed to read image: {path}")
            self._real_cache[path] = preprocess_for_model(raw, target_size=TARGET_SIZE)[0]
        arr = self._real_cache[path].copy()
        if self.augment:
            arr = augment_binary_tensor(arr, rng)
        return arr[np.newaxis, :, :]

    def _render_fast_synthetic(self, strokes: List[np.ndarray], thickness: int) -> np.ndarray:
        """Render strokes directly to a normalized (1, 150, 220) binary float32 tensor."""
        src_w, src_h = 420.0, 200.0
        canvas = np.zeros((TARGET_HEIGHT, TARGET_WIDTH), dtype=np.uint8)
        sx = (TARGET_WIDTH - 16) / src_w
        sy = (TARGET_HEIGHT - 16) / src_h
        scale = min(sx, sy)
        ox = (TARGET_WIDTH - src_w * scale) / 2.0
        oy = (TARGET_HEIGHT - src_h * scale) / 2.0

        t = max(1, int(round(thickness * 0.75)))
        for stroke in strokes:
            pts = np.empty_like(stroke, dtype=np.int32)
            pts[:, 0] = np.clip(np.round(stroke[:, 0] * scale + ox), 1, TARGET_WIDTH - 2)
            pts[:, 1] = np.clip(np.round(stroke[:, 1] * scale + oy), 1, TARGET_HEIGHT - 2)
            cv2.polylines(canvas, [pts], isClosed=False, color=255, thickness=t, lineType=cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0

    def _generate_synthetic_pair(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, float]:
        is_genuine = bool(rng.random() < 0.5)
        template = build_person_template(rng)
        strokes1, meta1 = _sample_strokes(template, rng, forged=False)
        img1 = self._render_fast_synthetic(strokes1, meta1["thickness"])

        if is_genuine:
            strokes2, meta2 = _sample_strokes(template, rng, forged=False)
            img2 = self._render_fast_synthetic(strokes2, meta2["thickness"])
            label = 1.0
        else:
            if rng.random() < 0.7:
                # Skilled forgery of same template
                strokes2, meta2 = _sample_strokes(template, rng, forged=True)
            else:
                # Random impostor writer
                other_tpl = build_person_template(rng)
                strokes2, meta2 = _sample_strokes(other_tpl, rng, forged=False)
            img2 = self._render_fast_synthetic(strokes2, meta2["thickness"])
            label = 0.0

        if self.augment:
            img1 = augment_binary_tensor(img1, rng)
            img2 = augment_binary_tensor(img2, rng)

        return img1[np.newaxis, :, :], img2[np.newaxis, :, :], label

    def _sample_real_pair(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, float]:
        pid = self.person_ids[int(rng.integers(0, len(self.person_ids)))]
        genuine = self.real_people[pid]["genuine"]
        forged = self.real_people[pid]["forged"]

        is_genuine = bool(rng.random() < 0.5)
        if is_genuine:
            i1 = int(rng.integers(0, len(genuine)))
            i2 = (i1 + int(rng.integers(1, len(genuine)))) % len(genuine)
            x1 = self._get_real_tensor(genuine[i1], rng)
            x2 = self._get_real_tensor(genuine[i2], rng)
            return x1, x2, 1.0

        g_path = genuine[int(rng.integers(0, len(genuine)))]
        x1 = self._get_real_tensor(g_path, rng)
        if forged and (len(self.person_ids) == 1 or rng.random() < 0.75):
            f_path = forged[int(rng.integers(0, len(forged)))]
            x2 = self._get_real_tensor(f_path, rng)
        else:
            other_pid = pid
            while other_pid == pid and len(self.person_ids) > 1:
                other_pid = self.person_ids[int(rng.integers(0, len(self.person_ids)))]
            other_g = self.real_people[other_pid]["genuine"]
            x2 = self._get_real_tensor(other_g[int(rng.integers(0, len(other_g)))], rng)
        return x1, x2, 0.0

    def __len__(self) -> int:
        return self.num_pairs

    def __getitem__(
        self,
        index: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pair_seed = (self.base_seed + self.epoch * 10_000_003 + int(index) * 97) & 0xFFFFFFFF
        rng = np.random.default_rng(pair_seed)

        if rng.random() < self.synthetic_ratio:
            x1, x2, label = self._generate_synthetic_pair(rng)
        else:
            x1, x2, label = self._sample_real_pair(rng)

        return (
            torch.from_numpy(x1),
            torch.from_numpy(x2),
            torch.tensor(label, dtype=torch.float32),
        )


def find_best_threshold(
    distances: np.ndarray,
    labels: np.ndarray,
) -> Tuple[float, float]:
    """Sweep Euclidean distance thresholds in [0.1, 1.5] to maximize accuracy."""
    if len(distances) == 0:
        return 0.65, 0.0

    best_thr = 0.65
    best_acc = -1.0
    for thr in np.linspace(0.10, 1.50, 141):
        preds = (distances <= thr).astype(np.float32)
        acc = float(np.mean(preds == labels))
        if acc > best_acc:
            best_acc = acc
            best_thr = float(thr)
    return round(best_thr, 4), round(best_acc, 4)


def _split_people(
    people_map: Dict[str, Dict[str, List[Path]]],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[Dict[str, Dict[str, List[Path]]], Dict[str, Dict[str, List[Path]]]]:
    """Split writers into train/val sets so no writer appears in both splits."""
    pids = sorted(people_map.keys())
    rng = random.Random(seed)
    rng.shuffle(pids)

    if len(pids) < 2:
        return people_map, people_map

    n_val = max(1, int(round(len(pids) * val_ratio)))
    val_pids = set(pids[:n_val])
    train_map = {k: v for k, v in people_map.items() if k not in val_pids}
    val_map = {k: v for k, v in people_map.items() if k in val_pids}
    return train_map, val_map


def evaluate(
    model: SiameseNetwork,
    loader: DataLoader,
    criterion: ContrastiveLoss,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Evaluate validation loss, optimal distance threshold, and accuracy."""
    model.eval()
    total_loss = 0.0
    all_dists: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    with torch.no_grad():
        for x1, x2, labels in loader:
            x1, x2, labels = x1.to(device), x2.to(device), labels.to(device)
            emb1, emb2 = model(x1, x2)
            loss = criterion(emb1, emb2, labels)
            total_loss += float(loss.item()) * x1.size(0)
            dists = model.compute_distance(emb1, emb2)
            all_dists.append(dists.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    n_samples = max(1, len(loader.dataset))
    avg_loss = total_loss / n_samples
    distances_arr = np.concatenate(all_dists) if all_dists else np.array([])
    labels_arr = np.concatenate(all_labels) if all_labels else np.array([])
    best_thr, best_acc = find_best_threshold(distances_arr, labels_arr)
    return avg_loss, best_thr, best_acc


def train(
    data_dir: Path,
    val_dir: Optional[Path],
    output_path: Path,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    margin: float = 1.0,
    embedding_dim: int = 128,
    pairs_per_person: int = 40,
    seed: int = 42,
    total_pairs: Optional[int] = None,
    val_pairs: int = 400,
    synthetic_ratio: float = 0.5,
    resume: bool = False,
    max_epochs_this_run: Optional[int] = None,
    resume_path: Optional[Path] = None,
) -> None:
    """Train the Siamese CNN using either static pairs or on-the-fly 1M generation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if resume_path is None:
        resume_path = output_path.parent / "siamese_resume.pt"

    real_people = discover_person_signatures(data_dir)
    if val_dir is not None and val_dir.is_dir():
        val_people = discover_person_signatures(val_dir)
        train_people = real_people
    elif real_people:
        train_people, val_people = _split_people(real_people, val_ratio=0.2, seed=seed)
    else:
        train_people, val_people = {}, {}

    use_on_the_fly = total_pairs is not None and total_pairs > 0

    if use_on_the_fly:
        pairs_per_epoch = max(batch_size, int(total_pairs) // max(1, epochs))
        print(
            f"On-the-fly mode ENABLED | target total pairs={total_pairs:,} "
            f"({pairs_per_epoch:,} pairs/epoch x {epochs} epochs) | "
            f"synthetic_ratio={synthetic_ratio:.2f} | disk writes=0"
        )
        print(f"Real train writers: {len(train_people)} | Real val writers: {len(val_people)}")

        train_ds: Dataset = OnTheFlySignaturePairDataset(
            real_people=train_people,
            num_pairs=pairs_per_epoch,
            synthetic_ratio=synthetic_ratio,
            augment=True,
            seed=seed,
        )
        val_ds: Dataset = OnTheFlySignaturePairDataset(
            real_people=val_people,
            num_pairs=max(64, val_pairs),
            synthetic_ratio=1.0 if not val_people else min(0.5, synthetic_ratio),
            augment=False,
            seed=seed + 999,
        )
    else:
        if not train_people:
            raise RuntimeError(
                f"No valid person folders with >=2 genuine signatures found in {data_dir}.\n"
                "Pass --pairs 50000 to enable on-the-fly synthetic training."
            )
        print(f"Train writers: {len(train_people)} | Val writers: {len(val_people)}")
        train_ds = SignaturePairDataset(
            train_people, pairs_per_person=pairs_per_person, augment=True, seed=seed
        )
        val_ds = SignaturePairDataset(
            val_people, pairs_per_person=pairs_per_person, augment=False, seed=seed + 1
        )
        print(f"Train pairs: {len(train_ds)} | Val pairs: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    model = SiameseNetwork(embedding_dim=embedding_dim).to(device)
    criterion = ContrastiveLoss(margin=margin)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    start_epoch = 1
    best_score = -1.0
    best_val_loss = float("inf")
    best_thr_saved = 0.65
    total_pairs_seen = 0

    if resume and resume_path.is_file():
        print(f"Resuming training from checkpoint: {resume_path}")
        state = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_score = float(state.get("best_score", -1.0))
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        best_thr_saved = float(state.get("best_threshold", 0.65))
        total_pairs_seen = int(state.get("total_pairs_seen", 0))
        print(
            f"  Resumed at Epoch {start_epoch}/{epochs} | "
            f"best_val_acc={best_score * 100:.2f}% | pairs_seen={total_pairs_seen:,}"
        )
    elif resume:
        print(f"No resume checkpoint found at {resume_path}; starting fresh.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    end_epoch = epochs
    if max_epochs_this_run is not None:
        end_epoch = min(epochs, start_epoch + max_epochs_this_run - 1)

    for epoch in range(start_epoch, end_epoch + 1):
        if isinstance(train_ds, OnTheFlySignaturePairDataset):
            train_ds.set_epoch(epoch)

        model.train()
        running_loss = 0.0
        epoch_pairs = 0
        t0 = time.perf_counter()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs}", leave=False)

        for x1, x2, labels in pbar:
            x1, x2, labels = x1.to(device), x2.to(device), labels.to(device)
            optimizer.zero_grad()
            emb1, emb2 = model(x1, x2)
            loss = criterion(emb1, emb2, labels)
            loss.backward()
            optimizer.step()

            bs = x1.size(0)
            running_loss += float(loss.item()) * bs
            epoch_pairs += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        elapsed = max(1e-6, time.perf_counter() - t0)
        total_pairs_seen += epoch_pairs
        pairs_per_sec = epoch_pairs / elapsed
        mem_mb = _get_process_memory_mb()

        train_loss = running_loss / max(1, epoch_pairs)
        val_loss, best_thr, val_acc = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc * 100:.2f}% | "
            f"best_thr={best_thr:.3f} | {pairs_per_sec:.1f} pairs/s | "
            f"RAM={mem_mb:.0f} MB | seen={total_pairs_seen:,}"
        )

        # Save clean inference weights whenever val improves (and always on epoch 1)
        is_better = (val_acc > best_score) or (
            abs(val_acc - best_score) < 1e-6 and val_loss < best_val_loss
        )
        if is_better or not output_path.is_file():
            best_score = max(best_score, val_acc) if not is_better else val_acc
            if is_better:
                best_val_loss = val_loss
                best_thr_saved = best_thr
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "embedding_dim": embedding_dim,
                "margin": margin,
                "best_threshold": best_thr_saved if is_better else best_thr,
                "val_accuracy": val_acc,
                "input_size": list(TARGET_SIZE),
                "total_pairs_seen": total_pairs_seen,
            }
            torch.save(checkpoint, output_path)
            print(f"  -> Saved inference weights to {output_path}")

        # Always save full resume checkpoint after every epoch
        resume_state = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "best_score": best_score,
            "best_val_loss": best_val_loss,
            "best_threshold": best_thr_saved,
            "total_pairs_seen": total_pairs_seen,
            "embedding_dim": embedding_dim,
            "margin": margin,
        }
        torch.save(resume_state, resume_path)

    print(
        f"Training session complete (through Epoch {end_epoch}/{epochs}). "
        f"Best val_acc={best_score * 100:.2f}% | "
        f"Pairs seen={total_pairs_seen:,} | Weights: {output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train custom PyTorch Siamese CNN signature verifier offline (supports up to 1M on-the-fly pairs)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/train"),
        help="Path to real/custom training dataset folder (default: data/train)",
    )
    parser.add_argument(
        "--val-dir",
        type=Path,
        default=None,
        help="Optional separate validation dataset folder (default: 80/20 writer split)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("backend/weights/siamese_sig.pth"),
        help="Output inference checkpoint path (default: backend/weights/siamese_sig.pth)",
    )
    parser.add_argument(
        "--pairs",
        type=int,
        default=50000,
        help="Total on-the-fly training pairs across all epochs (default: 50000; up to 1000000+)",
    )
    parser.add_argument(
        "--val-pairs",
        type=int,
        default=400,
        help="Validation pairs per epoch in on-the-fly mode (default: 400)",
    )
    parser.add_argument(
        "--synthetic-ratio",
        type=float,
        default=0.5,
        help="Fraction of on-the-fly pairs generated synthetically (0.0..1.0, default: 0.5)",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--pairs-per-person", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from `backend/weights/siamese_resume.pt` if present",
    )
    parser.add_argument(
        "--max-epochs-this-run",
        type=int,
        default=None,
        help="Optional cap on epochs to execute in this session before pausing cleanly",
    )
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        val_dir=args.val_dir,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        margin=args.margin,
        embedding_dim=args.embedding_dim,
        pairs_per_person=args.pairs_per_person,
        seed=args.seed,
        total_pairs=args.pairs,
        val_pairs=args.val_pairs,
        synthetic_ratio=args.synthetic_ratio,
        resume=args.resume,
        max_epochs_this_run=args.max_epochs_this_run,
    )


if __name__ == "__main__":
    main()
