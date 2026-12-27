r"""Dataset validation and 5-epoch dry-run helper for Signature Verification.

Checks `data/` (or `data/train/`) for:
  1. Valid person/writer folder structure and genuine/forged naming.
  2. Corrupted, empty, or unreadable image files.
  3. Runs a 5-epoch dry run of `backend.train_verifier` to verify tensor shapes,
     CPU/CUDA execution, and checkpoint saving to `backend/weights/siamese_sig.pth`.
  4. Verifies `SignatureVerifier` loads the checkpoint and switches to
     "Custom Siamese CNN Active".

Usage:
  .\.venv\Scripts\python.exe prepare_and_test.py
  .\.venv\Scripts\python.exe prepare_and_test.py --data-dir data/train
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import torch

from backend.model import ContrastiveLoss, SiameseNetwork
from backend.preprocess import TARGET_HEIGHT, TARGET_WIDTH
from backend.train_verifier import (
    IMAGE_EXTENSIONS,
    _classify_file,
    discover_person_signatures,
    train,
)
from backend.verify import SignatureVerifier

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS_PATH = ROOT_DIR / "backend" / "weights" / "siamese_sig.pth"


def resolve_data_dir(requested: Path | None) -> Path:
    """Resolve dataset root: prefer explicit arg, else `data/train`, else `data`."""
    if requested is not None:
        return requested
    train_dir = ROOT_DIR / "data" / "train"
    data_dir = ROOT_DIR / "data"
    if train_dir.is_dir() and any(p.is_dir() for p in train_dir.iterdir()):
        return train_dir
    return data_dir


def inspect_dataset(data_dir: Path) -> Tuple[bool, Dict[str, List[Path]]]:
    """Validate folder layout, naming conventions, and OpenCV image readability."""
    print("=" * 72)
    print(f"[1/3] Inspecting dataset directory: {data_dir}")
    print("=" * 72)

    issues: Dict[str, List[Path]] = {
        "corrupted": [],
        "unclassified": [],
    }

    if not data_dir.is_dir():
        print(f"ERROR: Directory does not exist: {data_dir}")
        return False, issues

    person_dirs = sorted(
        p for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not person_dirs:
        print("ERROR: No writer/person subfolders found inside this directory.")
        print("\nExpected one of these layouts:")
        print("  Option A (flat person folders):")
        print("    data/train/person_01/real_1.png")
        print("    data/train/person_01/real_2.png")
        print("    data/train/person_01/forged_1.png")
        print("  Option B (nested genuine/forged folders):")
        print("    data/train/person_01/genuine/sig_1.png")
        print("    data/train/person_01/forged/sig_f1.png")
        return False, issues

    total_images = 0
    total_genuine = 0
    total_forged = 0
    valid_people = 0

    for pdir in person_dirs:
        p_genuine = 0
        p_forged = 0
        p_unclassified = 0
        p_corrupted = 0

        for file_path in sorted(pdir.rglob("*")):
            if not file_path.is_file() or file_path.name == ".gitkeep":
                continue
            if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            total_images += 1
            img = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
            if img is None or img.size == 0:
                p_corrupted += 1
                issues["corrupted"].append(file_path)
                continue

            label = _classify_file(file_path)
            if label == "genuine":
                p_genuine += 1
                total_genuine += 1
            elif label == "forged":
                p_forged += 1
                total_forged += 1
            else:
                p_unclassified += 1
                issues["unclassified"].append(file_path)

        status = "OK"
        if p_genuine < 2:
            status = "WARN (<2 genuine; will be skipped)"
        elif p_forged == 0:
            status = "OK (no forgeries; will use cross-person negatives)"
            valid_people += 1
        else:
            valid_people += 1

        print(
            f"  - {pdir.name:<20} | genuine={p_genuine:<3} | forged={p_forged:<3} | "
            f"unclassified={p_unclassified:<2} | corrupted={p_corrupted:<2} | {status}"
        )

    print("-" * 72)
    print(
        f"Summary: {len(person_dirs)} folders | {total_images} images | "
        f"{total_genuine} genuine | {total_forged} forged | "
        f"{len(issues['unclassified'])} unclassified | {len(issues['corrupted'])} corrupted"
    )

    if issues["corrupted"]:
        print("\nCorrupted / unreadable images found:")
        for bad in issues["corrupted"][:20]:
            print(f"  [CORRUPTED] {bad}")
        if len(issues["corrupted"]) > 20:
            print(f"  ... and {len(issues['corrupted']) - 20} more.")

    if issues["unclassified"]:
        print("\nUnclassified images (rename with 'real'/'genuine' or 'forged'/'fake', or place in genuine/ & forged/ subfolders):")
        for unk in issues["unclassified"][:20]:
            print(f"  [UNCLASSIFIED] {unk}")
        if len(issues["unclassified"]) > 20:
            print(f"  ... and {len(issues['unclassified']) - 20} more.")

    if valid_people == 0:
        print("\nERROR: Need at least 1 person folder with >= 2 genuine signatures to form pairs.")
        return False, issues

    discovered = discover_person_signatures(data_dir)
    if not discovered:
        print("\nERROR: `discover_person_signatures()` found no usable writers.")
        return False, issues

    return len(issues["corrupted"]) == 0, issues


def run_tensor_smoke_check() -> torch.device:
    """Verify SiameseNetwork forward pass and ContrastiveLoss on active device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 72)
    print(f"[2/3] Running tensor-shape & device smoke check (device={device})")
    print("=" * 72)

    model = SiameseNetwork(embedding_dim=128).to(device)
    criterion = ContrastiveLoss(margin=1.0)
    x1 = torch.randn(2, 1, TARGET_HEIGHT, TARGET_WIDTH, device=device)
    x2 = torch.randn(2, 1, TARGET_HEIGHT, TARGET_WIDTH, device=device)
    y = torch.tensor([1.0, 0.0], device=device)

    emb1, emb2 = model(x1, x2)
    loss = criterion(emb1, emb2, y)
    loss.backward()

    print(
        f"  Smoke check PASSED | input={tuple(x1.shape)} -> "
        f"embedding={tuple(emb1.shape)} | loss={loss.item():.4f}"
    )
    return device


def run_dry_run_training(data_dir: Path, output_path: Path, epochs: int = 5) -> None:
    """Run a quick 5-epoch training pass and verify SignatureVerifier switches modes."""
    print(f"\nStarting {epochs}-epoch dry run -> {output_path}\n")
    train(
        data_dir=data_dir,
        val_dir=None,
        output_path=output_path,
        epochs=epochs,
        batch_size=8,
        lr=1e-3,
        margin=1.0,
        embedding_dim=128,
        pairs_per_person=20,
        seed=42,
    )

    print("\n" + "=" * 72)
    print("[3/3] Verifying saved checkpoint with SignatureVerifier")
    print("=" * 72)
    verifier = SignatureVerifier(siamese_weights=output_path)
    status = verifier.get_status()
    print(f"  Status Badge  : {status['status_badge']}")
    print(f"  Verifier Mode : {status['verifier_mode']}")
    print(f"  Detector Mode : {status['detector_mode']}")
    print(f"  Threshold     : {status['threshold']}")

    if status["verifier_mode"] != "siamese_cnn":
        raise RuntimeError(
            f"Checkpoint saved but SignatureVerifier stayed in fallback mode: {status['load_error']}"
        )

    print("\nDry run succeeded! Next, run full training with PowerShell:")
    print(
        f'  .\\.venv\\Scripts\\python.exe -m backend.train_verifier --data-dir "{data_dir}" '
        f'--epochs 30 --batch-size 16 --pairs-per-person 60 --output backend/weights/siamese_sig.pth'
    )
    print("\nThen start the web server and verify the active badge:")
    print("  .\\.venv\\Scripts\\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate signature dataset and run a 5-epoch Siamese CNN dry run."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Dataset directory (auto-detects data/train or data/ if omitted)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Dry-run epochs (default: 5)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_WEIGHTS_PATH,
        help="Where to save dry-run weights (default: backend/weights/siamese_sig.pth)",
    )
    parser.add_argument(
        "--ignore-corrupted",
        action="store_true",
        help="Proceed with dry run even if corrupted images were detected.",
    )
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    ok, issues = inspect_dataset(data_dir)
    if not ok:
        if issues["corrupted"] and args.ignore_corrupted:
            print("\nWARNING: Continuing despite corrupted files (--ignore-corrupted).")
        else:
            print("\nAborting dry run until dataset issues above are resolved.")
            sys.exit(1)

    run_tensor_smoke_check()
    run_dry_run_training(data_dir=data_dir, output_path=args.output, epochs=args.epochs)


if __name__ == "__main__":
    main()
