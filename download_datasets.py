"""Structured signature dataset downloader for Bengali, Hindi, and English.

Downloads real handwritten signature datasets directly from public mirrors
(no Kaggle credentials required) and organizes them neatly under:

  data/real_signatures/
  ├── bengali/
  │   └── bengali_001/
  │       ├── genuine/
  │       └── forged/
  ├── hindi/
  │   └── hindi_001/
  │       ├── genuine/
  │       └── forged/
  └── english/
      └── english_001/
          ├── genuine/
          └── forged/

Also preserves optional Kaggle (`kagglehub`) and direct `--url` modes.
Your existing `data/train/` and `backend/weights/siamese_resume.pt` remain
completely untouched so paused training can resume cleanly.

Usage:
  .\\.venv\\Scripts\\python.exe download_datasets.py --source public
  .\\.venv\\Scripts\\python.exe download_datasets.py --source kaggle --dataset all
  .\\.venv\\Scripts\\python.exe download_datasets.py --url https://example.com/sigs.zip
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

PUBLIC_BHSIG260_URL = "https://www.dropbox.com/s/s59wvm0uxxx4oag/BHSig260.zip?dl=1"
PUBLIC_CEDAR_URLS = (
    "https://github.com/nikostsagk/signature-verification/releases/download/cedar/cedar_dataset.zip",
)

KAGGLE_DATASETS: Dict[str, Dict[str, str]] = {
    "bhsig260": {
        "handle": "ishanikathuria/handwritten-signature-datasets",
        "label": "BHSig260 (Bengali & Hindi Signatures)",
    },
    "cedar": {
        "handle": "shreelakshmigp/cedardataset",
        "label": "CEDAR Handwritten Signature Dataset",
    },
}


def has_kaggle_credentials() -> bool:
    """Return True if Kaggle API credentials are available via env or kaggle.json."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return kaggle_json.is_file()


def print_kaggle_instructions() -> None:
    """Print clear setup instructions when Kaggle credentials are absent."""
    kaggle_dir = Path.home() / ".kaggle"
    print("=" * 72)
    print("Kaggle credentials not found — skipping Kaggle download.")
    print("=" * 72)
    print("\nTo optionally download via Kaggle API:")
    print("  1. Sign in at https://www.kaggle.com/ -> Settings -> API -> Create New Token")
    print(f"  2. Save `kaggle.json` to: {kaggle_dir / 'kaggle.json'}")
    print("     (Or set PowerShell env vars: $env:KAGGLE_USERNAME and $env:KAGGLE_KEY)")
    print("  3. Run: .\\.venv\\Scripts\\python.exe download_datasets.py --source kaggle")
    print("\nTip: Use `--source public` to download directly without Kaggle keys.")
    print("=" * 72)


def _download_file(url: str, dest: Path, label: str) -> bool:
    """Download a file from `url` to `dest` with simple progress reporting."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
    )
    print(f"Downloading {label} from:\n  {url}")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            chunk_size = 1024 * 256
            with open(dest, "wb") as fh:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if total > 0 and downloaded % (chunk_size * 20) < chunk_size:
                        pct = downloaded * 100.0 / total
                        print(
                            f"  ... {downloaded / (1024*1024):.1f} / {total / (1024*1024):.1f} MB ({pct:.0f}%)",
                            flush=True,
                        )
        print(f"  Saved {downloaded / (1024*1024):.2f} MB -> {dest}")
        return True
    except Exception as exc:
        print(f"  WARNING: Download failed for {label}: {exc}")
        return False


def _extract_zip(archive: Path, dest_dir: Path) -> bool:
    """Extract `archive` into `dest_dir` safely."""
    if not zipfile.is_zipfile(archive):
        print(f"  WARNING: Not a valid zip archive: {archive}")
        return False
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive.name} -> {dest_dir} ...")
    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(dest_dir)
    print("  Extraction complete.")
    return True


def _organize_bhsig260(extracted_dir: Path, out_root: Path) -> Dict[str, Tuple[int, int, int]]:
    """Organize BHSig260 Bengali & Hindi files into `out_root/{bengali,hindi}/<writer>/{genuine,forged}/`."""
    counts: Dict[str, Tuple[int, int, int]] = {}

    for lang in ("bengali", "hindi"):
        lang_out = out_root / lang
        lang_out.mkdir(parents=True, exist_ok=True)
        writers = set()
        genuine_n = 0
        forged_n = 0

        for path in sorted(extracted_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            rel_lower = str(path).lower()
            if lang == "bengali" and "bengali" not in rel_lower and not path.name.upper().startswith("B-"):
                continue
            if lang == "hindi" and "hindi" not in rel_lower and not path.name.upper().startswith("H-"):
                continue

            stem = path.stem.upper()
            # Standard BHSig260 naming: B-S-1-G-01.tif or H-S-1-F-01.tif
            m = re.match(r"^[BH]-S-(\d+)-([GF])-(\d+)", stem)
            if m:
                wid = f"{lang}_{int(m.group(1)):03d}"
                label = "genuine" if m.group(2) == "G" else "forged"
            else:
                # Fallback based on parent directory / token
                wid = f"{lang}_{path.parent.name}"
                if any(tok in stem for tok in ("-G-", "_G_", "GENUINE", "REAL", "ORIG")):
                    label = "genuine"
                elif any(tok in stem for tok in ("-F-", "_F_", "FORG", "FAKE")):
                    label = "forged"
                else:
                    continue

            dest_dir = lang_out / wid / label
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / path.name
            if not dest_file.exists():
                shutil.copy2(path, dest_file)

            writers.add(wid)
            if label == "genuine":
                genuine_n += 1
            else:
                forged_n += 1

        counts[lang] = (len(writers), genuine_n, forged_n)

    return counts


def _organize_cedar(extracted_dir: Path, out_root: Path) -> Tuple[int, int, int]:
    """Organize CEDAR English files into `out_root/english/english_<id>/{genuine,forged}/`."""
    lang_out = out_root / "english"
    lang_out.mkdir(parents=True, exist_ok=True)

    writers = set()
    genuine_n = 0
    forged_n = 0

    for path in sorted(extracted_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        stem_lower = path.stem.lower()
        parent_lower = path.parent.name.lower()

        m_orig = re.match(r"^original_(\d+)_(\d+)", stem_lower)
        m_forg = re.match(r"^forgeries?_(\d+)_(\d+)", stem_lower)

        if m_orig:
            wid = f"english_{int(m_orig.group(1)):03d}"
            label = "genuine"
        elif m_forg:
            wid = f"english_{int(m_forg.group(1)):03d}"
            label = "forged"
        elif "full_org" in parent_lower or parent_lower in ("genuine", "original", "orig"):
            nums = re.findall(r"\d+", stem_lower)
            if not nums:
                continue
            wid = f"english_{int(nums[0]):03d}"
            label = "genuine"
        elif "full_forg" in parent_lower or parent_lower in ("forged", "forgeries", "forg"):
            nums = re.findall(r"\d+", stem_lower)
            if not nums:
                continue
            wid = f"english_{int(nums[0]):03d}"
            label = "forged"
        else:
            continue

        dest_dir = lang_out / wid / label
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / path.name
        if not dest_file.exists():
            shutil.copy2(path, dest_file)

        writers.add(wid)
        if label == "genuine":
            genuine_n += 1
        else:
            forged_n += 1

    return len(writers), genuine_n, forged_n


def download_public_datasets(raw_dir: Path, out_root: Path) -> Dict[str, Tuple[int, int, int]]:
    """Download BHSig260 (Bengali/Hindi) and CEDAR (English) from public mirrors."""
    summary: Dict[str, Tuple[int, int, int]] = {}
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. BHSig260 (Bengali + Hindi)
    print("\n" + "=" * 72)
    print("[1/2] BHSig260 — Real Bengali & Hindi Signatures")
    print("=" * 72)
    bhsig_zip = raw_dir / "BHSig260.zip"
    bhsig_ext = raw_dir / "BHSig260_extracted"
    if not bhsig_zip.is_file() or not zipfile.is_zipfile(bhsig_zip):
        _download_file(PUBLIC_BHSIG260_URL, bhsig_zip, "BHSig260.zip")
    else:
        print(f"Using cached archive: {bhsig_zip}")

    if bhsig_zip.is_file() and _extract_zip(bhsig_zip, bhsig_ext):
        bh_counts = _organize_bhsig260(bhsig_ext, out_root)
        summary.update(bh_counts)
    else:
        summary["bengali"] = (0, 0, 0)
        summary["hindi"] = (0, 0, 0)

    # 2. CEDAR (English)
    print("\n" + "=" * 72)
    print("[2/2] CEDAR — Real English Signatures")
    print("=" * 72)
    eng_counts = (0, 0, 0)
    for idx, url in enumerate(PUBLIC_CEDAR_URLS, start=1):
        cedar_zip = raw_dir / f"cedar_mirror_{idx}.zip"
        cedar_ext = raw_dir / f"cedar_mirror_{idx}_extracted"
        if not cedar_zip.is_file() or not zipfile.is_zipfile(cedar_zip):
            ok = _download_file(url, cedar_zip, f"CEDAR mirror #{idx}")
            if not ok:
                continue
        else:
            print(f"Using cached archive: {cedar_zip}")

        if _extract_zip(cedar_zip, cedar_ext):
            eng_counts = _organize_cedar(cedar_ext, out_root)
            if eng_counts[0] > 0:
                print(
                    f"  Found English CEDAR images in mirror #{idx}: "
                    f"{eng_counts[0]} writers, {eng_counts[1]} genuine, {eng_counts[2]} forged."
                )
                break
            else:
                print(f"  Mirror #{idx} did not contain CEDAR signature PNGs; trying next mirror...")
    summary["english"] = eng_counts

    return summary


def download_from_url(url: str, raw_dir: Path) -> bool:
    """Download a direct .zip archive using `requests` and extract to `raw_dir`."""
    try:
        import requests
    except ImportError:
        print("ERROR: `requests` is not installed. Run: .\\.venv\\Scripts\\pip.exe install requests")
        return False

    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_dir / "downloaded_dataset.zip"

    print(f"Downloading archive from {url} ...")
    try:
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            downloaded = 0
            with open(archive_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
                        downloaded += len(chunk)
            print(f"  Downloaded {downloaded / (1024 * 1024):.2f} MB")
    except Exception as exc:
        print(f"WARNING: Direct URL download failed: {exc}")
        return False

    if zipfile.is_zipfile(archive_path):
        extract_dir = raw_dir / "url_extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_dir)
        print(f"Extracted zip into {extract_dir}")
    return True


def _copy_cache_to_raw(src_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if any(dest_dir.iterdir()):
        return
    if src_path.is_dir():
        shutil.copytree(src_path, dest_dir, dirs_exist_ok=True)
        print(f"  Copied dataset files to: {dest_dir}")


def download_kaggle_datasets(selected: List[str], raw_dir: Path) -> None:
    try:
        import kagglehub
    except ImportError:
        print("`kagglehub` is not installed. Run: .\\.venv\\Scripts\\pip.exe install kagglehub")
        return

    raw_dir.mkdir(parents=True, exist_ok=True)
    for key in selected:
        info = KAGGLE_DATASETS[key]
        print(f"\nDownloading {info['label']} ({info['handle']}) ...")
        try:
            cache_path = Path(kagglehub.dataset_download(info["handle"]))
            _copy_cache_to_raw(cache_path, raw_dir / key)
        except Exception as exc:
            print(f"  WARNING: Could not download {key}: {exc}")


def print_summary(summary: Dict[str, Tuple[int, int, int]], out_root: Path) -> None:
    print("\n" + "=" * 72)
    print(f"Structured Real Signature Summary -> {out_root}")
    print("=" * 72)
    print(f"  {'Language':<12} | {'Writers':>8} | {'Genuine':>8} | {'Forged':>8} | {'Total':>8}")
    print("  " + "-" * 58)
    tw = tg = tf = 0
    for lang in ("english", "bengali", "hindi"):
        w, g, f = summary.get(lang, (0, 0, 0))
        tw += w
        tg += g
        tf += f
        print(f"  {lang.capitalize():<12} | {w:>8} | {g:>8} | {f:>8} | {g + f:>8}")
    print("  " + "-" * 58)
    print(f"  {'TOTAL':<12} | {tw:>8} | {tg:>8} | {tf:>8} | {tg + tf:>8}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and organize English, Bengali, and Hindi signature datasets."
    )
    parser.add_argument(
        "--source",
        choices=("public", "kaggle", "auto"),
        default="public",
        help="Download source (default: public — no Kaggle key needed)",
    )
    parser.add_argument(
        "--dataset",
        choices=("bhsig260", "cedar", "all"),
        default="all",
        help="Dataset selection for Kaggle source (default: all)",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Temporary raw archive directory (default: data/raw)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/real_signatures"),
        help="Structured output directory (default: data/real_signatures)",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Optional direct HTTP(S) .zip dataset URL",
    )
    args = parser.parse_args()

    if args.url:
        download_from_url(args.url, args.raw_dir)
        sys.exit(0)

    if args.source == "kaggle":
        if not has_kaggle_credentials():
            print_kaggle_instructions()
            sys.exit(0)
        selected = list(KAGGLE_DATASETS.keys()) if args.dataset == "all" else [args.dataset]
        download_kaggle_datasets(selected, args.raw_dir)
        sys.exit(0)

    if args.source == "auto" and has_kaggle_credentials():
        selected = list(KAGGLE_DATASETS.keys()) if args.dataset == "all" else [args.dataset]
        download_kaggle_datasets(selected, args.raw_dir)
        sys.exit(0)

    summary = download_public_datasets(args.raw_dir, args.output_dir)
    print_summary(summary, args.output_dir)


if __name__ == "__main__":
    main()
