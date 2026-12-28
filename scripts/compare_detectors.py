"""Compare the default detector against backend/locate.py in separate processes.

Usage:
    python scripts/compare_detectors.py <input_file> <output_dir>

Each detector runs in its own fresh Python subprocess so total process peak
memory (RSS) and elapsed run time are measured cleanly without cross-talk.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _get_peak_rss_mb() -> float:
    """Return total process peak working set / RSS in MiB."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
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
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            k32.K32GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            ok = k32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if ok:
            return counters.PeakWorkingSetSize / (1024.0 * 1024.0)
        return 0.0

    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _draw_boxes(
    preview_bgr,
    boxes: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    import cv2

    canvas = preview_bgr.copy()
    h, w = canvas.shape[:2]
    for idx, b in enumerate(boxes):
        nx0, ny0, nx1, ny1 = b["norm_bbox"]
        x0 = max(0, min(w - 1, int(round(nx0 * w))))
        y0 = max(0, min(h - 1, int(round(ny0 * h))))
        x1 = max(x0 + 1, min(w, int(round(nx1 * w))))
        y1 = max(y0 + 1, min(h, int(round(ny1 * h))))
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 180, 0), 3)
        label = f"#{idx + 1} ({b['conf']:.2f})"
        cv2.putText(
            canvas,
            label,
            (x0, max(18, y0 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 140, 0),
            2,
            cv2.LINE_AA,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _run_worker(mode: str, input_file: Path, output_dir: Path) -> None:
    import cv2

    from backend.detector import SignatureDetector
    from backend.locate import Source
    from backend.preprocess import decode_document_bytes, is_pdf_bytes

    data = input_file.read_bytes()
    pdf = is_pdf_bytes(data, filename=input_file.name)
    detector = SignatureDetector()

    t0 = time.perf_counter()
    if mode == "current":
        bgr = decode_document_bytes(data, filename=input_file.name, pdf_dpi=180)
        raw_cands = detector.detect_all(bgr, max_candidates=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ih, iw = bgr.shape[:2]
        boxes = [
            {
                "norm_bbox": [
                    round(c["bbox"][0] / float(max(1, iw)), 4),
                    round(c["bbox"][1] / float(max(1, ih)), 4),
                    round(c["bbox"][2] / float(max(1, iw)), 4),
                    round(c["bbox"][3] / float(max(1, ih)), 4),
                ],
                "conf": round(float(c.get("confidence", 0.0)), 4),
            }
            for c in raw_cands
            if not c.get("fallback_used", False)
        ]
        preview = bgr
    elif mode == "locate":
        raw_cands = detector.detect_all_from_bytes(data, is_pdf=pdf, max_candidates=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        boxes = [
            {
                "norm_bbox": c["norm_bbox"],
                "conf": round(float(c.get("confidence", 0.0)), 4),
            }
            for c in raw_cands
            if not c.get("fallback_used", False)
        ]
        with Source(data, pdf) as src:
            preview = src.render((0.0, 0.0, 1.0, 1.0), 1200)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    peak_mb = _get_peak_rss_mb()
    scale = 1200.0 / float(max(preview.shape[:2]))
    if scale < 1.0:
        preview = cv2.resize(
            preview,
            (
                max(1, int(round(preview.shape[1] * scale))),
                max(1, int(round(preview.shape[0] * scale))),
            ),
            interpolation=cv2.INTER_AREA,
        )

    out_path = output_dir / f"{input_file.stem}_{mode}_boxes.png"
    _draw_boxes(preview, boxes, out_path)

    print(
        json.dumps(
            {
                "mode": mode,
                "input": str(input_file),
                "found": len(boxes),
                "boxes": boxes,
                "elapsed_ms": round(elapsed_ms, 2),
                "peak_rss_mb": round(peak_mb, 2),
                "output_image": str(out_path),
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare current detector vs backend/locate.py")
    parser.add_argument("input_file", help="Path to an image or PDF document")
    parser.add_argument("output_dir", help="Directory where boxed visualizations will be saved")
    parser.add_argument("--worker", choices=["current", "locate"], help=argparse.SUPPRESS)
    args = parser.parse_args()

    input_file = Path(args.input_file).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not input_file.is_file():
        raise SystemExit(f"Input file not found: {input_file}")

    if args.worker:
        _run_worker(args.worker, input_file, output_dir)
        return

    print(f"Comparing detectors on: {input_file.name}")
    for mode in ("current", "locate"):
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(input_file), str(output_dir), "--worker", mode],
            capture_output=True,
            text=True,
            check=True,
        )
        summary_line = proc.stdout.strip().splitlines()[-1]
        info = json.loads(summary_line)
        confs = [b["conf"] for b in info["boxes"]]
        print(
            f"  [{mode:7s}] found={info['found']} confs={confs} "
            f"time={info['elapsed_ms']:.1f}ms peak_rss={info['peak_rss_mb']:.2f}MB "
            f"saved={info['output_image']}"
        )


if __name__ == "__main__":
    main()
