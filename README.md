# Signature Detection & Verification (Offline Self-Hosted MVP)

A fully local, offline-capable web application for detecting, normalizing, and verifying handwritten signatures between two documents (for example, an **ID Card / Reference Document** and an **Application / Notebook Page**). No external AI APIs or cloud services are used.

## Folder Structure

```text
Signature test/
├── backend/
│   ├── __init__.py
│   ├── app.py               # FastAPI server serving API endpoints and static frontend
│   ├── preprocess.py        # OpenCV cleanup (grayscale, illumination norm, line removal, deskew, 150x220 resize)
│   ├── detector.py          # Signature detection & cropping (custom YOLOv8 .pt + OpenCV contour fallback)
│   ├── model.py             # Custom PyTorch Siamese CNN architecture + Contrastive Loss
│   ├── train_verifier.py    # Offline training script -> saves backend/weights/siamese_sig.pth
│   ├── verify.py            # End-to-end verification pipeline (Siamese CNN + OpenCV SSIM/ORB fallback)
│   └── weights/             # Store trained yolo_sig.pt (optional) and siamese_sig.pth here
├── frontend/
│   ├── index.html           # Minimalist corporate verification UI (100% offline, no CDNs)
│   ├── style.css
│   └── script.js
├── data/                    # Training datasets (BHSig260, CEDAR, or custom photos)
├── requirements.txt
└── README.md
```

## 1. Installation

> **Python note:** Python **3.10–3.12** is recommended for the smoothest prebuilt wheel compatibility with `torch`, `torchvision`, and `ultralytics`.

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Run Immediately (MVP Baseline Mode)

Before training custom weights, you can launch the server right away. When `backend/weights/siamese_sig.pth` is missing, the app automatically runs in **MVP Baseline Mode** using OpenCV SSIM, ORB feature matching, and soft ink-overlap scoring, clearly indicated by the status badge in the header.

```powershell
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

Open your browser at `http://127.0.0.1:8000`.

## 3. Prepare a Signature Dataset

`backend/train_verifier.py` supports both common folder layouts under `data/train/`:

### Option A — Flat Person Folders (Custom Photos)
```text
data/train/
├── person_01/
│   ├── real_1.png
│   ├── real_2.png
│   ├── forged_1.png
│   └── forged_2.png
└── person_02/
    ├── genuine_1.png
    ├── genuine_2.png
    └── fake_1.png
```

### Option B — Nested Subfolders (BHSig260 / CEDAR style)
```text
data/train/
├── person_01/
│   ├── genuine/
│   │   ├── sig_1.png
│   │   └── sig_2.png
│   └── forged/
│       └── sig_f1.png
```

Filename tokens recognized automatically:
- **Genuine:** `real`, `genuine`, `orig`, `-g-`, `_g_`
- **Forged:** `forged`, `forg`, `fake`, `-f-`, `_f_`

> **Switching from synthetic to real datasets (`BHSig260` / `CEDAR`):** To train on real signatures later, simply replace or clear `data/train/`, drop your `BHSig260` or `CEDAR` writer folders into `data/train/`, and re-run the exact same `backend.train_verifier` command below to overwrite `backend/weights/siamese_sig.pth`.

## 4. Train the Custom Siamese CNN Locally

Run offline training (uses GPU automatically if CUDA is available, otherwise CPU):

```powershell
python -m backend.train_verifier `
  --data-dir data/train `
  --epochs 25 `
  --batch-size 16 `
  --lr 0.001 `
  --margin 1.0 `
  --pairs-per-person 40 `
  --output backend/weights/siamese_sig.pth
```

If you have a separate validation folder, pass `--val-dir data/val`. Otherwise, the script automatically performs an **80/20 writer-level split** (no writer appears in both train and validation).

Once `backend/weights/siamese_sig.pth` exists, restart `uvicorn` and the header badge switches to **Custom Siamese CNN Active**.

## 5. Optional: Custom YOLOv8 Signature Detector

To upgrade from the OpenCV contour-based detector to a custom YOLOv8 model, place your trained weights at:

- `backend/weights/yolo_sig.pt` (or `backend/weights/best.pt`)

Restart the server and `detector.py` will automatically load the YOLOv8 model, falling back to OpenCV if a document yields zero YOLO detections.

## 6. API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Serves the offline verification web UI |
| `GET` | `/api/health` | Basic liveness check (`{"status": "ok"}`) |
| `GET` | `/api/status` | Returns active badge, verifier mode, detector mode, and weights status |
| `POST` | `/api/verify` | Accepts `reference_image` and `query_image` multipart uploads; returns bounding boxes, base64 raw crops, base64 cleaned binary images (`150×220`), Euclidean distance, calibrated similarity %, processing time (ms), and verdict |

### Verdict Thresholds
- **≥ 75.0%** → `MATCHED`
- **50.0% – 74.9%** → `MANUAL REVIEW`
- **< 50.0%** → `MISMATCHED`
