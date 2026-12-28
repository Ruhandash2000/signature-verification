"""One preprocessing path for BOTH training and inference.
Needs opencv-contrib-python-headless (for cv2.ximgproc.thinning).
Do NOT feed this to the current siamese_sig.onnx: retrain first."""
import cv2
import numpy as np


def canonical(bgr, size=(150, 220), stroke=3):
    """Signature crop -> (h, w) uint8, ink=255, uniform stroke width. None if no ink."""
    # Red channel suppresses reddish guilloche; L keeps colored pens. Blend both.
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    g = cv2.addWeighted(L, 0.5, bgr[:, :, 2], 0.5, 0)
    s = 440 / g.shape[1]
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    g = cv2.bilateralFilter(g, 5, 25, 5)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    ink = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k)
    t, _ = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (ink > max(t, 18)).astype(np.uint8)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    good = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 25]
    if not good:
        return None
    mask = np.isin(lab, good).astype(np.uint8) * 255
    x, y, w, h = cv2.boundingRect(mask)
    mask = mask[y:y + h, x:x + w]

    H, W = size
    s = min((W - 12) / w, (H - 12) / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    small = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((H, W), np.uint8)
    ox, oy = (W - nw) // 2, (H - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = (small > 60) * 255
    skeleton = cv2.ximgproc.thinning(canvas)
    return cv2.dilate(skeleton, np.ones((stroke, stroke), np.uint8))
