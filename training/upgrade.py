"""Pieces to add to train_verifier.py (training only, PyTorch)."""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

rng = np.random.default_rng()


def degrade_as_id_card(bgr):
    """Clean paper signature -> small, faint, guilloche-backed card print.
    Apply BEFORE ink.canonical()."""
    h, w = bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.full((h, w, 3), 225, np.float32)
    for _ in range(3):
        f, p = rng.uniform(0.08, 0.3), rng.uniform(0, 6.28)
        wave = np.sin(f * yy + 6 * np.sin(f * 0.3 * xx + p)) > 0.85
        bg[wave] = rng.uniform(150, 215, 3)
    alpha = (255 - bgr.astype(np.float32)) / 255 * rng.uniform(0.55, 1.0)
    out = (bg * (1 - alpha)).astype(np.uint8)
    nw = int(rng.integers(70, 180))
    out = cv2.resize(out, (nw, max(16, int(h * nw / w))), interpolation=cv2.INTER_AREA)
    out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.2, 1.0))
    q = int(rng.integers(35, 85))
    out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)


class Embedder(nn.Module):
    """Input: (N, 1, 150, 220) in [0, 1]."""

    def __init__(self, dim=128):
        super().__init__()
        m = torchvision.models.mobilenet_v3_large(weights="IMAGENET1K_V2")
        old = m.features[0][0]
        conv = nn.Conv2d(1, old.out_channels, 3, 2, 1, bias=False)
        conv.weight.data = old.weight.data.sum(1, keepdim=True)
        m.features[0][0] = conv
        self.features = m.features
        self.head = nn.Sequential(nn.Linear(960, dim), nn.BatchNorm1d(dim))

    def forward(self, x):
        x = self.features(x).mean((2, 3))
        return F.normalize(self.head(x), dim=1)


class ArcFaceWithForgeries(nn.Module):
    """ArcFace on writer IDs + triplet term against skilled forgeries."""

    def __init__(self, n_writers, dim=128, s=30.0, m=0.3):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_writers, dim))
        self.s, self.m = s, m

    def forward(self, anchor, positive, forgery, writer):
        emb = torch.cat([anchor, positive])
        y = torch.cat([writer, writer])
        cos = (emb @ F.normalize(self.W, dim=1).T).clamp(-1 + 1e-7, 1 - 1e-7)
        margin = F.one_hot(y, cos.shape[1]) * self.m
        arc = F.cross_entropy(self.s * torch.cos(torch.acos(cos) + margin), y)
        hard = F.relu((anchor * forgery).sum(1) - (anchor * positive).sum(1) + 0.2)
        return arc + hard.mean()


def calibrate(cos, same, far=0.01, frr=0.02):
    """Fit on CROSS-DOMAIN pairs of writers unused in training. same: 1 genuine, 0 not."""
    cos, same = np.asarray(cos, float), np.asarray(same, int)
    lr = LogisticRegression(C=1e6, class_weight="balanced").fit(cos[:, None], same)
    fpr, tpr, _ = roc_curve(same, cos)
    i = np.argmin(np.abs(fpr - (1 - tpr)))
    t_match = float(np.quantile(cos[same == 0], 1 - far))
    return {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0]),
            "t_match": t_match,
            "t_mismatch": float(np.quantile(cos[same == 1], frr)),
            "eer": float((fpr[i] + 1 - tpr[i]) / 2),
            "frr_at_far": float((cos[same == 1] < t_match).mean())}
