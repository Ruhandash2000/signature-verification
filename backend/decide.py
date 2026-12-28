import math

import numpy as np


def decide(emb_a, emb_b, cal, ambiguous=False, low_res=False):
    """cal = calibration.json from training/upgrade.py, fitted for THIS model."""
    cos = float(np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b)))
    z = cal["a"] * cos + cal["b"]
    confidence = 100 / (1 + math.exp(-max(-30.0, min(30.0, z))))
    if ambiguous or low_res:
        status = "MANUAL REVIEW"
    elif cos >= cal["t_match"]:
        status = "MATCHED"
    elif cos < min(cal["t_mismatch"], cal["t_match"]):
        status = "MISMATCHED"
    else:
        status = "MANUAL REVIEW"
    return {"status": status, "confidence": round(confidence, 1), "cosine": round(cos, 4)}
