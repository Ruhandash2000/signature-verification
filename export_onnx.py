"""Export trained PyTorch Siamese CNN weights to lightweight ONNX format.

Produces:
  - backend/weights/siamese_sig.onnx       (self-contained single ONNX graph)
  - backend/weights/siamese_sig_onnx.json  (threshold, margin, embedding_dim metadata)

Running ONNX Runtime in production uses ~120 MB RAM instead of full PyTorch
so the exact same Custom Siamese CNN runs smoothly on free tiers (e.g. Render).

Usage:
  .\\.venv\\Scripts\\python.exe export_onnx.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from backend.model import SiameseNetwork
from backend.preprocess import TARGET_HEIGHT, TARGET_WIDTH


def export_siamese_to_onnx(
    weights_path: Path,
    onnx_path: Path,
    meta_path: Path,
) -> None:
    if not weights_path.is_file():
        raise FileNotFoundError(f"PyTorch weights not found: {weights_path}")

    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    embedding_dim = int(checkpoint.get("embedding_dim", 128))
    best_threshold = float(checkpoint.get("best_threshold", 0.65))
    margin = float(checkpoint.get("margin", 1.0))
    val_accuracy = float(checkpoint.get("val_accuracy", 0.0))

    model = SiameseNetwork(embedding_dim=embedding_dim)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Export single-branch encoder (shared weights for reference & query).
    # Replace AdaptiveAvgPool2d((4, 6)) with exact equivalent slice-mean pooling
    # on fixed (18, 27) feature maps so ONNX opset 17 exports cleanly.
    def _exact_adaptive_pool_4x6(x: torch.Tensor) -> torch.Tensor:
        h_in, w_in = x.shape[2], x.shape[3]
        h_out, w_out = 4, 6
        rows = []
        for i in range(h_out):
            hs = (i * h_in) // h_out
            he = ((i + 1) * h_in + h_out - 1) // h_out
            cols = []
            for j in range(w_out):
                ws = (j * w_in) // w_out
                we = ((j + 1) * w_in + w_out - 1) // w_out
                cols.append(x[:, :, hs:he, ws:we].mean(dim=(2, 3), keepdim=True))
            rows.append(torch.cat(cols, dim=3))
        return torch.cat(rows, dim=2)

    class EncoderWrapper(torch.nn.Module):
        def __init__(self, net: SiameseNetwork) -> None:
            super().__init__()
            self.conv_body = torch.nn.Sequential(*list(net.features.children())[:-1])
            self.projection = net.projection

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.conv_body(x)
            pooled = _exact_adaptive_pool_4x6(feat)
            emb = self.projection(pooled)
            return torch.nn.functional.normalize(emb, p=2, dim=1)

    wrapper = EncoderWrapper(model).eval()
    dummy = torch.randn(1, 1, TARGET_HEIGHT, TARGET_WIDTH, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["signature"],
        output_names=["embedding"],
        dynamic_axes={"signature": {0: "batch"}, "embedding": {0: "batch"}},
    )
    try:
        # Prefer legacy single-file exporter so no external .data sidecar is written
        torch.onnx.export(wrapper, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(onnx_path), **export_kwargs)

    metadata = {
        "embedding_dim": embedding_dim,
        "best_threshold": best_threshold,
        "margin": margin,
        "val_accuracy": val_accuracy,
        "input_size": [TARGET_HEIGHT, TARGET_WIDTH],
        "source_checkpoint": weights_path.name,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"Exported ONNX model: {onnx_path} ({size_mb:.2f} MB)")
    print(f"Saved metadata     : {meta_path}")
    print(f"  threshold={best_threshold:.4f} | val_acc={val_accuracy * 100:.2f}% | embedding_dim={embedding_dim}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Siamese CNN weights to ONNX.")
    parser.add_argument("--weights", type=Path, default=Path("backend/weights/siamese_sig.pth"))
    parser.add_argument("--onnx", type=Path, default=Path("backend/weights/siamese_sig.onnx"))
    parser.add_argument("--meta", type=Path, default=Path("backend/weights/siamese_sig_onnx.json"))
    args = parser.parse_args()

    export_siamese_to_onnx(args.weights, args.onnx, args.meta)


if __name__ == "__main__":
    main()
