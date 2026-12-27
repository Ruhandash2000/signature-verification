"""Generate a realistic synthetic handwritten signature dataset for offline training.

Creates 25 simulated writers (`person_01` .. `person_25`) inside `data/train/`:
  - 12 genuine variations (`real_01.png` .. `real_12.png`)
  - 12 forged variations  (`forged_01.png` .. `forged_12.png`)

Each writer has a distinct multi-segment cursive Bezier template (initial loop,
connected body loops, optional trailing flourish/underline). Genuine samples
apply natural human variation (small control-point drift, rotation, scale,
pen thickness, and ink shade). Forged samples introduce altered curves,
missing/extra loops, distorted slant, or hesitant hand tremor.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

CANVAS_W = 420
CANVAS_H = 200


def eval_cubic_bezier(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    steps: int = 24,
) -> np.ndarray:
    """Sample `steps` points along a cubic Bezier curve."""
    t = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, None]
    omt = 1.0 - t
    pts = (
        (omt**3) * p0
        + 3.0 * (omt**2) * t * p1
        + 3.0 * omt * (t**2) * p2
        + (t**3) * p3
    )
    return pts


def build_person_template(rng: np.random.Generator) -> dict:
    """Create a unique cursive signature template for one simulated writer."""
    n_segments = int(rng.integers(5, 9))
    base_y = float(rng.uniform(0.48, 0.62)) * CANVAS_H
    start_x = float(rng.uniform(0.10, 0.18)) * CANVAS_W
    end_x = float(rng.uniform(0.78, 0.90)) * CANVAS_W
    xs = np.linspace(start_x, end_x, n_segments + 1)

    # Anchor points along the signature body
    anchors: List[np.ndarray] = []
    for i, x in enumerate(xs):
        if i == 0:
            y = base_y + rng.uniform(-35, 10)
        elif i == 1:
            # Distinct initial capital tall stroke
            y = base_y - rng.uniform(35, 65)
        else:
            y = base_y + rng.uniform(-30, 30)
        anchors.append(np.array([x, y], dtype=np.float32))

    # Control-point offsets for each cubic Bezier segment
    ctrl1_offsets: List[np.ndarray] = []
    ctrl2_offsets: List[np.ndarray] = []
    for i in range(n_segments):
        dx = xs[i + 1] - xs[i]
        # Alternate upward/downward loops for natural cursive flow
        sign = -1.0 if i % 2 == 0 else 1.0
        c1 = np.array(
            [dx * rng.uniform(0.15, 0.45), sign * rng.uniform(25, 68)],
            dtype=np.float32,
        )
        c2 = np.array(
            [dx * rng.uniform(0.55, 0.90), -sign * rng.uniform(18, 60)],
            dtype=np.float32,
        )
        ctrl1_offsets.append(c1)
        ctrl2_offsets.append(c2)

    has_underline = bool(rng.random() < 0.55)
    has_crossbar = bool(rng.random() < 0.40)
    slant = float(rng.uniform(-0.22, 0.25))
    base_thickness = int(rng.integers(2, 4))

    return {
        "anchors": anchors,
        "ctrl1": ctrl1_offsets,
        "ctrl2": ctrl2_offsets,
        "base_y": base_y,
        "has_underline": has_underline,
        "has_crossbar": has_crossbar,
        "slant": slant,
        "thickness": base_thickness,
    }


def _sample_strokes(
    template: dict,
    rng: np.random.Generator,
    forged: bool = False,
) -> Tuple[List[np.ndarray], dict]:
    """Sample polyline strokes from a template with genuine or forged perturbations."""
    anchors = [a.copy() for a in template["anchors"]]
    ctrl1 = [c.copy() for c in template["ctrl1"]]
    ctrl2 = [c.copy() for c in template["ctrl2"]]
    n_seg = len(ctrl1)

    slant = template["slant"]
    tremor_amp = 0.0
    has_underline = template["has_underline"]
    has_crossbar = template["has_crossbar"]

    if not forged:
        # Natural human micro-variation
        for a in anchors:
            a += rng.normal(0.0, [3.2, 3.5]).astype(np.float32)
        for c in ctrl1:
            c += rng.normal(0.0, [3.5, 4.5]).astype(np.float32)
        for c in ctrl2:
            c += rng.normal(0.0, [3.5, 4.5]).astype(np.float32)
        slant += float(rng.uniform(-0.04, 0.04))
        tremor_amp = float(rng.uniform(0.0, 0.4))
    else:
        # Realistic forgery distortions
        mode = int(rng.integers(0, 4))
        if mode == 0:
            # Altered curves + distorted control points
            for a in anchors:
                a += rng.normal(0.0, [14.0, 18.0]).astype(np.float32)
            for c in ctrl1:
                c += rng.normal(0.0, [18.0, 28.0]).astype(np.float32)
            for c in ctrl2:
                c += rng.normal(0.0, [18.0, 28.0]).astype(np.float32)
            tremor_amp = float(rng.uniform(1.5, 3.0))
        elif mode == 1:
            # Missing or extra loops
            if n_seg > 4 and rng.random() < 0.5:
                drop_idx = int(rng.integers(1, n_seg - 1))
                anchors.pop(drop_idx)
                ctrl1.pop(drop_idx)
                ctrl2.pop(drop_idx)
                n_seg -= 1
            else:
                # Flip loop directions & add sharp extraneous loop
                for i in range(n_seg):
                    if i % 2 == 0:
                        ctrl1[i][1] *= -1.1
                        ctrl2[i][1] *= -0.9
            has_underline = not has_underline
            tremor_amp = float(rng.uniform(1.0, 2.2))
        elif mode == 2:
            # Distorted slant & aspect stretch + hesitant tremor
            slant = -slant + float(rng.choice([-0.38, 0.38]))
            for a in anchors:
                a[1] = template["base_y"] + (a[1] - template["base_y"]) * rng.uniform(0.45, 1.55)
                a += rng.normal(0.0, [8.0, 10.0]).astype(np.float32)
            tremor_amp = float(rng.uniform(2.0, 3.8))
        else:
            # Combined altered initial stroke + reversed flourish + tremor
            anchors[0] += np.array([rng.uniform(-25, 25), rng.uniform(-35, 35)], dtype=np.float32)
            anchors[1] += np.array([rng.uniform(-20, 20), rng.uniform(35, 75)], dtype=np.float32)
            for c in ctrl1:
                c *= rng.uniform(0.5, 1.6)
            has_crossbar = not has_crossbar
            tremor_amp = float(rng.uniform(1.8, 3.2))

    # Build main cursive chain
    main_pts: List[np.ndarray] = []
    for i in range(n_seg):
        p0 = anchors[i]
        p3 = anchors[i + 1]
        p1 = p0 + ctrl1[i]
        p2 = p0 + ctrl2[i]
        seg = eval_cubic_bezier(p0, p1, p2, p3, steps=26)
        main_pts.append(seg)
    strokes: List[np.ndarray] = [np.vstack(main_pts)]

    # Optional trailing underline flourish
    if has_underline:
        u0 = np.array([anchors[0][0] + rng.uniform(10, 35), template["base_y"] + rng.uniform(32, 48)], dtype=np.float32)
        u3 = np.array([anchors[-1][0] - rng.uniform(0, 25), template["base_y"] + rng.uniform(26, 44)], dtype=np.float32)
        u1 = u0 + np.array([(u3[0] - u0[0]) * 0.35, rng.uniform(-8, 12)], dtype=np.float32)
        u2 = u0 + np.array([(u3[0] - u0[0]) * 0.70, rng.uniform(-12, 8)], dtype=np.float32)
        strokes.append(eval_cubic_bezier(u0, u1, u2, u3, steps=22))

    # Optional crossbar / dot stroke
    if has_crossbar and len(anchors) >= 3:
        cx = anchors[2][0]
        cy = template["base_y"] - rng.uniform(22, 42)
        c0 = np.array([cx - rng.uniform(18, 32), cy + rng.uniform(-4, 4)], dtype=np.float32)
        c3 = np.array([cx + rng.uniform(22, 42), cy + rng.uniform(-6, 6)], dtype=np.float32)
        c1 = (2 * c0 + c3) / 3.0 + np.array([0, rng.uniform(-4, 4)], dtype=np.float32)
        c2 = (c0 + 2 * c3) / 3.0 + np.array([0, rng.uniform(-4, 4)], dtype=np.float32)
        strokes.append(eval_cubic_bezier(c0, c1, c2, c3, steps=14))

    # Apply slant, rotation, scale, translation, and tremor
    angle_deg = float(rng.uniform(-3.5, 3.5) if not forged else rng.uniform(-12.0, 12.0))
    scale = float(rng.uniform(0.94, 1.06) if not forged else rng.uniform(0.82, 1.16))
    tx = float(rng.uniform(-10.0, 10.0))
    ty = float(rng.uniform(-8.0, 8.0))

    rad = np.deg2rad(angle_deg)
    cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
    cx, cy = CANVAS_W / 2.0, CANVAS_H / 2.0

    transformed: List[np.ndarray] = []
    for stroke in strokes:
        pts = stroke.copy()
        # Apply horizontal slant around center
        pts[:, 0] = pts[:, 0] + slant * (pts[:, 1] - cy)
        # Rotate & scale around canvas center
        dx = (pts[:, 0] - cx) * scale
        dy = (pts[:, 1] - cy) * scale
        pts[:, 0] = cx + dx * cos_a - dy * sin_a + tx
        pts[:, 1] = cy + dx * sin_a + dy * cos_a + ty
        # Add tremor if any
        if tremor_amp > 0.0:
            pts += rng.normal(0.0, tremor_amp, size=pts.shape).astype(np.float32)
        transformed.append(pts)

    meta = {
        "thickness": max(1, template["thickness"] + int(rng.integers(-1, 2))),
    }
    return transformed, meta


def render_signature_image(
    strokes: List[np.ndarray],
    thickness: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render strokes onto a realistic off-white paper canvas with subtle grain."""
    bg_val = int(rng.integers(244, 253))
    canvas = np.full((CANVAS_H, CANVAS_W, 3), bg_val, dtype=np.uint8)

    # Subtle paper texture
    noise = rng.normal(0.0, 2.2, size=canvas.shape)
    canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Natural ink color (dark navy / charcoal / black)
    ink_palette = [
        (35, 28, 22),   # black-brown
        (75, 38, 20),   # dark blue ballpoint (BGR)
        (45, 45, 45),   # dark charcoal
        (95, 42, 18),   # navy fountain ink (BGR)
    ]
    ink_color = ink_palette[int(rng.integers(0, len(ink_palette)))]

    for stroke in strokes:
        pts = np.round(stroke).astype(np.int32)
        pts[:, 0] = np.clip(pts[:, 0], 4, CANVAS_W - 5)
        pts[:, 1] = np.clip(pts[:, 1], 4, CANVAS_H - 5)
        for j in range(len(pts) - 1):
            # Slight pen-pressure thickness modulation
            seg_thick = max(1, thickness + (1 if (j % 9 == 0 and rng.random() < 0.35) else 0))
            cv2.line(
                canvas,
                tuple(pts[j]),
                tuple(pts[j + 1]),
                ink_color,
                thickness=seg_thick,
                lineType=cv2.LINE_AA,
            )

    return canvas


def generate_dataset(
    output_dir: Path,
    num_people: int = 25,
    genuine_per_person: int = 12,
    forged_per_person: int = 12,
    seed: int = 42,
) -> None:
    """Generate the full synthetic signature dataset under `output_dir`."""
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_files = 0
    for idx in range(1, num_people + 1):
        person_dir = output_dir / f"person_{idx:02d}"
        person_dir.mkdir(parents=True, exist_ok=True)

        template = build_person_template(rng)

        for g_idx in range(1, genuine_per_person + 1):
            strokes, meta = _sample_strokes(template, rng, forged=False)
            img = render_signature_image(strokes, meta["thickness"], rng)
            cv2.imwrite(str(person_dir / f"real_{g_idx:02d}.png"), img)
            total_files += 1

        for f_idx in range(1, forged_per_person + 1):
            strokes, meta = _sample_strokes(template, rng, forged=True)
            img = render_signature_image(strokes, meta["thickness"], rng)
            cv2.imwrite(str(person_dir / f"forged_{f_idx:02d}.png"), img)
            total_files += 1

    print(
        f"Generated synthetic dataset in '{output_dir}': "
        f"{num_people} writers x ({genuine_per_person} genuine + {forged_per_person} forged) "
        f"= {total_files} images."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic handwritten signature dataset for offline training."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/train"))
    parser.add_argument("--num-people", type=int, default=25)
    parser.add_argument("--genuine", type=int, default=12)
    parser.add_argument("--forged", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_dataset(
        output_dir=args.output_dir,
        num_people=args.num_people,
        genuine_per_person=args.genuine,
        forged_per_person=args.forged,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
