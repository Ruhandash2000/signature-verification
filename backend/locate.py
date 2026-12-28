"""Coarse-to-fine signature localization. All boxes are normalized (x0, y0, x1, y1)."""
import cv2
import numpy as np
import pymupdf


class Source:
    """Page 1 of a PDF, or an image. Renders any region on demand."""

    def __init__(self, data: bytes, is_pdf: bool):
        self.is_pdf = is_pdf
        if is_pdf:
            self.doc = pymupdf.open(stream=data, filetype="pdf")
            self.page = self.doc[0]
            self.w, self.h = self.page.rect.width, self.page.rect.height
            self.max_dpi = self._max_dpi()
        else:
            self.img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if self.img is None:
                raise ValueError("Unreadable image")
            self.h, self.w = self.img.shape[:2]

    def _max_dpi(self):
        """Cap at about 1.5x the native scan DPI; more adds no detail."""
        best = 0.0
        for info in self.page.get_image_info():
            x0, y0, x1, y1 = info["bbox"]
            area = (x1 - x0) * (y1 - y0)
            if area > 0.25 * self.w * self.h:
                best = max(best, (info["width"] * info["height"] / (area / 72**2)) ** 0.5)
        return min(600.0, max(150.0, best * 1.5)) if best else 600.0

    def close(self):
        if self.is_pdf and getattr(self, "doc", None) is not None:
            self.doc.close()
            self.doc = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def render(self, box, long_side):
        x0 = max(0.0, min(1.0, float(box[0])))
        y0 = max(0.0, min(1.0, float(box[1])))
        x1 = max(0.0, min(1.0, float(box[2])))
        y1 = max(0.0, min(1.0, float(box[3])))
        if x1 <= x0 or y1 <= y0:
            raise ValueError("Render box must have positive width and height")
        if self.is_pdf:
            clip = pymupdf.Rect(x0 * self.w, y0 * self.h, x1 * self.w, y1 * self.h)
            zoom = min(long_side / max(clip.width, clip.height, 1e-3), self.max_dpi / 72)
            pix = self.page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip,
                                       colorspace=pymupdf.csRGB, alpha=False)
            rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
            out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
            pymupdf.TOOLS.store_shrink(100)
            return out
        px0 = max(0, min(self.w - 1, int(x0 * self.w)))
        py0 = max(0, min(self.h - 1, int(y0 * self.h)))
        px1 = max(px0 + 1, min(self.w, int(np.ceil(x1 * self.w))))
        py1 = max(py0 + 1, min(self.h, int(np.ceil(y1 * self.h))))
        crop = self.img[py0:py1, px0:px1]
        s = min(1.0, long_side / max(crop.shape[:2]))
        return cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def pad(box, frac=0.08):
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * frac, (y1 - y0) * frac
    return (max(0, x0 - dx), max(0, y0 - dy), min(1, x1 + dx), min(1, y1 + dy))


def find_regions(src):
    """Large content blobs (card front/back, photos of documents)."""
    g = cv2.cvtColor(src.render((0, 0, 1, 1), 1000), cv2.COLOR_BGR2GRAY)
    grad = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    mask = (grad > 20).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = g.shape
    regions = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(c)
        if 0.04 < (w * h) / (W * H) < 0.85 and min(w, h) > 0.1 * min(W, H):
            regions.append(pad((x / W, y / H, (x + w) / W, (y + h) / H), 0.04))
    return regions[:4]


def quadrants(box, size=0.6):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    return [(x0 + a * w, y0 + b * h, x0 + (a + size) * w, y0 + (b + size) * h)
            for a in (0, 1 - size) for b in (0, 1 - size)]


def locate(src, run_yolo, conf_min=0.2):
    """run_yolo(640x640 BGR) -> iterable of (x0, y0, x1, y1, conf) in 640 px."""
    full = (0.0, 0.0, 1.0, 1.0)
    regions = find_regions(src)
    tiles = [full]
    for r in regions:
        tiles += [r] + quadrants(r)
    # Also sweep the page: a signature may lie outside every region.
    tiles += quadrants(full)

    found = []
    for t in tiles:
        img = src.render(t, 640)
        s = 640 / max(img.shape[:2])
        if s != 1:  # upscale when the DPI cap or a small image limits size
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[:h, :w] = img[:640, :640]
        for bx0, by0, bx1, by1, conf in run_yolo(canvas):
            cut = ((bx0 < 3 and t[0] > 0.001) or (by0 < 3 and t[1] > 0.001) or
                   (bx1 > w - 3 and t[2] < 0.999) or (by1 > h - 3 and t[3] < 0.999))
            if conf < conf_min or cut:
                continue
            tw, th = t[2] - t[0], t[3] - t[1]
            box = (t[0] + max(bx0, 0) / w * tw, t[1] + max(by0, 0) / h * th,
                   t[0] + min(bx1, w) / w * tw, t[1] + min(by1, h) / h * th)
            if box[2] > box[0] and box[3] > box[1]:
                found.append({"box": box, "conf": float(conf)})
    return suppress(found)


def suppress(cands, overlap=0.6):
    """Drop duplicates, including fragments contained in a stronger box."""
    keep = []
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    for c in sorted(cands, key=lambda c: c["conf"], reverse=True):
        a = c["box"]
        for k in keep:
            b = k["box"]
            inter = (max(0, min(a[2], b[2]) - max(a[0], b[0])) *
                     max(0, min(a[3], b[3]) - max(a[1], b[1])))
            if inter / min(area(a), area(b)) > overlap:
                break
        else:
            keep.append(c)
    return keep


def select(cands, portraits=(), gate=None, margin=0.15):
    """Pick ONE signature per document. Returns (candidate or None, ambiguous)."""
    if not cands:
        return None, True
    for c in cands:
        score = c["conf"] * (gate(c["box"]) if gate else 1.0)
        cx, cy = (c["box"][0] + c["box"][2]) / 2, (c["box"][1] + c["box"][3]) / 2
        for px0, py0, px1, py1 in portraits:
            # soft prior: beside or just below a portrait
            if (abs(cx - (px0 + px1) / 2) < (px1 - px0) * 1.5 and
                    py0 < cy < py1 + (py1 - py0)):
                score *= 1.5
                break
        c["score"] = score
    ranked = sorted(cands, key=lambda c: c["score"], reverse=True)
    close = len(ranked) > 1 and ranked[1]["score"] > ranked[0]["score"] * (1 - margin)
    return ranked[0], close or ranked[0]["score"] < 0.35
