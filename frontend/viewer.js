/* Reusable 1x-10x document viewer with cursor-anchored zoom, clamped pan,
 * touch pinch zoom, and normalized [0..1] crop selection.
 *
 * Uses previewWrap transform so the image, select box, and candidate layer
 * move together while keeping borders/tags constant screen size via
 * --viewer-zoom.
 */
(function () {
  "use strict";

  const MIN_ZOOM = 1;
  const MAX_ZOOM = 10;
  const MIN_CROP_SIZE = 0.005;
  const PAN_THRESHOLD_PX = 4;

  function clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
  }

  function createDocumentViewer(opts) {
    const dropzone = opts.dropzone;
    const previewWrap = opts.previewWrap;
    const img = opts.img;
    const onBoxChange = opts.onBoxChange || function () {};
    const onZoomChange = opts.onZoomChange || function () {};
    const onCropDone = opts.onCropDone || function () {};
    const onViewChange = opts.onViewChange || function () {};

    let scale = 1;
    let tx = 0;
    let ty = 0;
    let cropMode = false;
    let isDrawingCrop = false;
    let cropStart = null;
    let cropPointerId = null;
    let currentBox = null;

    const activePointers = new Map();
    let panPointerId = null;
    let panStartClient = null;
    let panStartTx = 0;
    let panStartTy = 0;
    let didPan = false;
    let pinchLastDist = 0;
    let suppressNextClick = false;
    let hasPreview = false;

    previewWrap.style.transformOrigin = "0 0";
    previewWrap.style.setProperty("--viewer-zoom", "1");

    function getVisibleBox() {
      const dr = dropzone.getBoundingClientRect();
      const ir = img.getBoundingClientRect();
      if (ir.width < 1 || ir.height < 1) return [0, 0, 1, 1];
      const x0 = clamp((Math.max(dr.left, ir.left) - ir.left) / ir.width, 0, 1);
      const y0 = clamp((Math.max(dr.top, ir.top) - ir.top) / ir.height, 0, 1);
      const x1 = clamp((Math.min(dr.right, ir.right) - ir.left) / ir.width, 0, 1);
      const y1 = clamp((Math.min(dr.bottom, ir.bottom) - ir.top) / ir.height, 0, 1);
      if (x1 <= x0 || y1 <= y0) return [0, 0, 1, 1];
      return [x0, y0, x1, y1];
    }

    function notifyZoom() {
      onZoomChange(scale);
    }

    function notifyViewChange() {
      onViewChange(scale, getVisibleBox());
    }

    function applyTransform() {
      previewWrap.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
      previewWrap.style.setProperty("--viewer-zoom", String(scale));
    }

    function getUnscaledSize() {
      return {
        w: previewWrap.offsetWidth || img.clientWidth || 1,
        h: previewWrap.offsetHeight || img.clientHeight || 1,
      };
    }

    function clampPan() {
      if (scale <= 1.0001) {
        scale = 1;
        tx = 0;
        ty = 0;
        return;
      }
      const baseLeft = previewWrap.offsetLeft;
      const baseTop = previewWrap.offsetTop;
      const { w, h } = getUnscaledSize();
      const sw = w * scale;
      const sh = h * scale;
      const vw = dropzone.clientWidth || 1;
      const vh = dropzone.clientHeight || 1;

      if (sw <= vw) {
        tx = (vw - sw) / 2 - baseLeft;
      } else {
        const minTx = vw - sw - baseLeft;
        const maxTx = -baseLeft;
        tx = clamp(tx, minTx, maxTx);
      }

      if (sh <= vh) {
        ty = (vh - sh) / 2 - baseTop;
      } else {
        const minTy = vh - sh - baseTop;
        const maxTy = -baseTop;
        ty = clamp(ty, minTy, maxTy);
      }
    }

    function setZoom(targetScale, clientX, clientY) {
      if (!hasPreview || isDrawingCrop) return;
      const nextScale = clamp(targetScale, MIN_ZOOM, MAX_ZOOM);
      if (Math.abs(nextScale - scale) < 1e-4) return;

      const dropRect = dropzone.getBoundingClientRect();
      const baseLeft = previewWrap.offsetLeft;
      const baseTop = previewWrap.offsetTop;
      const vw = dropzone.clientWidth || dropRect.width || 1;
      const vh = dropzone.clientHeight || dropRect.height || 1;

      const anchorX =
        typeof clientX === "number"
          ? clientX - dropRect.left - dropzone.clientLeft
          : vw / 2;
      const anchorY =
        typeof clientY === "number"
          ? clientY - dropRect.top - dropzone.clientTop
          : vh / 2;

      const localX = (anchorX - baseLeft - tx) / scale;
      const localY = (anchorY - baseTop - ty) / scale;

      scale = nextScale;
      tx = anchorX - baseLeft - localX * scale;
      ty = anchorY - baseTop - localY * scale;

      clampPan();
      applyTransform();
      notifyZoom();
      notifyViewChange();
    }

    function zoomBy(factor, clientX, clientY) {
      setZoom(scale * factor, clientX, clientY);
    }

    function reset() {
      scale = 1;
      tx = 0;
      ty = 0;
      isDrawingCrop = false;
      cropStart = null;
      cropPointerId = null;
      panPointerId = null;
      didPan = false;
      pinchLastDist = 0;
      currentBox = null;
      dropzone.classList.remove("panning");
      applyTransform();
      notifyZoom();
      notifyViewChange();
    }

    function setCropMode(on) {
      cropMode = Boolean(on);
      if (!cropMode && isDrawingCrop) {
        isDrawingCrop = false;
        cropStart = null;
        cropPointerId = null;
        currentBox = null;
        onBoxChange(null);
      }
    }

    function setHasPreview(on) {
      hasPreview = Boolean(on);
      dropzone.classList.toggle("has-preview", hasPreview);
      if (!hasPreview) {
        reset();
      } else {
        clampPan();
        applyTransform();
        notifyZoom();
      }
    }

    function clientToNorm(clientX, clientY) {
      const r = img.getBoundingClientRect();
      if (r.width < 1 || r.height < 1) return [0, 0];
      return [
        clamp((clientX - r.left) / r.width, 0, 1),
        clamp((clientY - r.top) / r.height, 0, 1),
      ];
    }

    function pointerDistance() {
      const pts = Array.from(activePointers.values());
      if (pts.length < 2) return 0;
      return Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
    }

    function pointerMidpoint() {
      const pts = Array.from(activePointers.values());
      return {
        x: (pts[0].x + pts[1].x) / 2,
        y: (pts[0].y + pts[1].y) / 2,
      };
    }

    function cancelAllInteractions() {
      if (isDrawingCrop) {
        isDrawingCrop = false;
        cropStart = null;
        cropPointerId = null;
        currentBox = null;
        onBoxChange(null);
        onCropDone(null);
      }
      panPointerId = null;
      panStartClient = null;
      didPan = false;
      pinchLastDist = 0;
      dropzone.classList.remove("panning");
    }

    // Swallow the click event right after a pan so panning never clicks a candidate box
    dropzone.addEventListener(
      "click",
      function (e) {
        if (suppressNextClick) {
          suppressNextClick = false;
          e.preventDefault();
          e.stopPropagation();
        }
      },
      true
    );

    dropzone.addEventListener(
      "wheel",
      function (e) {
        if (!hasPreview) return;
        e.preventDefault();
        if (isDrawingCrop) return;
        const dy = clamp(e.deltaY, -120, 120);
        const factor = Math.exp(-dy * 0.0022);
        zoomBy(factor, e.clientX, e.clientY);
      },
      { passive: false }
    );

    dropzone.addEventListener("dblclick", function (e) {
      if (!hasPreview || cropMode || isDrawingCrop) return;
      if (e.target.closest(".chip-btn") || e.target.closest(".candidate-box")) return;
      e.preventDefault();
      if (scale < 2.0) {
        setZoom(2.5, e.clientX, e.clientY);
      } else {
        setZoom(1, e.clientX, e.clientY);
      }
    });

    dropzone.addEventListener("pointerdown", function (e) {
      if (!hasPreview) return;
      if (e.button !== 0 && e.pointerType === "mouse") return;
      if (e.target.closest(".chip-btn")) return;

      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      // Two-finger touch pinch zoom (blocked while drawing a crop)
      if (activePointers.size === 2) {
        if (!isDrawingCrop) {
          panPointerId = null;
          didPan = false;
          dropzone.classList.remove("panning");
          pinchLastDist = pointerDistance();
        }
        return;
      }

      if (cropMode && activePointers.size === 1) {
        e.preventDefault();
        e.stopPropagation();
        isDrawingCrop = true;
        cropPointerId = e.pointerId;
        cropStart = clientToNorm(e.clientX, e.clientY);
        currentBox = [cropStart[0], cropStart[1], cropStart[0], cropStart[1]];
        onBoxChange(currentBox);
        return;
      }

      // Do NOT call setPointerCapture so clicks on .candidate-box still fire cleanly
      panPointerId = e.pointerId;
      panStartClient = { x: e.clientX, y: e.clientY };
      panStartTx = tx;
      panStartTy = ty;
      didPan = false;
    });

    window.addEventListener("pointermove", function (e) {
      if (!activePointers.has(e.pointerId)) return;
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      // Pinch zoom
      if (activePointers.size === 2) {
        if (isDrawingCrop) return;
        const dist = pointerDistance();
        if (pinchLastDist > 0 && dist > 0) {
          const mid = pointerMidpoint();
          e.preventDefault();
          zoomBy(dist / pinchLastDist, mid.x, mid.y);
        }
        pinchLastDist = dist;
        return;
      }

      // Crop drag
      if (isDrawingCrop && e.pointerId === cropPointerId && cropStart) {
        e.preventDefault();
        const end = clientToNorm(e.clientX, e.clientY);
        currentBox = [
          Math.min(cropStart[0], end[0]),
          Math.min(cropStart[1], end[1]),
          Math.max(cropStart[0], end[0]),
          Math.max(cropStart[1], end[1]),
        ];
        onBoxChange(currentBox);
        return;
      }

      // Pan drag
      if (panPointerId === e.pointerId && panStartClient) {
        const dx = e.clientX - panStartClient.x;
        const dy = e.clientY - panStartClient.y;
        if (!didPan && Math.hypot(dx, dy) > PAN_THRESHOLD_PX) {
          didPan = true;
          dropzone.classList.add("panning");
        }
        if (didPan) {
          e.preventDefault();
          tx = panStartTx + dx;
          ty = panStartTy + dy;
          clampPan();
          applyTransform();
          notifyViewChange();
        }
      }
    });

    function handlePointerEnd(e, isCancel) {
      if (!activePointers.has(e.pointerId)) return;
      activePointers.delete(e.pointerId);

      if (activePointers.size < 2) {
        pinchLastDist = 0;
      }

      if (isDrawingCrop && e.pointerId === cropPointerId) {
        isDrawingCrop = false;
        cropPointerId = null;
        cropStart = null;
        const finished =
          !isCancel &&
          currentBox &&
          currentBox[2] - currentBox[0] >= MIN_CROP_SIZE &&
          currentBox[3] - currentBox[1] >= MIN_CROP_SIZE
            ? currentBox.slice()
            : null;
        currentBox = null;
        suppressNextClick = true;
        onBoxChange(finished);
        onCropDone(finished);
        return;
      }

      if (panPointerId === e.pointerId) {
        const wasPanning = didPan;
        panPointerId = null;
        panStartClient = null;
        didPan = false;
        dropzone.classList.remove("panning");
        if (wasPanning && !isCancel) {
          suppressNextClick = true;
          // Clear flag on next tick if no click event fires (e.g. released outside dropzone)
          setTimeout(function () {
            suppressNextClick = false;
          }, 0);
        }
      }

      if (isCancel && activePointers.size === 0) {
        cancelAllInteractions();
      }
    }

    window.addEventListener("pointerup", function (e) {
      handlePointerEnd(e, false);
    });

    window.addEventListener("pointercancel", function (e) {
      handlePointerEnd(e, true);
    });

    return {
      setCropMode: setCropMode,
      setHasPreview: setHasPreview,
      zoomBy: zoomBy,
      setZoom: setZoom,
      reset: reset,
      getZoom: function () {
        return scale;
      },
      getVisibleBox: getVisibleBox,
      isDrawing: function () {
        return isDrawingCrop;
      },
      clamp: function () {
        clampPan();
        applyTransform();
      },
    };
  }

  window.createDocumentViewer = createDocumentViewer;
})();
