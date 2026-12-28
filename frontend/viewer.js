/* createViewer(container, img, onBox) -> {setCropMode, reset}
   1x-10x wheel/pinch zoom, drag to pan, drag to crop in crop mode.
   onBox receives [x0, y0, x1, y1] normalized to the image.
   Give the container a fixed height; the image should be width:100%. */
function createViewer(container, img, onBox) {
  let k = 1, x = 0, y = 0, crop = false, start = null;
  const pts = new Map();
  const sel = document.createElement("div");
  const stage = document.createElement("div");
  Object.assign(container.style, { overflow: "hidden", position: "relative", touchAction: "none" });
  Object.assign(stage.style, { position: "relative", transformOrigin: "0 0" });
  Object.assign(sel.style, { position: "absolute", outline: "1px solid #e11d48",
    boxShadow: "0 0 0 1px #fff", display: "none", pointerEvents: "none" });
  stage.append(img, sel);
  container.append(stage);
  img.style.width = "100%";
  img.style.display = "block";
  img.draggable = false;

  const draw = () => { stage.style.transform = `translate(${x}px,${y}px) scale(${k})`; };
  const local = e => {
    const r = container.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };
  const norm = ([px, py]) => [
    Math.min(1, Math.max(0, (px - x) / k / img.clientWidth)),
    Math.min(1, Math.max(0, (py - y) / k / img.clientHeight))];
  function zoom(f, [px, py]) {
    const nk = Math.min(10, Math.max(1, k * f));
    x = px - (px - x) * nk / k;
    y = py - (py - y) * nk / k;
    k = nk;
    if (k === 1) x = y = 0;
    draw();
  }

  container.addEventListener("wheel", e => {
    e.preventDefault();
    zoom(Math.exp(-e.deltaY * 0.0015), local(e));
  }, { passive: false });

  container.addEventListener("pointerdown", e => {
    container.setPointerCapture(e.pointerId);
    pts.set(e.pointerId, local(e));
    start = crop && pts.size === 1 ? norm(local(e)) : null;
  });

  container.addEventListener("pointermove", e => {
    if (!pts.has(e.pointerId)) return;
    const prev = pts.get(e.pointerId), cur = local(e);
    if (pts.size === 2) {
      const other = [...pts].find(([id]) => id !== e.pointerId)[1];
      const d = p => Math.hypot(p[0] - other[0], p[1] - other[1]);
      if (d(prev) > 0) zoom(d(cur) / d(prev), [(cur[0] + other[0]) / 2, (cur[1] + other[1]) / 2]);
    } else if (start) {
      const end = norm(cur);
      const b = [Math.min(start[0], end[0]), Math.min(start[1], end[1]),
                 Math.max(start[0], end[0]), Math.max(start[1], end[1])];
      Object.assign(sel.style, { display: "block", left: b[0] * 100 + "%", top: b[1] * 100 + "%",
        width: (b[2] - b[0]) * 100 + "%", height: (b[3] - b[1]) * 100 + "%" });
      sel.box = b;
    } else {
      x += cur[0] - prev[0];
      y += cur[1] - prev[1];
      draw();
    }
    pts.set(e.pointerId, cur);
  });

  const up = e => {
    pts.delete(e.pointerId);
    if (start && sel.box && sel.box[2] - sel.box[0] > 0.005) onBox(sel.box);
    start = null;
    sel.box = null;
  };
  container.addEventListener("pointerup", up);
  container.addEventListener("pointercancel", up);

  return {
    setCropMode: on => { crop = on; container.style.cursor = on ? "crosshair" : "grab"; },
    reset: () => { k = 1; x = y = 0; sel.style.display = "none"; draw(); }
  };
}
