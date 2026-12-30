(function () {
  "use strict";

  const API_BASE =
    window.APP_CONFIG && typeof window.APP_CONFIG.API_BASE_URL === "string"
      ? window.APP_CONFIG.API_BASE_URL.replace(/\/+$/, "")
      : "";

  const state = {
    referenceFile: null,
    queryFile: null,
    refPreviewUrl: null,
    queryPreviewUrl: null,
    refBbox: null,
    queryBbox: null,
    cropMode: { reference: false, query: false },
    ambiguous: { reference: false, query: false },
    pendingFixSlot: null,
    missingDocs: [],
    verifyRequestId: 0,
  };

  const viewers = {};
  const sharpTileSeq = { reference: 0, query: 0 };
  const sharpTileTimers = { reference: null, query: null };

  const $ = (id) => document.getElementById(id);

  // Header & Stepper
  const statusBadge = $("statusBadge");
  const statusText = $("statusText");
  const detectorPill = $("detectorPill");
  const step1 = $("step1");
  const step2 = $("step2");
  const step3 = $("step3");

  // Actions & Results
  const verifyBtn = $("verifyBtn");
  const swapBtn = $("swapBtn");
  const resetBtn = $("resetBtn");
  const actionHint = $("actionHint");
  const errorBanner = $("errorBanner");
  const loadingSection = $("loadingSection");
  const resultsSection = $("resultsSection");
  const manualFixBtn = $("manualFixBtn");
  const printBtn = $("printBtn");
  const summaryCard = $("summaryCard");
  const verdictBadge = $("verdictBadge");
  const verdictNote = $("verdictNote");
  const similarityValue = $("similarityValue");
  const progressTrack = $("progressTrack");
  const progressFill = $("progressFill");
  const refBboxMeta = $("refBboxMeta");
  const queryBboxMeta = $("queryBboxMeta");
  const refCroppedImg = $("refCroppedImg");
  const queryCroppedImg = $("queryCroppedImg");
  const refCleanedImg = $("refCleanedImg");
  const queryCleanedImg = $("queryCleanedImg");
  const metricDetection = $("metricDetection");
  const metricEngine = $("metricEngine");
  const metricDistance = $("metricDistance");
  const metricThreshold = $("metricThreshold");
  const metricTime = $("metricTime");

  // Lightbox
  const lightboxModal = $("lightboxModal");
  const lightboxBackdrop = $("lightboxBackdrop");
  const lightboxTitle = $("lightboxTitle");
  const lightboxImg = $("lightboxImg");
  const lightboxClose = $("lightboxClose");

  function slotEls(slot) {
    const p = slot === "reference" ? "ref" : "query";
    return {
      card: $(p + "Card"),
      ready: $(p + "ReadyPill"),
      dropzone: $(p + "Dropzone"),
      input: $(p + "Input"),
      placeholder: $(p + "Placeholder"),
      previewWrap: $(p + "PreviewWrap"),
      preview: $(p + "Preview"),
      sharpTile: $(p + "SharpTile"),
      selectBox: $(p + "SelectBox"),
      candidateLayer: $(p + "CandidateLayer"),
      pdfPreview: $(p + "PdfPreview"),
      pdfName: $(p + "PdfName"),
      pdfMeta: $(p + "PdfMeta"),
      overlay: $(p + "HoverOverlay"),
      viewerHint: $(p + "ViewerHint"),
      fileName: $(p + "FileName"),
      fileSize: $(p + "FileSize"),
      cropBtn: $(p + "CropBtn"),
      changeBtn: $(p + "ChangeBtn"),
      clearBtn: $(p + "ClearBtn"),
      zoomBar: $(p + "ZoomBar"),
      zoomOut: $(p + "ZoomOut"),
      zoomIn: $(p + "ZoomIn"),
      zoomLabel: $(p + "ZoomLabel"),
      zoomReset: $(p + "ZoomReset"),
    };
  }

  function setStepper(stage) {
    [step1, step2, step3].forEach((el) => el.classList.remove("step-active", "step-done"));
    if (stage === "upload") step1.classList.add("step-active");
    else if (stage === "processing") {
      step1.classList.add("step-done");
      step2.classList.add("step-active");
    } else {
      step1.classList.add("step-done");
      step2.classList.add("step-done");
      step3.classList.add("step-active");
    }
  }

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }

  function isPdfFile(file) {
    return (
      file.type === "application/pdf" ||
      (typeof file.name === "string" && file.name.toLowerCase().endsWith(".pdf"))
    );
  }

  function isSupportedFile(file) {
    return file.type.startsWith("image/") || isPdfFile(file);
  }

  function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / 1048576).toFixed(2) + " MB";
  }

  function formatDetector(mode) {
    if (mode === "manual_crop") return "Manual Signature Crop";
    if (mode === "yolo_onnx") return "YOLO11 ONNX (Grid + Zoom)";
    if (mode === "opencv_id_zone") return "ID Card Zone Detector (OpenCV)";
    if (mode === "yolov8") return "YOLOv8 Custom Detector";
    return "OpenCV Contour Fallback";
  }

  function formatEngine(mode) {
    return mode === "siamese_cnn" ? "Custom Siamese CNN" : "MVP Baseline Mode (OpenCV SSIM / ORB)";
  }

  function applySelectBoxUI(slot) {
    const els = slotEls(slot);
    const bbox = slot === "reference" ? state.refBbox : state.queryBbox;
    const isCropping = state.cropMode[slot];

    els.dropzone.classList.toggle("crop-mode", isCropping);
    els.cropBtn.classList.toggle("active", isCropping);
    els.cropBtn.classList.toggle("has-crop", !isCropping && Boolean(bbox));
    if (viewers[slot]) viewers[slot].setCropMode(isCropping);

    if (isCropping) {
      els.cropBtn.textContent = "Drag on signature...";
    } else if (bbox) {
      els.cropBtn.textContent = "Reset Area";
    } else {
      els.cropBtn.textContent = "Select Area";
    }

    if (bbox && bbox.length === 4) {
      els.selectBox.style.left = (bbox[0] * 100).toFixed(2) + "%";
      els.selectBox.style.top = (bbox[1] * 100).toFixed(2) + "%";
      els.selectBox.style.width = ((bbox[2] - bbox[0]) * 100).toFixed(2) + "%";
      els.selectBox.style.height = ((bbox[3] - bbox[1]) * 100).toFixed(2) + "%";
      els.selectBox.classList.remove("hidden");
    } else {
      els.selectBox.classList.add("hidden");
    }

    if (els.viewerHint) {
      const hasPreview = !els.previewWrap.classList.contains("hidden");
      if (!hasPreview) {
        els.viewerHint.classList.add("hidden");
        els.viewerHint.textContent = "";
      } else if (isCropping) {
        els.viewerHint.textContent = "Drag to select signature · Esc to cancel";
        els.viewerHint.classList.remove("hidden");
      } else if (bbox) {
        els.viewerHint.textContent = "Signature area selected · Double-click to zoom";
        els.viewerHint.classList.remove("hidden");
      } else {
        els.viewerHint.textContent = "Double-click or scroll to zoom · Drag to pan";
        els.viewerHint.classList.remove("hidden");
      }
    }
  }

  function updateControls() {
    const hr = Boolean(state.referenceFile);
    const hq = Boolean(state.queryFile);
    const hb = hr && hq;
    const ha = hr || hq;
    verifyBtn.disabled = !hb;
    swapBtn.classList.toggle("hidden", !ha);
    resetBtn.classList.toggle("hidden", !ha && resultsSection.classList.contains("hidden"));
    actionHint.textContent = hb
      ? "Ready — auto-detect runs automatically, or use 'Select Area' to crop manually"
      : hr
      ? "Upload the Target Document (Application / Notebook Page) to continue"
      : hq
      ? "Upload the Reference Document (ID Card) to continue"
      : "Select both documents to begin verification";
  }

  function applyStatusBadge(st) {
    const isCnn = st.verifier_mode === "siamese_cnn";
    statusText.textContent = st.status_badge || (isCnn ? "Custom Siamese CNN Active" : "MVP Baseline Mode");
    statusBadge.classList.remove("status-loading", "status-baseline", "status-cnn");
    statusBadge.classList.add(isCnn ? "status-cnn" : "status-baseline");
    if (st.detector_mode) {
      const dLabel =
        st.detector_mode === "yolo_onnx"
          ? "YOLO11 Grid+Zoom"
          : st.detector_mode === "yolov8"
          ? "YOLOv8"
          : "Smart OpenCV";
      detectorPill.textContent = "Detector: " + dLabel;
    }
  }

  async function loadStatus() {
    try {
      const r = await fetch(API_BASE + "/api/status");
      if (!r.ok) throw new Error("err");
      applyStatusBadge(await r.json());
    } catch (_e) {
      statusText.textContent = "Waking Server...";
      statusBadge.classList.remove("status-loading", "status-cnn");
      statusBadge.classList.add("status-baseline");
    }
  }

  async function fetchPdfPreview(slot, file) {
    const els = slotEls(slot);
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch(API_BASE + "/api/preview", { method: "POST", body: fd });
      if (!res.ok) throw new Error("preview failed");
      const data = await res.json();
      const currentFile = slot === "reference" ? state.referenceFile : state.queryFile;
      if (currentFile !== file) return; // User swapped/cleared while loading
      if (data.preview_image) {
        els.pdfPreview.classList.add("hidden");
        els.preview.src = data.preview_image;
        els.previewWrap.classList.remove("hidden");
        els.cropBtn.classList.remove("hidden");
        els.zoomBar.classList.remove("hidden");
        if (viewers[slot]) {
          viewers[slot].reset();
          viewers[slot].setHasPreview(true);
        }
        applySelectBoxUI(slot);
      }
    } catch (_e) {
      els.pdfMeta.textContent = formatFileSize(file.size) + " · Page 1 rendered at 180 DPI on verify";
    }
  }

  function clearSharpTile(slot) {
    if (sharpTileTimers[slot]) {
      clearTimeout(sharpTileTimers[slot]);
      sharpTileTimers[slot] = null;
    }
    sharpTileSeq[slot] += 1;
    const els = slotEls(slot);
    if (els.sharpTile) {
      els.sharpTile.removeAttribute("src");
      els.sharpTile.classList.add("hidden");
    }
  }

  function scheduleSharpPdfTile(slot, scale, visibleBox) {
    const file = slot === "reference" ? state.referenceFile : state.queryFile;
    if (!file || !isPdfFile(file) || scale <= 1.25 || !Array.isArray(visibleBox) || visibleBox.length !== 4) {
      clearSharpTile(slot);
      return;
    }
    if (sharpTileTimers[slot]) {
      clearTimeout(sharpTileTimers[slot]);
    }
    const seq = ++sharpTileSeq[slot];
    sharpTileTimers[slot] = setTimeout(async () => {
      sharpTileTimers[slot] = null;
      const bw = visibleBox[2] - visibleBox[0];
      const bh = visibleBox[3] - visibleBox[1];
      if (bw < 0.01 || bh < 0.01) return;
      const pad = 0.05;
      const box = [
        Math.max(0, visibleBox[0] - bw * pad),
        Math.max(0, visibleBox[1] - bh * pad),
        Math.min(1, visibleBox[2] + bw * pad),
        Math.min(1, visibleBox[3] + bh * pad),
      ];
      const fd = new FormData();
      fd.append("file", file);
      fd.append("box", JSON.stringify(box));
      try {
        const res = await fetch(API_BASE + "/api/preview", { method: "POST", body: fd });
        if (!res.ok) return;
        const data = await res.json();
        const currentFile = slot === "reference" ? state.referenceFile : state.queryFile;
        const currentZoom = viewers[slot] ? viewers[slot].getZoom() : 1;
        if (seq !== sharpTileSeq[slot] || currentFile !== file || currentZoom <= 1.25) return;
        const els = slotEls(slot);
        if (data.preview_image && els.sharpTile) {
          els.sharpTile.style.left = (box[0] * 100).toFixed(4) + "%";
          els.sharpTile.style.top = (box[1] * 100).toFixed(4) + "%";
          els.sharpTile.style.width = ((box[2] - box[0]) * 100).toFixed(4) + "%";
          els.sharpTile.style.height = ((box[3] - box[1]) * 100).toFixed(4) + "%";
          els.sharpTile.src = data.preview_image;
          els.sharpTile.classList.remove("hidden");
        }
      } catch (_e) {
        // Keep base preview visible if sharp tile request fails
      }
    }, 400);
  }

  function renderSlot(slot, file) {
    const isRef = slot === "reference";
    const els = slotEls(slot);

    if (isRef && state.refPreviewUrl) {
      URL.revokeObjectURL(state.refPreviewUrl);
      state.refPreviewUrl = null;
    }
    if (!isRef && state.queryPreviewUrl) {
      URL.revokeObjectURL(state.queryPreviewUrl);
      state.queryPreviewUrl = null;
    }

    state.verifyRequestId += 1;
    if (isRef) state.refBbox = null;
    else state.queryBbox = null;
    state.cropMode[slot] = false;
    clearCandidateBoxes(slot);
    clearSharpTile(slot);
    if (viewers[slot]) {
      viewers[slot].reset();
      viewers[slot].setHasPreview(false);
    }
    els.zoomBar.classList.add("hidden");

    if (!file) {
      if (isRef) {
        state.referenceFile = null;
        els.input.value = "";
      } else {
        state.queryFile = null;
        els.input.value = "";
      }
      els.card.classList.remove("card-ready");
      els.ready.classList.add("hidden");
      els.overlay.classList.add("hidden");
      els.preview.removeAttribute("src");
      els.previewWrap.classList.add("hidden");
      els.pdfPreview.classList.add("hidden");
      els.placeholder.classList.remove("hidden");
      els.fileName.textContent = "No file selected";
      els.fileSize.textContent = "";
      els.cropBtn.classList.add("hidden");
      els.changeBtn.classList.add("hidden");
      els.clearBtn.classList.add("hidden");
      applySelectBoxUI(slot);
      return;
    }

    if (isRef) state.referenceFile = file;
    else state.queryFile = file;

    els.card.classList.add("card-ready");
    els.ready.classList.remove("hidden");
    els.overlay.classList.remove("hidden");
    els.placeholder.classList.add("hidden");
    els.fileName.textContent = file.name;
    els.fileSize.textContent = "(" + formatFileSize(file.size) + ")";
    els.changeBtn.classList.remove("hidden");
    els.clearBtn.classList.remove("hidden");

    if (isPdfFile(file)) {
      els.preview.removeAttribute("src");
      els.previewWrap.classList.add("hidden");
      els.pdfName.textContent = file.name;
      els.pdfMeta.textContent = formatFileSize(file.size) + " · Loading page 1 preview...";
      els.pdfPreview.classList.remove("hidden");
      els.cropBtn.classList.add("hidden");
      fetchPdfPreview(slot, file);
    } else {
      const url = URL.createObjectURL(file);
      if (isRef) state.refPreviewUrl = url;
      else state.queryPreviewUrl = url;
      els.pdfPreview.classList.add("hidden");
      els.preview.src = url;
      els.previewWrap.classList.remove("hidden");
      els.cropBtn.classList.remove("hidden");
      els.zoomBar.classList.remove("hidden");
      if (viewers[slot]) {
        viewers[slot].setHasPreview(true);
      }
    }
    applySelectBoxUI(slot);
  }

  function setFile(slot, file) {
    if (!file) return;
    if (!isSupportedFile(file)) {
      showError("Invalid file type. Please upload an image (PNG, JPG, WEBP) or a PDF document.");
      return;
    }
    clearError();
    state.pendingFixSlot = null;
    state.missingDocs = [];
    renderSlot(slot, file);
    if (resultsSection.classList.contains("hidden")) setStepper("upload");
    updateControls();
  }

  function clearFile(slot) {
    state.pendingFixSlot = null;
    state.missingDocs = [];
    renderSlot(slot, null);
    updateControls();
  }

  function swapDocuments() {
    state.verifyRequestId += 1;
    state.pendingFixSlot = null;
    state.missingDocs = [];
    const a = state.referenceFile;
    const b = state.queryFile;
    renderSlot("reference", b);
    renderSlot("query", a);
    clearError();
    updateControls();
  }

  function resetAll() {
    state.verifyRequestId += 1;
    state.pendingFixSlot = null;
    state.missingDocs = [];
    renderSlot("reference", null);
    renderSlot("query", null);
    clearError();
    loadingSection.classList.add("hidden");
    resultsSection.classList.add("hidden");
    setStepper("upload");
    updateControls();
  }

  function clearCandidateBoxes(slot) {
    const els = slotEls(slot);
    if (els.candidateLayer) {
      els.candidateLayer.innerHTML = "";
      els.candidateLayer.classList.add("hidden");
    }
    els.dropzone.classList.remove("has-candidates");
    state.ambiguous[slot] = false;
  }

  function renderCandidateBoxes(slot, boxes, isAmbiguous) {
    const els = slotEls(slot);
    clearCandidateBoxes(slot);
    if (!isAmbiguous || !Array.isArray(boxes) || boxes.length === 0 || !els.candidateLayer) return;

    state.ambiguous[slot] = true;
    els.dropzone.classList.add("has-candidates");
    els.candidateLayer.classList.remove("hidden");

    boxes.forEach((c, idx) => {
      const nb = c.norm_bbox;
      if (!Array.isArray(nb) || nb.length !== 4) return;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "candidate-box";
      btn.style.left = (nb[0] * 100).toFixed(2) + "%";
      btn.style.top = (nb[1] * 100).toFixed(2) + "%";
      btn.style.width = ((nb[2] - nb[0]) * 100).toFixed(2) + "%";
      btn.style.height = ((nb[3] - nb[1]) * 100).toFixed(2) + "%";
      btn.title = `Select signature #${idx + 1} (conf ${Number(c.confidence || 0).toFixed(2)})`;

      const tag = document.createElement("span");
      tag.className = "candidate-tag";
      tag.textContent = `#${idx + 1} (${Number(c.confidence || 0).toFixed(2)})`;
      btn.appendChild(tag);

      btn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (slot === "reference") state.refBbox = nb.slice();
        else state.queryBbox = nb.slice();
        applySelectBoxUI(slot);
        clearCandidateBoxes(slot);
        if (!state.ambiguous.reference && !state.ambiguous.query) {
          verifySignatures();
        }
      });

      els.candidateLayer.appendChild(btn);
    });
  }

  function toggleCropMode(slot) {
    const bbox = slot === "reference" ? state.refBbox : state.queryBbox;
    if (bbox && !state.cropMode[slot]) {
      // Clicking "Reset Area" clears the selection
      if (slot === "reference") state.refBbox = null;
      else state.queryBbox = null;
      applySelectBoxUI(slot);
      return;
    }
    state.cropMode[slot] = !state.cropMode[slot];
    applySelectBoxUI(slot);
  }

  function bindSlotInteractions(slot) {
    const els = slotEls(slot);

    viewers[slot] = window.createDocumentViewer({
      dropzone: els.dropzone,
      previewWrap: els.previewWrap,
      img: els.preview,
      onBoxChange: (box) => {
        if (slot === "reference") state.refBbox = box;
        else state.queryBbox = box;
        applySelectBoxUI(slot);
      },
      onZoomChange: (z) => {
        if (els.zoomLabel) els.zoomLabel.textContent = z.toFixed(1) + "x";
      },
      onViewChange: (z, visibleBox) => {
        scheduleSharpPdfTile(slot, z, visibleBox);
      },
      onCropDone: () => {
        state.cropMode[slot] = false;
        applySelectBoxUI(slot);
        if (state.pendingFixSlot === slot) {
          state.pendingFixSlot = null;
          const drawnBox = slot === "reference" ? state.refBbox : state.queryBbox;
          if (drawnBox) {
            const otherSlot = slot === "reference" ? "query" : "reference";
            const otherBox = otherSlot === "reference" ? state.refBbox : state.queryBbox;
            if (state.missingDocs.includes(otherSlot) && !otherBox) {
              state.pendingFixSlot = otherSlot;
              const otherEls = slotEls(otherSlot);
              otherEls.card.scrollIntoView({ behavior: "smooth", block: "center" });
              if (!state.cropMode[otherSlot]) toggleCropMode(otherSlot);
            } else if (state.referenceFile && state.queryFile) {
              verifySignatures();
            }
          }
        }
      },
    });

    els.zoomIn.addEventListener("click", (e) => {
      e.stopPropagation();
      viewers[slot].zoomBy(1.25);
    });
    els.zoomOut.addEventListener("click", (e) => {
      e.stopPropagation();
      viewers[slot].zoomBy(0.8);
    });
    els.zoomReset.addEventListener("click", (e) => {
      e.stopPropagation();
      viewers[slot].reset();
    });

    els.dropzone.addEventListener("click", (e) => {
      const currentFile = slot === "reference" ? state.referenceFile : state.queryFile;
      if (currentFile) return; // Never open picker when a file is loaded
      if (state.cropMode[slot]) return;
      if (e.target.closest(".chip-btn") || e.target.closest(".candidate-box")) return;
      els.input.click();
    });

    els.dropzone.addEventListener("keydown", (e) => {
      const currentFile = slot === "reference" ? state.referenceFile : state.queryFile;
      if (currentFile) return; // Never open picker via Enter/Space on loaded preview
      if ((e.key === "Enter" || e.key === " ") && !state.cropMode[slot]) {
        e.preventDefault();
        els.input.click();
      }
    });

    els.input.addEventListener("change", () => {
      if (els.input.files && els.input.files[0]) setFile(slot, els.input.files[0]);
    });

    ["dragenter", "dragover"].forEach((ev) =>
      els.dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (!state.cropMode[slot]) els.dropzone.classList.add("dragover");
      })
    );

    ["dragleave", "drop"].forEach((ev) =>
      els.dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        e.stopPropagation();
        els.dropzone.classList.remove("dragover");
      })
    );

    els.dropzone.addEventListener("drop", (e) => {
      if (state.cropMode[slot]) return;
      const fs = e.dataTransfer && e.dataTransfer.files;
      if (fs && fs[0]) setFile(slot, fs[0]);
    });

    els.cropBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleCropMode(slot);
    });

    els.changeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      els.input.click();
    });

    els.clearBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      clearFile(slot);
    });
  }

  function renderResults(d) {
    applyStatusBadge(d);
    setStepper("done");

    const v = (d.verdict || "MANUAL REVIEW").toUpperCase();
    const hasScore =
      d.similarity_percent !== null &&
      d.similarity_percent !== undefined &&
      Number.isFinite(Number(d.similarity_percent));
    const sim = hasScore ? Math.max(0, Math.min(100, Number(d.similarity_percent))) : 0;
    const scorePctEl = document.querySelector(".score-pct");

    summaryCard.classList.remove("theme-matched", "theme-review", "theme-mismatched");
    verdictBadge.classList.remove("verdict-matched", "verdict-review", "verdict-mismatched");
    progressFill.classList.remove("fill-matched", "fill-review", "fill-mismatched");

    if (v === "MATCHED") {
      summaryCard.classList.add("theme-matched");
      verdictBadge.classList.add("verdict-matched");
      progressFill.classList.add("fill-matched");
      verdictNote.textContent = "High structural agreement between the reference and target signatures.";
    } else if (v === "MISMATCHED") {
      summaryCard.classList.add("theme-mismatched");
      verdictBadge.classList.add("verdict-mismatched");
      progressFill.classList.add("fill-mismatched");
      verdictNote.textContent = "Significant divergence detected between the two signature specimens.";
    } else {
      summaryCard.classList.add("theme-review");
      verdictBadge.classList.add("verdict-review");
      progressFill.classList.add("fill-review");
      verdictNote.textContent = d.message || (
        hasScore
          ? "Score falls within the review band. Recommend manual examiner verification."
          : "No signature found."
      );
    }

    if (hasScore && d.message) {
      verdictNote.textContent = d.message;
    }

    let missingDocs = [];
    if (Array.isArray(d.missing_documents)) {
      missingDocs = d.missing_documents.filter((s) => s === "reference" || s === "query");
    } else if (!hasScore && !d.selection_required) {
      if (d.reference && d.reference.fallback_used) missingDocs.push("reference");
      if (d.query && d.query.fallback_used) missingDocs.push("query");
    }
    state.missingDocs = missingDocs;

    if (!hasScore && !d.selection_required && missingDocs.length > 0 && manualFixBtn) {
      const targetSlot = missingDocs.includes("reference") ? "reference" : "query";
      if (missingDocs.length === 2) {
        verdictNote.textContent =
          "No signature found automatically on either document — select the signature area on both documents to compare.";
      } else if (targetSlot === "reference") {
        verdictNote.textContent =
          "No signature found automatically on ID Card — select the signature area to compute the similarity score.";
      } else {
        verdictNote.textContent =
          "No signature found automatically on Application — select the signature area to compute the similarity score.";
      }
      manualFixBtn.dataset.slot = targetSlot;
      manualFixBtn.textContent =
        targetSlot === "reference" ? "Select Signature on ID Card" : "Select Signature on Application";
      manualFixBtn.classList.remove("hidden");
    } else if (manualFixBtn) {
      manualFixBtn.classList.add("hidden");
      delete manualFixBtn.dataset.slot;
    }

    clearCandidateBoxes("reference");
    clearCandidateBoxes("query");
    if (d.selection_required && d.candidates) {
      renderCandidateBoxes("reference", d.candidates.reference, Boolean(d.candidates.reference_ambiguous));
      renderCandidateBoxes("query", d.candidates.query, Boolean(d.candidates.query_ambiguous));
    }

    verdictBadge.textContent = v;
    if (hasScore) {
      similarityValue.textContent = sim.toFixed(1);
      if (scorePctEl) scorePctEl.classList.remove("hidden");
      progressFill.style.width = sim + "%";
      progressTrack.setAttribute("aria-valuenow", sim.toFixed(1));
    } else {
      similarityValue.textContent = "--";
      if (scorePctEl) scorePctEl.classList.add("hidden");
      progressFill.style.width = "0%";
      progressTrack.setAttribute("aria-valuenow", "0");
    }

    const ref = d.reference || {};
    const qry = d.query || {};
    refCroppedImg.src = ref.cropped_image || "";
    refCleanedImg.src = ref.cleaned_image || "";
    queryCroppedImg.src = qry.cropped_image || "";
    queryCleanedImg.src = qry.cleaned_image || "";

    refBboxMeta.textContent = (
      "bbox " + (Array.isArray(ref.bbox) ? "[" + ref.bbox.join(", ") + "]" : "--") +
      (typeof ref.confidence === "number" ? " conf " + ref.confidence.toFixed(2) : "")
    ).trim();
    queryBboxMeta.textContent = (
      "bbox " + (Array.isArray(qry.bbox) ? "[" + qry.bbox.join(", ") + "]" : "--") +
      (typeof qry.confidence === "number" ? " conf " + qry.confidence.toFixed(2) : "")
    ).trim();

    metricDetection.textContent = formatDetector(d.detector_mode);
    metricEngine.textContent = formatEngine(d.verifier_mode);
    metricDistance.textContent =
      d.euclidean_distance === null || d.euclidean_distance === undefined
        ? "--"
        : Number(d.euclidean_distance).toFixed(4);
    metricThreshold.textContent =
      d.threshold_display ||
      (typeof d.threshold_used === "number" ? d.threshold_used.toFixed(4) : "--");
    metricTime.textContent = Number(d.processing_time_ms || 0).toFixed(2) + " ms";

    // Populate Print-Only A4 Report Header metadata
    const printReportId = $("printReportId");
    const printReportDate = $("printReportDate");
    const printRefFile = $("printRefFile");
    const printQueryFile = $("printQueryFile");
    const now = new Date();
    if (printReportId) {
      const y = String(now.getFullYear());
      const m = String(now.getMonth() + 1).padStart(2, "0");
      const day = String(now.getDate()).padStart(2, "0");
      const suffix = Math.floor(Math.random() * 0xffff).toString(16).toUpperCase().padStart(4, "0");
      printReportId.textContent = "SV-" + y + m + day + "-" + suffix;
    }
    if (printReportDate) {
      printReportDate.textContent = now.toLocaleString("en-US", {
        year: "numeric",
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
    }
    if (printRefFile) {
      printRefFile.textContent = (state.referenceFile && state.referenceFile.name) || "--";
    }
    if (printQueryFile) {
      printQueryFile.textContent = (state.queryFile && state.queryFile.name) || "--";
    }

    resultsSection.classList.remove("hidden");
    resetBtn.classList.remove("hidden");
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function verifySignatures() {
    if (!state.referenceFile || !state.queryFile) return;

    const reqId = ++state.verifyRequestId;
    const reqRef = state.referenceFile;
    const reqQuery = state.queryFile;

    clearError();
    resultsSection.classList.add("hidden");
    loadingSection.classList.remove("hidden");
    setStepper("processing");
    verifyBtn.disabled = true;

    const fd = new FormData();
    fd.append("reference_image", reqRef);
    fd.append("query_image", reqQuery);
    if (state.refBbox) fd.append("ref_bbox", JSON.stringify(state.refBbox));
    if (state.queryBbox) fd.append("query_bbox", JSON.stringify(state.queryBbox));

    try {
      const r = await fetch(API_BASE + "/api/verify", { method: "POST", body: fd });
      const p = await r.json();
      if (
        reqId !== state.verifyRequestId ||
        state.referenceFile !== reqRef ||
        state.queryFile !== reqQuery
      ) {
        return; // Ignore stale response after file change/swap/reset
      }
      if (!r.ok) throw new Error(p.detail || "Verification failed.");
      renderResults(p);
    } catch (err) {
      if (
        reqId !== state.verifyRequestId ||
        state.referenceFile !== reqRef ||
        state.queryFile !== reqQuery
      ) {
        return;
      }
      setStepper("upload");
      showError(err.message || "Unable to complete signature verification.");
    } finally {
      if (reqId === state.verifyRequestId) {
        loadingSection.classList.add("hidden");
        updateControls();
      }
    }
  }

  // Lightbox Zoom
  function openLightbox(title, src) {
    if (!src) return;
    lightboxTitle.textContent = title;
    lightboxImg.src = src;
    lightboxModal.classList.remove("hidden");
    document.body.style.overflow = "hidden";
  }

  function closeLightbox() {
    lightboxModal.classList.add("hidden");
    lightboxImg.removeAttribute("src");
    document.body.style.overflow = "";
  }

  document.querySelectorAll(".zoom-trigger").forEach((btn) => {
    btn.addEventListener("click", () => {
      const card = btn.closest(".compare-card");
      const img = btn.querySelector("img");
      if (img && img.src) {
        openLightbox((card && card.getAttribute("data-zoom-title")) || "Specimen Inspection", img.src);
      }
    });
  });

  lightboxClose.addEventListener("click", closeLightbox);
  lightboxBackdrop.addEventListener("click", closeLightbox);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!lightboxModal.classList.contains("hidden")) {
        closeLightbox();
        return;
      }
      ["reference", "query"].forEach((s) => {
        if (state.cropMode[s]) {
          state.cropMode[s] = false;
          if (state.pendingFixSlot === s) state.pendingFixSlot = null;
          applySelectBoxUI(s);
        }
      });
    }
  });

  bindSlotInteractions("reference");
  bindSlotInteractions("query");
  swapBtn.addEventListener("click", swapDocuments);
  resetBtn.addEventListener("click", resetAll);
  verifyBtn.addEventListener("click", verifySignatures);
  if (manualFixBtn) {
    manualFixBtn.addEventListener("click", () => {
      const slot = manualFixBtn.dataset.slot || "reference";
      state.pendingFixSlot = slot;
      const els = slotEls(slot);
      els.card.scrollIntoView({ behavior: "smooth", block: "center" });
      if (!state.cropMode[slot]) {
        toggleCropMode(slot);
      }
    });
  }
  printBtn.addEventListener("click", () => window.print());

  // Theme Toggle (Light / Dark Mode)
  const themeToggle = $("themeToggle");
  const faviconLink = document.querySelector('link[rel="icon"]');
  function syncThemeUI() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    if (themeToggle) {
      themeToggle.setAttribute("aria-checked", isDark ? "true" : "false");
    }
    if (faviconLink) {
      faviconLink.setAttribute("href", isDark ? "./logo-dark.png" : "./logo-light.png");
    }
  }
  if (themeToggle) {
    syncThemeUI();
    themeToggle.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      const applyTheme = () => {
        document.documentElement.setAttribute("data-theme", next);
        try {
          localStorage.setItem("sv-theme", next);
        } catch (_e) {
          // Ignore storage errors in restricted browsing modes
        }
        syncThemeUI();
      };
      const prefersReduced =
        window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      if (typeof document.startViewTransition === "function" && !prefersReduced) {
        document.startViewTransition(applyTheme);
      } else {
        applyTheme();
      }
    });
  }

  loadStatus();
  updateControls();
})();
