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
  };

  // Header & Stepper
  const statusBadge = document.getElementById("statusBadge");
  const statusText = document.getElementById("statusText");
  const detectorPill = document.getElementById("detectorPill");
  const step1 = document.getElementById("step1");
  const step2 = document.getElementById("step2");
  const step3 = document.getElementById("step3");

  // Upload cards
  const refCard = document.getElementById("refCard");
  const refReadyPill = document.getElementById("refReadyPill");
  const refDropzone = document.getElementById("refDropzone");
  const refInput = document.getElementById("refInput");
  const refPlaceholder = document.getElementById("refPlaceholder");
  const refPreview = document.getElementById("refPreview");
  const refPdfPreview = document.getElementById("refPdfPreview");
  const refPdfName = document.getElementById("refPdfName");
  const refPdfMeta = document.getElementById("refPdfMeta");
  const refHoverOverlay = document.getElementById("refHoverOverlay");
  const refFileName = document.getElementById("refFileName");
  const refFileSize = document.getElementById("refFileSize");
  const refClearBtn = document.getElementById("refClearBtn");

  const queryCard = document.getElementById("queryCard");
  const queryReadyPill = document.getElementById("queryReadyPill");
  const queryDropzone = document.getElementById("queryDropzone");
  const queryInput = document.getElementById("queryInput");
  const queryPlaceholder = document.getElementById("queryPlaceholder");
  const queryPreview = document.getElementById("queryPreview");
  const queryPdfPreview = document.getElementById("queryPdfPreview");
  const queryPdfName = document.getElementById("queryPdfName");
  const queryPdfMeta = document.getElementById("queryPdfMeta");
  const queryHoverOverlay = document.getElementById("queryHoverOverlay");
  const queryFileName = document.getElementById("queryFileName");
  const queryFileSize = document.getElementById("queryFileSize");
  const queryClearBtn = document.getElementById("queryClearBtn");

  // Actions & Status
  const verifyBtn = document.getElementById("verifyBtn");
  const swapBtn = document.getElementById("swapBtn");
  const resetBtn = document.getElementById("resetBtn");
  const actionHint = document.getElementById("actionHint");
  const errorBanner = document.getElementById("errorBanner");
  const loadingSection = document.getElementById("loadingSection");
  const resultsSection = document.getElementById("resultsSection");
  const printBtn = document.getElementById("printBtn");

  // Results
  const summaryCard = document.getElementById("summaryCard");
  const verdictBadge = document.getElementById("verdictBadge");
  const verdictNote = document.getElementById("verdictNote");
  const similarityValue = document.getElementById("similarityValue");
  const progressTrack = document.getElementById("progressTrack");
  const progressFill = document.getElementById("progressFill");

  const refBboxMeta = document.getElementById("refBboxMeta");
  const queryBboxMeta = document.getElementById("queryBboxMeta");
  const refCroppedImg = document.getElementById("refCroppedImg");
  const queryCroppedImg = document.getElementById("queryCroppedImg");
  const refCleanedImg = document.getElementById("refCleanedImg");
  const queryCleanedImg = document.getElementById("queryCleanedImg");

  const metricDetection = document.getElementById("metricDetection");
  const metricEngine = document.getElementById("metricEngine");
  const metricDistance = document.getElementById("metricDistance");
  const metricThreshold = document.getElementById("metricThreshold");
  const metricTime = document.getElementById("metricTime");

  // Lightbox
  const lightboxModal = document.getElementById("lightboxModal");
  const lightboxBackdrop = document.getElementById("lightboxBackdrop");
  const lightboxTitle = document.getElementById("lightboxTitle");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxClose = document.getElementById("lightboxClose");

  function setStepper(stage) {
    // stage: "upload" | "processing" | "done"
    [step1, step2, step3].forEach((el) => el.classList.remove("step-active", "step-done"));
    if (stage === "upload") {
      step1.classList.add("step-active");
    } else if (stage === "processing") {
      step1.classList.add("step-done");
      step2.classList.add("step-active");
    } else if (stage === "done") {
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
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }

  function formatDetector(mode) {
    return mode === "yolov8" ? "YOLOv8 Custom Detector" : "OpenCV Contour Fallback";
  }

  function formatEngine(mode) {
    return mode === "siamese_cnn" ? "Custom Siamese CNN" : "MVP Baseline Mode (OpenCV SSIM / ORB)";
  }

  function updateControls() {
    const hasRef = Boolean(state.referenceFile);
    const hasQuery = Boolean(state.queryFile);
    const hasBoth = hasRef && hasQuery;
    const hasAny = hasRef || hasQuery;

    verifyBtn.disabled = !hasBoth;
    swapBtn.classList.toggle("hidden", !hasAny);
    resetBtn.classList.toggle("hidden", !hasAny && resultsSection.classList.contains("hidden"));

    if (hasBoth) {
      actionHint.textContent = "Ready — click above to extract and verify both signatures";
    } else if (hasRef && !hasQuery) {
      actionHint.textContent = "Upload the Target Document (Application / Notebook Page) to continue";
    } else if (!hasRef && hasQuery) {
      actionHint.textContent = "Upload the Reference Document (ID Card) to continue";
    } else {
      actionHint.textContent = "Select both documents to begin verification";
    }
  }

  function applyStatusBadge(status) {
    const isCNN = status.verifier_mode === "siamese_cnn";
    const defaultLabel = isCNN ? "Custom Siamese CNN Active" : "MVP Baseline Mode";
    statusText.textContent = status.status_badge || defaultLabel;
    statusBadge.classList.remove("status-loading", "status-baseline", "status-cnn");
    statusBadge.classList.add(isCNN ? "status-cnn" : "status-baseline");
    if (status.detector_mode) {
      detectorPill.textContent =
        "Detector: " + (status.detector_mode === "yolov8" ? "YOLOv8" : "OpenCV Fallback");
    }
  }

  async function loadStatus() {
    try {
      const res = await fetch(API_BASE + "/api/status");
      if (!res.ok) throw new Error("Status unavailable");
      const data = await res.json();
      applyStatusBadge(data);
    } catch (_err) {
      statusText.textContent = "Server Unavailable";
      statusBadge.classList.remove("status-loading", "status-cnn");
      statusBadge.classList.add("status-baseline");
    }
  }

  function renderSlot(slot, file) {
    const isRef = slot === "reference";
    const cardEl = isRef ? refCard : queryCard;
    const readyEl = isRef ? refReadyPill : queryReadyPill;
    const previewEl = isRef ? refPreview : queryPreview;
    const pdfPreviewEl = isRef ? refPdfPreview : queryPdfPreview;
    const pdfNameEl = isRef ? refPdfName : queryPdfName;
    const pdfMetaEl = isRef ? refPdfMeta : queryPdfMeta;
    const overlayEl = isRef ? refHoverOverlay : queryHoverOverlay;
    const placeholderEl = isRef ? refPlaceholder : queryPlaceholder;
    const fileNameEl = isRef ? refFileName : queryFileName;
    const fileSizeEl = isRef ? refFileSize : queryFileSize;
    const clearBtnEl = isRef ? refClearBtn : queryClearBtn;

    if (isRef && state.refPreviewUrl) {
      URL.revokeObjectURL(state.refPreviewUrl);
      state.refPreviewUrl = null;
    }
    if (!isRef && state.queryPreviewUrl) {
      URL.revokeObjectURL(state.queryPreviewUrl);
      state.queryPreviewUrl = null;
    }

    if (!file) {
      if (isRef) {
        state.referenceFile = null;
        refInput.value = "";
      } else {
        state.queryFile = null;
        queryInput.value = "";
      }
      cardEl.classList.remove("card-ready");
      readyEl.classList.add("hidden");
      overlayEl.classList.add("hidden");
      previewEl.removeAttribute("src");
      previewEl.classList.add("hidden");
      pdfPreviewEl.classList.add("hidden");
      placeholderEl.classList.remove("hidden");
      fileNameEl.textContent = "No file selected";
      fileSizeEl.textContent = "";
      clearBtnEl.classList.add("hidden");
      return;
    }

    if (isRef) state.referenceFile = file;
    else state.queryFile = file;

    cardEl.classList.add("card-ready");
    readyEl.classList.remove("hidden");
    overlayEl.classList.remove("hidden");
    placeholderEl.classList.add("hidden");
    fileNameEl.textContent = file.name;
    fileSizeEl.textContent = "(" + formatFileSize(file.size) + ")";
    clearBtnEl.classList.remove("hidden");

    if (isPdfFile(file)) {
      previewEl.removeAttribute("src");
      previewEl.classList.add("hidden");
      pdfNameEl.textContent = file.name;
      pdfMetaEl.textContent = formatFileSize(file.size) + " · Page 1 rendered at 250 DPI";
      pdfPreviewEl.classList.remove("hidden");
    } else {
      const objectUrl = URL.createObjectURL(file);
      if (isRef) state.refPreviewUrl = objectUrl;
      else state.queryPreviewUrl = objectUrl;
      pdfPreviewEl.classList.add("hidden");
      previewEl.src = objectUrl;
      previewEl.classList.remove("hidden");
    }
  }

  function setFile(slot, file) {
    if (!file) return;
    if (!isSupportedFile(file)) {
      showError("Invalid file type. Please upload an image (PNG, JPG, WEBP) or a PDF document.");
      return;
    }
    clearError();
    renderSlot(slot, file);
    if (resultsSection.classList.contains("hidden")) {
      setStepper("upload");
    }
    updateControls();
  }

  function clearFile(slot) {
    renderSlot(slot, null);
    updateControls();
  }

  function swapDocuments() {
    const tmpRef = state.referenceFile;
    const tmpQuery = state.queryFile;
    renderSlot("reference", tmpQuery);
    renderSlot("query", tmpRef);
    clearError();
    updateControls();
  }

  function resetAll() {
    renderSlot("reference", null);
    renderSlot("query", null);
    clearError();
    loadingSection.classList.add("hidden");
    resultsSection.classList.add("hidden");
    setStepper("upload");
    updateControls();
  }

  function bindDropzone(dropzone, input, slot) {
    dropzone.addEventListener("click", () => input.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        input.click();
      }
    });

    input.addEventListener("change", () => {
      if (input.files && input.files[0]) setFile(slot, input.files[0]);
    });

    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove("dragover");
      });
    });

    dropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files[0]) setFile(slot, files[0]);
    });
  }

  function renderResults(data) {
    applyStatusBadge(data);
    setStepper("done");

    const verdict = (data.verdict || "MANUAL REVIEW").toUpperCase();
    const sim = Math.max(0, Math.min(100, Number(data.similarity_percent || 0)));

    summaryCard.classList.remove("theme-matched", "theme-review", "theme-mismatched");
    verdictBadge.classList.remove("verdict-matched", "verdict-review", "verdict-mismatched");
    progressFill.classList.remove("fill-matched", "fill-review", "fill-mismatched");

    if (verdict === "MATCHED") {
      summaryCard.classList.add("theme-matched");
      verdictBadge.classList.add("verdict-matched");
      progressFill.classList.add("fill-matched");
      verdictNote.textContent = "High structural agreement between the reference and target signatures.";
    } else if (verdict === "MISMATCHED") {
      summaryCard.classList.add("theme-mismatched");
      verdictBadge.classList.add("verdict-mismatched");
      progressFill.classList.add("fill-mismatched");
      verdictNote.textContent = "Significant divergence detected between the two signature specimens.";
    } else {
      summaryCard.classList.add("theme-review");
      verdictBadge.classList.add("verdict-review");
      progressFill.classList.add("fill-review");
      verdictNote.textContent = "Score falls within the review band. Recommend manual examiner verification.";
    }

    verdictBadge.textContent = verdict;
    similarityValue.textContent = sim.toFixed(1);
    progressFill.style.width = sim + "%";
    progressTrack.setAttribute("aria-valuenow", sim.toFixed(1));

    const ref = data.reference || {};
    const query = data.query || {};

    refCroppedImg.src = ref.cropped_image || "";
    refCleanedImg.src = ref.cleaned_image || "";
    queryCroppedImg.src = query.cropped_image || "";
    queryCleanedImg.src = query.cleaned_image || "";

    const refBox = Array.isArray(ref.bbox) ? `[${ref.bbox.join(", ")}]` : "--";
    const refConf = typeof ref.confidence === "number" ? `conf ${ref.confidence.toFixed(2)}` : "";
    refBboxMeta.textContent = `bbox ${refBox} ${refConf}`.trim();

    const queryBox = Array.isArray(query.bbox) ? `[${query.bbox.join(", ")}]` : "--";
    const queryConf = typeof query.confidence === "number" ? `conf ${query.confidence.toFixed(2)}` : "";
    queryBboxMeta.textContent = `bbox ${queryBox} ${queryConf}`.trim();

    metricDetection.textContent = formatDetector(data.detector_mode);
    metricEngine.textContent = formatEngine(data.verifier_mode);
    metricDistance.textContent = Number(data.euclidean_distance || 0).toFixed(4);
    metricThreshold.textContent =
      data.threshold_display ||
      (typeof data.threshold_used === "number" ? data.threshold_used.toFixed(4) : "--");
    metricTime.textContent = Number(data.processing_time_ms || 0).toFixed(2) + " ms";

    resultsSection.classList.remove("hidden");
    resetBtn.classList.remove("hidden");
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function verifySignatures() {
    if (!state.referenceFile || !state.queryFile) return;

    clearError();
    resultsSection.classList.add("hidden");
    loadingSection.classList.remove("hidden");
    setStepper("processing");
    verifyBtn.disabled = true;

    const formData = new FormData();
    formData.append("reference_image", state.referenceFile);
    formData.append("query_image", state.queryFile);

    try {
      const response = await fetch(API_BASE + "/api/verify", {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Verification failed.");
      renderResults(payload);
    } catch (err) {
      setStepper("upload");
      showError(err.message || "Unable to complete signature verification.");
    } finally {
      loadingSection.classList.add("hidden");
      updateControls();
    }
  }

  // Lightbox Zoom
  function openLightbox(title, imgSrc) {
    if (!imgSrc) return;
    lightboxTitle.textContent = title;
    lightboxImg.src = imgSrc;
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
      const title = (card && card.getAttribute("data-zoom-title")) || "Specimen Inspection";
      if (img && img.src) openLightbox(title, img.src);
    });
  });

  lightboxClose.addEventListener("click", closeLightbox);
  lightboxBackdrop.addEventListener("click", closeLightbox);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !lightboxModal.classList.contains("hidden")) {
      closeLightbox();
    }
  });

  // Bindings
  bindDropzone(refDropzone, refInput, "reference");
  bindDropzone(queryDropzone, queryInput, "query");
  refClearBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    clearFile("reference");
  });
  queryClearBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    clearFile("query");
  });
  swapBtn.addEventListener("click", swapDocuments);
  resetBtn.addEventListener("click", resetAll);
  verifyBtn.addEventListener("click", verifySignatures);
  printBtn.addEventListener("click", () => window.print());

  loadStatus();
  updateControls();
})();
