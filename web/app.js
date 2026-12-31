"use strict";

(() => {
  const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
  const FALLBACK_MODES = [
    "auto",
    "adaptive",
    "bradley_roth",
    "dl_docshadow",
    "dl_yolo_classical",
    "hybrid_cascade",
    "otsu",
    "sauvola"
  ];
  const FALLBACK_LANGUAGES = ["tur+eng", "tur", "eng", "amh"];
  const LANGUAGE_LABELS = {
    "tur+eng": "Turkish + English (Latin)",
    tur: "Turkish (Latin)",
    eng: "English (Latin)",
    amh: "Amharic (Ge'ez)"
  };
  const LANGUAGE_PACKS = {
    "tur+eng": ["tur", "eng"],
    tur: ["tur"],
    eng: ["eng"],
    amh: ["amh"]
  };
  const MODE_LABELS = {
    auto: "Auto — condition-aware",
    adaptive: "Adaptive Gaussian",
    bradley_roth: "Bradley–Roth",
    otsu: "Otsu",
    sauvola: "Sauvola",
    dl_yolo_classical: "YOLO page warp + classical",
    dl_docshadow: "Deep — DocShadow",
    hybrid_cascade: "Hybrid cascade — verify and escalate"
  };

  const byId = (id) => document.getElementById(id);
  const healthBadge = byId("health-badge");
  const healthLabel = byId("health-label");
  const errorBanner = byId("error-banner");
  const processForm = byId("process-form");
  const fileInput = byId("file-input");
  const dropzone = byId("dropzone");
  const filePreview = byId("file-preview");
  const thumbnail = byId("thumbnail");
  const processButton = byId("process-button");
  const buttonLabel = byId("button-label");
  const modeSelect = byId("mode-select");
  const languageSelect = byId("language-select");
  const comparisonSection = byId("comparison-section");
  const comparisonFrame = byId("comparison-frame");
  const afterClip = byId("after-clip");
  const overlayFrame = byId("overlay-frame");
  const overlayToggle = byId("overlay-toggle");
  const outputSection = byId("output-section");
  const outputContent = byId("output-content");
  const copyButton = byId("copy-button");
  const downloadButton = byId("download-button");
  const copyFeedback = byId("copy-feedback");
  const tabs = Array.from(document.querySelectorAll(".tab-button"));

  let selectedFile = null;
  let originalObjectUrl = null;
  let activeFormat = "plain";
  let activeOutputs = { plain: "", markdown: "", json: "" };
  let copyFeedbackTimer = null;

  function showError(message) {
    errorBanner.textContent = message;
    errorBanner.hidden = false;
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.hidden = true;
  }

  function formatBytes(bytes) {
    if (bytes < 1024 * 1024) {
      return `${Math.max(1, Math.round(bytes / 1024))} KB`;
    }
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function updateSubmitState() {
    processButton.disabled = !selectedFile || processButton.classList.contains("is-loading");
  }

  function clearSelectedFile() {
    selectedFile = null;
    fileInput.value = "";
    filePreview.hidden = true;
    thumbnail.removeAttribute("src");
    byId("file-name").textContent = "";
    byId("file-size").textContent = "";
    if (originalObjectUrl) {
      URL.revokeObjectURL(originalObjectUrl);
      originalObjectUrl = null;
    }
    comparisonSection.hidden = true;
    outputSection.hidden = true;
    overlayToggle.disabled = true;
    updateSubmitState();
  }

  function selectFile(file) {
    clearError();
    if (!file) return;
    if (!file.type || !file.type.toLowerCase().startsWith("image/")) {
      showError("Choose a supported image file. The upload must have an image content type.");
      return;
    }
    if (file.size === 0) {
      showError("The selected file is empty.");
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      showError("This file exceeds the 10 MB upload limit.");
      return;
    }

    if (originalObjectUrl) URL.revokeObjectURL(originalObjectUrl);
    selectedFile = file;
    originalObjectUrl = URL.createObjectURL(file);
    thumbnail.src = originalObjectUrl;
    byId("file-name").textContent = file.name;
    byId("file-size").textContent = formatBytes(file.size);
    filePreview.hidden = false;
    updateSubmitState();
  }

  function populateModes(availableModes) {
    const supported = new Set(FALLBACK_MODES);
    const modes = Array.isArray(availableModes)
      ? availableModes.filter((mode) => supported.has(mode))
      : FALLBACK_MODES;
    const selected = modeSelect.value || "auto";
    modeSelect.replaceChildren();
    for (const mode of modes.length ? modes : FALLBACK_MODES) {
      const option = document.createElement("option");
      option.value = mode;
      option.textContent = MODE_LABELS[mode] || mode;
      modeSelect.appendChild(option);
    }
    modeSelect.value = modes.includes(selected) ? selected : "auto";
  }

  function populateLanguages(languageOptions, installedPacks, tesseractAvailable) {
    const supported = new Set(FALLBACK_LANGUAGES);
    const languages = Array.isArray(languageOptions)
      ? languageOptions.filter((language) => supported.has(language))
      : FALLBACK_LANGUAGES;
    const availablePacks = new Set(
      tesseractAvailable && Array.isArray(installedPacks) ? installedPacks : []
    );
    const selected = languageSelect.value || "tur+eng";
    languageSelect.replaceChildren();
    const displayedLanguages = languages.length ? languages : FALLBACK_LANGUAGES;
    for (const language of displayedLanguages) {
      const missing = (LANGUAGE_PACKS[language] || []).filter(
        (pack) => !availablePacks.has(pack)
      );
      const option = document.createElement("option");
      option.value = language;
      option.textContent = missing.length
        ? `${LANGUAGE_LABELS[language]} — missing ${missing.join(", ")}`
        : LANGUAGE_LABELS[language];
      option.disabled = missing.length > 0;
      languageSelect.appendChild(option);
    }
    const enabled = displayedLanguages.filter((language) =>
      (LANGUAGE_PACKS[language] || []).every((pack) => availablePacks.has(pack))
    );
    if (enabled.includes(selected)) {
      languageSelect.value = selected;
    } else if (enabled.length) {
      languageSelect.value = enabled[0];
    } else {
      languageSelect.selectedIndex = 0;
    }
  }

  async function checkHealth() {
    try {
      const response = await fetch("/api/health");
      if (!response.ok) throw new Error(`Backend returned HTTP ${response.status}.`);
      const health = await response.json();
      populateModes(health.available_modes);
      populateLanguages(
        health.language_options,
        health.tesseract_languages,
        health.tesseract_available
      );
      if (health.status === "ok" && health.tesseract_available) {
        healthBadge.dataset.state = "online";
        healthLabel.textContent = "Backend online";
      } else {
        healthBadge.dataset.state = "partial";
        healthLabel.textContent = "Backend online · OCR packs unavailable";
      }
    } catch (error) {
      healthBadge.dataset.state = "offline";
      healthLabel.textContent = "Backend unavailable";
      showError(`Could not check the backend: ${error.message}`);
    }
  }

  function setLoading(isLoading) {
    processButton.classList.toggle("is-loading", isLoading);
    processButton.setAttribute("aria-busy", String(isLoading));
    buttonLabel.textContent = isLoading ? "Processing…" : "Process document";
    updateSubmitState();
  }

  function imageDataUrl(rawBase64) {
    return `data:image/png;base64,${rawBase64}`;
  }

  function renderMetrics(result) {
    byId("metric-method").textContent = result.selected_method || "—";
    byId("metric-count").textContent = String(result.ocr_count ?? result.ocr_items?.length ?? 0);
    const timings = result.timings_ms || {};
    const timingNames = [
      ["preprocess", "Pre"],
      ["binarize_or_select", "Select"],
      ["ocr", "OCR"],
      ["layout", "Layout"],
      ["total", "Total"]
    ];
    byId("metric-timings").textContent = timingNames
      .filter(([key]) => Number.isFinite(Number(timings[key])))
      .map(([key, label]) => `${label} ${Number(timings[key]).toFixed(1)}`)
      .join(" · ") || "Unavailable";
  }

  function renderResult(result, file) {
    byId("before-image").src = originalObjectUrl || URL.createObjectURL(file);
    byId("after-image").src = imageDataUrl(result.cleaned_img_base64);
    byId("overlay-image").src = imageDataUrl(result.overlay_img_base64);
    comparisonSection.hidden = false;
    outputSection.hidden = false;
    overlayToggle.disabled = false;
    overlayToggle.setAttribute("aria-pressed", "false");
    overlayToggle.textContent = "Show OCR boxes";
    comparisonFrame.hidden = false;
    overlayFrame.hidden = true;
    byId("comparison-slider").disabled = false;
    afterClip.style.clipPath = "inset(0 50% 0 0)";

    let formattedJson = result.layout_json || "{}";
    try {
      formattedJson = JSON.stringify(JSON.parse(formattedJson), null, 2);
    } catch {
      formattedJson = String(formattedJson);
    }
    activeOutputs = {
      plain: String(result.plain_text || ""),
      markdown: String(result.markdown || ""),
      json: formattedJson
    };
    renderActiveOutput();
    renderMetrics(result);
  }

  function renderActiveOutput() {
    outputContent.textContent = activeOutputs[activeFormat];
    const activeTab = tabs.find((tab) => tab.dataset.format === activeFormat);
    if (activeTab) outputContent.setAttribute("aria-labelledby", activeTab.id);
  }

  function showTab(tab) {
    activeFormat = tab.dataset.format;
    for (const candidate of tabs) {
      const selected = candidate === tab;
      candidate.classList.toggle("is-active", selected);
      candidate.setAttribute("aria-selected", String(selected));
      candidate.tabIndex = selected ? 0 : -1;
    }
    renderActiveOutput();
  }

  async function copyActiveOutput() {
    const text = activeOutputs[activeFormat];
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        const temporary = document.createElement("textarea");
        temporary.value = text;
        temporary.setAttribute("readonly", "");
        temporary.style.position = "fixed";
        temporary.style.opacity = "0";
        document.body.appendChild(temporary);
        temporary.select();
        const copied = document.execCommand("copy");
        temporary.remove();
        if (!copied) throw new Error("Clipboard access was denied.");
      }
      copyFeedback.textContent = "Copied";
    } catch {
      copyFeedback.textContent = "Copy unavailable";
    }
    window.clearTimeout(copyFeedbackTimer);
    copyFeedbackTimer = window.setTimeout(() => {
      copyFeedback.textContent = "";
    }, 1800);
  }

  function downloadActiveOutput() {
    const extensions = { plain: "txt", markdown: "md", json: "json" };
    const mimeTypes = {
      plain: "text/plain;charset=utf-8",
      markdown: "text/markdown;charset=utf-8",
      json: "application/json;charset=utf-8"
    };
    const blob = new Blob([activeOutputs[activeFormat]], {
      type: mimeTypes[activeFormat]
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `shadowdoc-result.${extensions[activeFormat]}`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  }

  processForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearError();
    if (!selectedFile) {
      showError("Choose an image before processing.");
      return;
    }

    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("mode", modeSelect.value);
    formData.append("lang", languageSelect.value);
    setLoading(true);
    try {
      const response = await fetch("/api/process", {
        method: "POST",
        body: formData
      });
      let payload;
      try {
        payload = await response.json();
      } catch {
        payload = {};
      }
      if (!response.ok) {
        throw new Error(payload.detail || `Request failed with HTTP ${response.status}.`);
      }
      renderResult(payload, selectedFile);
    } catch (error) {
      showError(
        error instanceof TypeError
          ? "Could not reach the backend. Check your connection and try again."
          : error.message
      );
    } finally {
      setLoading(false);
    }
  });

  fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));
  byId("remove-file").addEventListener("click", clearSelectedFile);

  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });
  for (const eventName of ["dragenter", "dragover"]) {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragging");
    });
  }
  for (const eventName of ["dragleave", "drop"]) {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragging");
    });
  }
  dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (file) selectFile(file);
  });

  byId("comparison-slider").addEventListener("input", (event) => {
    afterClip.style.clipPath = `inset(0 ${100 - Number(event.target.value)}% 0 0)`;
  });
  overlayToggle.addEventListener("click", () => {
    const showingOverlay = overlayToggle.getAttribute("aria-pressed") !== "true";
    overlayToggle.setAttribute("aria-pressed", String(showingOverlay));
    overlayToggle.textContent = showingOverlay ? "Show comparison" : "Show OCR boxes";
    comparisonFrame.hidden = showingOverlay;
    overlayFrame.hidden = !showingOverlay;
    byId("comparison-slider").disabled = showingOverlay;
  });
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => showTab(tab));
    tab.addEventListener("keydown", (event) => {
      if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
        event.preventDefault();
        const direction = event.key === "ArrowRight" ? 1 : -1;
        const currentIndex = tabs.indexOf(tab);
        const nextTab = tabs[(currentIndex + direction + tabs.length) % tabs.length];
        showTab(nextTab);
        nextTab.focus();
      }
    });
  });
  copyButton.addEventListener("click", copyActiveOutput);
  downloadButton.addEventListener("click", downloadActiveOutput);

  checkHealth();
})();
