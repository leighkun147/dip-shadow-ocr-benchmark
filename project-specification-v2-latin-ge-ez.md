# Project Specification (v2): Cross-Script Micro-Feature-Aware Document Shadow Restoration and Adaptive OCR (Latin & Ge'ez)

**Course:** YZM209 – Digital Image Processing (Samsun University)\
**Repository:** `dip-shadow-ocr-benchmark`\
**Product Name:** ShadowDoc AI\
**Core Deliverable:** A research-grade hybrid classical–deep document restoration pipeline supporting **Turkish (Latin), English (Latin), and Amharic (Ge'ez)**, deployed as a live, stateless, CPU-only cloud web application.

---

## 1. What We Are Building & Why It Matters (Contribution)

### The Core Problem

When a user takes a phone photo of a printed lecture page under uneven lighting, cast shadows, or perspective tilt, standard OCR engines fail badly. Our Week 1–2 pilot tests already confirmed this: raw Tesseract (`tur+eng`) dropped to **68.79% mean CER** overall (**62.92%–100.00%** on full-page desk captures with tilt/shadows vs. **4.75%–6.54%** on close-ups).

For **diacritic-bearing and abugida scripts**, pixel-level shadow removal is not enough. Standard restoration losses (`L1`, `SSIM`) treat every pixel equally. Yet losing or blurring **1–3 pixel character-defining marks** barely changes global `PSNR` or `SSIM` while completely flipping character identity and word meaning:

* **Turkish (Latin):** Detached/edge-attached diacritics (`i↔ı`, `I↔İ`, `c↔ç`, `g↔ğ`, `o↔ö`, `s↔ş`, `u↔ü`, `â/î/û`).
* **Amharic (Ge'ez abugida):** Stroke-fused vowel orders (`ለ/ሉ/ሊ/ላ/ሌ/ል/ሎ`, `በ/ቡ/ቢ/ባ/ቤ/ብ/ቦ`) and minimal-pair top-bar consonants (`ሰ↔ሸ`, `ተ↔ቸ`, `ነ↔ኘ`, `ዘ↔ዠ`, `ከ↔ኸ`).

### Our 4-Level Contribution Hierarchy (Defensible & Reviewer-Proof)

We do **not** claim to invent U-Net, YOLO, Otsu, or cascaded routing. Instead, our contributions are ranked honestly by scientific novelty:

| Rank | Contribution | Claim Type | Exact Definition |
| :--- | :--- | :--- | :--- |
| **1 (Primary)** | **Cross-Script Micro-Feature Illumination Loss (`MF-IllumNet`)** | Methodological | A compact Residual Illumination U-Net predicting a smooth lighting surface $\hat{B}_\theta(I)$ so $I_{\mathrm{clean}} = \mathrm{clip}(I / \hat{B}_\theta(I), 0, 1)$, trained using **automated minimal-pair glyph subtraction** (`W_mf(x,y) = \|render(c) - render(c')\|`) at matching baselines. **Zero extra parameters or inference cost.** Proven via a 2×2 loss ablation (**A:** `L1+SSIM`, **B:** `+W_mf`, **C:** `+Edge`, **D:** `+W_mf+Edge`) plus cross-script transfer tests (`MF-TR`, `MF-AM`, `MF-BOTH`). |
| **2 (Secondary)** | **Quality-Prediction-Based Classical-to-Deep Escalation Cascade** | Systems | A deployable inference policy $J(x, b) = \widehat{\mathrm{CER}}_b(x) + \beta \cdot T_b(x)$ where $\widehat{\mathrm{CER}}_b(x) = f_b(\phi(x))$ is predicted from cheap pre-OCR image features (contrast, shadow severity $I_{\mathrm{illum}}$, Otsu separability $\eta$, blur, contour confidence). Routes easy pages to fast Tier-0 Classical (`LAB/HSV` + `51×51 MORPH_CLOSE`), failed quads to Tier-1 `YOLO-seg` rescue, and hard shadows to Tier-2 `MF-IllumNet`. |
| **3 (Supporting)** | **Paired Cross-Script Shadow-Restoration-to-OCR Protocol** | Dataset / Experimental | Pixel-aligned real printed **TR+EN** and **AM** lecture page pairs (fixed camera/locked exposure + homography/ECC registration check) with strict 3-way document separation (`synthetic train` $\neq$ `real dev` $\neq$ `real test`). Evaluates `CER`, `WER`, confusion-pair **`TDER`** (Turkish), **`GFER`** (Ge'ez Feature-Flip Error Rate), and secondary `PSNR/SSIM` **separately per script**. |
| **4 (Supporting)** | **ONNX FP32 vs. INT8 CPU Deployment & Web Product** | Engineering / Evaluation | Exports `MF-IllumNet`, `YOLO-seg`, and `script_clf` to ONNX Runtime on fixed CPU hardware, measuring both model-level (`PSNR/SSIM`, MB, ms) and pipeline-level (`CER`, `TDER`, `GFER`, end-to-end `p50`/`p95` latency) drift. Deployed as a public web app. |

### The Mathematical Objective (`MF-IllumNet`)

$$
\mathcal{L} = \mathcal{L}_{L1} + \lambda_s \mathcal{L}_{\mathrm{SSIM}} + \lambda_m \frac{\sum_{x,y} W_{\mathrm{mf}}(x,y) \cdot |\hat{I}(x,y) - I(x,y)|}{\sum_{x,y} W_{\mathrm{mf}}(x,y) + \epsilon} + \lambda_e \left\| W_{\mathrm{mf}} \odot \left(\nabla \hat{I} - \nabla I\right) \right\|_1
$$

### How `W_mf(x,y)` Is Generated Automatically (Zero Manual Labeling)

1. Render both characters of a minimal pair using the exact same font, size, and Pillow baseline anchor (`anchor="ls"`).
2. Compute `diff = np.abs(render(char) - render(pair_char))`. Using `abs()` captures **both** added features (dots, cedillas, loops, top bars) **and** shortened/removed strokes (e.g., 6th-order Ge'ez `ል` vs. `ለ`), penalizing both *omission* and *hallucination*.
3. Threshold `diff > 20`, dilate (`3×3` or `5×5`) to cover anti-aliasing edges, paste into the full-page mask canvas, and apply the **exact same homography matrix $H$** used to warp the synthetic shadowed page.

### The 4 Research Questions (RQs)

1. **RQ1 (Micro-Feature Preservation):** Does minimal-pair `W_mf` supervision reduce `TDER` (Turkish), `GFER` (Amharic), and downstream `CER` compared with uniform `L1 + SSIM` and generic edge-aware (`L1 + SSIM + Edge`) training? Does it transfer across unrelated scripts (`MF-TR` $\leftrightarrow$ `MF-AM`)?
2. **RQ2 (Adaptive Inference):** Can a lightweight feature-based predictor $f_b(\phi(x))$ achieve a better OCR accuracy–CPU latency Pareto frontier than Always-Classical, Always-Deep, and Fixed-Threshold escalation?
3. **RQ3 (Synthetic-to-Real Transfer):** How well do multi-font synthetic-trained models generalize to unseen real camera-captured Turkish–English and Amharic documents?
4. **RQ4 (CPU Deployment):** What is the exact trade-off between `FP32` and `INT8` ONNX quantization in restoration fidelity, `TDER`/`GFER`, model size, and end-to-end CPU `p50`/`p95` latency?

### Scope Discipline & Known Disclosed Limitations

* **Primary Benchmark Domain:** Printed Turkish, English, and Amharic documents only. Classroom whiteboards/blackboards live in a separate exploratory folder (`data/exploratory_boards/`) and are **never** mixed into primary tables.
* **Single-Script Routing Only:** We explicitly **never** pass `lang="tur+eng+amh"` in one Tesseract call (mixed Latin/Ethiopic decoding degrades all three). Instead, `src/script_router.py` routes each page to either `tur+eng` or `amh`. Mixed-script pages (Amharic + English sentences on the same sheet) are disclosed as a known v1 limitation.
* **Separate Reporting:** Latin `CER` and Ethiopic `CER` are **never** averaged together into one number, since 1 Ge'ez character encodes a CV syllable rather than 1 Latin letter.
* **Unicode Hygiene:** Normalize Turkish text with `unicodedata.normalize("NFC", text)` before evaluation to avoid Python's `"İ".lower()` two-code-point bug (`'i\u0307'`).

---

## 2. The End Product: What It Is & How People Use It

**ShadowDoc AI** is a **stateless, cloud-hosted web application** (no login, no database—uploaded photos are processed in RAM and never stored).

### User Flow (Step by Step)

1. **Open the Website:** User opens the public HTTPS URL on desktop or phone.
2. **Upload or Snap a Photo:** User drags and drops a shadowed, angled photo of a Turkish, English, or Amharic printed page (or snaps it directly on mobile).
3. **Choose Mode (Default: `Auto`):**
   * `Auto (Cost-Aware Cascade)`: Runs `Tier 0 → Tier 1 (YOLO-seg if needed) → Tier 2 (MF-IllumNet if needed)`.
   * `Classical Fast Path`: Runs Week 1–2 OpenCV code only (`LAB/HSV` warp + `51×51 MORPH_CLOSE` + `Otsu/Adaptive`).
   * `Deep Learning`: Forces `YOLO-seg` + `MF-IllumNet` (`unet_illum.onnx`).
4. **Choose Script:** `Auto (Detect Latin vs. Ge'ez)` | `TR + EN` | `Amharic (Ge'ez)`.
5. **Choose OCR Backend:** `Tesseract 5` (supports `tur+eng` and `amh`) or `EasyOCR` (`tr, en` for Latin pages).
6. **Inspect Results Instantly:**
   * **Before / After Slider:** Raw shadowed upload vs. flattened, shadow-free output.
   * **Detection Overlay Toggle:** Shows the page polygon from `LAB/HSV` or `YOLO-seg`.
   * **Structured Text Tabs:** Reading-order output from `src/layout.py` (headings, paragraphs, bullet lists, supporting both Latin and Ethiopic punctuation `።`, `፣`, `፤`, `፡`) as **Plain Text**, **Markdown**, or **JSON**, rendered with `Noto Sans Ethiopic` so Ge'ez never displays as blank boxes (`□□□`).
   * **Telemetry Bar:** Exact route taken, detected script, confidence, and end-to-end latency in `ms`.

---

## 3. Complete Tech Stack (And Why Each Tool Was Chosen)

### A. Frontend (Zero-Build Static Website)

| Technology | Role | Why We Chose It | What We Rejected (& Why) |
| :--- | :--- | :--- | :--- |
| **HTML5** (`web/index.html`) | Page skeleton: upload dropzone, mode/script/OCR dropdowns, slider, output tabs. | Zero build step, instant to read and debug. | **React / Next.js:** Adds `node_modules`, bundlers, and boilerplate for a single-page app. |
| **CSS3** (`web/style.css`) | Responsive layout, before/after slider, loads **`Noto Sans Ethiopic`** web font. | \~180 lines of clean CSS; ensures Amharic renders cleanly on any browser. | **Tailwind / Bootstrap:** Unnecessary extra toolchain. |
| **Vanilla JavaScript** (`web/app.js`) | Handles file upload, `fetch("/api/process")` with `FormData`, Base64 image rendering, tabs/copy/download. | Full line-by-line visibility from click → HTTP → DOM update. | **Gradio / Streamlit:** Looks generic and hides real HTTP API communication. |

### B. Backend, Optimization & Cloud Hosting

| Technology | Role | Why We Chose It | What We Rejected (& Why) |
| :--- | :--- | :--- | :--- |
| **Python 3.12** | Core language for CV, ML, API, and evaluation. | Matches existing `.venv`, OpenCV, PyTorch, and OCR ecosystem. | **Node.js / Go / C#:** Weak native CV/OCR research ecosystem. |
| **FastAPI + Uvicorn** (`app/main.py`) | Exposes `POST /api/process`, `GET /api/health`, Pydantic validation, serves `web/`. | Typed, fast, auto-generates `/docs` (Swagger) for testing. | **Django:** Unneeded ORM/auth/migrations. **Flask:** Lacks built-in typing and `/docs`. |
| **ONNX Runtime** | Executes `yolo_seg.onnx`, `unet_illum.onnx`, and `script_clf.onnx` on CPU. | Lightweight container, fast CPU inference, powers our RQ4 **FP32 vs. INT8** study. | **Raw PyTorch in Production:** Multi-GB wheels and slow CPU cold starts. |
| **Docker** (`Dockerfile`) | Packages OS deps (`tesseract-ocr-tur`, `tesseract-ocr-amh`, `libgl1`), Python, ONNX models, FastAPI, and `web/`. | Guarantees identical system OCR languages locally and in the cloud. | **Plain `pip install` on PaaS:** Frequently misses OS-level Tesseract packs. |
| **Cloud Host** (e.g., Hugging Face Spaces Docker or small Linux VM) | Serves the public HTTPS web app. | Generous CPU RAM (handles EasyOCR + ONNX without OOM crashes). | **Serverless / 512 MB Free Tiers:** Crashes under OCR/ONNX memory limits. |

### C. Computer Vision, Deep Learning & OCR

| Technology | Role | Why We Chose It | What We Rejected (& Why) |
| :--- | :--- | :--- | :--- |
| **OpenCV (`cv2`) + NumPy** | Perspective warp, LAB/HSV mask, `51×51 MORPH_CLOSE`, Otsu/Adaptive/Sauvola/Bradley-Roth, ECC alignment. | Already built and verified; forms our Tier-0 classical fast path. | Dropping OpenCV: loses core YZM209 curriculum alignment and Week 1–2 work. |
| **Tesseract 5 (`pytesseract`)** | Single-script OCR backend (`lang="tur+eng"` or `lang="amh"`). | Lightweight, standard baseline, native support for both Turkish and Amharic. | Passing `tur+eng+amh` together: degrades accuracy across all three scripts. |
| **EasyOCR (`['tr', 'en']`)** | Deep scene-text OCR (CRAFT + CRNN) for Latin pages; returns `[polygon, text, conf]` boxes. | Clean `pip` install, strong on tilted text, feeds `src/layout.py`. | **PaddleOCR:** Frequent NumPy/Python conflicts. **Amharic in EasyOCR:** Absent from standard pretrained release (Amharic stays Tesseract-only). |
| **PyTorch (Google Colab T4)** | Offline training of `MF-IllumNet` (`A/B/C/D` + cross-script transfer) and `script_clf`. | Clean custom `W_mf` + edge + SSIM loss. Free GPU in Colab. | **BEDSR-Net (\~19.8M params) / GANs:** Too heavy for CPU and prone to hallucinating strokes. |
| **Ultralytics `YOLO11n-seg` / `YOLOv8n-seg`** | Tier-1 geometry rescue segmenting tilted/occluded document polygons. | Nano segmentation model yields exact 4-corner masks and exports cleanly to ONNX. | **YOLO `detect`:** Gives flat boxes (cannot compute homography). **SAM:** Too slow on CPU. |
| **scikit-learn (`Ridge` / `RandomForest`)** | Lightweight CER predictor $f_b(\phi(x))$ for the Tier-0/1/2 escalation cascade. | Low-capacity, interpretable, avoids overfitting small real dev sets. | **End-to-end CNN Router:** Overfits badly on \~5–10 real dev pages. |

---

## 4. Complete Repository Structure

Existing files are marked `[KEEP]`; new files to build are marked `[NEW]`:

```text
dip-shadow-ocr-benchmark/
├── PROJECT_SPEC_V2.md              # [NEW] This final master specification
├── README.md                       # [KEEP + UPDATE] Live URL, headline tables, setup
├── Dockerfile                      # [NEW] OS libs (tesseract-ocr-tur, tesseract-ocr-amh, libgl1)
├── requirements.txt                # [KEEP + SPLIT] Lean production CPU dependencies
├── requirements-train.txt          # [NEW] Colab GPU deps (torch, ultralytics, albumentations)
│
├── data/
│   ├── pilot/                      # [KEEP] 9 pilot images (Week 1–2 history)
│   ├── pilot_metadata.csv          # [KEEP]
│   ├── raw/
│   │   ├── tr_en/                  # [NEXT] ~12–15 printed TR/EN pages x 5 conditions + paired refs
│   │   └── amharic/                # [NEXT] ~10–12 printed AM pages x 5 conditions + paired refs
│   ├── ground_truth/
│   │   ├── tr_en/                  # [KEEP + EXPAND] Exact UTF-8 NFC .txt transcriptions
│   │   └── amharic/                # [NEW] Exact UTF-8 Ge'ez .txt transcriptions
│   ├── exploratory_boards/         # [NEW] Separate whiteboard/blackboard gallery (excluded from tables)
│   └── splits.csv                  # [GENERATED] Page-grouped dev/test split stratified per script
│
├── src/                            # Pure Python core library (ZERO web/HTML code)
│   ├── __init__.py                 # [KEEP]
│   ├── metrics.py                  # [KEEP + EXTEND] NFC norm, CER/WER, TDER, GFER, homophone norm, PSNR/SSIM, ECC align
│   ├── preprocess.py               # [KEEP] Tier-0 LAB/HSV warp + 51x51 MORPH_CLOSE division
│   ├── binarize.py                 # [KEEP] Otsu, Adaptive Gaussian, Bradley-Roth, Sauvola
│   ├── selector.py                 # [KEEP] Baseline rule router (eta, I_illum)
│   ├── mf_masks.py                 # [NEW] Baseline-aligned minimal-pair pixel_diff_mask() for TR & AM
│   ├── script_router.py            # [NEW] ONNX latin/ethiopic classifier + manual override logic
│   ├── dl_detect.py                # [NEW] Tier-1 YOLO-seg ONNX wrapper -> 4-corner polygon
│   ├── dl_enhance.py               # [NEW] Tier-2 MF-IllumNet ONNX wrapper -> clean grayscale
│   ├── router_ml.py                # [NEW] Feature extractor phi(x) + f_b(phi(x)) cost-aware cascade
│   ├── ocr_engines.py              # [NEW] Single-script dispatch: (tur+eng | EasyOCR) vs (amh)
│   ├── layout.py                   # [NEW] Reading-order builder (Latin + Ethiopic punctuation ። ፣)
│   └── pipeline.py                 # [NEW] Master entrypoint: process_document(img, mode, script, ocr_engine)
│
├── notebooks/                      # Run ONLY on Google Colab (T4 GPU)
│   ├── 01_synth_shadows.ipynb      # [NEW] Multi-font TR+AM generator (~2,500–3,000 pairs) + W_mf + crops
│   ├── 02_train_yolo_seg.ipynb     # [NEW] Fine-tunes YOLO11n-seg -> models/yolo_seg.onnx
│   ├── 02b_train_script_clf.ipynb  # [NEW] Tiny 3-conv Latin vs Ethiopic CNN -> models/script_clf.onnx
│   ├── 03_train_mf_illumnet.ipynb  # [NEW] Trains A/B/C/D + MF-TR/MF-AM/MF-BOTH -> ONNX FP32/INT8
│   └── 04_train_router.ipynb       # [NEW] Fits f_b(phi(x)) & plots Pareto frontier (CER vs. latency)
│
├── models/                         # Gitignored binaries (hosted via GitHub Releases / LFS)
│   ├── unet_illum_a_fp32.onnx      # Baseline A (L1 + SSIM)
│   ├── unet_illum_d_fp32.onnx      # Full MF-IllumNet (L1 + SSIM + W_mf + Edge)
│   ├── unet_illum_d_int8.onnx      # Quantized INT8 model for RQ4
│   ├── yolo_seg.onnx               # Tier-1 geometry rescue
│   ├── script_clf.onnx             # ~1 MB Latin vs. Ge'ez crop classifier
│   └── router_cascade.joblib       # Trained feature-based CER predictor
│
├── app/                            # Thin HTTP wrapper (~80–120 lines)
│   └── main.py                     # [NEW] FastAPI (/api/process, /api/health, mounts web/)
│
├── web/                            # Zero-build static frontend (3 files total)
│   ├── index.html                  # [NEW] Upload UI, mode/script/OCR selectors, output tabs
│   ├── style.css                   # [NEW] Responsive layout + slider + Noto Sans Ethiopic font
│   └── app.js                      # [NEW] fetch("/api/process"), renders images + text + telemetry
│
├── scripts/                        # Offline reproducible benchmark & report scripts
│   ├── 01_run_pilot.py             # [KEEP]
│   ├── 02_verify_preprocess.py     # [KEEP]
│   ├── 03_verify_binarize.py       # [KEEP]
│   ├── 04_verify_selector.py       # [KEEP]
│   ├── 05_make_splits.py           # [KEEP + UPDATE] Stratify page-grouped splits per script
│   ├── 06_calibrate_selector.py    # [KEEP]
│   ├── 07_eval_loss_ablation.py    # [NEW] RQ1: Evaluates A/B/C/D & MF-TR/MF-AM/MF-BOTH separately per script
│   ├── 08_eval_cascade.py          # [NEW] RQ2: Always-Classical vs Always-Deep vs Fixed vs Cascade vs Oracle
│   └── 09_benchmark_onnx.py        # [NEW] RQ4: FP32 vs INT8 model & end-to-end p50/p95 CPU latency
│
└── results/                        # Saved figures, CSV tables, and JSON configs
    ├── figures/                    # [KEEP + EXTEND]
    ├── tables/                     # [KEEP + EXTEND] Table A (TR+EN) & Table B (AM) kept separate
    └── selector_config.json        # [GENERATED]
```

---

## 5. Exact Step-by-Step Build Order

1. **Brick 1 — `src/metrics.py` Upgrade:** Add NFC normalization, Turkish confusion-pair `TDER` (`i↔ı`, `I↔İ`, `c↔ç`, `g↔ğ`, `o↔ö`, `s↔ş`, `u↔ü`), Ge'ez `GFER` (vowel-order + top-bar consonant family tables + optional homophone normalization), `PSNR/SSIM`, and ECC alignment check with quick unit tests.
2. **Brick 2 — `src/mf_masks.py` Prototype (Local Check):** Render Turkish and Amharic minimal pairs using `anchor="ls"` and inspect the generated $W_{\mathrm{mf}}$ heatmap PNGs visually before touching Colab.
3. **Brick 3 — Thin Live Website Slice:** Build `src/ocr_engines.py` + `src/layout.py` + `src/pipeline.py` + `app/main.py` + `web/{index.html,style.css,app.js}` wired to your *existing* classical pipeline + single-script OCR (`tur+eng` / `amh`). You get a real working TR/EN/AM website immediately.
4. **Brick 4 — Real Paired Dataset (`data/raw/`):** Shoot printed TR+EN and AM lecture pages (fixed camera, locked exposure, source documents strictly disjoint from synthetic PDFs) and run `05_make_splits.py` stratified per script.
5. **Brick 5 — Colab Synthetic Generator (`01_synth_shadows.ipynb`):** Generate \~2,500–3,000 multi-font TR+AM shadow pairs, exact $W_{\mathrm{mf}}$ maps, YOLO-seg polygon labels, and `latin`/`ethiopic` crops.
6. **Brick 6 — Train Deep Models (`Colab T4`):** Train `script_clf`, `YOLO11n-seg`, and `MF-IllumNet` (`A/B/C/D` + `MF-TR`/`MF-AM`/`MF-BOTH`), run `07_eval_loss_ablation.py`, and export ONNX `FP32` & `INT8`.
7. **Brick 7 — Cost-Aware Cascade (`src/router_ml.py` + `04_train_router.ipynb`):** Fit $f_b(\phi(x))$ and run `08_eval_cascade.py` (Pareto curve + end-to-end `p50`/`p95` CPU latency).
8. **Brick 8 — Dockerize & Deploy:** Run `09_benchmark_onnx.py`, build `Dockerfile` (with `tesseract-ocr-tur` and `tesseract-ocr-amh`), deploy to cloud, and verify the public HTTPS URL.