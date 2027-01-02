# YZM209 – Shadow Removal & Adaptive OCR Preprocessing Benchmark

![Python](https://img.shields.io/badge/Python-3.12-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Classical%20DIP-green)
![Tesseract](https://img.shields.io/badge/Tesseract-tur%2Beng-orange)

**Türkçe Başlık:** Türkçe-İngilizce Ders Notlarında Gölge Giderme ve Uyarlamalı Optik Karakter Tanıma Ön İşleme Kıyaslaması  
**Author:** Leykun Hailemichael Hagos (`9241478125`) — Samsun Üniversitesi, Yazılım Mühendisliği  
**Instructor:** Doç. Dr. Muammer Türkoğlu · **Term:** 2026–2027 Fall

## Overview
CPU-only document enhancement and OCR benchmark for Turkish–English lecture notes and whiteboard photos. It combines classical Digital Image Processing, YOLO/DocShadow ONNX models, and a verify-and-escalate cascade. Classical selection uses Otsu separability ($\eta = \sigma_B^2 / \sigma_T^2$) and illumination non-uniformity ($I_{\mathrm{illum}} = (P_{95}(B) - P_5(B)) / (\mathrm{median}(B) + \varepsilon)$).

## Processing Modes
- `auto`, `otsu`, `adaptive`, `sauvola`, and `bradley_roth` for the established classical path.
- `dl_yolo_classical` and `dl_docshadow` for CPU ONNX page segmentation and shadow removal.
- `hybrid_cascade` for classical geometry first, ONNX fallback/escalation, and a text-coverage-aware OCR safety lock. Its classical fast lane shares the `auto` selector.

OCR-facing DocShadow modes transfer its low-frequency illumination correction onto the original-resolution page to preserve small ink details; direct DocShadow benchmarks can still request the resized model output.

Inference uses OpenCV, NumPy, ONNX Runtime, and Tesseract; the optional router uses scikit-learn/joblib. YOLO training/export is a separate GPU/Colab workflow (`scripts/train_yolo_ablation.py`).

## Synthetic Router Data
```bash
PYTHONPATH=. python scripts/generate_synthetic.py
PYTHONPATH=. python scripts/train_router.py
```
The generator writes clean and shadowed English, Turkish, and Amharic PNGs with exact UTF-8 ground truth. Amharic generation requires Noto Sans Ethiopic or Abyssinica SIL; router training needs the DocShadow ONNX model and matching Tesseract language packs.
Generated pages include mild Gaussian capture blur and a JPEG cycle. Router training consumes illumination/shadow features only and rejects manifests or samples under `data/real_blind_40/` to keep the blind evaluation set isolated.

## Race A
The blind-photo manifest contract and folder layout are documented in
[`data/real_blind_40/README.md`](./data/real_blind_40/README.md). To smoke-test
the five-mode harness on four synthetic pages per language:
```bash
PYTHONPATH=. python scripts/run_race_a.py \
  --manifest data/synthetic/manifest.csv \
  --limit-per-language 4 \
  --output-dir results/race_a_smoke
```
The Race A CSVs report preprocessing, OCR, total, and wrapper CPU timings separately.
Race A accepts the six frozen evaluation conditions: `clean`, `soft`, `hard`,
`tilt`, `wood_flat`, and `wood_tilt`.

## Final Frozen Evaluation Results

The following results are from the frozen 42-photo blind evaluation (7 pages
per condition). Race A and Race B use the photos only for evaluation; the
router was trained and evaluated on synthetic data only. No model or threshold
was fit using `data/real_blind_40/`.

### Environment and verification

| Item | Value |
| :--- | :--- |
| CPU / RAM | Intel Core Ultra 7 258V, 8 logical CPUs / 32.16 GB |
| Python / OpenCV / ONNX Runtime / Tesseract | 3.12.3 / 5.1.0 / 1.32.0 / 5.3.4 |
| Tesseract language packs | `eng`, `tur`, `amh` |
| Unit tests | 104 passed, 0 failed, 50 subtests passed |
| Race A set | 42 photos: 12 `eng`, 12 `tur`, 12 `amh`, 6 `mix` |

### Race A overall

CER and TDER are percentages. Timings are per page; warp failures are counts.

| Mode | CER | TDER | Warp failures | DocShadow calls | Preprocess ms | OCR ms | Total ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 69.75 | 82.96 | 0 | 0.00% | 0.00 | 525.09 | 525.09 |
| `classical_auto` | 51.54 | 65.72 | 10 | 0.00% | 49.48 | 1013.09 | 1065.44 |
| `classical_sauvola` | 54.52 | 72.34 | 10 | 0.00% | 71.98 | 1043.53 | 1118.31 |
| `ai_only` | 55.38 | 76.27 | 0 | 100.00% | 1087.66 | 752.01 | 1841.57 |
| `hybrid_cascade` | **48.93** | **63.96** | **0** | 73.81% | 614.48 | 1951.86 | 2569.02 |

`hybrid_cascade` had the lowest overall CER and zero warp failures. The
production `models/yolo_doc_seg.onnx` checkpoint was explicitly selected for
both `ai_only` and `hybrid_cascade`.

### Race A CER / TDER by condition

Each cell is `CER% / TDER%`; `n/a` means no Turkish-diacritic metric applies.

| Condition | `raw` | `classical_auto` | `classical_sauvola` | `ai_only` | `hybrid_cascade` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `clean` | 19.67 / 39.75 | 13.54 / 16.63 | 13.78 / 24.99 | 13.80 / 31.54 | **12.63 / 16.63** |
| `soft` | 92.97 / 94.78 | 51.23 / 78.24 | 53.83 / 79.45 | 66.68 / 93.90 | **51.23 / 78.24** |
| `hard` | 67.79 / 85.38 | **16.90 / 26.40** | 25.77 / 48.75 | 43.58 / 66.16 | **16.90 / 26.40** |
| `tilt` | 98.97 / 99.73 | 69.83 / 86.44 | 73.75 / 93.52 | 79.84 / 93.83 | **68.16 / 86.44** |
| `wood_flat` | 51.15 / 82.67 | 71.15 / 90.30 | 70.60 / 90.09 | **55.65 / 82.21** | 69.48 / 82.82 |
| `wood_tilt` | 87.96 / 95.44 | 86.62 / 96.32 | 89.38 / 97.27 | **72.72 / 90.01** | 75.18 / 93.25 |

### Race A CER / TDER by language

Each cell is `CER% / TDER%`; TDER is not applicable to `eng` or `amh`.

| Language | `raw` | `classical_auto` | `classical_sauvola` | `ai_only` | `hybrid_cascade` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `eng` (12 pages) | 66.74 / n/a | 41.91 / n/a | 45.13 / n/a | 49.48 / n/a | **39.01 / n/a** |
| `tur` (12 pages) | 80.72 / 83.80 | 55.12 / 66.07 | 61.76 / 73.43 | 63.27 / 75.11 | **53.20 / 63.74** |
| `amh` (12 pages) | 60.59 / n/a | 55.98 / n/a | 56.32 / n/a | **47.82 / n/a** | 52.05 / n/a |
| `mix` (6 pages) | 72.16 / 81.28 | 54.78 / 65.02 | 55.22 / 70.16 | 66.49 / 78.60 | **53.99 / 64.40** |

### Clean pages and page-level cases

Hybrid-minus-Classical-Auto CER deltas on the seven clean pages:

| Image | Auto CER | Hybrid CER | Delta (percentage points) | DocShadow called |
| :--- | ---: | ---: | ---: | :--- |
| `P1_en_clean.jpg` | 17.62 | 12.83 | -4.80 | No |
| `P2_en_clean.jpg` | 6.54 | 6.54 | +0.00 | No |
| `P3_tr_clean.jpg` | 5.33 | 5.33 | +0.00 | No |
| `P4_tr_clean.jpg` | 31.52 | 30.00 | -1.52 | Yes |
| `P5_mix_clean.jpg` | 12.03 | 12.03 | +0.00 | No |
| `P6_am_clean.jpg` | 11.25 | 11.25 | +0.00 | No |
| `P7_am_clean.jpg` | 10.46 | 10.46 | +0.00 | No |

Hybrid produced 9 light-wood YOLO warp rescues: 3 on `wood_flat` and 6 on
`wood_tilt`. The largest hybrid CER reductions versus raw included
`P3_tr_hard.jpg` (92.27% to 17.01%), `P2_en_hard.jpg` (90.87% to 16.80%), and
`P2_en_soft.jpg` (92.00% to 23.73%). The largest reported regression against
Classical Auto was `P7_am_wood_flat.jpg` (+0.84 percentage points).

### Race B: matched YOLO ablation and production checkpoint

All rows were evaluated on the same 42 photos. The OCR-regression count is
based on the script's confidence/text-length proxy because Race B has no
ground-truth text.

| Model | ONNX MB | CPU ms/image | Warp rescues | Clean-page clips | OCR regressions | Val mask mAP50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv5n (matched) | 7.970 | 30.853 | 1 | 2 | 1 | 0.995 |
| YOLOv8n (matched) | 13.711 | 64.964 | 8 | 3 | 1 | 1.000 |
| YOLO11n (matched) | 11.595 | 59.914 | 8 | 1 | 1 | 1.000 |
| YOLO11 production (`yolo_doc_seg.onnx`) | 11.686 | 65.355 | 10 | 0 | 1 | 1.000 |

The production checkpoint is reported separately and is not part of the
matched three-generation comparison.

### Jung visual-fidelity benchmark

| Method | Images | Mean PSNR (dB) | Mean SSIM | Mean CPU ms/image |
| :--- | ---: | ---: | ---: | ---: |
| Classical 51 | 20 | 21.090 | 0.8332 | 15.43 |
| DocShadow ONNX | 20 | 17.548 | 0.8395 | 457.81 |
| Raw | 20 | 13.094 | 0.7942 | 0.00 |

The per-image values for all three methods are in
[`dl_paired_benchmark.csv`](results/final_report_bundle/tables/dl_paired_benchmark.csv).

### Synthetic cross-script evaluation and router

CER/TDER below are synthetic-set means. `n/a` indicates TDER does not apply.

| Script | Shadow | Points | Classical CER | DocShadow CER | Classical TDER | DocShadow TDER |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `amh` | hard cast | 9 | 1.71 | 2.50 | n/a | n/a |
| `amh` | none | 1 | 1.65 | 2.75 | n/a | n/a |
| `amh` | soft ramp | 9 | 2.14 | 2.38 | n/a | n/a |
| `eng` | hard cast | 9 | 0.00 | 0.98 | n/a | n/a |
| `eng` | none | 1 | 0.00 | 0.00 | n/a | n/a |
| `eng` | soft ramp | 9 | 0.00 | 0.00 | n/a | n/a |
| `tur` | hard cast | 9 | 1.70 | 2.48 | 2.74 | 3.70 |
| `tur` | none | 1 | 1.76 | 1.76 | 2.90 | 2.90 |
| `tur` | soft ramp | 9 | 1.70 | 1.76 | 2.58 | 2.90 |

The router evaluated 57 synthetic samples; training-set accuracy was 78.9%
(in-sample, not a generalization estimate). Its six input features are
`i_illum`, `eta`, `shadow_grad_p95`, `dark_blob_ratio`, `residual_illum`, and
`stain_ratio`. The learned tree selects Classical at `i_illum <= 0.32`,
DocShadow for `0.32 < i_illum <= 0.55`, and Classical above `0.55`; the
low-illumination branch is Classical for both `eta` branches.

### Models and figures

ONNX sizes use decimal MB. These frozen model files remain gitignored.

| Model | Size (MB) |
| :--- | ---: |
| DocShadow | 120.042 |
| Shadow router tree (`shadow_router_tree.joblib`) | 0.003 |
| YOLOv5n matched | 7.970 |
| YOLOv8n matched | 13.711 |
| YOLO11n matched | 11.595 |
| YOLO11 production | 11.686 |

The reproducible bundle builder writes the machine-readable evidence, raw
benchmark outputs, and five 300-DPI figures to
`results/final_report_bundle/`. Figure files are `fig1_race_a_pareto.png`,
`fig2_condition_language_bars.png`, `fig3_race_b_yolo_ablation.png`,
`fig4_synthetic_script_curves.png`, and `fig5_visual_rescue_strips.png`.
Rebuild it with:

```bash
PYTHONPATH=. .venv/bin/python scripts/build_final_bundle.py
```

### Final benchmark figures

These publication figures show the 42-page Race A and Race B results, synthetic
cross-script behavior, and real-page examples.

| Race A accuracy / preprocessing trade-off | Race A condition and language results |
| :---: | :---: |
| ![Race A Pareto graph: mean preprocessing time versus CER](results/final_report_bundle/figures/fig1_race_a_pareto.png) | ![Race A CER by acquisition condition and language](results/final_report_bundle/figures/fig2_condition_language_bars.png) |

| Matched YOLO ablation | Synthetic script curves |
| :---: | :---: |
| ![Race B YOLOv5n, YOLOv8n, and YOLO11n comparison](results/final_report_bundle/figures/fig3_race_b_yolo_ablation.png) | ![Synthetic CER and Turkish TDER across shadow severities](results/final_report_bundle/figures/fig4_synthetic_script_curves.png) |

**Real-page visual comparison** (Raw, Classical Auto, AI Only, Hybrid Cascade;
each title shows the measured per-page CER):

![Real-page visual rescue strips for English wood tilt, Turkish hard shadow, and Amharic soft shadow](results/final_report_bundle/figures/fig5_visual_rescue_strips.png)

### DocShadow support figures

These support comparisons include the public shadow examples and the paired
classical-versus-DocShadow visual benchmark.

| Classical and DocShadow comparison | Public shadow samples |
| :---: | :---: |
| ![Classical and DocShadow comparison on paired document images](results/figures/dl_vs_classical_comparison.png) | ![Public shadow sample images used for DocShadow evaluation](results/figures/dl_public_shadow_samples.png) |

### Project development and school-report figures

The following milestone, test, UI, and report-appendix visuals are included
for a complete view of the project work. The Week 1 pilot samples are shown in
the section below.

#### Metrics, OCR, and pipeline milestones

| Turkish TDER / NFC tests | Geez GFER tests |
| :---: | :---: |
| ![Turkish TDER and NFC test results](results/figures/m02_turkish_tder_nfc_tests.png) | ![Geez GFER test results](results/figures/m03_geez_gfer_tests.png) |

| PSNR / SSIM alignment | OCR engines |
| :---: | :---: |
| ![PSNR and SSIM alignment tests](results/figures/m04_psnr_ssim_alignment_tests..png) | ![OCR engine comparison tests](results/figures/m05_ocr_engines_tests.png) |

| Layout tests | Pipeline tests |
| :---: | :---: |
| ![Document layout tests](results/figures/m06_layout_tests.png) | ![Document pipeline tests](results/figures/m07_pipeline_tests.png) |

| FastAPI documentation | FastAPI tests |
| :---: | :---: |
| ![FastAPI documentation preview](results/figures/m08_fastapi_docs.png) | ![FastAPI test results](results/figures/m08_fastapi_tests.png) |

| Web tests | Web UI |
| :---: | :---: |
| ![Web application test results](results/figures/m09_web_tests.png) | ![Web application interface](results/figures/m09_web_ui.png) |

#### Week 1 / Week 2 preprocessing

| Week 1 pilot terminal | Binarization comparison |
| :---: | :---: |
| ![Week 1 pilot benchmark terminal output](results/figures/week1_pilot_terminal.png) | ![Week 2 binarization comparison](results/figures/week2_binarize_comparison.png) |

| Binarization terminal | Preprocessing preview |
| :---: | :---: |
| ![Week 2 binarization terminal output](results/figures/week2_binarize_terminal.png) | ![Week 2 preprocessing preview](results/figures/week2_preprocess_preview.png) |

| Preprocessing terminal | Selector terminal |
| :---: | :---: |
| ![Week 2 preprocessing terminal output](results/figures/week2_preprocess_terminal.png) | ![Week 2 selector terminal output](results/figures/week2_selector_terminal.png) |

#### Final report and appendix visuals

| API and web UI | M02 / M03 appendix |
| :---: | :---: |
| ![API and web UI report figure](results/figures/report2/api_and_web_ui.png) | ![M02 and M03 report appendix](results/figures/report2/ek_a_m02_m03.png) |

| M04 / M06 appendix | M07 / M08 appendix |
| :---: | :---: |
| ![M04 and M06 report appendix](results/figures/report2/ek_a_m04_m06.png) | ![M07 and M08 report appendix](results/figures/report2/ek_a_m07_m08.png) |

| Week 2 terminal appendix |
| :---: |
| ![Week 2 terminal report appendix](results/figures/report2/ek_a_week2_terminals.png) |

## Week 1 Pilot Baseline (Raw Tesseract `tur+eng`)

![Week 1 Pilot Samples](results/figures/week1_pilot_samples.png)

| Condition | Mean CER (%) | Mean WER (%) | TR Diacritic Err (%) |
| :--- | :---: | :---: | :---: |
| `closeup` | **5.64** | **11.64** | **13.64** |
| `dim` | 62.92 | 77.28 | — |
| `soft_shadow` | 84.74 | 96.39 | — |
| `clean` (full page) | 87.60 | 95.65 | 100.00 |
| `tilted` | 94.98 | 98.30 | 100.00 |

## Quick Reproduction
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sudo apt-get install -y tesseract-ocr tesseract-ocr-tur tesseract-ocr-eng
PYTHONPATH=. python scripts/01_run_pilot.py
```

## Roadmap (`H1`–`H4`)
- [x] **Week 1 (`H1`, `H3`):** Repo setup, 9-photo TR/EN pilot set, `src/metrics.py`, and raw Tesseract baseline.
- [ ] **Week 2 (`H1`, `H2`):** 100+ dataset (incl. whiteboard/handwritten), `preprocess.py`, `binarize.py`, `selector.py`, 30% page-grouped dev calibration.
- [ ] **Week 3 (`H3`):** Full ablation vs. Otsu, Adaptive, Sauvola, Bradley-Roth + Turkish diacritic (`ç, ğ, ı, ö, ş, ü`) error analysis on 70% test split.
- [ ] **Week 4 (`H4`):** Thin CPU FastAPI service (`POST /enhance`), Docker, warm latency (`mean`, `median`, `p95`) vs. size and CER.

## References
[1] Otsu (1979) · [2] Sauvola & Pietikäinen (2000) · [3] Bako et al. (2016) · [4] Kligler et al. (2018) · [5] Lin et al. (2020, BEDSR-Net) · [6] Smith (2007, Tesseract)