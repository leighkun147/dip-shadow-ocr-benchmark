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