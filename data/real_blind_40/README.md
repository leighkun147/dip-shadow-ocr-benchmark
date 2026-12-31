# Blind real-photo benchmark input

Drop the 40 collected images and their UTF-8 ground truth into this directory:

```text
data/real_blind_40/
├── images/
│   ├── page_001.jpg
│   └── ...
├── gt/
│   ├── page_001.txt
│   └── ...
└── manifest.csv
```

`manifest.csv` must have these columns:

| Column | Meaning |
|---|---|
| `image_path` | Image path relative to `manifest.csv`, for example `images/page_001.jpg` |
| `gt_path` | UTF-8 text path relative to `manifest.csv`, for example `gt/page_001.txt` |
| `lang` | `eng`, `tur`, `amh`, or `mix` (`mix` runs Tesseract `tur+eng`) |
| `condition` | `clean`, `soft`, `hard`, or `tilt` |

Use one row per page. Keep each ground-truth file paired with exactly one image,
and record the condition labels before running the benchmark. No image renaming
or source-code edits are required; run:

```bash
PYTHONPATH=. python scripts/run_race_a.py \
  --manifest data/real_blind_40/manifest.csv \
  --output-dir results
```

The script writes `race_a_per_page.csv` and `race_a_summary.csv` inside the
requested output directory. It uses CPU ONNX inference and requires the local
Tesseract packs matching the languages in the manifest.
