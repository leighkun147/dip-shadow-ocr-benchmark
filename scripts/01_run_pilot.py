import os
from pathlib import Path
import cv2
import pandas as pd
import pytesseract
from src.metrics import compute_cer_wer, compute_turkish_char_error

PILOT_DIR = Path("data/pilot")
GT_DIR = Path("data/ground_truth")
META_PATH = Path("data/pilot_metadata.csv")
OUT_PATH = Path("results/tables/pilot_baseline.csv")

def main():
    df = pd.read_csv(META_PATH)
    rows = []
    for _, r in df.iterrows():
        img_path = PILOT_DIR / r["filename"]
        gt_path = GT_DIR / r["gt_file"]
        if not img_path.exists() or not gt_path.exists():
            print(f"[SKIP] Missing {img_path} or {gt_path}")
            continue
        img = cv2.imread(str(img_path))
        gt_text = gt_path.read_text(encoding="utf-8")
        ocr_text = pytesseract.image_to_string(img, lang="tur+eng")
        cer, wer = compute_cer_wer(gt_text, ocr_text)
        tr_err = compute_turkish_char_error(gt_text, ocr_text)
        rows.append({
            "image_id": r["image_id"],
            "lang": r["lang"],
            "condition": r["condition"],
            "size_kb": round(os.path.getsize(img_path) / 1024.0, 1),
            "cer_pct": round(cer * 100, 2),
            "wer_pct": round(wer * 100, 2),
            "tr_char_err_pct": round(tr_err * 100, 2) if tr_err is not None else None,
        })
    out_df = pd.DataFrame(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False)
    print("\n=== WEEK 1 PILOT BASELINE (RAW TESSERACT tur+eng) ===")
    print(out_df.to_string(index=False))
    print("\n=== MEAN BY CONDITION ===")
    print(out_df.groupby("condition")[["cer_pct", "wer_pct", "tr_char_err_pct"]].mean().round(2))

if __name__ == "__main__":
    main()
