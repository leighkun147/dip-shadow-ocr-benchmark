from pathlib import Path
import cv2
import pandas as pd
import pytesseract
from src.binarize import apply_binarizer
from src.metrics import compute_cer_wer
from src.preprocess import preprocess_image
from src.selector import SelectorConfig, enhance_document

PILOT_DIR = Path("data/pilot")
GT_DIR = Path("data/ground_truth")
META_PATH = Path("data/pilot_metadata.csv")
BASELINE_PATH = Path("results/tables/pilot_baseline.csv")


def ocr_cer_pct(img, gt: str) -> float:
    text = pytesseract.image_to_string(img, lang="tur+eng")
    cer, _ = compute_cer_wer(gt, text)
    return round(cer * 100.0, 2)


def main():
    meta = pd.read_csv(META_PATH)
    base = pd.read_csv(BASELINE_PATH).set_index("image_id")
    cfg = SelectorConfig()
    rows = []

    for _, r in meta.iterrows():
        img = cv2.imread(str(PILOT_DIR / r["filename"]))
        gt = (GT_DIR / r["gt_file"]).read_text(encoding="utf-8")

        proc, _ = preprocess_image(img)
        sel_img, info = enhance_document(img, config=cfg)

        rows.append({
            "image_id": r["image_id"],
            "condition": r["condition"],
            "i_illum": info["i_illum"],
            "eta": info["eta"],
            "route": info["selected_method"],
            "raw": base.loc[r["image_id"], "cer_pct"],
            "otsu": ocr_cer_pct(apply_binarizer(proc, "otsu"), gt),
            "adaptive": ocr_cer_pct(apply_binarizer(proc, "adaptive"), gt),
            "selector": ocr_cer_pct(sel_img, gt),
        })

    df = pd.DataFrame(rows)
    print("=== PILOT ADAPTIVE SELECTOR DRY RUN ===")
    print(df.to_string(index=False))

    print("\n=== MEAN CER (%) ===")
    print(df[["raw", "otsu", "adaptive", "selector"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
