from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import pandas as pd
import pytesseract
from src.metrics import compute_cer_wer
from src.preprocess import preprocess_image

PILOT_DIR = Path("data/pilot")
GT_DIR = Path("data/ground_truth")
META_PATH = Path("data/pilot_metadata.csv")
BASELINE_PATH = Path("results/tables/pilot_baseline.csv")


def main():
    meta = pd.read_csv(META_PATH)
    base = pd.read_csv(BASELINE_PATH).set_index("image_id")
    rows = []
    preview_pair = None

    for _, r in meta.iterrows():
        img = cv2.imread(str(PILOT_DIR / r["filename"]))
        gt = (GT_DIR / r["gt_file"]).read_text(encoding="utf-8")

        proc, info = preprocess_image(img)
        text = pytesseract.image_to_string(proc, lang="tur+eng")
        cer, wer = compute_cer_wer(gt, text)

        raw_cer = base.loc[r["image_id"], "cer_pct"]
        rows.append({
            "image_id": r["image_id"],
            "condition": r["condition"],
            "warped": info["warped"],
            "i_illum": info["i_illum"],
            "raw_cer": raw_cer,
            "proc_cer": round(cer * 100, 2),
            "delta_cer": round(cer * 100 - raw_cer, 2),
        })
        if r["image_id"] == "en_01_soft":
            preview_pair = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB), proc)

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    if preview_pair:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(preview_pair[0]); axes[0].set_title("Raw (en_01_soft)"); axes[0].axis("off")
        axes[1].imshow(preview_pair[1], cmap="gray"); axes[1].set_title("Preprocessed"); axes[1].axis("off")
        plt.tight_layout()
        plt.savefig("results/figures/week2_preprocess_preview.png", dpi=150)
        print("\nSaved results/figures/week2_preprocess_preview.png")


if __name__ == "__main__":
    main()
