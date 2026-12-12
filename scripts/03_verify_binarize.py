from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import pandas as pd
import pytesseract
from src.binarize import BINARIZERS, apply_binarizer
from src.metrics import compute_cer_wer
from src.preprocess import preprocess_image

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
    rows = []
    panels = {}

    for _, r in meta.iterrows():
        img = cv2.imread(str(PILOT_DIR / r["filename"]))
        gt = (GT_DIR / r["gt_file"]).read_text(encoding="utf-8")

        proc, info = preprocess_image(img)
        row = {
            "image_id": r["image_id"],
            "condition": r["condition"],
            "raw": base.loc[r["image_id"], "cer_pct"],
            "gray": ocr_cer_pct(proc, gt),
        }

        method_imgs = {}
        for name in BINARIZERS:
            bin_img = apply_binarizer(proc, name)
            row[name] = ocr_cer_pct(bin_img, gt)
            method_imgs[name] = bin_img

        best_m = min(BINARIZERS, key=lambda m: row[m])
        row["best_bin"] = f"{best_m} ({row[best_m]})"
        rows.append(row)

        if r["image_id"] == "en_01_soft":
            panels = {
                f"Raw ({row['raw']}%)": cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                f"Preproc Gray ({row['gray']}%)": proc,
                f"Otsu ({row['otsu']}%)": method_imgs["otsu"],
                f"Adaptive ({row['adaptive']}%)": method_imgs["adaptive"],
                f"Sauvola ({row['sauvola']}%)": method_imgs["sauvola"],
                f"Bradley-Roth ({row['bradley_roth']}%)": method_imgs["bradley_roth"],
            }

    df = pd.DataFrame(rows)
    print("=== PILOT CER (%) BY BINARIZER ===")
    print(df.to_string(index=False))

    num_cols = ["raw", "gray", "otsu", "adaptive", "sauvola", "bradley_roth"]
    print("\n=== MEAN CER (%) OVERALL ===")
    print(df[num_cols].mean().round(2).to_string())

    if panels:
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        for ax, (title, im) in zip(axes.flat, panels.items()):
            ax.imshow(im, cmap=None if im.ndim == 3 else "gray")
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        plt.tight_layout()
        out_fig = Path("results/figures/week2_binarize_comparison.png")
        plt.savefig(out_fig, dpi=150)
        print(f"\nSaved {out_fig}")


if __name__ == "__main__":
    main()
