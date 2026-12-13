import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytesseract
from src.binarize import BINARIZERS, apply_binarizer
from src.metrics import compute_cer_wer
from src.preprocess import preprocess_image
from src.selector import SelectorConfig, choose_binarizer, compute_otsu_eta


def ocr_cer_pct(img, gt: str) -> float:
    text = pytesseract.image_to_string(img, lang="tur+eng")
    cer, _ = compute_cer_wer(gt, text)
    return cer * 100.0


def main():
    parser = argparse.ArgumentParser(description="Calibrate selector thresholds on the 30% dev split.")
    parser.add_argument("--splits", type=Path, default=Path("data/splits.csv"))
    parser.add_argument("--img-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--gt-dir", type=Path, default=Path("data/ground_truth"))
    parser.add_argument("--config-out", type=Path, default=Path("results/selector_config.json"))
    parser.add_argument("--table-out", type=Path, default=Path("results/tables/dev_calibration.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.splits)
    dev = df[df["split"] == "dev"].copy()
    if dev.empty:
        raise ValueError("No rows with split == 'dev' found.")

    records = []
    for _, r in dev.iterrows():
        img = cv2.imread(str(args.img_dir / r["filename"]))
        if img is None:
            raise FileNotFoundError(f"Missing image: {args.img_dir / r['filename']}")
        gt = (args.gt_dir / r["gt_file"]).read_text(encoding="utf-8")

        raw_cer = ocr_cer_pct(img, gt)
        proc, pre_info = preprocess_image(img)
        eta = compute_otsu_eta(proc)

        rec = {
            "image_id": r["image_id"],
            "condition": r["condition"],
            "eta": round(eta, 4),
            "i_illum": pre_info["i_illum"],
            "raw": round(raw_cer, 2),
        }
        for name in BINARIZERS:
            rec[name] = round(ocr_cer_pct(apply_binarizer(proc, name), gt), 2)
        records.append(rec)

    dev_df = pd.DataFrame(records)
    args.table_out.parent.mkdir(parents=True, exist_ok=True)
    dev_df.to_csv(args.table_out, index=False)

    eta_grid = np.round(np.linspace(0.55, 0.85, 13), 3)
    illum_grid = np.round(np.linspace(0.20, 0.65, 10), 3)
    local_candidates = ["adaptive", "bradley_roth", "sauvola"]

    best_cer = float("inf")
    best_cfg = SelectorConfig()

    for local_m in local_candidates:
        for eta_min in eta_grid:
            for illum_max in illum_grid:
                cfg = SelectorConfig(
                    eta_min=float(eta_min),
                    illum_max=float(illum_max),
                    clean_method="otsu",
                    local_method=local_m,
                )
                cers = [
                    row[choose_binarizer(row["eta"], row["i_illum"], cfg)]
                    for _, row in dev_df.iterrows()
                ]
                mean_cer = float(np.mean(cers))
                if mean_cer < best_cer:
                    best_cer = mean_cer
                    best_cfg = cfg

    best_cfg.save(args.config_out)

    dev_df["route"] = [
        choose_binarizer(row["eta"], row["i_illum"], best_cfg) for _, row in dev_df.iterrows()
    ]
    dev_df["selector"] = [row[row["route"]] for _, row in dev_df.iterrows()]

    print("=== CALIBRATED DEV CONFIG ===")
    print(best_cfg)
    print(f"Saved -> {args.config_out}\n")

    print("=== DEV SPLIT MEAN CER (%) ===")
    cols = ["raw", "otsu", "adaptive", "sauvola", "bradley_roth", "selector"]
    print(dev_df[cols].mean().round(2).to_string())

    shadow_mask = dev_df["condition"].astype(str).str.contains("shadow|dim", case=False, na=False)
    if shadow_mask.any():
        raw_s = dev_df.loc[shadow_mask, "raw"].mean()
        sel_s = dev_df.loc[shadow_mask, "selector"].mean()
        rel_drop = ((raw_s - sel_s) / raw_s * 100.0) if raw_s > 0 else 0.0
        print(f"\nShadowed/Dim Dev CER: raw={raw_s:.2f}% -> selector={sel_s:.2f}% (relative drop: {rel_drop:.1f}%)")


if __name__ == "__main__":
    main()
