import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def assign_page_grouped_splits(
    meta: pd.DataFrame, dev_ratio: float = 0.30, seed: int = 42
) -> pd.DataFrame:
    df = meta.copy()
    if "page_id" not in df.columns:
        df["page_id"] = df["gt_file"].fillna(df["image_id"]).astype(str).str.replace(".txt", "", regex=False)
    if "subset" not in df.columns:
        df["subset"] = "printed"
    if "language" not in df.columns:
        df["language"] = df["image_id"].astype(str).str.split("_").str[0]

    rng = np.random.default_rng(seed)
    df["split"] = "visual_only"

    printed = df[df["subset"] == "printed"]
    dev_pages: set[str] = set()

    for lang, grp in printed.groupby("language"):
        pages = sorted(grp["page_id"].unique())
        rng.shuffle(pages)
        n_dev = max(1, int(round(len(pages) * dev_ratio))) if len(pages) > 1 else len(pages)
        dev_pages.update(pages[:n_dev])

    is_printed = df["subset"] == "printed"
    df.loc[is_printed & df["page_id"].isin(dev_pages), "split"] = "dev"
    df.loc[is_printed & ~df["page_id"].isin(dev_pages), "split"] = "test"
    return df


def main():
    parser = argparse.ArgumentParser(description="Create page-grouped 30/70 dev/test splits.")
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/splits.csv"))
    parser.add_argument("--dev-ratio", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta = pd.read_csv(args.metadata)
    splits = assign_page_grouped_splits(meta, dev_ratio=args.dev_ratio, seed=args.seed)

    # Zero-leakage assertion
    dev_p = set(splits.loc[splits["split"] == "dev", "page_id"])
    test_p = set(splits.loc[splits["split"] == "test", "page_id"])
    assert dev_p.isdisjoint(test_p), f"Page leakage detected: {dev_p & test_p}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(args.output, index=False)

    print(f"Saved {args.output} ({len(splits)} total rows)")
    print(splits.groupby(["split", "language"]).size().to_string())
    print(f"\nDev pages ({len(dev_p)}): {sorted(dev_p)}")
    print(f"Test pages ({len(test_p)}): {sorted(test_p)}")


if __name__ == "__main__":
    main()
