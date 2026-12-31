#!/usr/bin/env python3
"""Compare classical and DocShadow OCR on synthetic pages and fit a small tree."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import statistics
import sys

import cv2
import joblib
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.binarize import binarize_sauvola
from src.dl_deshadow import DocShadowONNX
from src.hybrid_cascade import (
    ROUTER_FEATURE_NAMES,
    derive_sauvola_window,
    extract_dip_features,
    feature_vector,
    residual_illumination,
)
from src.metrics import compute_cer_wer, compute_turkish_char_error
from src.ocr_engines import run_ocr
from src.preprocess import remove_shadow_division

TESSERACT_LANGUAGES = {"eng": "eng", "tur": "tur", "amh": "amh"}
TREE_FEATURE_NAMES = ROUTER_FEATURE_NAMES
REAL_BLIND_DIR = ROOT / "data" / "real_blind_40"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "synthetic" / "manifest.csv",
    )
    parser.add_argument(
        "--model-path", type=Path, default=ROOT / "models" / "docshadow_sd7k.onnx"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--model-output", type=Path, default=ROOT / "models" / "shadow_router_tree.joblib")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"image_path", "gt_path", "lang", "shadow_type", "severity"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Synthetic manifest must contain: {', '.join(sorted(required))}")
    return rows


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _reject_real_blind_path(path: Path) -> None:
    blind_root = REAL_BLIND_DIR.resolve()
    if path.resolve().is_relative_to(blind_root):
        raise ValueError(
            "Router training refuses data under data/real_blind_40 to prevent "
            "evaluation leakage."
        )


def _router_target(
    cer_docshadow: float,
    cer_classical: float,
    i_illum: float,
    residual_illum: float,
) -> int:
    clean_lighting = i_illum <= 0.30 and residual_illum <= 0.15
    return int(cer_docshadow < cer_classical and not clean_lighting)


def _recognized_text(image: np.ndarray, lang: str) -> str:
    items = run_ocr(image, engine="tesseract", lang=TESSERACT_LANGUAGES[lang])
    return " ".join(str(item[1]).strip() for item in items if str(item[1]).strip())


def evaluate_synthetic_set(
    manifest_path: Path,
    model_path: Path,
    limit: int | None = None,
) -> tuple[list[dict], list[list[float]], list[int]]:
    if not model_path.is_file():
        raise FileNotFoundError(f"DocShadow ONNX model not found: {model_path}")
    _reject_real_blind_path(manifest_path)
    rows = _read_manifest(manifest_path)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive.")
        rows = rows[:limit]
    root = manifest_path.parent
    deshadower = DocShadowONNX(model_path=model_path)
    page_records: list[dict] = []
    features_for_tree: list[list[float]] = []
    labels: list[int] = []

    for row in rows:
        lang = row["lang"]
        if lang not in TESSERACT_LANGUAGES:
            raise ValueError(f"Unsupported language in manifest: {lang}")
        image_path = _resolve_path(root, row["image_path"])
        gt_path = _resolve_path(root, row["gt_path"])
        _reject_real_blind_path(image_path)
        _reject_real_blind_path(gt_path)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read synthetic image: {image_path}")
        reference = gt_path.read_text(encoding="utf-8")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        classical_gray, _ = remove_shadow_division(gray, kernel_size=51)
        initial_features = extract_dip_features(gray)
        window_size = derive_sauvola_window(
            initial_features["stroke_w"], classical_gray.shape
        )
        classical_binary = binarize_sauvola(
            classical_gray, window_size=window_size
        )
        features = extract_dip_features(gray, binarized=classical_binary)
        residual = residual_illumination(classical_gray)
        stain_ratio = float(features["dark_blob_ratio"])
        docshadow_image, _ = deshadower.enhance(image, preserve_full_res=True)
        docshadow_gray = cv2.cvtColor(docshadow_image, cv2.COLOR_BGR2GRAY)
        docshadow_binary = binarize_sauvola(
            docshadow_gray, window_size=window_size
        )
        text_classical = _recognized_text(classical_binary, lang)
        text_docshadow = _recognized_text(docshadow_binary, lang)
        cer_classical = compute_cer_wer(reference, text_classical)[0]
        cer_docshadow = compute_cer_wer(reference, text_docshadow)[0]
        tder_classical = (
            compute_turkish_char_error(reference, text_classical)
            if lang == "tur"
            else None
        )
        tder_docshadow = (
            compute_turkish_char_error(reference, text_docshadow)
            if lang == "tur"
            else None
        )
        router_target = _router_target(
            cer_docshadow,
            cer_classical,
            features["i_illum"],
            residual,
        )
        page_records.append(
            {
                "image_path": row["image_path"],
                "lang": lang,
                "shadow_type": row["shadow_type"],
                "severity": float(row["severity"]),
                "window_size": window_size,
                "classical_cer": cer_classical,
                "docshadow_cer": cer_docshadow,
                "classical_tder": tder_classical,
                "docshadow_tder": tder_docshadow,
                "docshadow_wins": bool(router_target),
            }
        )
        features_for_tree.append(
            feature_vector(
                {
                    **features,
                    "residual_illum": residual,
                    "stain_ratio": stain_ratio,
                }
            )
        )
        labels.append(router_target)
        print(
            f"{lang:>3} {row['shadow_type']:<10} severity={float(row['severity']):.1f} "
            f"CER classical={cer_classical:.4f} DocShadow={cer_docshadow:.4f}"
        )
    return page_records, features_for_tree, labels


def _summary_rows(page_records: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, float], list[dict]] = defaultdict(list)
    for record in page_records:
        grouped[
            (record["lang"], record["shadow_type"], record["severity"])
        ].append(record)
    summary = []
    for (lang, shadow_type, severity), records in sorted(grouped.items()):
        tur_classical = [
            row["classical_tder"] for row in records if row["classical_tder"] is not None
        ]
        tur_docshadow = [
            row["docshadow_tder"] for row in records if row["docshadow_tder"] is not None
        ]
        summary.append(
            {
                "lang": lang,
                "shadow_type": shadow_type,
                "severity": severity,
                "sample_count": len(records),
                "classical_cer": statistics.fmean(
                    row["classical_cer"] for row in records
                ),
                "docshadow_cer": statistics.fmean(
                    row["docshadow_cer"] for row in records
                ),
                "classical_tder": statistics.fmean(tur_classical) if tur_classical else "",
                "docshadow_tder": statistics.fmean(tur_docshadow) if tur_docshadow else "",
                "docshadow_win_count": sum(row["docshadow_wins"] for row in records),
            }
        )
    return summary


def train_router(
    features: list[list[float]], labels: list[int], model_path: Path
) -> tuple[DecisionTreeClassifier, str]:
    if len(features) != len(labels) or not features:
        raise ValueError("Router training requires equally sized non-empty features and labels.")
    if any(len(row) != len(TREE_FEATURE_NAMES) for row in features):
        raise ValueError("Router features must use the six documented shadow measurements.")
    classifier = DecisionTreeClassifier(
        max_depth=3,
        min_samples_leaf=5,
        random_state=42,
        class_weight="balanced",
    )
    classifier.fit(np.asarray(features, dtype=np.float64), np.asarray(labels, dtype=np.int64))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, model_path)
    return classifier, export_text(classifier, feature_names=list(TREE_FEATURE_NAMES))


def main() -> None:
    args = _arguments()
    if not args.manifest.is_file():
        raise FileNotFoundError(f"Synthetic manifest not found: {args.manifest}")
    page_records, features, labels = evaluate_synthetic_set(
        args.manifest, args.model_path, args.limit
    )
    if len(page_records) < 5:
        raise ValueError("At least five synthetic pages are required to train the router.")
    classifier, rules = train_router(features, labels, args.model_output)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    curve_path = args.output_dir / "synthetic_script_curves.csv"
    curve_rows = _summary_rows(page_records)
    with curve_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(curve_rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(curve_rows)
    rules_path = args.output_dir / "router_tree_rules.txt"
    rules_path.write_text(rules, encoding="utf-8")
    print(f"\nRouter classes: {classifier.classes_.tolist()}")
    print(rules)
    print(f"Saved grouped OCR curves: {curve_path}")
    print(f"Saved tree rules: {rules_path}")
    print(f"Saved router model: {args.model_output}")


if __name__ == "__main__":
    main()
