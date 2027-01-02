#!/usr/bin/env python3
"""Compare all locally available YOLO page-segmentation ONNX models."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dl_segment import SUPPORTED_MODEL_VARIANTS, YoloDocSegmenter
from src.metrics import compute_cer_wer
from src.ocr_engines import run_ocr
from src.preprocess import compute_illumination_index, estimate_background, safe_perspective_warp

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
DEFAULT_MODEL_PATHS = {
    "yolov5n": ROOT / "models" / "yolov5n_seg.onnx",
    "yolov8n": ROOT / "models" / "yolov8n_seg.onnx",
    "yolo11n": ROOT / "models" / "yolo11n_seg.onnx",
}
LEGACY_YOLO11_PATH = ROOT / "models" / "yolo_doc_seg.onnx"
OUTPUT_PATH = ROOT / "results" / "race_b_yolo_ablation.csv"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--yolo-model",
        help="Optional variant name or ONNX path; otherwise use all available variants.",
    )
    parser.add_argument("--lang", default="eng")
    parser.add_argument("--ground-truth-dir", type=Path)
    parser.add_argument(
        "--metadata-json",
        type=Path,
        help="Optional model metadata with val_mask_map50 and per-image condition/GT.",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def _model_choices(selection: str | None) -> list[tuple[str, Path]]:
    if selection:
        candidate = Path(selection)
        if candidate.suffix.lower() == ".onnx":
            normalized = candidate.stem.lower().replace("_", "").replace("-", "")
            model_name = next(
                (
                    variant
                    for variant in SUPPORTED_MODEL_VARIANTS
                    if variant.replace("_", "") in normalized
                ),
                "yolo11n",
            )
            return [(model_name, candidate)]
        variant = selection.lower().replace("_", "").replace("-", "")
        aliases = {
            key.replace("_", ""): key
            for key in SUPPORTED_MODEL_VARIANTS
        }
        if variant not in aliases:
            raise ValueError(
                f"Unknown --yolo-model '{selection}'; use a supported variant or ONNX path."
            )
        name = aliases[variant]
        path = DEFAULT_MODEL_PATHS[name]
        if name == "yolo11n" and not path.is_file() and LEGACY_YOLO11_PATH.is_file():
            path = LEGACY_YOLO11_PATH
        return [(name, path)]

    paths = []
    for variant, path in DEFAULT_MODEL_PATHS.items():
        if path.is_file():
            paths.append((variant, path))
        elif variant == "yolo11n" and LEGACY_YOLO11_PATH.is_file():
            paths.append((variant, LEGACY_YOLO11_PATH))
        else:
            print(f"Skipping {variant}: model file not found at {path}")
    return paths


def _load_metadata(path: Path | None) -> dict:
    if path is None:
        return {}
    with path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise ValueError("Metadata JSON must contain a top-level object.")
    return metadata


def _model_map50(metadata: dict, model: str) -> float | str:
    values = metadata.get("val_mask_map50", {})
    if isinstance(values, dict):
        value = values.get(model)
    else:
        value = values if isinstance(values, (int, float)) else None
    model_record = metadata.get("models", {}).get(model, metadata.get(model, {}))
    if value is None and isinstance(model_record, dict):
        value = model_record.get("val_mask_map50")
    return value if isinstance(value, (int, float)) else ""


def _image_metadata(metadata: dict, image_path: Path) -> dict:
    images = metadata.get("images", {})
    value = images.get(image_path.name, images.get(image_path.stem, {}))
    return value if isinstance(value, dict) else {}


def _ocr(image: np.ndarray, lang: str) -> tuple[str, float, list[list[object]]]:
    items = run_ocr(image, engine="tesseract", lang=lang)
    text = " ".join(str(item[1]) for item in items)
    confidence = (
        statistics.fmean(float(item[2]) for item in items) * 100.0 if items else 0.0
    )
    return text, confidence, items


def _is_clean(image: np.ndarray, metadata: dict, image_name: str) -> bool:
    condition = str(metadata.get("condition", "")).lower()
    if condition:
        return condition == "clean"
    name = image_name.lower()
    if "clean" in name:
        return True
    if any(
        marker in name
        for marker in ("shadow", "dim", "tilt", "closeup", "wood_flat", "wood_tilt")
    ):
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    illumination = compute_illumination_index(estimate_background(gray, 51))
    return illumination <= 0.5


def _ground_truth(
    image_path: Path, image_metadata: dict, ground_truth_dir: Path | None
) -> str | None:
    text = image_metadata.get("gt_text")
    if isinstance(text, str):
        return text
    supplied_path = image_metadata.get("gt_path")
    candidate = Path(supplied_path) if supplied_path else None
    if candidate is None and ground_truth_dir is not None:
        candidate = ground_truth_dir / f"{image_path.stem}.txt"
    if candidate is None:
        return None
    if not candidate.is_absolute() and ground_truth_dir is not None:
        candidate = ground_truth_dir / candidate
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    return None


def _benchmark_model(
    model_name: str,
    model_path: Path,
    images: list[Path],
    args: argparse.Namespace,
    metadata: dict,
) -> dict:
    segmenter = YoloDocSegmenter(model_path=model_path, model_variant=model_name)
    resolved_model_path = model_path.resolve()
    try:
        display_model_path = str(resolved_model_path.relative_to(ROOT))
    except ValueError:
        display_model_path = str(resolved_model_path)
    rescues = 0
    clipping = 0
    regressions = 0
    clean_pages = 0
    ground_truth_pages = 0
    latencies: list[float] = []
    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode image: {image_path}")
        image_metadata = _image_metadata(metadata, image_path)
        _, classical_warped = safe_perspective_warp(image)

        started = time.perf_counter()
        yolo_image, yolo_info = segmenter.segment(image)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        latencies.append(elapsed_ms)
        if not classical_warped and bool(yolo_info["warped"]):
            rescues += 1

        if not _is_clean(image, image_metadata, image_path.name):
            continue
        clean_pages += 1
        raw_text, raw_confidence, _ = _ocr(image, args.lang)
        output_text, output_confidence, output_items = _ocr(yolo_image, args.lang)
        height, width = yolo_image.shape[:2]
        margin = max(1, round(min(height, width) * 0.02))
        if any(
            bbox[0] <= margin
            or bbox[1] <= margin
            or bbox[2] >= width - margin
            or bbox[3] >= height - margin
            for bbox, _, _ in output_items
        ):
            clipping += 1

        reference = _ground_truth(image_path, image_metadata, args.ground_truth_dir)
        if reference is not None:
            ground_truth_pages += 1
            raw_cer = compute_cer_wer(reference, raw_text)[0]
            output_cer = compute_cer_wer(reference, output_text)[0]
            regressions += output_cer > raw_cer
        else:
            regressions += (
                len(output_text) < len(raw_text)
                and output_confidence < raw_confidence
            )

    return {
        "model": model_name,
        "model_path": display_model_path,
        "image_count": len(images),
        "mean_cpu_ms_per_image": round(statistics.fmean(latencies), 3),
        "classical_failed_warp_rescues": rescues,
        "clean_page_count": clean_pages,
        "clean_page_margin_clipping_count": clipping,
        "clean_page_ocr_regression_count": regressions,
        "ground_truth_page_count": ground_truth_pages,
        "ocr_regression_reference": "ground_truth_CER_when_available_else_raw_OCR_proxy",
        "val_mask_map50": _model_map50(metadata, model_name),
    }


def main() -> None:
    args = _arguments()
    if not args.input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {args.input_dir}")
    images = sorted(
        path
        for path in args.input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise ValueError(f"No supported images found in {args.input_dir}")
    metadata = _load_metadata(args.metadata_json)
    models = _model_choices(args.yolo_model)
    if not models:
        print("No YOLO ONNX models are available; nothing to benchmark.")
        return

    rows = [
        _benchmark_model(name, path, images, args, metadata)
        for name, path in models
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nRace B summary ({len(images)} images):")
    for row in rows:
        print(
            f"{row['model']}: {row['mean_cpu_ms_per_image']:.2f} ms/image, "
            f"warp rescues={row['classical_failed_warp_rescues']}, "
            f"clean-page clipping={row['clean_page_margin_clipping_count']}, "
            f"OCR regressions={row['clean_page_ocr_regression_count']}, "
            f"val mask mAP50={row['val_mask_map50'] or 'n/a'}"
        )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
