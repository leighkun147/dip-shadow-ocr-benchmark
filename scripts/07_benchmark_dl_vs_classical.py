import csv
from pathlib import Path
import statistics
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pytesseract

from src.binarize import apply_binarizer
from src.metrics import compute_cer_wer, compute_psnr, compute_ssim
from src.pipeline import (
    _get_docshadow_model,
    _get_yolo_segmenter,
    process_document,
)
from src.preprocess import preprocess_image, remove_shadow_division


ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "data" / "pilot"
GROUND_TRUTH_DIR = ROOT / "data" / "ground_truth"
PILOT_METADATA = ROOT / "data" / "pilot_metadata.csv"
JUNG_TEST_DIR = ROOT / "data" / "public" / "jung" / "Jung" / "test"
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"
LOCAL_METHODS = ("raw", "gray", "adaptive", "auto", "dl_yolo_classical", "dl_docshadow")
PLOT_METHODS = (
    ("raw", "Raw"),
    ("gray", "Classical Preproc"),
    ("adaptive", "Classical Adaptive"),
    ("dl_yolo_classical", "YOLO+Classical"),
    ("dl_docshadow", "DocShadow ONNX"),
)


def _read_metadata() -> list[dict[str, str]]:
    with PILOT_METADATA.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _cer(reference: str, hypothesis: str) -> float:
    return compute_cer_wer(reference, hypothesis)[0] * 100.0


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _pilot_benchmark() -> list[dict]:
    records: list[dict] = []
    plot_cache: dict[tuple[str, str], tuple[np.ndarray, float]] = {}
    metadata_rows = _read_metadata()

    for row in metadata_rows:
        image_path = PILOT_DIR / row["filename"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read pilot image: {image_path}")
        reference = (GROUND_TRUTH_DIR / row["gt_file"]).read_text(encoding="utf-8")
        language = row["lang"]

        for method in LOCAL_METHODS:
            started = time.perf_counter()
            warped = False
            selected_method = method
            if method == "raw":
                output_image = image
                hypothesis = pytesseract.image_to_string(image, lang=language)
            elif method in {"gray", "adaptive"}:
                output_image, preprocess_info = preprocess_image(image)
                warped = bool(preprocess_info["warped"])
                if method == "adaptive":
                    output_image = apply_binarizer(output_image, "adaptive")
                hypothesis = pytesseract.image_to_string(output_image, lang=language)
            else:
                output_image, _, result = process_document(
                    image, mode=method, lang=language
                )
                hypothesis = result["plain_text"]
                warped = bool(result["selector"]["warped"])
                selected_method = result["selected_method"]

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            cer_pct = _cer(reference, hypothesis)
            records.append(
                {
                    "image_id": row["image_id"],
                    "language": language,
                    "condition": row["condition"],
                    "method": method,
                    "selected_method": selected_method,
                    "cer_pct": round(cer_pct, 4),
                    "warped": warped,
                    "cpu_ms": round(elapsed_ms, 3),
                }
            )
            if row["image_id"] in {"en_01_soft", "tr_01_tilt1"}:
                if output_image.ndim == 2:
                    plot_image = output_image.copy()
                else:
                    plot_image = cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB)
                plot_cache[(row["image_id"], method)] = (plot_image, cer_pct)

    _write_csv(
        TABLE_DIR / "dl_vs_classical_ocr.csv",
        records,
        [
            "image_id",
            "language",
            "condition",
            "method",
            "selected_method",
            "cer_pct",
            "warped",
            "cpu_ms",
        ],
    )
    _print_pilot_summary(records)
    _plot_pilot_examples(plot_cache)
    return records


def _print_pilot_summary(records: list[dict]) -> None:
    methods = list(LOCAL_METHODS)
    header = (
        f"{'Method':<22} {'EN mean CER %':>14} {'TR mean CER %':>14} "
        f"{'Combined CER %':>15} {'Warp successes':>15} {'Mean CPU ms/page':>18}"
    )
    print("\n=== PART A: PILOT OCR AND LATENCY SUMMARY ===")
    print(header)
    print("-" * len(header))
    for method in methods:
        values = [record for record in records if record["method"] == method]
        en = [record["cer_pct"] for record in values if record["language"] == "eng"]
        tr = [record["cer_pct"] for record in values if record["language"] == "tur"]
        all_cer = [record["cer_pct"] for record in values]
        warp_successes = sum(bool(record["warped"]) for record in values)
        mean_ms = statistics.fmean(record["cpu_ms"] for record in values)
        print(
            f"{method:<22} "
            f"{statistics.fmean(en) if en else float('nan'):>14.2f} "
            f"{statistics.fmean(tr) if tr else float('nan'):>14.2f} "
            f"{statistics.fmean(all_cer):>15.2f} "
            f"{warp_successes:>15d} "
            f"{mean_ms:>18.2f}"
        )


def _plot_pilot_examples(
    plot_cache: dict[tuple[str, str], tuple[np.ndarray, float]]
) -> None:
    figure, axes = plt.subplots(2, len(PLOT_METHODS), figsize=(20, 8))
    for row_index, image_id in enumerate(("en_01_soft", "tr_01_tilt1")):
        for col_index, (method, label) in enumerate(PLOT_METHODS):
            axis = axes[row_index, col_index]
            image, cer_pct = plot_cache[(image_id, method)]
            axis.imshow(image, cmap="gray" if image.ndim == 2 else None)
            axis.set_title(f"{label}\nCER {cer_pct:.2f}%", fontsize=10)
            axis.axis("off")
        axes[row_index, 0].set_ylabel(image_id, fontsize=11)
    figure.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_DIR / "dl_vs_classical_comparison.png", dpi=150)
    plt.close(figure)


def _jung_pairs() -> list[tuple[Path, Path]]:
    input_dir = JUNG_TEST_DIR / "input"
    target_dir = JUNG_TEST_DIR / "target"
    input_paths = {path.stem: path for path in input_dir.glob("*") if path.is_file()}
    target_paths = {path.stem: path for path in target_dir.glob("*") if path.is_file()}
    if not input_paths or input_paths.keys() != target_paths.keys():
        raise ValueError("Jung test input and target directories must contain matching pairs.")
    return [
        (input_paths[stem], target_paths[stem])
        for stem in sorted(input_paths, key=lambda value: int(value.split("_")[-1]))
    ]


def _paired_benchmark(deshadower) -> list[dict]:
    records: list[dict] = []
    sample_cache: dict[tuple[str, str], tuple[np.ndarray, float, float]] = {}
    pairs = _jung_pairs()
    methods = ("raw", "classical_51", "docshadow_onnx")

    for input_path, target_path in pairs:
        shadowed = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        target = cv2.imread(str(target_path), cv2.IMREAD_COLOR)
        if shadowed is None or target is None:
            raise FileNotFoundError(f"Could not read paired image: {input_path} / {target_path}")
        if shadowed.shape != target.shape:
            raise ValueError(
                f"Paired dimensions differ for {input_path.stem}: "
                f"{shadowed.shape} != {target.shape}"
            )

        outputs: dict[str, np.ndarray] = {}
        timings: dict[str, float] = {}
        outputs["raw"] = shadowed
        timings["raw"] = 0.0

        started = time.perf_counter()
        gray = cv2.cvtColor(shadowed, cv2.COLOR_BGR2GRAY)
        classical_gray, _ = remove_shadow_division(gray, kernel_size=51)
        outputs["classical_51"] = cv2.cvtColor(
            classical_gray, cv2.COLOR_GRAY2BGR
        )
        timings["classical_51"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        outputs["docshadow_onnx"], _ = deshadower.enhance(shadowed)
        timings["docshadow_onnx"] = (time.perf_counter() - started) * 1000.0

        for method in methods:
            psnr = compute_psnr(target, outputs[method])
            ssim = compute_ssim(target, outputs[method])
            records.append(
                {
                    "image_id": input_path.stem,
                    "method": method,
                    "psnr": psnr,
                    "ssim": ssim,
                    "cpu_ms": round(timings[method], 3),
                }
            )
            if input_path.stem in {"rect_1", "rect_10", "rect_20"}:
                sample_cache[(input_path.stem, method)] = (
                    outputs[method],
                    psnr,
                    ssim,
                )

    _write_csv(
        TABLE_DIR / "dl_paired_benchmark.csv",
        records,
        ["image_id", "method", "psnr", "ssim", "cpu_ms"],
    )
    _print_paired_summary(records)
    _plot_paired_samples(sample_cache)
    return records


def _print_paired_summary(records: list[dict]) -> None:
    methods = ("raw", "classical_51", "docshadow_onnx")
    print("\n=== PART B: JUNG PAIRED SHADOW BENCHMARK ===")
    print(f"{'Method':<20} {'Mean PSNR':>12} {'Mean SSIM':>12} {'Mean CPU ms/image':>20}")
    print("-" * 68)
    for method in methods:
        values = [record for record in records if record["method"] == method]
        print(
            f"{method:<20} "
            f"{statistics.fmean(record['psnr'] for record in values):>12.3f} "
            f"{statistics.fmean(record['ssim'] for record in values):>12.4f} "
            f"{statistics.fmean(record['cpu_ms'] for record in values):>20.2f}"
        )


def _plot_paired_samples(
    samples: dict[tuple[str, str], tuple[np.ndarray, float, float]]
) -> None:
    method_labels = (
        ("raw", "Shadowed Input"),
        ("classical_51", "Classical 51x51"),
        ("docshadow_onnx", "DocShadow ONNX"),
        ("target", "Ground Truth"),
    )
    figure, axes = plt.subplots(3, 4, figsize=(18, 12))
    for row_index, image_id in enumerate(("rect_1", "rect_10", "rect_20")):
        for col_index, (method, label) in enumerate(method_labels):
            axis = axes[row_index, col_index]
            if method == "target":
                target_path = JUNG_TEST_DIR / "target" / f"{image_id}.jpg"
                image = cv2.imread(str(target_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise FileNotFoundError(f"Could not read target image: {target_path}")
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                psnr, ssim = float("inf"), 1.0
            else:
                image, psnr, ssim = samples[(image_id, method)]
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            psnr_label = "∞" if np.isinf(psnr) else f"{psnr:.2f}"
            axis.imshow(image)
            axis.set_title(
                f"{label}\nPSNR {psnr_label} dB · SSIM {ssim:.3f}",
                fontsize=9,
            )
            axis.axis("off")
        axes[row_index, 0].set_ylabel(image_id, fontsize=11)
    figure.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_DIR / "dl_public_shadow_samples.png", dpi=150)
    plt.close(figure)


def main() -> None:
    pilot_rows = _read_metadata()
    smoke_path = PILOT_DIR / pilot_rows[0]["filename"]
    smoke_image = cv2.imread(str(smoke_path), cv2.IMREAD_COLOR)
    if smoke_image is None:
        raise FileNotFoundError(f"Could not read model smoke image: {smoke_path}")

    segmenter = _get_yolo_segmenter()
    deshadower = _get_docshadow_model()
    _, yolo_smoke = segmenter.segment(smoke_image)
    _, docshadow_smoke = deshadower.enhance(smoke_image)
    print("=== ONNX MODEL SMOKE CHECK ===")
    print(
        f"YOLO11-seg: warped={yolo_smoke['warped']}, "
        f"confidence={yolo_smoke['confidence']:.3f}, "
        f"inference={yolo_smoke['inference_ms']:.2f} ms"
    )
    print(
        f"DocShadow: proc_shape={docshadow_smoke['proc_shape']}, "
        f"inference={docshadow_smoke['inference_ms']:.2f} ms"
    )

    _pilot_benchmark()
    _paired_benchmark(deshadower)
    print("\nSaved:")
    print(f"  {TABLE_DIR / 'dl_vs_classical_ocr.csv'}")
    print(f"  {FIGURE_DIR / 'dl_vs_classical_comparison.png'}")
    print(f"  {TABLE_DIR / 'dl_paired_benchmark.csv'}")
    print(f"  {FIGURE_DIR / 'dl_public_shadow_samples.png'}")


if __name__ == "__main__":
    main()
