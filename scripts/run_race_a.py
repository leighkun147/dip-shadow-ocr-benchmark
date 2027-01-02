#!/usr/bin/env python3
"""Run five OCR modes on the same manifest and summarize CER, TDER, and latency."""

import argparse
import csv
from pathlib import Path
import statistics
import sys
import time

import cv2


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import compute_cer_wer, compute_turkish_char_error
from src.ocr_engines import run_ocr
from src.pipeline import process_document

MODE_ORDER = (
    "raw",
    "classical_auto",
    "classical_sauvola",
    "ai_only",
    "hybrid_cascade",
)
LANGUAGE_MAP = {
    "eng": "eng",
    "tur": "tur",
    "amh": "amh",
    "mix": "tur+eng",
}
CONDITION_MAP = {
    "clean": "clean",
    "soft": "soft",
    "soft_shadow": "soft",
    "soft_ramp": "soft",
    "hard": "hard",
    "hard_cast": "hard",
    "tilt": "tilt",
    "tilted": "tilt",
    "wood_flat": "wood_flat",
    "wood_tilt": "wood_tilt",
}
CONDITION_ORDER = ("clean", "soft", "hard", "tilt", "wood_flat", "wood_tilt")
MANIFEST_COLUMNS = {"image_path", "gt_path", "lang", "condition"}
CSV_LINE_TERMINATOR = "\n"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--yolo-model", type=Path)
    parser.add_argument(
        "--limit-per-language",
        type=int,
        help="Optional balanced smoke-test limit; applies to each language.",
    )
    return parser.parse_args()


def _read_manifest(path: Path, limit_per_language: int | None) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not MANIFEST_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(
                f"Manifest must contain columns: {', '.join(sorted(MANIFEST_COLUMNS))}"
            )
        rows = list(reader)
    if limit_per_language is not None and limit_per_language < 1:
        raise ValueError("--limit-per-language must be positive.")
    if limit_per_language is not None:
        counts: dict[str, int] = {}
        selected = []
        for row in rows:
            language = row["lang"].strip().lower()
            if counts.get(language, 0) < limit_per_language:
                selected.append(row)
                counts[language] = counts.get(language, 0) + 1
        rows = selected
    if not rows:
        raise ValueError("Manifest contains no benchmark pages.")
    return rows


def _relative_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _normalize_condition(value: str) -> str:
    condition = value.strip().lower()
    if condition not in CONDITION_MAP:
        raise ValueError(
            f"Unsupported condition '{value}'. Use clean, soft, hard, or tilt."
        )
    return CONDITION_MAP[condition]


def _run_page_mode(
    image,
    mode: str,
    lang: str,
    yolo_model: Path | None,
) -> dict:
    tesseract_lang = LANGUAGE_MAP[lang]
    started = time.perf_counter()
    if mode == "raw":
        items = run_ocr(image, engine="tesseract", lang=tesseract_lang)
        text = " ".join(
            str(item[1]).strip() for item in items if str(item[1]).strip()
        )
        total_ms = (time.perf_counter() - started) * 1000.0
        return {
            "text": text,
            "warped": None,
            "docshadow_called": False,
            "warp_lane": "",
            "winner": "",
            "selected_method": "raw",
            "preprocess_ms": 0.0,
            "ocr_ms": total_ms,
            "total_ms": total_ms,
            "cpu_ms": total_ms,
        }

    pipeline_mode = {
        "classical_auto": "auto",
        "classical_sauvola": "sauvola",
        "ai_only": "dl_docshadow",
        "hybrid_cascade": "hybrid_cascade",
    }[mode]
    _, _, result = process_document(
        image,
        mode=pipeline_mode,
        lang=tesseract_lang,
        yolo_model=yolo_model,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    trace = result.get("cascade_trace", {})
    timings = result["timings_ms"]
    preprocess_ms = float(
        timings["preprocess"] + timings["binarize_or_select"]
    )
    if mode == "hybrid_cascade":
        stage_timings = trace["stage_timings_ms"]
        preprocess_ms += float(
            stage_timings["shadow_gate"] + stage_timings["docshadow"]
        )
    return {
        "text": result["plain_text"],
        "warped": bool(result["selector"]["warped"]),
        "docshadow_called": mode == "ai_only" or bool(trace.get("docshadow_called")),
        "warp_lane": str(trace.get("warp_lane", "")),
        "winner": str(trace.get("winner", "")),
        "selected_method": str(result["selected_method"]),
        "preprocess_ms": preprocess_ms,
        "ocr_ms": float(timings["ocr"]),
        "total_ms": float(timings["total"]),
        "cpu_ms": elapsed_ms,
    }


def _page_rows(
    manifest_path: Path,
    rows: list[dict[str, str]],
    yolo_model: Path | None,
) -> list[dict]:
    root = manifest_path.parent
    records: list[dict] = []
    for row in rows:
        lang = row["lang"].strip().lower()
        if lang not in LANGUAGE_MAP:
            raise ValueError(f"Unsupported manifest language '{row['lang']}'.")
        condition = _normalize_condition(row["condition"])
        image_path = _relative_path(root, row["image_path"])
        gt_path = _relative_path(root, row["gt_path"])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read manifest image: {image_path}")
        reference = gt_path.read_text(encoding="utf-8")
        for mode in MODE_ORDER:
            result = _run_page_mode(image, mode, lang, yolo_model)
            cer = compute_cer_wer(reference, result["text"])[0] * 100.0
            tder = (
                compute_turkish_char_error(reference, result["text"]) * 100.0
                if lang in {"tur", "mix"}
                else None
            )
            records.append(
                {
                    "image_path": str(row["image_path"]),
                    "gt_path": str(row["gt_path"]),
                    "lang": lang,
                    "condition": condition,
                    "mode": mode,
                    "cer_pct": cer,
                    "tder_pct": tder,
                    "warp_success": result["warped"],
                    "docshadow_called": result["docshadow_called"],
                    "warp_lane": result["warp_lane"],
                    "winner": result["winner"],
                    "selected_method": result["selected_method"],
                    "preprocess_ms": result["preprocess_ms"],
                    "ocr_ms": result["ocr_ms"],
                    "total_ms": result["total_ms"],
                    "cpu_ms": result["cpu_ms"],
                }
            )
        print(f"Finished {image_path.name} ({lang}/{condition})")
    return records


def _summary_row(mode: str, breakdown: str, group: str, records: list[dict]) -> dict:
    valid_tder = [
        float(row["tder_pct"]) for row in records if row["tder_pct"] is not None
    ]
    geometry_records = [row for row in records if row["warp_success"] is not None]
    return {
        "mode": mode,
        "breakdown": breakdown,
        "group": group,
        "page_count": len(records),
        "mean_cer_pct": statistics.fmean(float(row["cer_pct"]) for row in records),
        "mean_tder_pct": statistics.fmean(valid_tder) if valid_tder else "",
        "failed_warp_count": sum(not row["warp_success"] for row in geometry_records),
        "docshadow_escalation_rate_pct": (
            statistics.fmean(bool(row["docshadow_called"]) for row in records) * 100.0
        ),
        "mean_preprocess_ms": statistics.fmean(
            float(row["preprocess_ms"]) for row in records
        ),
        "mean_ocr_ms": statistics.fmean(float(row["ocr_ms"]) for row in records),
        "mean_total_ms": statistics.fmean(
            float(row["total_ms"]) for row in records
        ),
        "mean_cpu_ms_per_page": statistics.fmean(
            float(row["cpu_ms"]) for row in records
        ),
    }


def _summary_rows(records: list[dict]) -> list[dict]:
    summaries = []
    for mode in MODE_ORDER:
        mode_records = [row for row in records if row["mode"] == mode]
        summaries.append(_summary_row(mode, "overall", "all", mode_records))
        for lang in ("eng", "tur", "amh", "mix"):
            group = [row for row in mode_records if row["lang"] == lang]
            if group:
                summaries.append(_summary_row(mode, "language", lang, group))
        for condition in CONDITION_ORDER:
            group = [row for row in mode_records if row["condition"] == condition]
            if group:
                summaries.append(_summary_row(mode, "condition", condition, group))
    return summaries


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty benchmark CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            lineterminator=CSV_LINE_TERMINATOR,
        )
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(
    manifest_path: Path,
    output_dir: Path,
    yolo_model: Path | None = None,
    limit_per_language: int | None = None,
) -> tuple[Path, Path, list[dict]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Race A manifest not found: {manifest_path}")
    rows = _read_manifest(manifest_path, limit_per_language)
    per_page = _page_rows(manifest_path, rows, yolo_model)
    summary = _summary_rows(per_page)
    per_page_path = output_dir / "race_a_per_page.csv"
    summary_path = output_dir / "race_a_summary.csv"
    _write_csv(per_page_path, per_page)
    _write_csv(summary_path, summary)
    return per_page_path, summary_path, summary


def main() -> None:
    args = _arguments()
    _, _, summary = run_benchmark(
        args.manifest,
        args.output_dir,
        yolo_model=args.yolo_model,
        limit_per_language=args.limit_per_language,
    )
    print("\nRace A overall summary:")
    print(
        f"{'Mode':<18} {'CER %':>10} {'TDER %':>10} {'Warp fail':>11} "
        f"{'DocShadow %':>13} {'Preproc ms':>12} {'OCR ms':>10} "
        f"{'Total ms':>10} {'CPU ms/page':>13}"
    )
    print("-" * 111)
    for row in summary:
        if row["breakdown"] != "overall":
            continue
        tder = row["mean_tder_pct"]
        print(
            f"{row['mode']:<18} {row['mean_cer_pct']:>10.2f} "
            f"{(tder if tder != '' else float('nan')):>10.2f} "
            f"{row['failed_warp_count']:>11d} "
            f"{row['docshadow_escalation_rate_pct']:>13.2f} "
            f"{row['mean_preprocess_ms']:>12.2f} "
            f"{row['mean_ocr_ms']:>10.2f} "
            f"{row['mean_total_ms']:>10.2f} "
            f"{row['mean_cpu_ms_per_page']:>13.2f}"
        )
    print(f"\nWrote Race A CSVs to {args.output_dir}")


if __name__ == "__main__":
    main()
