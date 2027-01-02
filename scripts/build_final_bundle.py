#!/usr/bin/env python3
"""Build a reproducible, self-contained evidence bundle from local evaluations."""

import contextlib
import csv
from datetime import datetime
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BUNDLE = ROOT / "results" / "final_report_bundle"
FIGURES = BUNDLE / "figures"
BLIND_MANIFEST = ROOT / "data" / "real_blind_40" / "manifest.csv"
BLIND_IMAGE_DIR = ROOT / "data" / "real_blind_40" / "images"
PRODUCTION_YOLO = ROOT / "models" / "yolo_doc_seg.onnx"
MATCHED_YOLO_MODELS = {
    "yolov5n": ROOT / "models" / "yolov5n_seg.onnx",
    "yolov8n": ROOT / "models" / "yolov8n_seg.onnx",
    "yolo11n": ROOT / "models" / "yolo11n_seg.onnx",
}
MODES = ("raw", "classical_auto", "classical_sauvola", "ai_only", "hybrid_cascade")
CONDITION_ORDER = ("clean", "soft", "hard", "tilt", "wood_flat", "wood_tilt")
EXPECTED_PAGE_COUNT = 42
EXPECTED_PAGES_PER_CONDITION = 7
MODE_LABELS = {
    "raw": "Raw",
    "classical_auto": "Classical Auto",
    "classical_sauvola": "Classical Sauvola",
    "ai_only": "AI Only",
    "hybrid_cascade": "Hybrid Cascade",
}
MODE_COLORS = {
    "raw": "#9aa3ad",
    "classical_auto": "#50677d",
    "classical_sauvola": "#8596a6",
    "ai_only": "#b2a898",
    "hybrid_cascade": "#25394d",
}
LANG_LABELS = {"eng": "EN", "tur": "TR", "amh": "AM", "mix": "Mix"}
LANG_COLORS = {"eng": "#25394d", "tur": "#607b91", "amh": "#9aa3ad"}
CSV_LINE_TERMINATOR = "\n"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns or list(rows[0]),
            lineterminator=CSV_LINE_TERMINATOR,
        )
        writer.writeheader()
        writer.writerows(rows)


def _validate_blind_manifest(rows: list[dict[str, str]]) -> None:
    condition_counts = {
        condition: sum(row["condition"] == condition for row in rows)
        for condition in CONDITION_ORDER
    }
    if (
        len(rows) != EXPECTED_PAGE_COUNT
        or condition_counts
        != {condition: EXPECTED_PAGES_PER_CONDITION for condition in CONDITION_ORDER}
        or any(row["condition"] not in CONDITION_ORDER for row in rows)
    ):
        raise ValueError(
            "Frozen Race A manifest must contain exactly 42 pages balanced "
            "across clean, soft, hard, tilt, wood_flat, and wood_tilt."
        )


def _run(command: list[str], output_path: Path, env: dict[str, str] | None = None) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    output_path.write_text(result.stdout, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(command)}\n"
            f"See {output_path} for captured output."
        )
    return result.stdout


def _module_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load benchmark module at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "Unavailable"


def _ram_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1_000_000, 3)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _package_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _tesseract_snapshot() -> dict:
    import pytesseract

    version = str(pytesseract.get_tesseract_version()).splitlines()[0].strip()
    listed = pytesseract.get_languages(config="")
    required = ("eng", "tur", "amh")
    return {
        "version": version,
        "installed_languages": sorted(listed),
        "required_languages": {language: language in listed for language in required},
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _input_file_inventory() -> list[dict]:
    candidates = [
        ROOT / "data" / "pilot_metadata.csv",
        ROOT / "data" / "synthetic" / "manifest.csv",
        BLIND_MANIFEST,
    ]
    for folder in (
        ROOT / "data" / "pilot",
        ROOT / "data" / "ground_truth",
        ROOT / "data" / "synthetic" / "images",
        ROOT / "data" / "synthetic" / "gt",
        ROOT / "data" / "public" / "jung" / "Jung" / "test" / "input",
        ROOT / "data" / "public" / "jung" / "Jung" / "test" / "target",
        BLIND_IMAGE_DIR,
        ROOT / "data" / "real_blind_40" / "gt",
    ):
        if folder.is_dir():
            candidates.extend(path for path in folder.iterdir() if path.is_file())
    if BLIND_MANIFEST.is_file():
        for row in _read_csv(BLIND_MANIFEST):
            for key in ("image_path", "gt_path"):
                candidate = BLIND_MANIFEST.parent / row[key]
                if candidate.is_file():
                    candidates.append(candidate)
    unique_paths = sorted(set(path.resolve() for path in candidates if path.is_file()))
    return [
        {
            "path": str(path.relative_to(ROOT)),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in unique_paths
    ]


def _environment_snapshot() -> dict:
    tesseract = _tesseract_snapshot()
    models = []
    for path in sorted(path for path in (ROOT / "models").iterdir() if path.is_file()):
        models.append(
            {
                "path": str(path.relative_to(ROOT)),
                "size_bytes": path.stat().st_size,
                "size_mb": round(path.stat().st_size / 1_000_000, 3),
                "sha256": _sha256(path),
            }
        )
    tracked_files = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    return {
        "captured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "cpu_model": _cpu_model(),
        "logical_cpu_count": os.cpu_count(),
        "ram_gb_decimal": _ram_gb(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "opencv": cv2.__version__,
        "onnxruntime": _package_version("onnxruntime"),
        "numpy": np.__version__,
        "matplotlib": _package_version("matplotlib"),
        "pytest": _package_version("pytest"),
        "tesseract": tesseract,
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip(),
        "tracked_file_count": len(tracked_files),
        "model_inventory": models,
        "input_file_inventory": _input_file_inventory(),
        "onnx_gitignored": subprocess.run(
            ["git", "check-ignore", "-q", "models/yolo_doc_seg.onnx"],
            cwd=ROOT,
            check=False,
        ).returncode
        == 0,
    }


def _run_tests() -> dict:
    env = os.environ.copy()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    output = _run(
        [sys.executable, "-m", "pytest", "-q"],
        BUNDLE / "pytest_output.txt",
        env,
    )
    passed = re.search(r"(\d+) passed", output)
    failed = re.search(r"(\d+) failed", output)
    subtests = re.search(r"(\d+) subtests passed", output)
    results = {
        "passed": int(passed.group(1)) if passed else 0,
        "failed": int(failed.group(1)) if failed else 0,
        "subtests_passed": int(subtests.group(1)) if subtests else 0,
        "output_file": "pytest_output.txt",
    }
    if not passed or results["failed"] != 0:
        raise RuntimeError("The full pytest suite did not pass; see pytest_output.txt.")
    return results


def _run_local_visual_benchmarks() -> tuple[list[dict], list[dict], dict[str, str]]:
    module = _module_from_path(
        "final_bundle_local_benchmark",
        ROOT / "scripts" / "07_benchmark_dl_vs_classical.py",
    )
    tables_dir = BUNDLE / "tables"
    module.TABLE_DIR = tables_dir
    module.FIGURE_DIR = BUNDLE / "support_figures"
    pilot_capture = io.StringIO()
    with contextlib.redirect_stdout(pilot_capture):
        pilot_records = module._pilot_benchmark()
    (BUNDLE / "pilot_benchmark.txt").write_text(
        pilot_capture.getvalue(), encoding="utf-8"
    )
    shutil.copy2(
        tables_dir / "dl_vs_classical_ocr.csv",
        BUNDLE / "pilot_ocr_benchmark.csv",
    )

    from src.dl_deshadow import DocShadowONNX

    deshadower = DocShadowONNX()
    jung_capture = io.StringIO()
    with contextlib.redirect_stdout(jung_capture):
        jung_records = module._paired_benchmark(deshadower)
    jung_text = jung_capture.getvalue()
    (BUNDLE / "jung_benchmark.txt").write_text(jung_text, encoding="utf-8")
    shutil.copy2(tables_dir / "dl_paired_benchmark.csv", BUNDLE / "jung_benchmark.csv")
    return pilot_records, jung_records, {"pilot": pilot_capture.getvalue(), "jung": jung_text}


def _evaluate_synthetic_router() -> tuple[list[dict], list[dict], dict]:
    from sklearn.metrics import accuracy_score, confusion_matrix
    import joblib

    from scripts import train_router

    manifest = ROOT / "data" / "synthetic" / "manifest.csv"
    blind_root = (ROOT / "data" / "real_blind_40").resolve()
    if manifest.resolve().is_relative_to(blind_root):
        raise ValueError("Synthetic evaluation manifest resolves inside the blind set.")
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        page_records, features, labels = train_router.evaluate_synthetic_set(
            manifest, ROOT / "models" / "docshadow_sd7k.onnx"
        )
    (BUNDLE / "synthetic_evaluation.txt").write_text(
        capture.getvalue(), encoding="utf-8"
    )
    curves = train_router._summary_rows(page_records)
    _write_csv(BUNDLE / "synthetic_script_curves.csv", curves)
    rules_path = ROOT / "results" / "router_tree_rules.txt"
    if not rules_path.is_file():
        raise FileNotFoundError(f"Trained router rules not found: {rules_path}")
    shutil.copy2(rules_path, BUNDLE / "router_tree_rules.txt")

    model_path = ROOT / "models" / "shadow_router_tree.joblib"
    model = joblib.load(model_path)
    predictions = model.predict(np.asarray(features, dtype=np.float64)).tolist()
    matrix = confusion_matrix(labels, predictions, labels=[0, 1]).tolist()
    metadata = {
        "model_path": str(model_path.relative_to(ROOT)),
        "model_sha256": _sha256(model_path),
        "synthetic_manifest": str(manifest.relative_to(ROOT)),
        "synthetic_manifest_sha256": _sha256(manifest),
        "training_scope": "synthetic dataset only; no data/real_blind_40 inputs",
        "evaluation_scope": "same synthetic samples used to train the persisted tree",
        "sample_count": len(labels),
        "label_counts": {
            "classical": int(sum(label == 0 for label in labels)),
            "docshadow": int(sum(label == 1 for label in labels)),
        },
        "accuracy_on_synthetic_training_set": float(accuracy_score(labels, predictions)),
        "confusion_matrix_labels_0_1": matrix,
        "tree_depth": int(model.get_depth()),
        "tree_nodes": int(model.tree_.node_count),
        "input_feature_count": int(model.n_features_in_),
        "router_feature_names": list(train_router.TREE_FEATURE_NAMES),
    }
    (BUNDLE / "router_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return page_records, curves, metadata


def _run_race_a() -> tuple[list[dict[str, str]], list[dict[str, str]], str]:
    if not BLIND_MANIFEST.is_file() or not PRODUCTION_YOLO.is_file():
        raise FileNotFoundError("Race A manifest or production YOLO checkpoint is missing.")
    output_dir = BUNDLE / "race_a"
    command = [
        sys.executable,
        "scripts/run_race_a.py",
        "--manifest",
        str(BLIND_MANIFEST.relative_to(ROOT)),
        "--output-dir",
        str(output_dir.relative_to(ROOT)),
        "--yolo-model",
        str(PRODUCTION_YOLO.relative_to(ROOT)),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    manifest_hash_before = _sha256(BLIND_MANIFEST)
    manifest_rows = _read_csv(BLIND_MANIFEST)
    _validate_blind_manifest(manifest_rows)
    stdout = _run(command, BUNDLE / "race_a_output.txt", env)
    if _sha256(BLIND_MANIFEST) != manifest_hash_before:
        raise AssertionError("Race A run changed the frozen blind manifest.")
    per_page = _read_csv(output_dir / "race_a_per_page.csv")
    summary = _read_csv(output_dir / "race_a_summary.csv")
    _validate_race_a(summary, len(per_page))
    if len({row["image_path"] for row in per_page}) != EXPECTED_PAGE_COUNT:
        raise ValueError("Race A output must contain exactly 42 unique blind pages.")
    (BUNDLE / "race_a_command.json").write_text(
        json.dumps(
            {
                "command": command,
                "yolo_model": str(PRODUCTION_YOLO.relative_to(ROOT)),
                "yolo_model_sha256": _sha256(PRODUCTION_YOLO),
                "ai_only_and_hybrid_use_explicit_model": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return per_page, summary, stdout


def _validate_race_a(summary: list[dict[str, str]], record_count: int) -> None:
    if record_count != EXPECTED_PAGE_COUNT * len(MODES):
        raise ValueError(
            f"Race A expected {EXPECTED_PAGE_COUNT * len(MODES)} records but got {record_count}."
        )
    overall = {
        row["mode"]: row for row in summary if row["breakdown"] == "overall"
    }
    if set(overall) != set(MODES):
        raise AssertionError(f"Race A modes are incomplete: {sorted(overall)}.")
    conditions = {
        row["group"]: row
        for row in summary
        if row["breakdown"] == "condition"
    }
    if set(conditions) != set(CONDITION_ORDER):
        raise AssertionError(
            f"Race A condition breakdown must include {CONDITION_ORDER}; got {tuple(conditions)}."
        )
    for condition in CONDITION_ORDER:
        for mode in MODES:
            row = next(
                (
                    item
                    for item in summary
                    if item["breakdown"] == "condition"
                    and item["group"] == condition
                    and item["mode"] == mode
                ),
                None,
            )
            if row is None or int(row["page_count"]) != EXPECTED_PAGES_PER_CONDITION:
                raise AssertionError(
                    f"Race A {condition}/{mode} summary must include "
                    f"{EXPECTED_PAGES_PER_CONDITION} pages."
                )


def _run_race_b() -> tuple[list[dict[str, str]], list[dict[str, str]], str, str]:
    missing = [name for name, path in MATCHED_YOLO_MODELS.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Matched YOLO ONNX models missing: {', '.join(missing)}")
    output_path = BUNDLE / "race_b_yolo_ablation.csv"
    command = [
        sys.executable,
        "scripts/run_race_b.py",
        "--input-dir",
        str(BLIND_IMAGE_DIR.relative_to(ROOT)),
        "--metadata-json",
        "models/yolo_ablation_meta.json",
        "--output",
        str(output_path.relative_to(ROOT)),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    stdout = _run(command, BUNDLE / "race_b_yolo_ablation.txt", env)
    rows = _read_csv(output_path)
    observed = {row["model"] for row in rows}
    expected = set(MATCHED_YOLO_MODELS)
    if observed != expected:
        raise AssertionError(f"Race B expected {expected}, observed {observed}.")
    if any(int(row["image_count"]) != EXPECTED_PAGE_COUNT for row in rows):
        raise AssertionError("Each matched Race B model must process all 42 images.")

    production_path = BUNDLE / "race_b_prod_yolo11n.csv"
    production_command = [
        sys.executable,
        "scripts/run_race_b.py",
        "--input-dir",
        str(BLIND_IMAGE_DIR.relative_to(ROOT)),
        "--metadata-json",
        "models/yolo_ablation_meta.json",
        "--yolo-model",
        str(PRODUCTION_YOLO.relative_to(ROOT)),
        "--output",
        str(production_path.relative_to(ROOT)),
    ]
    production_stdout = _run(
        production_command, BUNDLE / "race_b_prod_yolo11n.txt", env
    )
    production_rows = _read_csv(production_path)
    if len(production_rows) != 1 or production_rows[0]["model_path"] != str(
        PRODUCTION_YOLO.relative_to(ROOT)
    ):
        raise AssertionError("Production YOLO Race B did not use yolo_doc_seg.onnx.")
    if int(production_rows[0]["image_count"]) != EXPECTED_PAGE_COUNT:
        raise AssertionError("Production YOLO Race B must process all 42 images.")
    return rows, production_rows, stdout, production_stdout


def _configure_plot_style(plt) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.edgecolor": "#64748b",
            "axes.labelcolor": "#334155",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "text.color": "#1e293b",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "grid.color": "#d9e0e7",
            "grid.linewidth": 0.6,
        }
    )


def _save_figure(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")


def _overall_by_mode(summary: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {
        row["mode"]: row
        for row in summary
        if row["breakdown"] == "overall"
    }


def _figure_race_a_pareto(summary: list[dict[str, str]], plt) -> None:
    overall = _overall_by_mode(summary)
    figure, axis = plt.subplots(figsize=(8.5, 5.3))
    for mode in MODES:
        row = overall[mode]
        x = float(row["mean_preprocess_ms"])
        y = float(row["mean_cer_pct"])
        axis.scatter(
            x,
            y,
            s=75,
            color=MODE_COLORS[mode],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        tder = row["mean_tder_pct"]
        tder_text = "n/a" if not tder else f"{float(tder):.1f}%"
        axis.annotate(
            f"{MODE_LABELS[mode]}\nCER {y:.2f}% · TDER {tder_text}\nPreproc {x:.0f} ms",
            (x, y),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8,
        )
    axis.set_xlabel("Mean preprocessing time (ms/page)")
    axis.set_ylabel("Mean CER (%) — lower is better")
    axis.set_title("Race A accuracy–preprocessing trade-off")
    axis.grid(True, alpha=0.75)
    axis.spines[["top", "right"]].set_visible(False)
    _save_figure(figure, FIGURES / "fig1_race_a_pareto.png")
    plt.close(figure)


def _figure_condition_language(
    summary: list[dict[str, str]], plt
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    breakdowns = (
        ("condition", CONDITION_ORDER, "Condition"),
        ("language", ("eng", "tur", "amh", "mix"), "Language"),
    )
    for axis, (breakdown, groups, title) in zip(axes, breakdowns):
        rows = {
            (row["group"], row["mode"]): row
            for row in summary
            if row["breakdown"] == breakdown
        }
        x = np.arange(len(groups))
        width = 0.15
        for index, mode in enumerate(MODES):
            values = [
                float(rows[(group, mode)]["mean_cer_pct"])
                if (group, mode) in rows
                else 0.0
                for group in groups
            ]
            bars = axis.bar(
                x + (index - (len(MODES) - 1) / 2) * width,
                values,
                width,
                label=MODE_LABELS[mode],
                color=MODE_COLORS[mode],
            )
            for bar, value in zip(bars, values):
                axis.annotate(
                    f"{value:.1f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=5.5,
                )
        axis.set_xticks(x, groups)
        axis.set_ylabel("Mean CER (%)")
        axis.set_title(f"CER by {title.lower()}")
        axis.grid(axis="y", alpha=0.65)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    language_rows = {
        (row["group"], row["mode"]): row
        for row in summary
        if row["breakdown"] == "language"
    }
    tder_callout = "Turkish TDER: " + " · ".join(
        f"{MODE_LABELS[mode]} {float(language_rows[('tur', mode)]['mean_tder_pct']):.1f}%"
        for mode in MODES
        if language_rows[("tur", mode)]["mean_tder_pct"]
    )
    axes[1].text(
        0.5,
        -0.22,
        tder_callout,
        ha="center",
        va="top",
        transform=axes[1].transAxes,
        fontsize=8,
    )
    figure.suptitle("Race A performance by acquisition condition and script", y=1.02)
    figure.tight_layout()
    _save_figure(figure, FIGURES / "fig2_condition_language_bars.png")
    plt.close(figure)


def _figure_race_b(
    race_b: list[dict[str, str]],
    metadata_path: Path,
    plt,
) -> None:
    models = ("yolov5n", "yolov8n", "yolo11n")
    data = {row["model"]: row for row in race_b}
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    map50 = metadata["val_mask_map50"]
    sizes = {
        model: MATCHED_YOLO_MODELS[model].stat().st_size / 1_000_000
        for model in models
    }
    metrics = (
        ("mean_cpu_ms_per_image", "CPU latency (ms/image)", False),
        ("size_mb", "ONNX size (MB)", False),
        ("val_mask_map50", "Validation mask mAP50", True),
        ("classical_failed_warp_rescues", "Warp rescues (count)", False),
        ("clean_page_margin_clipping_count", "Clean-page margin clips (count)", False),
    )
    figure, axes = plt.subplots(1, 5, figsize=(17, 4.8))
    labels = ("YOLOv5n", "YOLOv8n", "YOLO11n")
    colors = ("#9aa3ad", "#607b91", "#25394d")
    for axis, (key, title, is_map) in zip(axes, metrics):
        if key == "size_mb":
            values = [sizes[model] for model in models]
        elif key == "val_mask_map50":
            values = [float(map50[model]) for model in models]
        else:
            values = [float(data[model][key]) for model in models]
        bars = axis.bar(labels, values, color=colors, width=0.68)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.65)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        if is_map:
            axis.set_ylim(0, 1.12)
        for bar, value in zip(bars, values):
            text = f"{value:.3f}" if is_map else f"{value:.1f}"
            axis.annotate(
                text,
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        axis.tick_params(axis="x", rotation=24)
    figure.suptitle("Matched three-generation YOLO ONNX ablation", y=1.03)
    figure.tight_layout()
    _save_figure(figure, FIGURES / "fig3_race_b_yolo_ablation.png")
    plt.close(figure)


def _figure_synthetic(curves: list[dict[str, str]], plt) -> None:
    filtered = [
        row for row in curves
        if row["shadow_type"] in {"soft_ramp", "hard_cast"}
        and float(row["severity"]) > 0
    ]
    figure, axis = plt.subplots(figsize=(9.5, 5.7))
    for lang in ("eng", "tur", "amh"):
        for shadow_type, linestyle in (("soft_ramp", "-"), ("hard_cast", "--")):
            rows = sorted(
                (
                    row for row in filtered
                    if row["lang"] == lang and row["shadow_type"] == shadow_type
                ),
                key=lambda row: float(row["severity"]),
            )
            axis.plot(
                [float(row["severity"]) * 100 for row in rows],
                [float(row["docshadow_cer"]) * 100 for row in rows],
                marker="o",
                markersize=3.5,
                linewidth=1.6,
                linestyle=linestyle,
                color=LANG_COLORS[lang],
                label=f"{LANG_LABELS[lang]} {'soft' if shadow_type == 'soft_ramp' else 'hard'}",
            )
    axis.set_xlabel("Synthetic shadow severity (%)")
    axis.set_ylabel("DocShadow CER (%)")
    axis.set_xticks(np.arange(10, 100, 10))
    axis.set_title("Synthetic cross-script shadow response")
    axis.grid(True, alpha=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=3, fontsize=8)
    tder_rows = [
        row for row in filtered
        if row["lang"] == "tur" and row["docshadow_tder"] not in ("", None)
    ]
    axis2 = axis.twinx()
    grouped_tder: dict[float, list[float]] = {}
    for row in tder_rows:
        grouped_tder.setdefault(float(row["severity"]), []).append(
            float(row["docshadow_tder"]) * 100
        )
    severity = sorted(grouped_tder)
    axis2.plot(
        [value * 100 for value in severity],
        [float(np.mean(grouped_tder[value])) for value in severity],
        color="#8b5e3c",
        marker="s",
        markersize=3.5,
        linestyle=":",
        linewidth=1.5,
        label="TR TDER",
    )
    axis2.set_ylabel("Turkish TDER (%)", color="#8b5e3c")
    axis2.tick_params(axis="y", colors="#8b5e3c")
    handles, labels = axis.get_legend_handles_labels()
    handles2, labels2 = axis2.get_legend_handles_labels()
    axis.legend(handles + handles2, labels + labels2, frameon=False, ncol=4, fontsize=8)
    _save_figure(figure, FIGURES / "fig4_synthetic_script_curves.png")
    plt.close(figure)


def _race_a_page_map(records: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (Path(row["image_path"]).name, row["mode"]): row
        for row in records
    }


def _figure_visual_rescue(
    race_a_records: list[dict[str, str]],
    plt,
) -> tuple[str, str, str]:
    from src.pipeline import process_document

    page_map = _race_a_page_map(race_a_records)
    mode_order = ("raw", "classical_auto", "ai_only", "hybrid_cascade")
    grouped: dict[str, dict[str, dict[str, str]]] = {}
    for row in race_a_records:
        name = Path(row["image_path"]).name
        grouped.setdefault(name, {})[row["mode"]] = row

    wood_rescues = [
        (name, modes)
        for name, modes in grouped.items()
        if modes["hybrid_cascade"]["condition"] in {"wood_flat", "wood_tilt"}
        and modes["hybrid_cascade"]["warp_lane"].startswith("yolo_")
        and modes["hybrid_cascade"]["warp_success"].lower() == "true"
    ]
    best_wood = max(
        wood_rescues,
        key=lambda item: float(item[1]["raw"]["cer_pct"])
        - float(item[1]["hybrid_cascade"]["cer_pct"]),
        default=None,
    )
    p1_clean = ("P1_en_clean.jpg", grouped.get("P1_en_clean.jpg"))
    p1_delta = (
        float(p1_clean[1]["raw"]["cer_pct"])
        - float(p1_clean[1]["hybrid_cascade"]["cer_pct"])
        if p1_clean[1]
        else float("-inf")
    )
    row1 = (
        best_wood[0]
        if best_wood
        and float(best_wood[1]["raw"]["cer_pct"])
        - float(best_wood[1]["hybrid_cascade"]["cer_pct"])
        >= p1_delta
        else "P1_en_clean.jpg"
    )
    turkish_cases = [
        (name, modes)
        for name, modes in grouped.items()
        if modes["raw"]["lang"] == "tur"
        and float(modes["ai_only"]["cer_pct"])
        > min(
            float(modes["hybrid_cascade"]["cer_pct"]),
            float(modes["classical_auto"]["cer_pct"]),
        )
    ]
    if not turkish_cases:
        turkish_cases = [
            (name, modes)
            for name, modes in grouped.items()
            if modes["raw"]["lang"] == "tur"
        ]
    row2 = max(
        turkish_cases,
        key=lambda item: float(item[1]["ai_only"]["cer_pct"])
        - min(
            float(item[1]["hybrid_cascade"]["cer_pct"]),
            float(item[1]["classical_auto"]["cer_pct"]),
        ),
        default=None,
    )
    amharic_cases = [
        (name, modes)
        for name, modes in grouped.items()
        if modes["raw"]["lang"] == "amh"
    ]
    row3 = max(
        amharic_cases,
        key=lambda item: float(item[1]["raw"]["cer_pct"])
        - float(item[1]["hybrid_cascade"]["cer_pct"]),
        default=None,
    )
    if row2 is None or row3 is None:
        raise ValueError("Race A does not contain the required Turkish and Amharic visual samples.")
    examples = (row1, row2[0], row3[0])
    figure, axes = plt.subplots(3, 4, figsize=(15, 11))
    for row_index, image_name in enumerate(examples):
        image_path = BLIND_IMAGE_DIR / image_name
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read visual sample: {image_path}")
        language = grouped[image_name]["raw"]["lang"]
        tess_lang = {"eng": "eng", "tur": "tur", "amh": "amh", "mix": "tur+eng"}[
            language
        ]
        outputs: dict[str, np.ndarray] = {"raw": image}
        for mode, pipeline_mode in (
            ("classical_auto", "auto"),
            ("ai_only", "dl_docshadow"),
            ("hybrid_cascade", "hybrid_cascade"),
        ):
            cleaned, _, _ = process_document(
                image,
                mode=pipeline_mode,
                lang=tess_lang,
                yolo_model=PRODUCTION_YOLO,
            )
            outputs[mode] = cleaned
        for column, mode in enumerate(mode_order):
            axis = axes[row_index, column]
            row = page_map[(image_name, mode)]
            display = outputs[mode]
            if display.ndim == 2:
                axis.imshow(display, cmap="gray", vmin=0, vmax=255)
            else:
                axis.imshow(cv2.cvtColor(display, cv2.COLOR_BGR2RGB))
            axis.set_title(
                f"{MODE_LABELS[mode]}\nCER {float(row['cer_pct']):.2f}%",
                fontsize=9,
            )
            axis.axis("off")
        axes[row_index, 0].set_ylabel(image_name, fontsize=9)
    figure.suptitle(
        "Real-page visual comparison; CER values are from the paired Race A run",
        y=1.01,
    )
    figure.tight_layout()
    _save_figure(figure, FIGURES / "fig5_visual_rescue_strips.png")
    plt.close(figure)
    return examples


def _make_figures(
    race_a_summary: list[dict[str, str]],
    race_a_records: list[dict[str, str]],
    race_b: list[dict[str, str]],
    synthetic_curves: list[dict[str, str]],
) -> tuple[dict[str, str], tuple[str, str, str]]:
    import matplotlib.pyplot as plt

    _configure_plot_style(plt)
    _figure_race_a_pareto(race_a_summary, plt)
    _figure_condition_language(race_a_summary, plt)
    _figure_race_b(
        race_b, ROOT / "models" / "yolo_ablation_meta.json", plt
    )
    _figure_synthetic(synthetic_curves, plt)
    sample_images = _figure_visual_rescue(race_a_records, plt)
    captions = {
        "fig1_race_a_pareto.png": (
            "Race A plots mean preprocessing latency against CER, annotating each mode with CER, TDER, and preprocessing time."
        ),
        "fig2_condition_language_bars.png": (
            "Two panels compare Race A CER by acquisition condition and script, with Turkish TDER called out."
        ),
        "fig3_race_b_yolo_ablation.png": (
            "The matched YOLO generations are compared on CPU latency, ONNX size, validation mask mAP50, and clean-page clipping."
        ),
        "fig4_synthetic_script_curves.png": (
            "Synthetic soft/hard shadow severity curves show DocShadow CER across EN/TR/AM and Turkish TDER."
        ),
        "fig5_visual_rescue_strips.png": (
            "Three real-page rows show raw, classical, AI-only, and hybrid outputs with their paired Race A CER."
        ),
    }
    return captions, sample_images


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _round_metrics(row: dict[str, str]) -> dict:
    output = {}
    for key, value in row.items():
        if value is None or value == "":
            output[key] = None
        elif isinstance(value, bool):
            output[key] = value
        elif isinstance(value, (int, float)):
            output[key] = value
        else:
            try:
                output[key] = float(value) if "." in value else int(value)
            except ValueError:
                output[key] = value
    return output


def _race_a_tables(
    records: list[dict[str, str]], summary: list[dict[str, str]]
) -> dict:
    clean_auto = {
        Path(row["image_path"]).name: float(row["cer_pct"])
        for row in records
        if row["condition"] == "clean" and row["mode"] == "classical_auto"
    }
    clean_deltas = []
    for row in records:
        name = Path(row["image_path"]).name
        if row["condition"] == "clean" and row["mode"] == "hybrid_cascade":
            auto = clean_auto[name]
            hybrid = float(row["cer_pct"])
            clean_deltas.append(
                {
                    "image": name,
                    "classical_auto_cer_pct": auto,
                    "hybrid_cer_pct": hybrid,
                    "delta_pp_hybrid_minus_auto": hybrid - auto,
                    "docshadow_called": row["docshadow_called"].lower() == "true",
                }
            )
    by_page: dict[str, dict[str, dict[str, str]]] = {}
    for row in records:
        name = Path(row["image_path"]).name
        by_page.setdefault(name, {})[row["mode"]] = row
    wins = []
    edges = []
    for name, modes in by_page.items():
        raw = float(modes["raw"]["cer_pct"])
        hybrid = float(modes["hybrid_cascade"]["cer_pct"])
        auto = float(modes["classical_auto"]["cer_pct"])
        wins.append(
            {
                "image": name,
                "condition": modes["raw"]["condition"],
                "language": modes["raw"]["lang"],
                "raw_cer_pct": raw,
                "hybrid_cer_pct": hybrid,
                "hybrid_improvement_vs_raw_pp": raw - hybrid,
                "hybrid_minus_auto_pp": hybrid - auto,
                "hybrid_tder_pct": (
                    float(modes["hybrid_cascade"]["tder_pct"])
                    if modes["hybrid_cascade"]["tder_pct"]
                    else None
                ),
                "warp_lane": modes["hybrid_cascade"]["warp_lane"],
                "docshadow_called": (
                    modes["hybrid_cascade"]["docshadow_called"].lower() == "true"
                ),
            }
        )
        edges.append(
            {
                "image": name,
                "condition": modes["raw"]["condition"],
                "language": modes["raw"]["lang"],
                "raw_cer_pct": raw,
                "classical_auto_cer_pct": auto,
                "ai_only_cer_pct": float(modes["ai_only"]["cer_pct"]),
                "hybrid_cer_pct": hybrid,
                "hybrid_minus_auto_pp": hybrid - auto,
            }
        )
    return {
        "overall": [
            _round_metrics(row)
            for row in summary
            if row["breakdown"] == "overall"
        ],
        "by_condition": [
            _round_metrics(row)
            for row in summary
            if row["breakdown"] == "condition"
        ],
        "by_language": [
            _round_metrics(row)
            for row in summary
            if row["breakdown"] == "language"
        ],
        "clean_page_deltas": clean_deltas,
        "light_wood_yolo_rescues": {
            condition: sum(
                row["mode"] == "hybrid_cascade"
                and row["condition"] == condition
                and row["warp_lane"].startswith("yolo_")
                and row["warp_success"].lower() == "true"
                for row in records
            )
            for condition in ("wood_flat", "wood_tilt")
        },
        "light_wood_yolo_rescue_count": sum(
            row["mode"] == "hybrid_cascade"
            and row["condition"] in {"wood_flat", "wood_tilt"}
            and row["warp_lane"].startswith("yolo_")
            and row["warp_success"].lower() == "true"
            for row in records
        ),
        "top_hybrid_wins_vs_raw": sorted(
            wins, key=lambda row: row["hybrid_improvement_vs_raw_pp"], reverse=True
        )[:5],
        "largest_hybrid_regressions_vs_auto": sorted(
            edges, key=lambda row: row["hybrid_minus_auto_pp"], reverse=True
        )[:5],
    }


def _jung_summary(records: list[dict[str, str]]) -> list[dict]:
    methods = sorted({row["method"] for row in records})
    summary = []
    for method in methods:
        rows = [row for row in records if row["method"] == method]
        summary.append(
            {
                "method": method,
                "image_count": len(rows),
                "mean_psnr_db": _mean([float(row["psnr"]) for row in rows]),
                "mean_ssim": _mean([float(row["ssim"]) for row in rows]),
                "mean_cpu_ms_per_image": _mean(
                    [float(row["cpu_ms"]) for row in rows]
                ),
            }
        )
    return summary


def _synthetic_summary(curves: list[dict[str, str]]) -> list[dict]:
    summary = []
    keys = sorted(
        {(row["lang"], row["shadow_type"]) for row in curves},
        key=lambda item: (item[0], item[1]),
    )
    for lang, shadow_type in keys:
        rows = [
            row for row in curves
            if row["lang"] == lang and row["shadow_type"] == shadow_type
        ]
        tder_rows = [
            row for row in rows
            if row["docshadow_tder"] not in ("", None)
        ]
        summary.append(
            {
                "lang": lang,
                "shadow_type": shadow_type,
                "severity_points": len(rows),
                "mean_classical_cer_pct": float(np.mean(
                    [float(row["classical_cer"]) * 100 for row in rows]
                )),
                "mean_docshadow_cer_pct": float(np.mean(
                    [float(row["docshadow_cer"]) * 100 for row in rows]
                )),
                "mean_classical_tder_pct": (
                    float(np.mean([float(row["classical_tder"]) * 100 for row in tder_rows]))
                    if tder_rows else None
                ),
                "mean_docshadow_tder_pct": (
                    float(np.mean([float(row["docshadow_tder"]) * 100 for row in tder_rows]))
                    if tder_rows else None
                ),
                "docshadow_wins": sum(int(row["docshadow_win_count"]) for row in rows),
            }
        )
    return summary


def _make_ledger(
    evidence: dict,
    figures: dict[str, str],
) -> str:
    env = evidence["environment"]
    tests = evidence["tests"]
    lines = [
        "# Final Evidence Ledger",
        "",
        f"Generated: {env['captured_at']}",
        f"Source commit: `{env['git_commit']}`",
        "",
        "> The real-photo manifest is used only for Race A/Race B evaluation. Router inference statistics and training-set accuracy use `data/synthetic/` only; no threshold or model is fitted using `data/real_blind_40/`.",
        "",
        "## System and environment",
        "",
        "| Item | Verified value |",
        "|---|---|",
        f"| CPU | {env['cpu_model']} ({env['logical_cpu_count']} logical CPUs) |",
        f"| RAM | {env['ram_gb_decimal']} GB decimal |",
        f"| Python | {env['python']} |",
        f"| Platform | {env['platform']} |",
        f"| OpenCV | {env['opencv']} |",
        f"| ONNX Runtime | {env['onnxruntime']} |",
        f"| Tesseract | {env['tesseract']['version']} |",
        f"| Tesseract language packs | {', '.join(env['tesseract']['installed_languages'])} |",
        f"| Git tracked files | {env['tracked_file_count']} |",
        f"| ONNX ignored by Git | {env['onnx_gitignored']} |",
        f"| Hashed evaluation/source files | {len(env['input_file_inventory'])} |",
        "",
        "### Model inventory",
        "",
        "| Model file | Size (MB, decimal) | SHA-256 |",
        "|---|---:|---|",
    ]
    for model in env["model_inventory"]:
        lines.append(
            f"| `{model['path']}` | {model['size_mb']:.3f} | `{model['sha256']}` |"
        )
    lines += [
        "",
        "## Full unit test verification",
        "",
        f"- Passed: **{tests['passed']}**",
        f"- Failed: **{tests['failed']}**",
        f"- Passed subtests: **{tests['subtests_passed']}**",
        f"- Raw output: [`{tests['output_file']}`]({tests['output_file']})",
        "",
        "## Experiment 1 — Jung paired visual-fidelity benchmark",
        "",
        "| Method | Images | Mean PSNR (dB) | Mean SSIM | Mean CPU (ms/image) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in evidence["jung"]["summary"]:
        lines.append(
            f"| {row['method']} | {row['image_count']} | {row['mean_psnr_db']:.3f} | "
            f"{row['mean_ssim']:.4f} | {row['mean_cpu_ms_per_image']:.2f} |"
        )
    lines += [
        "",
        f"Per-image data: [`jung_benchmark.csv`](jung_benchmark.csv); console summary: [`jung_benchmark.txt`](jung_benchmark.txt).",
        "",
        "## Experiment 2 — Synthetic cross-script curves and router",
        "",
        "| Script | Shadow type | Severity points | Classical mean CER % | DocShadow mean CER % | Classical mean TDER % | DocShadow mean TDER % | Router-positive samples |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in evidence["synthetic"]["summary"]:
        classical_tder = "n/a" if row["mean_classical_tder_pct"] is None else f"{row['mean_classical_tder_pct']:.2f}"
        docshadow_tder = "n/a" if row["mean_docshadow_tder_pct"] is None else f"{row['mean_docshadow_tder_pct']:.2f}"
        lines.append(
            f"| {row['lang']} | {row['shadow_type']} | {row['severity_points']} | "
            f"{row['mean_classical_cer_pct']:.2f} | {row['mean_docshadow_cer_pct']:.2f} | "
            f"{classical_tder} | {docshadow_tder} | {row['docshadow_wins']} |"
        )
    router = evidence["synthetic"]["router"]
    lines += [
        "",
        "### Trained router metadata",
        "",
        f"- Synthetic samples evaluated: {router['sample_count']}; class labels: {router['label_counts']}.",
        f"- Training-set accuracy (in-sample; not an independent generalization estimate): {router['accuracy_on_synthetic_training_set']:.3f}.",
        f"- Tree depth/nodes: {router['tree_depth']}/{router['tree_nodes']}; features: `{', '.join(router['router_feature_names'])}`.",
        f"- Model SHA-256: `{router['model_sha256']}`; synthetic manifest SHA-256: `{router['synthetic_manifest_sha256']}`.",
        "- Leakage policy: training/evaluation source is synthetic only; blind real photos are excluded.",
        "",
        "Decision-tree rules:",
        "",
        "```text",
        evidence["synthetic"]["rules"].rstrip(),
        "```",
        "",
        "Synthetic per-severity data: [`synthetic_script_curves.csv`](synthetic_script_curves.csv); router metadata: [`router_metadata.json`](router_metadata.json).",
        "",
        "## Experiment 3 — Race A, 42 blind real photos × 5 modes",
        "",
        f"- Explicit YOLO checkpoint for AI-only and hybrid: `{evidence['race_a']['production_yolo_path']}` (`{evidence['race_a']['production_yolo_sha256']}`).",
        f"- Verified pages/modes: {evidence['race_a']['page_count']} × 5 = {evidence['race_a']['record_count']} per-page rows.",
        f"- Light-wood YOLO rescue count (hybrid warp lane): {evidence['race_a']['light_wood_yolo_rescue_count']} total; wood_flat={evidence['race_a']['light_wood_yolo_rescues']['wood_flat']}, wood_tilt={evidence['race_a']['light_wood_yolo_rescues']['wood_tilt']}.",
        "",
        "### Overall",
        "",
        "| Mode | Pages | Mean CER % | Mean TDER % | Warp failures | DocShadow rate % | Preprocess ms/page | OCR ms/page | Total ms/page |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in evidence["race_a"]["overall"]:
        tder = "n/a" if row["mean_tder_pct"] is None else f"{row['mean_tder_pct']:.2f}"
        lines.append(
            f"| {row['mode']} | {row['page_count']} | {row['mean_cer_pct']:.2f} | {tder} | "
            f"{row['failed_warp_count']} | {row['docshadow_escalation_rate_pct']:.2f} | "
            f"{row['mean_preprocess_ms']:.2f} | {row['mean_ocr_ms']:.2f} | {row['mean_total_ms']:.2f} |"
        )
    for heading, key, order in (
        ("By condition", "by_condition", CONDITION_ORDER),
        ("By language", "by_language", ("eng", "tur", "amh", "mix")),
    ):
        rows = evidence["race_a"][key]
        lines += [
            "",
            f"### {heading}",
            "",
            "| Group | Mode | Pages | CER % | TDER % | Preprocess ms | OCR ms | Total ms | DocShadow % |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        rows = sorted(rows, key=lambda row: (order.index(row["group"]), MODES.index(row["mode"])))
        for row in rows:
            tder = "n/a" if row["mean_tder_pct"] is None else f"{row['mean_tder_pct']:.2f}"
            lines.append(
                f"| {row['group']} | {row['mode']} | {row['page_count']} | "
                f"{row['mean_cer_pct']:.2f} | {tder} | {row['mean_preprocess_ms']:.2f} | "
                f"{row['mean_ocr_ms']:.2f} | {row['mean_total_ms']:.2f} | "
                f"{row['docshadow_escalation_rate_pct']:.2f} |"
            )
    lines += [
        "",
        "### Clean-page hybrid deltas vs. Classical Auto",
        "",
        "| Image | Auto CER % | Hybrid CER % | Hybrid − Auto (pp) | DocShadow called |",
        "|---|---:|---:|---:|---|",
    ]
    for row in evidence["race_a"]["clean_page_deltas"]:
        lines.append(
            f"| {row['image']} | {row['classical_auto_cer_pct']:.2f} | "
            f"{row['hybrid_cer_pct']:.2f} | {row['delta_pp_hybrid_minus_auto']:+.2f} | "
            f"{row['docshadow_called']} |"
        )
    lines += [
        "",
        "### Top per-page wins and edge cases",
        "",
        "Largest hybrid CER improvements relative to raw:",
        "",
        "| Image | Condition | Language | Raw CER % | Hybrid CER % | Improvement (pp) | Hybrid TDER % | Lane | DocShadow |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in evidence["race_a"]["top_hybrid_wins_vs_raw"]:
        tder = "n/a" if row["hybrid_tder_pct"] is None else f"{row['hybrid_tder_pct']:.2f}"
        lines.append(
            f"| {row['image']} | {row['condition']} | {row['language']} | "
            f"{row['raw_cer_pct']:.2f} | {row['hybrid_cer_pct']:.2f} | "
            f"{row['hybrid_improvement_vs_raw_pp']:.2f} | {tder} | {row['warp_lane']} | "
            f"{row['docshadow_called']} |"
        )
    lines += [
        "",
        "Largest hybrid regressions relative to Classical Auto (positive delta means worse):",
        "",
        "| Image | Condition | Language | Raw CER % | Auto CER % | AI-only CER % | Hybrid CER % | Hybrid − Auto (pp) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in evidence["race_a"]["largest_hybrid_regressions_vs_auto"]:
        lines.append(
            f"| {row['image']} | {row['condition']} | {row['language']} | "
            f"{row['raw_cer_pct']:.2f} | {row['classical_auto_cer_pct']:.2f} | "
            f"{row['ai_only_cer_pct']:.2f} | {row['hybrid_cer_pct']:.2f} | "
            f"{row['hybrid_minus_auto_pp']:+.2f} |"
        )
    lines += [
        "",
        "### Light-wood geometry rescue count",
        "",
        "| Condition | Hybrid YOLO warp rescues |",
        "|---|---:|",
        f"| wood_flat | {evidence['race_a']['light_wood_yolo_rescues']['wood_flat']} |",
        f"| wood_tilt | {evidence['race_a']['light_wood_yolo_rescues']['wood_tilt']} |",
        f"| Total | {evidence['race_a']['light_wood_yolo_rescue_count']} |",
        "",
        "### Visual strip sample pages",
        "",
        f"Figure 5 uses rows: {', '.join(evidence['visual_rescue_sample_images'])}.",
        "",
        "",
        f"Race A raw output: [`race_a_output.txt`](race_a_output.txt); page rows: [`race_a/race_a_per_page.csv`](race_a/race_a_per_page.csv); grouped rows: [`race_a/race_a_summary.csv`](race_a/race_a_summary.csv).",
        "",
        "## Experiment 4 — Race B YOLO ONNX ablation",
        "",
        "### Matched three-generation models",
        "",
        "| Variant | ONNX size MB | CPU ms/image | Warp rescues | Clean-page clipping | OCR regressions | Ground-truth pages | val mask mAP50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in evidence["race_b"]["matched"]:
        lines.append(
            f"| {row['model']} | {row['onnx_size_mb']:.3f} | "
            f"{row['mean_cpu_ms_per_image']:.2f} | {row['classical_failed_warp_rescues']} | "
            f"{row['clean_page_margin_clipping_count']} | {row['clean_page_ocr_regression_count']} | "
            f"{row['ground_truth_page_count']} | {row['val_mask_map50']} |"
        )
    production = evidence["race_b"]["production"]
    lines += [
        "",
        "### Production YOLO11 checkpoint (separate, not part of matched training comparison)",
        "",
        "| Model file | Size MB | CPU ms/image | Warp rescues | Clean-page clipping | OCR regressions | val mask mAP50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `{production['model_path']}` | {production['onnx_size_mb']:.3f} | {production['mean_cpu_ms_per_image']:.2f} | {production['classical_failed_warp_rescues']} | {production['clean_page_margin_clipping_count']} | {production['clean_page_ocr_regression_count']} | {production['val_mask_map50']} |",
        "",
        "Race B regression count uses the script's OCR-confidence/text-length proxy because no ground truth is supplied to Race B.",
        "",
        f"Matched output: [`race_b_yolo_ablation.csv`](race_b_yolo_ablation.csv); production output: [`race_b_prod_yolo11n.csv`](race_b_prod_yolo11n.csv).",
        "",
        "## Generated publication figures",
        "",
        "| Figure | Caption |",
        "|---|---|",
    ]
    for filename, caption in figures.items():
        lines.append(f"| [`figures/{filename}`](figures/{filename}) | {caption} |")
    lines += [
        "",
        "All five figures are saved at 300 DPI.",
        "",
        "## Captured raw command output",
        "",
        f"- Race A: [`race_a_output.txt`](race_a_output.txt)",
        f"- Matched Race B: [`race_b_yolo_ablation.txt`](race_b_yolo_ablation.txt)",
        f"- Production Race B: [`race_b_prod_yolo11n.txt`](race_b_prod_yolo11n.txt)",
        f"- Synthetic OCR evaluation: [`synthetic_evaluation.txt`](synthetic_evaluation.txt)",
        f"- Pilot/Jung summary: [`pilot_benchmark.txt`](pilot_benchmark.txt), [`jung_benchmark.txt`](jung_benchmark.txt)",
        "",
    ]
    return "\n".join(lines)


def build() -> dict:
    BUNDLE.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    environment = _environment_snapshot()
    if not environment["onnx_gitignored"]:
        raise AssertionError("models/*.onnx must remain ignored by Git.")
    if not all(environment["tesseract"]["required_languages"].values()):
        raise AssertionError("One or more required Tesseract language packs are missing.")

    tests = _run_tests()
    _, jung_records, _ = _run_local_visual_benchmarks()
    synthetic_records, synthetic_curves, router_metadata = _evaluate_synthetic_router()
    race_a_records, race_a_summary, _ = _run_race_a()
    race_b_rows, production_rows, _, _ = _run_race_b()
    race_a = _race_a_tables(race_a_records, race_a_summary)
    matched_rows = []
    for row in race_b_rows:
        row_copy = dict(row)
        model_path = ROOT / row["model_path"]
        row_copy["onnx_size_mb"] = model_path.stat().st_size / 1_000_000
        matched_rows.append(_round_metrics(row_copy))
    production_row = dict(production_rows[0])
    production_row["onnx_size_mb"] = PRODUCTION_YOLO.stat().st_size / 1_000_000
    production_json = _round_metrics(production_row)
    race_b_json = {
        "matched": matched_rows,
        "production": production_json,
        "regression_note": (
            "Race B had no GT directory, so OCR regressions use the existing confidence/text-length proxy."
        ),
    }
    figure_captions, visual_sample_images = _make_figures(
        race_a_summary,
        race_a_records,
        race_b_rows,
        synthetic_curves,
    )
    jung_summary = _jung_summary(jung_records)
    synthetic_summary = _synthetic_summary(synthetic_curves)
    evidence = {
        "generated_at": environment["captured_at"],
        "environment": environment,
        "tests": tests,
        "jung": {
            "image_count": len({row["image_id"] for row in jung_records}),
            "summary": jung_summary,
            "per_image_records": [_round_metrics(row) for row in jung_records],
            "records_file": "jung_benchmark.csv",
            "stdout_file": "jung_benchmark.txt",
        },
        "synthetic": {
            "sample_count": len(synthetic_curves),
            "summary": synthetic_summary,
            "per_page_records": synthetic_records,
            "per_severity_records": synthetic_curves,
            "router": router_metadata,
            "rules": (BUNDLE / "router_tree_rules.txt").read_text(encoding="utf-8"),
        },
        "race_a": {
            **race_a,
            "page_count": len({row["image_path"] for row in race_a_records}),
            "record_count": len(race_a_records),
            "per_page_records": [_round_metrics(row) for row in race_a_records],
            "production_yolo_path": str(PRODUCTION_YOLO.relative_to(ROOT)),
            "production_yolo_sha256": _sha256(PRODUCTION_YOLO),
        },
        "race_b": {
            **race_b_json,
            "matched_per_model_records": race_b_rows,
            "production_records": production_rows,
        },
        "visual_rescue_sample_images": list(visual_sample_images),
        "figures": [
            {
                "path": f"figures/{filename}",
                "caption": caption,
                "dpi": 300,
                "size_bytes": (FIGURES / filename).stat().st_size,
            }
            for filename, caption in figure_captions.items()
        ],
        "raw_output_files": {
            "race_a": "race_a_output.txt",
            "race_b_matched": "race_b_yolo_ablation.txt",
            "race_b_production": "race_b_prod_yolo11n.txt",
            "synthetic": "synthetic_evaluation.txt",
            "jung": "jung_benchmark.txt",
        },
    }
    (BUNDLE / "final_evidence.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    ledger = _make_ledger(
        evidence,
        figure_captions,
    )
    (BUNDLE / "FINAL_EVIDENCE_LEDGER.md").write_text(ledger, encoding="utf-8")
    expected = [
        BUNDLE / "jung_benchmark.csv",
        BUNDLE / "jung_benchmark.txt",
        BUNDLE / "synthetic_script_curves.csv",
        BUNDLE / "router_tree_rules.txt",
        BUNDLE / "router_metadata.json",
        BUNDLE / "race_a" / "race_a_per_page.csv",
        BUNDLE / "race_a" / "race_a_summary.csv",
        BUNDLE / "race_b_yolo_ablation.csv",
        BUNDLE / "race_b_prod_yolo11n.csv",
        BUNDLE / "final_evidence.json",
        BUNDLE / "FINAL_EVIDENCE_LEDGER.md",
    ] + [FIGURES / filename for filename in figure_captions]
    missing = [str(path) for path in expected if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise AssertionError(f"Evidence bundle is incomplete: {missing}")
    print(f"Built complete evidence bundle at {BUNDLE.relative_to(ROOT)}")
    print(f"Figures: {len(figure_captions)}; all non-empty at 300 DPI")
    print(f"Race A: {evidence['race_a']['page_count']} pages, production checkpoint verified")
    print(f"Tests: {tests['passed']} passed, {tests['failed']} failed")
    return evidence


if __name__ == "__main__":
    build()
