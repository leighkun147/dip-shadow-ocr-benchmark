#!/usr/bin/env python3
"""Train matched YOLO segmentation variants and export CPU ONNX artifacts.

Run this training-only utility in a GPU-enabled Colab/runtime with Ultralytics
installed. Document inference remains PyTorch-free and uses onnxruntime.
"""

import argparse
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VARIANTS = {
    "yolov5n": "yolov5n-seg.pt",
    "yolov8n": "yolov8n-seg.pt",
    "yolo11n": "yolo11n-seg.pt",
}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/export YOLOv5n-seg, YOLOv8n-seg, and YOLO11n-seg."
    )
    parser.add_argument(
        "--dataset-yaml",
        type=Path,
        required=True,
        help="One Roboflow segmentation data.yaml shared by every model.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="0",
        help="Ultralytics device selector; defaults to GPU 0 for Colab.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "models" / "yolo_ablation"
    )
    parser.add_argument(
        "--models-dir", type=Path, default=ROOT / "models"
    )
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    dataset_yaml = args.dataset_yaml.expanduser().resolve()
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Roboflow dataset YAML not found: {dataset_yaml}")
    if args.epochs < 1 or args.imgsz != 640 or args.batch < 1:
        raise ValueError("epochs/batch must be positive and imgsz must be exactly 640.")

    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        if exc.name != "ultralytics":
            raise
        raise RuntimeError(
            "Training requires Ultralytics in the Colab/GPU environment; install "
            "it there with `pip install ultralytics`. It is not an inference dependency."
        ) from exc

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Shared data={dataset_yaml} imgsz=640 epochs={args.epochs} "
        f"seed={args.seed} device={args.device}"
    )
    for variant, pretrained_weights in VARIANTS.items():
        print(f"\n=== Training {variant} ===")
        model = YOLO(pretrained_weights, task="segment")
        model.train(
            data=str(dataset_yaml),
            epochs=args.epochs,
            imgsz=640,
            batch=args.batch,
            seed=args.seed,
            deterministic=True,
            device=args.device,
            project=str(args.output_dir / "training"),
            name=variant,
            exist_ok=True,
        )

        best_weights = args.output_dir / "training" / variant / "weights" / "best.pt"
        if not best_weights.is_file():
            raise FileNotFoundError(
                f"Training did not produce the expected checkpoint: {best_weights}"
            )
        trained_model = YOLO(str(best_weights), task="segment")
        exported = Path(
            trained_model.export(format="onnx", imgsz=640, device="cpu")
        )
        target = args.models_dir / f"{variant}_seg.onnx"
        if not exported.is_file():
            raise FileNotFoundError(f"Ultralytics did not create ONNX export: {exported}")
        if exported.resolve() != target.resolve():
            shutil.copy2(exported, target)
        print(f"Exported {variant} ONNX to {target}")


if __name__ == "__main__":
    main()
