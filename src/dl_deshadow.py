"""CPU ONNX wrapper for DocShadow document shadow removal."""

import importlib
from pathlib import Path
import time

import cv2
import numpy as np


PADDING_MULTIPLE = 32


def _load_onnxruntime():
    try:
        return importlib.import_module("onnxruntime")
    except ModuleNotFoundError as exc:
        if exc.name != "onnxruntime":
            raise
        raise ImportError(
            "DocShadow inference requires onnxruntime. Install the CPU package "
            "with `pip install onnxruntime`."
        ) from exc


class DocShadowONNX:
    def __init__(
        self,
        model_path: str | Path = "models/docshadow_sd7k.onnx",
        max_side: int = 768,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"DocShadow ONNX model not found: {self.model_path}")
        if max_side < 1:
            raise ValueError("max_side must be a positive integer.")
        onnxruntime = _load_onnxruntime()
        self.session = onnxruntime.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        outputs = self.session.get_outputs()
        if not outputs:
            raise ValueError("DocShadow ONNX model has no outputs.")
        self.output_name = outputs[0].name
        self.max_side = int(max_side)

    def enhance(
        self, image_bgr: np.ndarray, preserve_full_res: bool = False
    ) -> tuple[np.ndarray, dict]:
        if (
            not isinstance(image_bgr, np.ndarray)
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
            or image_bgr.dtype != np.uint8
            or image_bgr.size == 0
        ):
            raise ValueError("DocShadow expects a non-empty uint8 BGR image.")

        original = np.ascontiguousarray(image_bgr)
        original_height, original_width = original.shape[:2]
        scale = min(1.0, self.max_side / max(original_height, original_width))
        resized_width = max(1, int(round(original_width * scale)))
        resized_height = max(1, int(round(original_height * scale)))
        resized = cv2.resize(
            original, (resized_width, resized_height), interpolation=cv2.INTER_AREA
        ) if scale < 1.0 else original.copy()

        pad_bottom = (-resized_height) % PADDING_MULTIPLE
        pad_right = (-resized_width) % PADDING_MULTIPLE
        padded = cv2.copyMakeBorder(
            resized,
            0,
            pad_bottom,
            0,
            pad_right,
            cv2.BORDER_REFLECT_101,
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        inference_started = time.perf_counter()
        outputs = self.session.run(
            [self.output_name], {self.input_name: tensor.astype(np.float32, copy=False)}
        )
        inference_ms = (time.perf_counter() - inference_started) * 1000.0
        if not outputs:
            raise ValueError("DocShadow ONNX inference returned no outputs.")
        result = np.asarray(outputs[0])
        if result.ndim != 4 or result.shape[0] != 1 or result.shape[1] != 3:
            raise ValueError(f"Unexpected DocShadow output shape: {result.shape}.")
        restored_rgb = result[0].transpose(1, 2, 0)
        restored_rgb = np.clip(restored_rgb, 0.0, 1.0)
        restored_rgb = restored_rgb[:resized_height, :resized_width]
        restored_bgr = cv2.cvtColor(
            (restored_rgb * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR
        )
        if preserve_full_res:
            ds_smooth = _smooth_illumination(restored_bgr)
            input_small = resized
            input_smooth = _smooth_illumination(input_small)
            ratio_small = np.clip(
                (ds_smooth.astype(np.float32) + 1.0)
                / (input_smooth.astype(np.float32) + 1.0),
                0.5,
                3.5,
            )
            ratio_full = cv2.resize(
                ratio_small,
                (original_width, original_height),
                interpolation=cv2.INTER_CUBIC,
            )
            restored_bgr = np.clip(
                original.astype(np.float32) * ratio_full, 0.0, 255.0
            ).astype(np.uint8)
        if restored_bgr.shape[:2] != (original_height, original_width):
            restored_bgr = cv2.resize(
                restored_bgr,
                (original_width, original_height),
                interpolation=cv2.INTER_CUBIC,
            )
        metadata = {
            "inference_ms": float(inference_ms),
            "proc_shape": [int(padded.shape[0]), int(padded.shape[1])],
            "padding_multiple": PADDING_MULTIPLE,
            "preserve_full_res": bool(preserve_full_res),
        }
        return restored_bgr, metadata


def _smooth_illumination(image: np.ndarray) -> np.ndarray:
    sigma = max(3.0, max(image.shape[:2]) * 0.02)
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
