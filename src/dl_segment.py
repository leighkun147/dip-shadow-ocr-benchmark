"""CPU ONNX wrapper for YOLO document-page segmentation."""

import importlib
import math
from pathlib import Path
import time

import cv2
import numpy as np

from src.preprocess import _order_points


MODEL_SIZE = 640
SUPPORTED_MODEL_VARIANTS = ("yolov5n", "yolov8n", "yolo11n")


def _load_onnxruntime():
    try:
        return importlib.import_module("onnxruntime")
    except ModuleNotFoundError as exc:
        if exc.name != "onnxruntime":
            raise
        raise ImportError(
            "YOLO document segmentation requires onnxruntime. Install the "
            "CPU package with `pip install onnxruntime`."
        ) from exc


class YoloDocSegmenter:
    def __init__(
        self,
        model_path: str | Path = "models/yolo_doc_seg.onnx",
        conf_thresh: float = 0.35,
        model_variant: str | None = None,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"YOLO segmentation model not found: {self.model_path}")
        if not 0.0 <= conf_thresh <= 1.0:
            raise ValueError("conf_thresh must be between 0 and 1.")
        self.model_variant = (
            self._normalize_variant(model_variant)
            if model_variant
            else self._infer_variant(self.model_path.stem)
        )
        onnxruntime = _load_onnxruntime()
        self.session = onnxruntime.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        self.conf_thresh = float(conf_thresh)

    @staticmethod
    def _normalize_variant(value: str) -> str:
        normalized = value.lower().replace("_", "").replace("-", "")
        for variant in SUPPORTED_MODEL_VARIANTS:
            if variant.replace("_", "") in normalized:
                return variant
        raise ValueError(
            f"Unknown YOLO model variant '{value}'. Choose from: "
            f"{', '.join(SUPPORTED_MODEL_VARIANTS)}."
        )

    @classmethod
    def _infer_variant(cls, value: str) -> str:
        normalized = value.lower().replace("_", "").replace("-", "")
        for variant in SUPPORTED_MODEL_VARIANTS:
            if variant.replace("_", "") in normalized:
                return variant
        return "yolo11n"

    @staticmethod
    def _letterbox(image: np.ndarray) -> tuple[np.ndarray, float, int, int, int, int]:
        height, width = image.shape[:2]
        scale = min(MODEL_SIZE / width, MODEL_SIZE / height)
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        resized = cv2.resize(
            image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
        )
        pad_x = (MODEL_SIZE - resized_width) // 2
        pad_y = (MODEL_SIZE - resized_height) // 2
        canvas = np.full((MODEL_SIZE, MODEL_SIZE, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        return (
            tensor.transpose(2, 0, 1)[None, ...],
            scale,
            pad_x,
            pad_y,
            resized_width,
            resized_height,
        )

    @staticmethod
    def _ordered_quad(contour: np.ndarray) -> np.ndarray:
        perimeter = cv2.arcLength(contour, True)
        quad = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            rectangle = cv2.minAreaRect(contour)
            quad = cv2.boxPoints(rectangle)
        return _order_points(np.asarray(quad, dtype=np.float32).reshape(4, 2))

    @staticmethod
    def _warp_quad(image: np.ndarray, points: np.ndarray) -> np.ndarray | None:
        top_left, top_right, bottom_right, bottom_left = points
        width = int(
            max(
                np.linalg.norm(bottom_right - bottom_left),
                np.linalg.norm(top_right - top_left),
            )
        )
        height = int(
            max(
                np.linalg.norm(top_right - bottom_right),
                np.linalg.norm(top_left - bottom_left),
            )
        )
        if width < 2 or height < 2:
            return None
        destination = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        )
        transform = cv2.getPerspectiveTransform(points, destination)
        return cv2.warpPerspective(image, transform, (width, height))

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        values = np.clip(values, -80.0, 80.0)
        return 1.0 / (1.0 + np.exp(-values))

    def _decode_outputs(
        self, predictions: np.ndarray, prototypes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        if predictions.ndim != 3 or prototypes.ndim != 4 or predictions.shape[0] != 1:
            raise ValueError("YOLO outputs have unexpected tensor dimensions.")

        prototype = prototypes[0]
        if prototype.shape[0] <= prototype.shape[-1]:
            mask_channels, mask_height, mask_width = prototype.shape
        else:
            prototype = prototype.transpose(2, 0, 1)
            mask_channels, mask_height, mask_width = prototype.shape
        if mask_channels <= 0 or mask_height <= 0 or mask_width <= 0:
            raise ValueError("YOLO prototype mask has invalid dimensions.")

        raw_predictions = predictions[0]
        if raw_predictions.shape[0] <= 256 and raw_predictions.shape[1] > 256:
            raw_predictions = raw_predictions.T
        feature_count = raw_predictions.shape[1]
        minimum_features = (
            5 + mask_channels + 1
            if self.model_variant == "yolov5n"
            else 4 + mask_channels + 1
        )
        if feature_count < minimum_features:
            raise ValueError(
                f"YOLO {self.model_variant} output has {feature_count} features; "
                f"at least {minimum_features} are required."
            )

        if self.model_variant == "yolov5n":
            class_scores = raw_predictions[:, 5:-mask_channels]
            scores = raw_predictions[:, 4] * np.max(class_scores, axis=1)
        else:
            class_scores = raw_predictions[:, 4:-mask_channels]
            scores = np.max(class_scores, axis=1)
        coefficients = raw_predictions[:, -mask_channels:].astype(np.float32)
        boxes_and_scores = np.column_stack(
            (raw_predictions[:, :4], scores.astype(np.float32))
        )
        return (
            boxes_and_scores,
            coefficients,
            prototype.astype(np.float32, copy=False),
            mask_height,
            mask_width,
        )

    def segment(self, image_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
        if (
            not isinstance(image_bgr, np.ndarray)
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
            or image_bgr.dtype != np.uint8
            or image_bgr.size == 0
        ):
            raise ValueError("YOLO segmentation expects a non-empty uint8 BGR image.")

        original = np.ascontiguousarray(image_bgr)
        height, width = original.shape[:2]
        (
            tensor,
            scale,
            pad_x,
            pad_y,
            resized_width,
            resized_height,
        ) = self._letterbox(original)
        inference_started = time.perf_counter()
        outputs = self.session.run(
            self.output_names, {self.input_name: tensor.astype(np.float32, copy=False)}
        )
        inference_ms = (time.perf_counter() - inference_started) * 1000.0
        if len(outputs) != 2:
            raise ValueError(
                f"Expected YOLO output0 and output1 tensors; got {len(outputs)} outputs."
            )

        (
            boxes_and_scores,
            coefficients,
            prototype,
            mask_height,
            mask_width,
        ) = self._decode_outputs(np.asarray(outputs[0]), np.asarray(outputs[1]))
        scores = boxes_and_scores[:, 4]
        best_index = int(np.argmax(scores))
        confidence = float(scores[best_index])
        metadata = {
            "warped": False,
            "confidence": confidence,
            "mask_area_ratio": 0.0,
            "inference_ms": float(inference_ms),
        }
        if not math.isfinite(confidence) or confidence < self.conf_thresh:
            metadata["reason"] = "confidence_below_threshold"
            return original.copy(), metadata

        center_x, center_y, box_width, box_height = map(
            float, boxes_and_scores[best_index, :4]
        )
        x1 = max(0, min(MODEL_SIZE, int(round(center_x - box_width / 2))))
        y1 = max(0, min(MODEL_SIZE, int(round(center_y - box_height / 2))))
        x2 = max(0, min(MODEL_SIZE, int(round(center_x + box_width / 2))))
        y2 = max(0, min(MODEL_SIZE, int(round(center_y + box_height / 2))))
        if x2 <= x1 or y2 <= y1:
            metadata["reason"] = "invalid_detection_box"
            return original.copy(), metadata

        mask_channels = prototype.shape[0]
        mask_logits = coefficients[best_index] @ prototype.reshape(
            mask_channels, mask_height * mask_width
        )
        mask = self._sigmoid(mask_logits.reshape(mask_height, mask_width))

        proto_scale_x = mask_width / MODEL_SIZE
        proto_scale_y = mask_height / MODEL_SIZE
        mask_x1 = max(0, min(mask_width, int(math.floor(x1 * proto_scale_x))))
        mask_y1 = max(0, min(mask_height, int(math.floor(y1 * proto_scale_y))))
        mask_x2 = max(mask_x1, min(mask_width, int(math.ceil(x2 * proto_scale_x))))
        mask_y2 = max(mask_y1, min(mask_height, int(math.ceil(y2 * proto_scale_y))))
        cropped_mask = np.zeros_like(mask)
        cropped_mask[mask_y1:mask_y2, mask_x1:mask_x2] = mask[
            mask_y1:mask_y2, mask_x1:mask_x2
        ]
        mask_at_input = cv2.resize(
            cropped_mask, (MODEL_SIZE, MODEL_SIZE), interpolation=cv2.INTER_LINEAR
        )
        unpadded = mask_at_input[
            pad_y : pad_y + resized_height,
            pad_x : pad_x + resized_width,
        ]
        original_mask = cv2.resize(
            unpadded, (width, height), interpolation=cv2.INTER_LINEAR
        )
        binary_mask = (original_mask >= 0.5).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            metadata["reason"] = "empty_page_mask"
            return original.copy(), metadata

        contour = max(contours, key=cv2.contourArea)
        largest_mask = np.zeros_like(binary_mask)
        cv2.drawContours(largest_mask, [contour], -1, 255, thickness=cv2.FILLED)
        mask_area_ratio = float(np.count_nonzero(largest_mask) / (height * width))
        metadata["mask_area_ratio"] = mask_area_ratio
        if mask_area_ratio < 0.10 or mask_area_ratio > 0.98:
            metadata["reason"] = "mask_area_out_of_range"
            return original.copy(), metadata

        points = self._ordered_quad(contour)
        warped = self._warp_quad(original, points)
        if warped is None:
            metadata["reason"] = "invalid_page_polygon"
            return original.copy(), metadata
        metadata["warped"] = True
        metadata["reason"] = "segmented"
        return warped, metadata
