"""Master entry point for the classical document enhancement pipeline."""

import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.binarize import BINARIZERS, apply_binarizer
from src.dl_deshadow import DocShadowONNX
from src.dl_segment import YoloDocSegmenter
from src.layout import (
    build_layout,
    layout_to_json,
    layout_to_markdown,
    layout_to_plain_text,
)
from src.ocr_engines import run_ocr
from src.preprocess import preprocess_image
from src.preprocess import safe_perspective_warp
from src.selector import SelectorConfig, choose_binarizer, compute_otsu_eta


DL_YOLO_CLASSICAL = "dl_yolo_classical"
DL_DOCSHADOW = "dl_docshadow"
PIPELINE_MODES = ["auto", *sorted(BINARIZERS), DL_YOLO_CLASSICAL, DL_DOCSHADOW]
_SUPPORTED_MODES = set(PIPELINE_MODES)


@lru_cache(maxsize=1)
def _get_yolo_segmenter() -> YoloDocSegmenter:
    return YoloDocSegmenter()


@lru_cache(maxsize=1)
def _get_docshadow_model() -> DocShadowONNX:
    return DocShadowONNX()


def _validate_bgr_image(img_bgr: np.ndarray) -> np.ndarray:
    if not isinstance(img_bgr, np.ndarray):
        raise ValueError("img_bgr must be a NumPy BGR image array.")
    if img_bgr.size == 0:
        raise ValueError("img_bgr must not be empty.")
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("img_bgr must have shape (height, width, 3).")
    if img_bgr.dtype != np.uint8:
        raise ValueError("img_bgr must use uint8 pixel values.")
    return np.ascontiguousarray(img_bgr)


def _normalize_ocr_items(items: list[list[object]]) -> list[list[object]]:
    normalized = []
    for item in items:
        if len(item) != 3:
            raise ValueError("Each OCR result must contain [bbox, text, conf].")
        bbox, text, confidence = item
        if len(bbox) != 4:
            raise ValueError("Each OCR bbox must contain [x1, y1, x2, y2].")
        normalized.append(
            [
                [int(coordinate) for coordinate in bbox],
                str(text),
                float(confidence),
            ]
        )
    return normalized


def _draw_ocr_boxes(image: np.ndarray, items: list[list[object]]) -> np.ndarray:
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    height, width = image.shape
    thickness = max(1, round(min(height, width) / 500))
    for bbox, _, _ in items:
        x1, y1, x2, y2 = bbox
        left = max(0, min(width - 1, x1))
        top = max(0, min(height - 1, y1))
        right = max(0, min(width - 1, x2 - 1))
        bottom = max(0, min(height - 1, y2 - 1))
        if right >= left and bottom >= top:
            cv2.rectangle(
                overlay,
                (left, top),
                (right, bottom),
                (0, 255, 0),
                thickness,
            )
    return overlay


def process_document(
    img_bgr: np.ndarray, mode: str = "auto", lang: str = "tur+eng"
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Preprocess, enhance, OCR, and structure a BGR document image.

    ``mode`` may be ``"auto"``, a classical binarizer name, ``"dl_yolo_classical"``,
    or ``"dl_docshadow"``.
    """
    started = time.perf_counter()
    image = _validate_bgr_image(img_bgr)
    if not isinstance(mode, str):
        raise ValueError("mode must be a string.")
    selected_mode = mode.strip().lower()
    if selected_mode not in _SUPPORTED_MODES:
        choices = ", ".join(sorted(_SUPPORTED_MODES))
        raise ValueError(f"Unknown mode '{mode}'. Choose from: {choices}.")

    dl_metadata = None
    eta = None
    stage_started = time.perf_counter()
    if selected_mode == DL_YOLO_CLASSICAL:
        rectified, yolo_info = _get_yolo_segmenter().segment(image)
        preprocessed_img, base_info = preprocess_image(
            rectified,
            use_warp=False,
            use_shadow_removal=True,
            kernel_size=51,
        )
        preprocess_info = {
            "warped": bool(yolo_info["warped"]),
            "i_illum": float(base_info["i_illum"]),
        }
        display_gray = preprocessed_img
        dl_metadata = {"yolo": yolo_info}
        preprocess_ms = (time.perf_counter() - stage_started) * 1000.0

        stage_started = time.perf_counter()
        eta = float(compute_otsu_eta(preprocessed_img))
        selected_method = choose_binarizer(
            eta, float(preprocess_info["i_illum"]), SelectorConfig()
        )
        cleaned_img = apply_binarizer(preprocessed_img, selected_method)
        binarize_or_select_ms = (time.perf_counter() - stage_started) * 1000.0
    elif selected_mode == DL_DOCSHADOW:
        yolo_path = Path("models/yolo_doc_seg.onnx")
        if yolo_path.is_file():
            rectified, yolo_info = _get_yolo_segmenter().segment(image)
        else:
            rectified, warped = safe_perspective_warp(image)
            yolo_info = {
                "warped": bool(warped),
                "reason": "yolo_model_not_found_classical_warp",
            }
        deshadowed, docshadow_info = _get_docshadow_model().enhance(rectified)
        preprocessed_img, base_info = preprocess_image(
            deshadowed,
            use_warp=False,
            use_shadow_removal=False,
        )
        preprocess_info = {
            "warped": bool(yolo_info["warped"]),
            "i_illum": float(base_info["i_illum"]),
        }
        display_gray = preprocessed_img
        cleaned_img = preprocessed_img
        selected_method = "docshadow_onnx"
        dl_metadata = {"yolo": yolo_info, "docshadow": docshadow_info}
        preprocess_ms = (time.perf_counter() - stage_started) * 1000.0
        binarize_or_select_ms = 0.0
    else:
        preprocessed_img, preprocess_info = preprocess_image(image)
        preprocess_ms = (time.perf_counter() - stage_started) * 1000.0
        if preprocessed_img.ndim != 2 or preprocessed_img.dtype != np.uint8:
            raise ValueError("preprocess_image must return a grayscale uint8 image.")
        display_gray = preprocessed_img

        stage_started = time.perf_counter()
        if selected_mode == "auto":
            eta = float(compute_otsu_eta(preprocessed_img))
            selected_method = choose_binarizer(
                eta, float(preprocess_info["i_illum"]), SelectorConfig()
            )
        else:
            selected_method = selected_mode
        cleaned_img = apply_binarizer(preprocessed_img, selected_method)
        binarize_or_select_ms = (time.perf_counter() - stage_started) * 1000.0

    if display_gray.ndim != 2 or display_gray.dtype != np.uint8:
        raise ValueError("OCR display image must be grayscale uint8.")

    stage_started = time.perf_counter()
    ocr_items = _normalize_ocr_items(
        run_ocr(cleaned_img, engine="tesseract", lang=lang)
    )
    ocr_ms = (time.perf_counter() - stage_started) * 1000.0

    stage_started = time.perf_counter()
    layout = build_layout(ocr_items)
    plain_text = layout_to_plain_text(layout)
    markdown = layout_to_markdown(layout)
    layout_json = layout_to_json(layout)
    layout_ms = (time.perf_counter() - stage_started) * 1000.0

    overlay_img = _draw_ocr_boxes(preprocessed_img, ocr_items)
    total_ms = (time.perf_counter() - started) * 1000.0
    result_dict = {
        "mode": selected_mode,
        "selected_method": selected_method,
        "selector": {
            "warped": bool(preprocess_info["warped"]),
            "i_illum": float(preprocess_info["i_illum"]),
            "eta": eta,
        },
        "engine": "tesseract",
        "lang": str(lang),
        "ocr_items": ocr_items,
        "ocr_count": len(ocr_items),
        "plain_text": plain_text,
        "markdown": markdown,
        "layout_json": layout_json,
        "timings_ms": {
            "preprocess": float(preprocess_ms),
            "binarize_or_select": float(binarize_or_select_ms),
            "ocr": float(ocr_ms),
            "layout": float(layout_ms),
            "total": float(total_ms),
        },
    }
    if dl_metadata is not None:
        result_dict["dl_metadata"] = dl_metadata
    return cleaned_img, overlay_img, result_dict
