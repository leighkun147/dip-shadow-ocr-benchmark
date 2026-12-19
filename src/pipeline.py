"""Master entry point for the classical document enhancement pipeline."""

import time

import cv2
import numpy as np

from src.binarize import BINARIZERS, apply_binarizer
from src.layout import (
    build_layout,
    layout_to_json,
    layout_to_markdown,
    layout_to_plain_text,
)
from src.ocr_engines import run_ocr
from src.preprocess import preprocess_image
from src.selector import SelectorConfig, choose_binarizer, compute_otsu_eta


_SUPPORTED_MODES = {"auto", *BINARIZERS}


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
    """Preprocess, binarize, OCR, and structure a BGR document image.

    ``mode`` is ``"auto"`` or one of the names in ``src.binarize.BINARIZERS``.
    """
    started = time.perf_counter()
    image = _validate_bgr_image(img_bgr)
    if not isinstance(mode, str):
        raise ValueError("mode must be a string.")
    selected_mode = mode.strip().lower()
    if selected_mode not in _SUPPORTED_MODES:
        choices = ", ".join(sorted(_SUPPORTED_MODES))
        raise ValueError(f"Unknown mode '{mode}'. Choose from: {choices}.")

    stage_started = time.perf_counter()
    preprocessed_img, preprocess_info = preprocess_image(image)
    preprocess_ms = (time.perf_counter() - stage_started) * 1000.0
    if preprocessed_img.ndim != 2 or preprocessed_img.dtype != np.uint8:
        raise ValueError("preprocess_image must return a grayscale uint8 image.")

    stage_started = time.perf_counter()
    eta = None
    if selected_mode == "auto":
        eta = float(compute_otsu_eta(preprocessed_img))
        selected_method = choose_binarizer(
            eta, float(preprocess_info["i_illum"]), SelectorConfig()
        )
    else:
        selected_method = selected_mode
    cleaned_img = apply_binarizer(preprocessed_img, selected_method)
    binarize_or_select_ms = (time.perf_counter() - stage_started) * 1000.0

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
    return cleaned_img, overlay_img, result_dict
