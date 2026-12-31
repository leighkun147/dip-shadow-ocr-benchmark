"""Master entry point for the classical document enhancement pipeline."""

import statistics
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
from src.hybrid_cascade import (
    dark_blob_ratio,
    extract_dip_features,
    predict_docshadow_wins,
    residual_illumination,
)
from src.ocr_engines import run_ocr
from src.preprocess import preprocess_image, safe_perspective_warp
from src.selector import SelectorConfig, choose_binarizer, compute_otsu_eta


DL_YOLO_CLASSICAL = "dl_yolo_classical"
DL_DOCSHADOW = "dl_docshadow"
HYBRID_CASCADE = "hybrid_cascade"
PIPELINE_MODES = [
    "auto",
    *sorted(BINARIZERS),
    DL_YOLO_CLASSICAL,
    DL_DOCSHADOW,
    HYBRID_CASCADE,
]
_SUPPORTED_MODES = set(PIPELINE_MODES)
STAIN_RATIO_THRESHOLD = 0.01
RESIDUAL_ILLUM_THRESHOLD = 0.08
CLASSICAL_CONFIDENCE_THRESHOLD = 45.0
BLUR_VETO_THRESHOLD = 20.0
MIN_SHADOW_BLUR_VARIANCE = BLUR_VETO_THRESHOLD


@lru_cache(maxsize=1)
def _get_yolo_segmenter() -> YoloDocSegmenter:
    return YoloDocSegmenter()


@lru_cache(maxsize=4)
def _get_yolo_segmenter_for_path(model_path: str) -> YoloDocSegmenter:
    return YoloDocSegmenter(model_path=model_path)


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


def _segmenter_for_model(model_path: str | Path | None) -> YoloDocSegmenter:
    if model_path is None:
        return _get_yolo_segmenter()
    return _get_yolo_segmenter_for_path(str(model_path))


def _ocr_text_confidence_and_coverage(
    items: list[list[object]],
) -> tuple[str, float, int]:
    valid_items = [item for item in items if str(item[1]).strip()]
    text = " ".join(str(item[1]).strip() for item in valid_items)
    confidence = (
        statistics.fmean(float(item[2]) for item in valid_items) * 100.0
        if valid_items
        else 0.0
    )
    character_count = sum(len(str(item[1]).strip()) for item in valid_items)
    return text, float(confidence), character_count


def _coverage_aware_scores(
    conf_cls: float, chars_cls: int, conf_ds: float, chars_ds: int
) -> tuple[float, float]:
    maximum_coverage = max(chars_cls, chars_ds, 1)
    score_cls = conf_cls * min(1.0, chars_cls / maximum_coverage)
    score_ds = conf_ds * min(1.0, chars_ds / maximum_coverage)
    return float(score_cls), float(score_ds)


def _process_hybrid_cascade(
    image: np.ndarray, lang: str, yolo_model: str | Path | None
) -> dict:
    total_started = time.perf_counter()
    classical_image, classical_warped = safe_perspective_warp(image)
    yolo_info = None
    if classical_warped:
        aligned_image = classical_image
        warp_lane = "classical"
    else:
        segmenter = _segmenter_for_model(yolo_model)
        aligned_image, yolo_info = segmenter.segment(image)
        warp_lane = f"yolo_{getattr(segmenter, 'model_variant', 'custom')}"
    geometry_preprocessed, preprocess_info = preprocess_image(
        aligned_image,
        use_warp=False,
        use_shadow_removal=True,
        kernel_size=51,
    )
    preprocess_ms = (time.perf_counter() - total_started) * 1000.0

    stage_started = time.perf_counter()
    gray_aligned = cv2.cvtColor(aligned_image, cv2.COLOR_BGR2GRAY)
    features = extract_dip_features(gray_aligned)
    selector_eta = float(compute_otsu_eta(geometry_preprocessed))
    binarize_mode = choose_binarizer(
        selector_eta,
        float(preprocess_info["i_illum"]),
        SelectorConfig(),
    )
    sauvola_window = None
    classical_binary = apply_binarizer(geometry_preprocessed, binarize_mode)
    features["dark_blob_ratio"] = dark_blob_ratio(classical_binary)
    binarize_or_select_ms = (time.perf_counter() - stage_started) * 1000.0

    ocr_started = time.perf_counter()
    classical_items = _normalize_ocr_items(
        run_ocr(classical_binary, engine="tesseract", lang=lang)
    )
    text_cls, conf_cls, chars_cls = _ocr_text_confidence_and_coverage(classical_items)
    classical_ocr_ms = (time.perf_counter() - ocr_started) * 1000.0

    gate_started = time.perf_counter()
    residual = residual_illumination(geometry_preprocessed)
    stain_ratio = dark_blob_ratio(classical_binary)
    clean_lighting_fast_path = bool(
        features["i_illum"] <= 0.30
        and residual <= 0.15
        and conf_cls >= 70.0
    )
    gradient = features["shadow_grad"]
    shadow_present = bool(
        features["i_illum"] > 0.10
        or gradient["mean"] > 0.015
        or gradient["p95"] > 0.08
    )
    severely_blurred = features["blur_var"] < BLUR_VETO_THRESHOLD
    if clean_lighting_fast_path:
        tree_decision = None
    else:
        tree_features = {
            **features,
            "residual_illum": residual,
            "stain_ratio": stain_ratio,
        }
        tree_decision = predict_docshadow_wins(tree_features)
    rule_decision = bool(
        stain_ratio > STAIN_RATIO_THRESHOLD
        or residual > RESIDUAL_ILLUM_THRESHOLD
        or conf_cls < CLASSICAL_CONFIDENCE_THRESHOLD
    )
    docshadow_called = bool(
        not clean_lighting_fast_path
        and shadow_present
        and not severely_blurred
        and (tree_decision is True or rule_decision)
    )

    docshadow_items = None
    text_ds = None
    docshadow_confidence = None
    chars_ds = None
    score_cls = conf_cls
    score_ds = None
    docshadow_binary = None
    deshadowed_gray = None
    docshadow_ocr_ms = 0.0
    docshadow_ms = 0.0
    gate_ms = (time.perf_counter() - gate_started) * 1000.0
    if docshadow_called:
        docshadow_started = time.perf_counter()
        deshadowed_image, _ = _get_docshadow_model().enhance(
            aligned_image, preserve_full_res=True
        )
        deshadowed_gray = cv2.cvtColor(deshadowed_image, cv2.COLOR_BGR2GRAY)
        if binarize_mode == "sauvola":
            docshadow_binary = apply_binarizer(
                deshadowed_gray,
                binarize_mode,
                window_size=sauvola_window,
            )
        else:
            docshadow_binary = apply_binarizer(deshadowed_gray, binarize_mode)
        docshadow_ms = (time.perf_counter() - docshadow_started) * 1000.0
        docshadow_ocr_started = time.perf_counter()
        docshadow_items = _normalize_ocr_items(
            run_ocr(docshadow_binary, engine="tesseract", lang=lang)
        )
        text_ds, docshadow_confidence, chars_ds = (
            _ocr_text_confidence_and_coverage(docshadow_items)
        )
        docshadow_ocr_ms = (
            time.perf_counter() - docshadow_ocr_started
        ) * 1000.0
        score_cls, score_ds = _coverage_aware_scores(
            conf_cls, chars_cls, docshadow_confidence, chars_ds
        )

    docshadow_wins = bool(
        docshadow_called
        and docshadow_items is not None
        and score_ds is not None
        and score_ds > score_cls
    )
    winner = "docshadow" if docshadow_wins else "classical"
    if docshadow_wins:
        assert docshadow_binary is not None
        assert deshadowed_gray is not None
        cleaned_image = docshadow_binary
        ocr_items = docshadow_items
        display_gray = deshadowed_gray
    else:
        cleaned_image = classical_binary
        ocr_items = classical_items
        display_gray = geometry_preprocessed

    trace = {
        "warp_lane": warp_lane,
        "binarize_mode": binarize_mode,
        "sauvola_window": sauvola_window,
        "docshadow_called": docshadow_called,
        "winner": winner,
        "features": features,
        "text_cls": text_cls,
        "text_ds": text_ds,
        "conf_cls": conf_cls,
        "conf_ds": docshadow_confidence,
        "chars_cls": chars_cls,
        "chars_ds": chars_ds,
        "score_cls": score_cls,
        "score_ds": score_ds,
        "selector_eta": selector_eta,
        "residual_illum": residual,
        "stain_ratio": stain_ratio,
        "shadow_present": shadow_present,
        "severely_blurred": severely_blurred,
        "clean_lighting_fast_path": clean_lighting_fast_path,
        "tree_predicted_docshadow_wins": tree_decision,
        "stage_timings_ms": {
            "geometry_and_preprocess": float(preprocess_ms),
            "features_and_classical_binarization": float(binarize_or_select_ms),
            "classical_ocr": float(classical_ocr_ms),
            "shadow_gate": float(gate_ms),
            "docshadow": float(docshadow_ms),
            "docshadow_ocr": float(docshadow_ocr_ms),
        },
        "latency_ms": (time.perf_counter() - total_started) * 1000.0,
    }
    return {
        "cleaned_img": cleaned_image,
        "display_gray": display_gray,
        "ocr_items": ocr_items,
        "preprocess_ms": float(preprocess_ms),
        "binarize_or_select_ms": float(binarize_or_select_ms),
        "ocr_ms": float(classical_ocr_ms + docshadow_ocr_ms),
        "selected_method": binarize_mode,
        "preprocess_info": {
            "warped": bool(classical_warped or (yolo_info and yolo_info["warped"])),
            "i_illum": float(preprocess_info["i_illum"]),
        },
        "trace": trace,
    }


def process_document(
    img_bgr: np.ndarray,
    mode: str = "auto",
    lang: str = "tur+eng",
    yolo_model: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Preprocess, enhance, OCR, and structure a BGR document image.

    ``mode`` may be ``"auto"``, a classical binarizer name, ``"dl_yolo_classical"``,
    ``"dl_docshadow"``, or ``"hybrid_cascade"``. ``yolo_model`` optionally selects
    a specific ONNX segmentation model for deep modes.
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
    cascade_trace = None
    precomputed_ocr = None
    if selected_mode == HYBRID_CASCADE:
        cascade_result = _process_hybrid_cascade(image, lang, yolo_model)
        cleaned_img = cascade_result["cleaned_img"]
        display_gray = cascade_result["display_gray"]
        preprocessed_img = display_gray
        preprocess_info = cascade_result["preprocess_info"]
        selected_method = cascade_result["selected_method"]
        eta = float(cascade_result["trace"]["selector_eta"])
        preprocess_ms = cascade_result["preprocess_ms"]
        binarize_or_select_ms = cascade_result["binarize_or_select_ms"]
        precomputed_ocr = cascade_result["ocr_items"]
        ocr_ms = cascade_result["ocr_ms"]
        cascade_trace = cascade_result["trace"]
    elif selected_mode == DL_YOLO_CLASSICAL:
        segmenter = _segmenter_for_model(yolo_model)
        rectified, yolo_info = segmenter.segment(image)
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
        yolo_path = Path(yolo_model) if yolo_model is not None else Path("models/yolo_doc_seg.onnx")
        if yolo_path.is_file():
            rectified, yolo_info = _segmenter_for_model(yolo_model).segment(image)
        else:
            rectified, warped = safe_perspective_warp(image)
            yolo_info = {
                "warped": bool(warped),
                "reason": "yolo_model_not_found_classical_warp",
            }
        deshadowed, docshadow_info = _get_docshadow_model().enhance(
            rectified, preserve_full_res=True
        )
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

    if precomputed_ocr is None:
        stage_started = time.perf_counter()
        ocr_items = _normalize_ocr_items(
            run_ocr(cleaned_img, engine="tesseract", lang=lang)
        )
        ocr_ms = (time.perf_counter() - stage_started) * 1000.0
    else:
        ocr_items = precomputed_ocr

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
    if cascade_trace is not None:
        result_dict["cascade_trace"] = cascade_trace
    return cleaned_img, overlay_img, result_dict
