"""Single-script OCR adapters with a shared result format.

Each result item is ``[bbox, text, conf]``. ``bbox`` is an integer
``[x1, y1, x2, y2]`` rectangle in pixel coordinates, with the bottom-right
edge exclusive. ``text`` is stripped, and ``conf`` is a float from 0.0 to
1.0 (Tesseract's 0-100 confidence is divided by 100).
"""

import importlib
import math

import cv2
import numpy as np
import pytesseract


_TESSERACT_LANGUAGES = {"tur+eng", "tur", "eng", "amh"}
_EASYOCR_LANGUAGES = {"tr+en", "tur+eng"}


def _validate_image(img: np.ndarray) -> np.ndarray:
    if not isinstance(img, np.ndarray):
        raise ValueError("Image must be a NumPy grayscale or BGR array.")
    if img.size == 0:
        raise ValueError("Image must not be empty.")
    if img.ndim == 2:
        pass
    elif img.ndim == 3 and img.shape[2] == 3:
        pass
    else:
        raise ValueError("Image must be 2D grayscale or 3-channel BGR.")
    if not np.issubdtype(img.dtype, np.number):
        raise ValueError("Image values must be numeric.")
    if not np.isfinite(img).all():
        raise ValueError("Image values must be finite.")
    if img.dtype == np.uint8:
        return np.ascontiguousarray(img)

    values = img.astype(np.float32)
    if values.min() >= 0.0 and values.max() <= 1.0:
        values *= 255.0
    return np.ascontiguousarray(np.clip(values, 0, 255).astype(np.uint8))


def _validate_language(engine: str, lang: str) -> str:
    if not isinstance(lang, str) or not lang.strip():
        raise ValueError("lang must be a non-empty language code.")
    language = lang.strip().lower()
    components = language.split("+")
    if "amh" in components and len(components) > 1:
        raise ValueError(
            "Amharic ('amh') must be requested separately; do not combine it "
            "with Latin languages."
        )

    if engine == "tesseract":
        if language not in _TESSERACT_LANGUAGES:
            allowed = ", ".join(sorted(_TESSERACT_LANGUAGES))
            raise ValueError(f"Unsupported Tesseract language '{lang}'. Use: {allowed}.")
    elif engine == "easyocr":
        if "amh" in components:
            raise ValueError("EasyOCR supports Latin only; Amharic ('amh') is unsupported.")
        if language not in _EASYOCR_LANGUAGES:
            allowed = ", ".join(sorted(_EASYOCR_LANGUAGES))
            raise ValueError(f"Unsupported EasyOCR language '{lang}'. Use: {allowed}.")
    return language


def _check_tesseract_languages(lang: str) -> None:
    try:
        installed = set(pytesseract.get_languages(config=""))
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError("Tesseract executable was not found on PATH.") from exc
    required = set(lang.split("+"))
    missing = sorted(required - installed)
    if missing:
        raise RuntimeError(
            "Requested Tesseract language pack(s) are not installed: "
            f"{', '.join(missing)}. Installed packs: {', '.join(sorted(installed)) or '(none)'}."
        )


def _tesseract_results(img: np.ndarray, lang: str) -> list[list[object]]:
    tesseract_img = (
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
    )
    data = pytesseract.image_to_data(
        tesseract_img,
        lang=lang,
        output_type=pytesseract.Output.DICT,
    )
    results: list[list[object]] = []
    for index, raw_text in enumerate(data.get("text", [])):
        text = str(raw_text or "").strip()
        if not text:
            continue
        try:
            confidence = float(data["conf"][index])
            left = int(data["left"][index])
            top = int(data["top"][index])
            width = int(data["width"][index])
            height = int(data["height"][index])
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if not math.isfinite(confidence) or confidence < 0 or width <= 0 or height <= 0:
            continue
        bbox = [left, top, left + width, top + height]
        results.append([bbox, text, min(confidence, 100.0) / 100.0])
    return results


def _easyocr_results(img: np.ndarray, lang: str) -> list[list[object]]:
    try:
        easyocr = importlib.import_module("easyocr")
    except ModuleNotFoundError as exc:
        if exc.name != "easyocr":
            raise
        raise ImportError(
            "EasyOCR was requested but is not installed. Install easyocr and "
            "its runtime dependencies to use engine='easyocr'."
        ) from exc

    reader = easyocr.Reader(["tr", "en"], gpu=False)
    detections = reader.readtext(img, detail=1)
    results: list[list[object]] = []
    for detection in detections:
        if len(detection) != 3:
            continue
        polygon, raw_text, raw_confidence = detection
        text = str(raw_text or "").strip()
        if not text:
            continue
        try:
            points = np.asarray(polygon, dtype=np.float64)
            confidence = float(raw_confidence)
        except (TypeError, ValueError):
            continue
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or points.shape[0] < 2
            or not np.isfinite(points).all()
            or not math.isfinite(confidence)
        ):
            continue
        x1 = math.floor(float(points[:, 0].min()))
        y1 = math.floor(float(points[:, 1].min()))
        x2 = math.ceil(float(points[:, 0].max()))
        y2 = math.ceil(float(points[:, 1].max()))
        if x2 <= x1 or y2 <= y1:
            continue
        bbox = [x1, y1, x2, y2]
        results.append([bbox, text, min(max(confidence, 0.0), 1.0)])
    return results


def run_ocr(img: np.ndarray, engine: str, lang: str) -> list[list[object]]:
    """Run a supported single-script OCR backend and normalize its detections."""
    if not isinstance(engine, str):
        raise ValueError("engine must be 'tesseract' or 'easyocr'.")
    selected_engine = engine.strip().lower()
    if selected_engine not in {"tesseract", "easyocr"}:
        raise ValueError(
            f"Unknown OCR engine '{engine}'. Choose 'tesseract' or 'easyocr'."
        )

    image = _validate_image(img)
    language = _validate_language(selected_engine, lang)
    if selected_engine == "tesseract":
        _check_tesseract_languages(language)
        return _tesseract_results(image, language)
    return _easyocr_results(image, language)
