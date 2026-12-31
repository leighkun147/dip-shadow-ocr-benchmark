"""Fast document features and optional interpretable shadow-router helpers."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.preprocess import compute_illumination_index, estimate_background
from src.selector import compute_otsu_eta


FEATURE_NAMES = (
    "eta",
    "i_illum",
    "shadow_grad",
    "blur_var",
    "stroke_w",
    "dark_blob_ratio",
)
ROUTER_FEATURE_NAMES = (
    "i_illum",
    "eta",
    "shadow_grad_p95",
    "dark_blob_ratio",
    "residual_illum",
    "stain_ratio",
)
FEATURE_MAX_SIDE = 256


def _gray_uint8(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Feature extraction requires a non-empty image array.")
    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError("Feature extraction expects grayscale or BGR input.")
    if gray.dtype != np.uint8:
        raise ValueError("Feature extraction expects uint8 pixels.")
    if min(gray.shape) < 3:
        raise ValueError("Feature extraction requires image dimensions of at least 3.")
    return np.ascontiguousarray(gray)


def _feature_scale(gray: np.ndarray) -> tuple[np.ndarray, float]:
    height, width = gray.shape
    scale = min(1.0, FEATURE_MAX_SIDE / max(height, width))
    if scale == 1.0:
        return gray, 1.0
    size = (max(3, round(width * scale)), max(3, round(height * scale)))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA), scale


def _feature_background(gray: np.ndarray, scale: float) -> np.ndarray:
    kernel_size = max(3, round(51 * scale))
    if kernel_size % 2 == 0:
        kernel_size += 1
    blur_size = max(3, round(21 * scale))
    if blur_size % 2 == 0:
        blur_size += 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    return cv2.GaussianBlur(closed, (blur_size, blur_size), 0)


def _foreground(binary: np.ndarray) -> np.ndarray:
    return (binary == 0).astype(np.uint8)


def _dark_blob_ratio(binary: np.ndarray) -> float:
    foreground = _foreground(binary)
    height, width = foreground.shape
    total_area = height * width
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        foreground, connectivity=8
    )
    minimum_large_component = max(80, int(total_area * 0.0005))
    large_area = sum(
        int(stats[index, cv2.CC_STAT_AREA])
        for index in range(1, component_count)
        if stats[index, cv2.CC_STAT_AREA] >= minimum_large_component
    )
    return float(np.clip(large_area / total_area, 0.0, 1.0))


def feature_vector(features: dict) -> list[float]:
    """Return only illumination and shadow measurements for the router."""
    gradient = features["shadow_grad"]
    values = [
        features["i_illum"],
        features["eta"],
        gradient["p95"],
        features["dark_blob_ratio"],
        features.get("residual_illum", 0.0),
        features.get("stain_ratio", features["dark_blob_ratio"]),
    ]
    return [float(value) for value in values]


def extract_dip_features(
    gray_image: np.ndarray, binarized: np.ndarray | None = None
) -> dict:
    """Extract six page features; shadow-gradient stores both mean and P95."""
    gray = _gray_uint8(gray_image)
    small_gray, scale = _feature_scale(gray)
    background = _feature_background(small_gray, scale)
    illumination = float(
        np.clip(compute_illumination_index(background), 0.0, 1.0)
    )
    grad_x = cv2.Sobel(background, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(background, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(grad_x, grad_y) / 255.0
    gradient = {
        "mean": float(np.clip(np.mean(magnitude), 0.0, 1.0)),
        "p95": float(np.clip(np.percentile(magnitude, 95), 0.0, 1.0)),
    }

    laplacian = cv2.Laplacian(small_gray, cv2.CV_64F)
    blur_variance = float(laplacian.var())
    if binarized is None:
        _, small_binary = cv2.threshold(
            small_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
    else:
        binary_gray = _gray_uint8(binarized)
        if binary_gray.shape != gray.shape:
            raise ValueError("Binarized feature image must match the input dimensions.")
        if scale == 1.0:
            small_binary = binary_gray
        else:
            small_binary = cv2.resize(
                binary_gray,
                (small_gray.shape[1], small_gray.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

    foreground = _foreground(small_binary)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        foreground, connectivity=8
    )
    max_character_area = max(100, int(foreground.size * 0.005))
    character_labels = [
        label
        for label in range(1, component_count)
        if 2 <= stats[label, cv2.CC_STAT_AREA] <= max_character_area
    ]
    character_mask = np.isin(labels, character_labels).astype(np.uint8)
    distance = cv2.distanceTransform(character_mask, cv2.DIST_L2, 3)
    stroke_pixels = distance[character_mask > 0]
    stroke_width = (
        float(np.median(stroke_pixels) * 2.0 / scale)
        if stroke_pixels.size
        else 0.0
    )
    return {
        "eta": float(compute_otsu_eta(small_gray)),
        "i_illum": illumination,
        "shadow_grad": gradient,
        "blur_var": blur_variance,
        "stroke_w": stroke_width,
        "dark_blob_ratio": _dark_blob_ratio(small_binary),
    }


def dark_blob_ratio(binary: np.ndarray) -> float:
    """Measure the page fraction occupied by connected components larger than text."""
    gray = _gray_uint8(binary)
    return _dark_blob_ratio(gray)


def derive_sauvola_window(stroke_width: float, image_shape: tuple[int, ...]) -> int:
    """Scale Sauvola's neighborhood to text strokes and clamp it to an odd page window."""
    if len(image_shape) < 2:
        raise ValueError("image_shape must include height and width.")
    min_side = min(int(image_shape[0]), int(image_shape[1]))
    max_window = min_side if min_side % 2 else min_side - 1
    if max_window < 3:
        raise ValueError("Image is too small for a Sauvola window.")
    requested = max(3, int(round(max(float(stroke_width), 0.0) * 6.0)))
    if requested % 2 == 0:
        requested += 1
    return min(requested, max_window)


def residual_illumination(gray_image: np.ndarray) -> float:
    gray = _gray_uint8(gray_image)
    background = estimate_background(gray, kernel_size=51)
    return float(
        np.clip(compute_illumination_index(background), 0.0, 1.0)
    )


@lru_cache(maxsize=4)
def _load_router(model_path: str):
    try:
        import joblib
    except ModuleNotFoundError as exc:
        if exc.name != "joblib":
            raise
        raise ImportError(
            "Loading a trained shadow router requires scikit-learn/joblib."
        ) from exc
    return joblib.load(model_path)


def predict_docshadow_wins(
    features: dict, model_path: str | Path = "models/shadow_router_tree.joblib"
) -> bool | None:
    """Return the optional tree's decision, or None when no trained router exists."""
    path = Path(model_path)
    if not path.is_file():
        return None
    prediction = _load_router(str(path.resolve())).predict([feature_vector(features)])
    return bool(int(prediction[0]) == 1)
