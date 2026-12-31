from collections.abc import Callable
import cv2
import numpy as np


def _ensure_gray_uint8(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.uint8, copy=False)


def _ensure_odd(n: int, minimum: int = 3) -> int:
    n = max(int(n), minimum)
    return n if n % 2 == 1 else n + 1


def binarize_otsu(gray: np.ndarray) -> np.ndarray:
    """Global Otsu thresholding (Otsu, 1979)."""
    g = _ensure_gray_uint8(gray)
    _, binary = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def binarize_adaptive(
    gray: np.ndarray, block_size: int = 31, c: int = 12
) -> np.ndarray:
    """OpenCV Adaptive Gaussian local thresholding."""
    g = _ensure_gray_uint8(gray)
    bs = _ensure_odd(block_size, minimum=3)
    return cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, c
    )


def binarize_sauvola(
    gray: np.ndarray, window_size: int = 31, k: float = 0.2, r: float = 128.0
) -> np.ndarray:
    """Local mean/std Sauvola binarization (Sauvola & Pietikainen, 2000)."""
    g = _ensure_gray_uint8(gray)
    ws = _ensure_odd(window_size, minimum=3)
    radius = ws // 2
    values = g.astype(np.float64)
    padded = np.pad(
        values,
        ((radius + 1, radius), (radius + 1, radius)),
        mode="reflect",
    )
    crop = (slice(1, g.shape[0] + 1), slice(1, g.shape[1] + 1))
    mean = cv2.boxFilter(
        padded,
        cv2.CV_64F,
        (ws, ws),
        normalize=True,
        anchor=(0, 0),
        borderType=cv2.BORDER_CONSTANT,
    )[crop]
    mean_square = cv2.boxFilter(
        padded * padded,
        cv2.CV_64F,
        (ws, ws),
        normalize=True,
        anchor=(0, 0),
        borderType=cv2.BORDER_CONSTANT,
    )[crop]
    stddev = np.sqrt(np.clip(mean_square - mean * mean, 0.0, None))
    thresh = mean * (1.0 + k * ((stddev / r) - 1.0))
    return np.where(g > thresh, 255, 0).astype(np.uint8)


def binarize_bradley_roth(
    gray: np.ndarray, window_size: int = 31, t: float = 0.12
) -> np.ndarray:
    """Integral-image local mean thresholding (Bradley & Roth, 2007)."""
    g = _ensure_gray_uint8(gray)
    h, w = g.shape
    radius = _ensure_odd(window_size, minimum=3) // 2

    integral = cv2.integral(g.astype(np.float64))  # shape: (h + 1, w + 1)

    ys = np.arange(h)
    xs = np.arange(w)
    y1 = np.maximum(0, ys - radius)
    y2 = np.minimum(h, ys + radius + 1)
    x1 = np.maximum(0, xs - radius)
    x2 = np.minimum(w, xs + radius + 1)

    area = (y2 - y1)[:, None] * (x2 - x1)[None, :]
    local_sum = (
        integral[y2[:, None], x2[None, :]]
        - integral[y1[:, None], x2[None, :]]
        - integral[y2[:, None], x1[None, :]]
        + integral[y1[:, None], x1[None, :]]
    )

    binary = (g.astype(np.float64) * area) > (local_sum * (1.0 - t))
    return (binary.astype(np.uint8)) * 255


BINARIZERS: dict[str, Callable[..., np.ndarray]] = {
    "otsu": binarize_otsu,
    "adaptive": binarize_adaptive,
    "sauvola": binarize_sauvola,
    "bradley_roth": binarize_bradley_roth,
}


def apply_binarizer(gray: np.ndarray, method: str, **kwargs) -> np.ndarray:
    if method not in BINARIZERS:
        valid = ", ".join(BINARIZERS)
        raise ValueError(f"Unknown binarizer '{method}'. Choose from: {valid}")
    return BINARIZERS[method](gray, **kwargs)
