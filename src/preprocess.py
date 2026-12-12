import cv2
import numpy as np


def _order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect


def _find_quad(
    contours: list[np.ndarray],
    img_shape: tuple[int, int],
    min_area_ratio: float,
    max_area_ratio: float,
) -> np.ndarray | None:
    h_s, w_s = img_shape
    img_area = float(h_s * w_s)
    min_area = min_area_ratio * img_area
    max_area = max_area_ratio * img_area
    mx, my = 0.015 * w_s, 0.015 * h_s

    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if not (min_area <= area <= max_area):
            continue
        if area > 0 and (cv2.contourArea(c) / area) < 0.70:
            continue
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.03, 0.04, 0.05, 0.06):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                pts = approx.reshape(4, 2).astype(np.float32)
                border_corners = sum(
                    1
                    for (x, y) in pts
                    if x <= mx or x >= w_s - mx or y <= my or y >= h_s - my
                )
                if border_corners >= 2:
                    continue
                return pts
    return None


def _extract_quad_from_mask(
    score_img: np.ndarray,
    img_shape: tuple[int, int],
    min_area_ratio: float,
    max_area_ratio: float,
) -> np.ndarray | None:
    closed = cv2.morphologyEx(
        score_img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    blur = cv2.GaussianBlur(closed, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_clean)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_clean)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return _find_quad(contours, img_shape, min_area_ratio, max_area_ratio)


def safe_perspective_warp(
    img_bgr: np.ndarray,
    min_area_ratio: float = 0.15,
    max_area_ratio: float = 0.85,
    min_warped_side: int = 1200,
) -> tuple[np.ndarray, bool]:
    """Detect full-page quad via LAB/HSV paper mask, gray Otsu, and Canny fallback."""
    h, w = img_bgr.shape[:2]
    scale = 800.0 / max(h, w)
    small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
    small_shape = small.shape[:2]

    # Pass 1: Low-saturation bright paper score (LAB L - 0.8 * HSV S)
    l_ch = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    s_ch = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
    paper_score = np.clip(l_ch - 0.8 * s_ch, 0, 255).astype(np.uint8)
    quad = _extract_quad_from_mask(paper_score, small_shape, min_area_ratio, max_area_ratio)

    # Pass 2: Grayscale Otsu fallback
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if quad is None:
        quad = _extract_quad_from_mask(gray, small_shape, min_area_ratio, max_area_ratio)

    # Pass 3: Canny edge fallback
    if quad is None:
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 30, 120)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        quad = _find_quad(contours, small_shape, min_area_ratio, max_area_ratio)

    if quad is None:
        return img_bgr, False

    pts = _order_points(quad / scale)
    (tl, tr, br, bl) = pts
    max_w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    max_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if max_w < 200 or max_h < 200:
        return img_bgr, False

    aspect = max_w / float(max_h)
    if not (0.45 <= aspect <= 2.2):
        return img_bgr, False

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(img_bgr, M, (max_w, max_h))

    if min(max_w, max_h) < min_warped_side:
        up = min_warped_side / float(min(max_w, max_h))
        warped = cv2.resize(
            warped, (int(max_w * up), int(max_h * up)), interpolation=cv2.INTER_CUBIC
        )

    return warped, True


def estimate_background(gray: np.ndarray, kernel_size: int = 51) -> np.ndarray:
    """Estimate illumination background surface B via morphological closing + blur."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    return cv2.GaussianBlur(closed, (21, 21), 0)


def compute_illumination_index(bg: np.ndarray, eps: float = 1e-6) -> float:
    """I_illum = (P95(B) - P5(B)) / (median(B) + eps)."""
    p95 = float(np.percentile(bg, 95))
    p5 = float(np.percentile(bg, 5))
    med = float(np.median(bg))
    return (p95 - p5) / (med + eps)


def remove_shadow_division(
    gray: np.ndarray, kernel_size: int = 51
) -> tuple[np.ndarray, float]:
    bg = estimate_background(gray, kernel_size=kernel_size)
    i_illum = compute_illumination_index(bg)
    norm = (gray.astype(np.float32) / (bg.astype(np.float32) + 1e-6)) * 255.0
    return np.clip(norm, 0, 255).astype(np.uint8), i_illum


def preprocess_image(
    img_bgr: np.ndarray,
    use_warp: bool = True,
    use_shadow_removal: bool = True,
    kernel_size: int = 51,
) -> tuple[np.ndarray, dict]:
    warped_flag = False
    work = img_bgr
    if use_warp:
        work, warped_flag = safe_perspective_warp(work)

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    bg = estimate_background(gray, kernel_size=kernel_size)
    i_illum = compute_illumination_index(bg)

    if use_shadow_removal:
        norm = (gray.astype(np.float32) / (bg.astype(np.float32) + 1e-6)) * 255.0
        out = np.clip(norm, 0, 255).astype(np.uint8)
    else:
        out = gray

    return out, {"warped": warped_flag, "i_illum": round(i_illum, 4)}
