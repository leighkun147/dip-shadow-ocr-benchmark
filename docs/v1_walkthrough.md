# v1 Image Processing Walkthrough

This note records the behavior of the existing classical pipeline before v2
features are added. It covers [preprocess.py](../src/preprocess.py),
[binarize.py](../src/binarize.py), and [selector.py](../src/selector.py).
The main entry point is `enhance_document`; it returns a binarized page and
metadata describing the geometric and thresholding decisions.

## Pipeline at a glance

```text
OpenCV BGR image
  -> optional page detection and perspective warp
  -> grayscale and illumination-background estimate
  -> optional shadow division normalization
  -> Otsu histogram separability (eta)
  -> route to Otsu or a local threshold method
  -> binary image + metadata
```

The selector's default route is Otsu for pages with sufficiently separable
foreground/background intensities and low estimated illumination variation.
Other pages use the configured local method, adaptive Gaussian by default.

## `src/preprocess.py`

### `safe_perspective_warp`

**Input:** A BGR image (`img_bgr`) and optional area, side-length, and warp
threshold settings. The implementation expects a valid, non-empty image; it
does not validate the array before using OpenCV.

**Output:** `(image, warped)`, where `warped` is `True` only when a plausible
four-corner page was found and transformed. If detection or geometry checks
fail, the original input image is returned with `False`.

The detector resizes the image so its longest side is about 800 pixels, then
tries three page-boundary cues in order:

1. A bright, low-saturation paper score: `LAB_L - 0.8 * HSV_S`, clipped to
   the 8-bit range.
2. Grayscale intensity.
3. Canny edges, dilated to join nearby edge fragments.

For the first two cues, `_extract_quad_from_mask` closes gaps with a 15x15
elliptical kernel, blurs, applies Otsu thresholding, and cleans the mask with
11x11 rectangular close/open operations. `_find_quad` examines the five
largest contours. It checks the convex hull's area against the configured
fraction of image area (defaults 0.15–0.85), rejects contours whose hull is
poorly filled, and approximates the hull with several perimeter-relative
epsilon values until it finds a convex four-point polygon. A candidate with
at least two corners near the image border is rejected.

`_order_points` labels corners using coordinate sums and differences. The
warp is rejected if either output side is under 200 pixels or the width/height
ratio is outside 0.45–2.2. Otherwise, a perspective transform maps the
corners to a rectangle. If the shorter output side is below
`min_warped_side` (default 1200), the result is enlarged with cubic
interpolation. This is geometric rectification only; it does not remove
shadows.

### Illumination estimate and shadow division

`estimate_background(gray, kernel_size=51)` estimates the slowly varying
background surface `B` by morphological closing with an elliptical kernel,
then Gaussian blurring with a 21x21 kernel.

`compute_illumination_index(B)` measures the spread of that surface:

```text
I_illum = (P95(B) - P5(B)) / (median(B) + 1e-6)
```

A larger value indicates more variation in estimated illumination; the small
epsilon protects the denominator from zero.

`remove_shadow_division(gray)` divides the grayscale image by the estimated
background, rescales to the 8-bit range, clips, and converts back to `uint8`:

```text
normalized = clip(gray / (B + 1e-6) * 255, 0, 255)
```

`preprocess_image` is the combined preprocessing API:

**Input:** A BGR image and flags for warping and shadow removal, plus the
background kernel size.

**Output:** A grayscale (or normalized grayscale) `uint8` image and a
metadata dictionary: `warped` and `i_illum` (rounded to four decimal places).
It estimates the background and illumination index even when shadow removal
is disabled; that flag controls only whether division normalization is
applied.

## `src/binarize.py`

All four binarizers accept an image array and return a 0/255 `uint8` binary
image. `_ensure_gray_uint8` converts a three-dimensional BGR image to
grayscale and casts to `uint8`; it does not rescale floating-point data.
Window sizes are made odd and at least 3 by `_ensure_odd`.

| Method | Implementation and defaults |
| --- | --- |
| `otsu` | Global Otsu thresholding (`cv2.THRESH_BINARY`): pixels above the selected threshold are white. |
| `adaptive` | OpenCV adaptive Gaussian thresholding, block size 31 and `C=12`. |
| `sauvola` | `skimage.filters.threshold_sauvola`, window 31, `k=0.2`, `r=128`; pixels above the local threshold are white. |
| `bradley_roth` | Integral-image local mean thresholding, window 31 and `t=0.12`; clipped neighborhoods are used at image borders. A pixel is white when `gray * area > local_sum * (1 - t)`. |

`BINARIZERS` maps these public method names to their functions.
`apply_binarizer(gray, method, **kwargs)` dispatches through this mapping and
raises `ValueError` listing valid names when the method is unknown.

## `src/selector.py`

### Otsu separability (`eta`)

`compute_otsu_eta(gray)` converts BGR input to grayscale when needed, builds a
256-bin histogram, and computes total intensity variance `sigma_T^2`. For
each threshold with non-empty lower and upper classes, it computes the
between-class variance `sigma_B^2`. The result is:

```text
eta = max_threshold(sigma_B^2) / sigma_T^2
```

It is clipped to `[0, 1]`. Empty histograms, constant images (near-zero total
variance), and histograms with no valid two-class threshold return `0.0`.
Higher `eta` indicates a histogram that is more cleanly separable by a global
threshold; it is not itself an OCR accuracy estimate.

### Rule-based routing

`SelectorConfig` holds the routing thresholds and preprocessing options. Its
defaults are:

```text
eta_min=0.65, illum_max=0.35
clean_method="otsu", local_method="adaptive"
kernel_size=51, use_warp=True, use_shadow_removal=True
```

`choose_binarizer(eta, i_illum, config)` chooses `clean_method` only when both
conditions hold:

```text
eta >= eta_min  AND  i_illum <= illum_max
```

Otherwise it returns `local_method`. The thresholds are configurable; this
baseline rule does not learn a model or estimate OCR quality.

### `enhance_document`

**Input:** A BGR image, optional `SelectorConfig`, and optional keyword
arguments for the chosen binarizer.

**Output:** `(binary_image, metadata)`. The function runs
`preprocess_image`, computes `eta`, selects a binarizer, and applies it. The
metadata contains `warped`, `i_illum`, `eta`, and `selected_method`.

One detail of the current implementation: `preprocess_image` rounds
`i_illum` to four decimal places in its metadata, and `enhance_document`
uses that rounded value for routing. `eta` is computed and routed without
that rounding.

## Baseline boundaries

- The pipeline is classical OpenCV/scikit-image preprocessing followed by
  thresholding; there is no OCR call inside `enhance_document`.
- Page detection can fall back to the original image, so `warped=False` is a
  normal outcome rather than an error.
- The default selector has only two routes: Otsu or adaptive Gaussian.
  Sauvola and Bradley-Roth are available through the binarizer API but are
  not selected by default.
- The thresholds and preprocessing parameters are fixed defaults unless a
  caller supplies a configuration. Later calibration or learned routing is
  outside this v1 behavior.
