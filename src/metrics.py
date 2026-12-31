from collections import Counter
import difflib
import re
from typing import Optional
import unicodedata
import cv2
import jiwer
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

TR_CONFUSION_PAIRS = (
    ("i", "ı"),
    ("I", "İ"),
    ("c", "ç"),
    ("g", "ğ"),
    ("o", "ö"),
    ("s", "ş"),
    ("u", "ü"),
)
TR_CHARS = frozenset(char for pair in TR_CONFUSION_PAIRS for char in pair)
TR_DIACRITIC_CHARS = frozenset("çğıöşüÇĞİÖŞÜ")

GEEZ_CONSONANT_ORDERS = {
    "ሀ": ("ሀ", "ሁ", "ሂ", "ሃ", "ሄ", "ህ", "ሆ"),
    "ለ": ("ለ", "ሉ", "ሊ", "ላ", "ሌ", "ል", "ሎ"),
    "ሐ": ("ሐ", "ሑ", "ሒ", "ሓ", "ሔ", "ሕ", "ሖ"),
    "መ": ("መ", "ሙ", "ሚ", "ማ", "ሜ", "ም", "ሞ"),
    "ሠ": ("ሠ", "ሡ", "ሢ", "ሣ", "ሤ", "ሥ", "ሦ"),
    "ረ": ("ረ", "ሩ", "ሪ", "ራ", "ሬ", "ር", "ሮ"),
    "ሰ": ("ሰ", "ሱ", "ሲ", "ሳ", "ሴ", "ስ", "ሶ"),
    "ሸ": ("ሸ", "ሹ", "ሺ", "ሻ", "ሼ", "ሽ", "ሾ"),
    "ቀ": ("ቀ", "ቁ", "ቂ", "ቃ", "ቄ", "ቅ", "ቆ"),
    "በ": ("በ", "ቡ", "ቢ", "ባ", "ቤ", "ብ", "ቦ"),
    "ቨ": ("ቨ", "ቩ", "ቪ", "ቫ", "ቬ", "ቭ", "ቮ"),
    "ተ": ("ተ", "ቱ", "ቲ", "ታ", "ቴ", "ት", "ቶ"),
    "ቸ": ("ቸ", "ቹ", "ቺ", "ቻ", "ቼ", "ች", "ቾ"),
    "ኀ": ("ኀ", "ኁ", "ኂ", "ኃ", "ኄ", "ኅ", "ኆ"),
    "ነ": ("ነ", "ኑ", "ኒ", "ና", "ኔ", "ን", "ኖ"),
    "ኘ": ("ኘ", "ኙ", "ኚ", "ኛ", "ኜ", "ኝ", "ኞ"),
    "አ": ("አ", "ኡ", "ኢ", "ኣ", "ኤ", "እ", "ኦ"),
    "ከ": ("ከ", "ኩ", "ኪ", "ካ", "ኬ", "ክ", "ኮ"),
    "ኸ": ("ኸ", "ኹ", "ኺ", "ኻ", "ኼ", "ኽ", "ኾ"),
    "ወ": ("ወ", "ዉ", "ዊ", "ዋ", "ዌ", "ው", "ዎ"),
    "ዐ": ("ዐ", "ዑ", "ዒ", "ዓ", "ዔ", "ዕ", "ዖ"),
    "ዘ": ("ዘ", "ዙ", "ዚ", "ዛ", "ዜ", "ዝ", "ዞ"),
    "ዠ": ("ዠ", "ዡ", "ዢ", "ዣ", "ዤ", "ዥ", "ዦ"),
    "የ": ("የ", "ዩ", "ዪ", "ያ", "ዬ", "ይ", "ዮ"),
    "ደ": ("ደ", "ዱ", "ዲ", "ዳ", "ዴ", "ድ", "ዶ"),
    "ዸ": ("ዸ", "ዹ", "ዺ", "ዻ", "ዼ", "ዽ", "ዾ"),
    "ጀ": ("ጀ", "ጁ", "ጂ", "ጃ", "ጄ", "ጅ", "ጆ"),
    "ገ": ("ገ", "ጉ", "ጊ", "ጋ", "ጌ", "ግ", "ጎ"),
    "ጠ": ("ጠ", "ጡ", "ጢ", "ጣ", "ጤ", "ጥ", "ጦ"),
    "ጨ": ("ጨ", "ጩ", "ጪ", "ጫ", "ጬ", "ጭ", "ጮ"),
    "ጰ": ("ጰ", "ጱ", "ጲ", "ጳ", "ጴ", "ጵ", "ጶ"),
    "ጸ": ("ጸ", "ጹ", "ጺ", "ጻ", "ጼ", "ጽ", "ጾ"),
    "ፀ": ("ፀ", "ፁ", "ፂ", "ፃ", "ፄ", "ፅ", "ፆ"),
    "ፈ": ("ፈ", "ፉ", "ፊ", "ፋ", "ፌ", "ፍ", "ፎ"),
    "ፐ": ("ፐ", "ፑ", "ፒ", "ፓ", "ፔ", "ፕ", "ፖ"),
}
_GEEZ_CHARACTER_INFO = {
    char: (family, order)
    for family, orders in GEEZ_CONSONANT_ORDERS.items()
    for order, char in enumerate(orders)
}
GEEZ_TOP_BAR_PAIRS = (
    ("ሰ", "ሸ"),
    ("ተ", "ቸ"),
    ("ነ", "ኘ"),
    ("ዘ", "ዠ"),
    ("ከ", "ኸ"),
)
_GEEZ_TOP_BAR_PARTNER = {
    char: partner
    for left, right in GEEZ_TOP_BAR_PAIRS
    for left_orders, right_orders in (
        (GEEZ_CONSONANT_ORDERS[left], GEEZ_CONSONANT_ORDERS[right]),
    )
    for char, partner in zip(left_orders, right_orders)
}
GEEZ_CHARS = frozenset(_GEEZ_CHARACTER_INFO)
_AMHARIC_HOMOPHONE_CANONICAL = {
    char: group[0]
    for group in (("ሀ", "ሐ", "ኀ"), ("ሰ", "ሠ"), ("አ", "ዐ"), ("ጸ", "ፀ"))
    for char in group
}


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", normalized).strip()


def count_turkish_characters(text: str) -> dict[str, int]:
    """Count occurrences of characters in the Turkish confusion pairs."""
    normalized = normalize_text(text)
    return dict(Counter(char for char in normalized if char in TR_CHARS))


def count_geez_characters(text: str) -> dict[str, int]:
    """Count occurrences of characters in the explicit seven-order Ge'ez table."""
    normalized = normalize_text(text)
    return dict(Counter(char for char in normalized if char in GEEZ_CHARS))


def _aligned_character_pairs(reference: str, hypothesis: str):
    if len(reference) == len(hypothesis):
        return zip(reference, hypothesis)

    matcher = difflib.SequenceMatcher(None, reference, hypothesis)
    return (
        (ref_char, hyp_char)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag == "replace" and i2 - i1 == j2 - j1
        for ref_char, hyp_char in zip(reference[i1:i2], hypothesis[j1:j2])
    )


def _geez_feature_flip_counts(reference: str, hypothesis: str) -> tuple[int, int, int]:
    vowel_order_flips = 0
    top_bar_flips = 0
    feature_flips = 0
    for ref_char, hyp_char in _aligned_character_pairs(reference, hypothesis):
        ref_info = _GEEZ_CHARACTER_INFO.get(ref_char)
        hyp_info = _GEEZ_CHARACTER_INFO.get(hyp_char)
        if ref_info is None or hyp_info is None:
            continue
        if ref_info[0] == hyp_info[0] and ref_info[1] != hyp_info[1]:
            vowel_order_flips += 1
            feature_flips += 1
        elif _GEEZ_TOP_BAR_PARTNER.get(ref_char) == hyp_char:
            top_bar_flips += 1
            feature_flips += 1
    return vowel_order_flips, top_bar_flips, feature_flips


def compute_geez_vowel_order_error(
    reference: str, hypothesis: str
) -> Optional[float]:
    """Return vowel-order flips per Ge'ez character in the reference."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    total_geez = sum(count_geez_characters(ref).values())
    if total_geez == 0:
        return None
    vowel_flips, _, _ = _geez_feature_flip_counts(ref, hyp)
    return vowel_flips / total_geez


def compute_geez_top_bar_error(reference: str, hypothesis: str) -> Optional[float]:
    """Return top-bar family flips per reference character in the listed families."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    top_bar_chars = frozenset(_GEEZ_TOP_BAR_PARTNER)
    total_top_bar = sum(count_geez_characters(ref).get(char, 0) for char in top_bar_chars)
    if total_top_bar == 0:
        return None
    _, top_bar_flips, _ = _geez_feature_flip_counts(ref, hyp)
    return top_bar_flips / total_top_bar


def compute_gfer(reference: str, hypothesis: str) -> Optional[float]:
    """Return combined vowel-order and top-bar flips per reference Ge'ez character."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    total_geez = sum(count_geez_characters(ref).values())
    if total_geez == 0:
        return None
    _, _, feature_flips = _geez_feature_flip_counts(ref, hyp)
    return feature_flips / total_geez


def normalize_amharic_homophones(text: str) -> str:
    """Normalize documented Amharic homophone groups when explicitly requested."""
    normalized = normalize_text(text)
    return "".join(_AMHARIC_HOMOPHONE_CANONICAL.get(char, char) for char in normalized)


def _to_grayscale_uint8(image: np.ndarray) -> np.ndarray:
    """Convert a grayscale or BGR image to grayscale uint8 without mutating it."""
    array = np.asarray(image)
    if array.ndim == 3:
        if array.shape[2] != 3:
            raise ValueError("Image must have 1 grayscale channel or 3 BGR channels.")
        if array.dtype == np.uint8:
            array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
        else:
            array = cv2.cvtColor(array.astype(np.float32), cv2.COLOR_BGR2GRAY)
    elif array.ndim != 2:
        raise ValueError("Image must be a 2D grayscale or 3D BGR array.")

    if not np.issubdtype(array.dtype, np.number):
        raise ValueError("Image values must be numeric.")
    if not np.isfinite(array).all():
        raise ValueError("Image values must be finite.")
    if array.dtype == np.uint8:
        return array

    values = array.astype(np.float32)
    if values.size and values.min() >= 0.0 and values.max() <= 1.0:
        values = values * 255.0
    return np.clip(values, 0, 255).astype(np.uint8)


def _matching_grayscale_pair(
    ref_img: np.ndarray, pred_img: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    reference = _to_grayscale_uint8(ref_img)
    prediction = _to_grayscale_uint8(pred_img)
    if reference.shape != prediction.shape:
        raise ValueError(
            "Reference and prediction images must have matching grayscale shapes; "
            f"got {reference.shape} and {prediction.shape}."
        )
    return reference, prediction


def compute_psnr(ref_img: np.ndarray, pred_img: np.ndarray) -> float:
    """Compute grayscale PSNR in dB; identical images return positive infinity."""
    reference, prediction = _matching_grayscale_pair(ref_img, pred_img)
    if np.array_equal(reference, prediction):
        return float("inf")
    return float(
        peak_signal_noise_ratio(reference, prediction, data_range=255)
    )


def compute_ssim(ref_img: np.ndarray, pred_img: np.ndarray) -> float:
    """Compute grayscale SSIM; both images must be at least 7x7 pixels."""
    reference, prediction = _matching_grayscale_pair(ref_img, pred_img)
    if min(reference.shape) < 7:
        raise ValueError("SSIM requires images with both dimensions at least 7 pixels.")
    return float(
        structural_similarity(reference, prediction, data_range=255)
    )


def align_image_pair(
    ref_img: np.ndarray,
    target_img: np.ndarray,
    warp_mode: int = cv2.MOTION_EUCLIDEAN,
    max_iter: int = 150,
    eps: float = 1e-5,
) -> tuple[np.ndarray, bool, Optional[float]]:
    """ECC-align target to reference; failed or differently sized inputs return target, False, None."""
    reference = _to_grayscale_uint8(ref_img)
    target = _to_grayscale_uint8(target_img)
    if reference.shape != target.shape:
        return target_img, False, None

    if warp_mode == cv2.MOTION_HOMOGRAPHY:
        warp_matrix = np.eye(3, 3, dtype=np.float32)
    elif warp_mode in (
        cv2.MOTION_TRANSLATION,
        cv2.MOTION_EUCLIDEAN,
        cv2.MOTION_AFFINE,
    ):
        warp_matrix = np.eye(2, 3, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported ECC warp mode: {warp_mode}")

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        max_iter,
        eps,
    )
    try:
        score, warp_matrix = cv2.findTransformECC(
            reference.astype(np.float32),
            target.astype(np.float32),
            warp_matrix,
            warp_mode,
            criteria,
        )
        height, width = reference.shape
        if warp_mode == cv2.MOTION_HOMOGRAPHY:
            aligned = cv2.warpPerspective(
                target_img,
                warp_matrix,
                (width, height),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )
        else:
            aligned = cv2.warpAffine(
                target_img,
                warp_matrix,
                (width, height),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )
    except cv2.error:
        return target_img, False, None
    return aligned, True, float(score)


def compute_cer_wer(reference: str, hypothesis: str) -> tuple[float, float]:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0, 0.0
    if not hyp:
        return 1.0, 1.0
    return jiwer.cer(ref, hyp), jiwer.wer(ref, hyp)


def _edit_aligned_characters(reference: str, hypothesis: str):
    rows = len(reference) + 1
    columns = len(hypothesis) + 1
    costs = [[0] * columns for _ in range(rows)]
    operations = [[""] * columns for _ in range(rows)]
    for row in range(1, rows):
        costs[row][0] = row
        operations[row][0] = "delete"
    for column in range(1, columns):
        costs[0][column] = column
        operations[0][column] = "insert"

    for row in range(1, rows):
        for column in range(1, columns):
            if reference[row - 1] == hypothesis[column - 1]:
                costs[row][column] = costs[row - 1][column - 1]
                operations[row][column] = "match"
                continue
            candidates = (
                (costs[row - 1][column - 1] + 1, "replace"),
                (costs[row - 1][column] + 1, "delete"),
                (costs[row][column - 1] + 1, "insert"),
            )
            costs[row][column], operations[row][column] = min(
                candidates, key=lambda candidate: candidate[0]
            )

    aligned = []
    row, column = len(reference), len(hypothesis)
    while row or column:
        operation = operations[row][column]
        if operation in {"match", "replace"}:
            aligned.append((reference[row - 1], hypothesis[column - 1]))
            row -= 1
            column -= 1
        elif operation == "delete":
            aligned.append((reference[row - 1], None))
            row -= 1
        else:
            aligned.append((None, hypothesis[column - 1]))
            column -= 1
    aligned.reverse()
    return aligned


def compute_turkish_char_error(reference: str, hypothesis: str) -> Optional[float]:
    """Return the fraction of reference Turkish diacritics deleted or substituted."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    reference_diacritics = sum(char in TR_DIACRITIC_CHARS for char in ref)
    if reference_diacritics == 0:
        return None
    errors = sum(
        ref_char in TR_DIACRITIC_CHARS and ref_char != hyp_char
        for ref_char, hyp_char in _edit_aligned_characters(ref, hyp)
        if ref_char is not None
    )
    return errors / reference_diacritics
