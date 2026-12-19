from collections import Counter
import difflib
import re
from typing import Optional
import unicodedata
import jiwer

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
_TR_CONFUSION_PARTNER = {
    char: partner
    for left, right in TR_CONFUSION_PAIRS
    for char, partner in ((left, right), (right, left))
}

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


def compute_cer_wer(reference: str, hypothesis: str) -> tuple[float, float]:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0, 0.0
    if not hyp:
        return 1.0, 1.0
    return jiwer.cer(ref, hyp), jiwer.wer(ref, hyp)


def _count_direct_pair_flips(reference: str, hypothesis: str) -> int:
    return sum(
        1
        for ref_char, hyp_char in zip(reference, hypothesis)
        if _TR_CONFUSION_PARTNER.get(ref_char) == hyp_char
    )


def compute_turkish_char_error(reference: str, hypothesis: str) -> Optional[float]:
    """Return direct Turkish confusion-pair substitutions per reference pair character."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    total_tr = sum(count_turkish_characters(ref).values())
    if total_tr == 0:
        return None
    if len(ref) == len(hyp):
        errors = _count_direct_pair_flips(ref, hyp)
    else:
        matcher = difflib.SequenceMatcher(None, ref, hyp)
        errors = 0
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "replace" and i2 - i1 == j2 - j1:
                errors += _count_direct_pair_flips(ref[i1:i2], hyp[j1:j2])
    return errors / total_tr
