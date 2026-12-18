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


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", normalized).strip()


def count_turkish_characters(text: str) -> dict[str, int]:
    """Count occurrences of characters in the Turkish confusion pairs."""
    normalized = normalize_text(text)
    return dict(Counter(char for char in normalized if char in TR_CHARS))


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
