import difflib
import re
from typing import Optional
import jiwer

TR_CHARS = set("çğıöşüÇĞİÖŞÜ")

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def compute_cer_wer(reference: str, hypothesis: str) -> tuple[float, float]:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0, 0.0
    if not hyp:
        return 1.0, 1.0
    return jiwer.cer(ref, hyp), jiwer.wer(ref, hyp)

def compute_turkish_char_error(reference: str, hypothesis: str) -> Optional[float]:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    total_tr = sum(1 for ch in ref if ch in TR_CHARS)
    if total_tr == 0:
        return None
    matcher = difflib.SequenceMatcher(None, ref, hyp)
    errors = 0
    for tag, i1, i2, _, _ in matcher.get_opcodes():
        if tag in ("replace", "delete"):
            errors += sum(1 for ch in ref[i1:i2] if ch in TR_CHARS)
    return errors / total_tr
