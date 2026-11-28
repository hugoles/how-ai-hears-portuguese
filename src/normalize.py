"""Text normalization applied identically to references and Whisper transcriptions before WER.

Choices (state them in the report, they change WER):
- Unicode NFC, lowercase
- text in brackets/parentheses removed (Whisper sometimes outputs "[música]")
- every punctuation/symbol becomes a space (so "guarda-chuva" -> "guarda chuva" on BOTH sides)
- diacritics are KEPT: "está" vs "esta" is a real difference in Portuguese
- digits are left as they are: Common Voice sentences contain no digits, so a digit in
  Whisper's output counts as an error (check how often this happens in Exp 3)
"""
from __future__ import annotations

import re
import unicodedata

_BRACKETS = re.compile(r"[\[(<][^\])>]*[\])>]")
_NON_WORD = re.compile(r"[^\w\s]|_")
_SPACES = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = _BRACKETS.sub(" ", text)
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()
