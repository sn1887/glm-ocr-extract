from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .constants import (
    ARABIC_RANGES,
    LATIN_RANGES,
    PRESENTATION_FORM_RANGES,
    SCRIPT_DOMINANT_THRESHOLD,
    SCRIPT_MIXED_THRESHOLD,
)


def _in_ranges(codepoint: int, ranges: Tuple[Tuple[int, int], ...]) -> bool:
    for start, end in ranges:
        if start <= codepoint <= end:
            return True
    return False


@dataclass
class ScriptCounts:
    arabic: int = 0
    latin: int = 0
    other_alpha: int = 0

    @property
    def total_alpha(self) -> int:
        return self.arabic + self.latin + self.other_alpha

    def ratios(self) -> Tuple[float, float]:
        total = self.total_alpha
        if total == 0:
            return 0.0, 0.0
        return self.arabic / total, self.latin / total


def count_script_chars(text: str) -> ScriptCounts:
    counts = ScriptCounts()
    for ch in text:
        if not ch.isalpha():
            continue
        codepoint = ord(ch)
        if _in_ranges(codepoint, ARABIC_RANGES):
            counts.arabic += 1
        elif _in_ranges(codepoint, LATIN_RANGES):
            counts.latin += 1
        else:
            counts.other_alpha += 1
    return counts


def detect_script(text: str) -> str:
    counts = count_script_chars(text)
    arabic_ratio, latin_ratio = counts.ratios()
    if arabic_ratio >= SCRIPT_MIXED_THRESHOLD and latin_ratio >= SCRIPT_MIXED_THRESHOLD:
        return "mixed"
    if arabic_ratio >= SCRIPT_DOMINANT_THRESHOLD:
        return "arabic"
    if latin_ratio >= SCRIPT_DOMINANT_THRESHOLD:
        return "latin"
    return "unknown"


def is_valid_native_text(text: str, min_chars: int, min_script_ratio: float) -> bool:
    if len(text) < min_chars:
        return False
    counts = count_script_chars(text)
    if counts.total_alpha == 0:
        return False
    arabic_ratio, latin_ratio = counts.ratios()
    dominant_ratio = max(arabic_ratio, latin_ratio)
    return dominant_ratio >= min_script_ratio


def contains_presentation_forms(text: str) -> bool:
    for ch in text:
        codepoint = ord(ch)
        if _in_ranges(codepoint, PRESENTATION_FORM_RANGES):
            return True
    return False
