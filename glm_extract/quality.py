from __future__ import annotations

import re
from typing import Tuple


FAILURE_PATTERNS: Tuple[str, ...] = (
    r"^```mark",
    r"^```$",
    r"^\s*$",
)


def assess_extraction_quality(text: str, char_threshold: int = 50) -> str:
    text_stripped = text.strip()
    for pattern in FAILURE_PATTERNS:
        if re.match(pattern, text_stripped, re.MULTILINE):
            return "error_placeholder"
    if len(text_stripped) < char_threshold:
        return "error_too_short"
    return "ok"
