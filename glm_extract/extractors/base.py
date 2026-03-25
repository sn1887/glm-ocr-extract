from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Protocol

from PIL import Image


@dataclass
class ExtractResult:
    text: str
    raw_response: Optional[Dict]
    error: Optional[str] = None


class Extractor(Protocol):
    name: str

    def extract(self, image: Image.Image, prompt: str) -> ExtractResult:
        ...
