from __future__ import annotations

import base64
import logging
import time
from typing import Dict, Optional

import requests
from PIL import Image

from .base import ExtractResult
from ..pdf_render import image_to_png_bytes


class OllamaGlmOcrExtractor:
    name = "ollama_glm_ocr"

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: int,
        retries: int,
        num_ctx: int | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.num_ctx = num_ctx

    def extract(self, image: Image.Image, prompt: str) -> ExtractResult:
        image_bytes = image_to_png_bytes(image)
        b64_image = base64.b64encode(image_bytes).decode("utf-8")
        request_meta = {
            "image_bytes": len(image_bytes),
            "image_b64_len": len(b64_image),
            "prompt_chars": len(prompt),
            "model": self.model,
            "endpoint": "/api/generate",
            "num_ctx": self.num_ctx,
        }
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [b64_image],
            "stream": False,
        }
        if self.num_ctx:
            payload["options"] = {"num_ctx": self.num_ctx}
        last_error: Optional[str] = None
        for attempt in range(1, self.retries + 1):
            try:
                response = requests.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                data = response.json()
                if isinstance(data, dict):
                    data["_request"] = request_meta
                text = data.get("response", "")
                return ExtractResult(text=text, raw_response=data, error=None)
            except requests.Timeout:
                last_error = "timeout"
                logging.warning(
                    "Ollama request timed out (attempt %s/%s)", attempt, self.retries
                )
            except Exception as exc:  # noqa: BLE001
                last_error = "error"
                logging.warning(
                    "Ollama request failed (attempt %s/%s): %s",
                    attempt,
                    self.retries,
                    exc,
                )
            time.sleep(min(2 ** attempt, 10))
        return ExtractResult(
            text="",
            raw_response={"error": last_error, "_request": request_meta},
            error=last_error,
        )
