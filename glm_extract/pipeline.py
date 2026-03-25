from __future__ import annotations

import json
import logging
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import fitz

from .constants import NATIVE_TEXT_LOWER_BOUND
from .extractors.base import Extractor
from .pdf_render import downscale_image_if_needed, render_page_to_image
from .quality import assess_extraction_quality
from .text_detection import contains_presentation_forms, detect_script, is_valid_native_text
from .utils import should_skip_existing_output


@dataclass
class RunnerSettings:
    dpi: int
    max_image_pixels: int
    force_ocr: bool
    native_text_min_chars: int
    native_text_min_script_ratio: float
    min_extracted_chars: int
    normalize_nfkc: bool
    retry_errors: bool
    resume: bool


def build_prompt(prompt_template: str, column_order: str) -> str:
    instruction = "Detect column flow direction and read accordingly."
    if column_order == "rtl":
        instruction = "Read right column first, then left, when columns are present."
    elif column_order == "ltr":
        instruction = "Read left column first, then right, when columns are present."
    if "{column_order_instruction}" in prompt_template:
        return prompt_template.format(column_order_instruction=instruction)
    return prompt_template


def classify_pdf_page_type(
    text: str,
    min_chars: int,
    min_script_ratio: float,
) -> str:
    if len(text) < NATIVE_TEXT_LOWER_BOUND:
        return "scanned_image"
    if len(text) < min_chars:
        return "mixed"
    if is_valid_native_text(text, min_chars=min_chars, min_script_ratio=min_script_ratio):
        return "native_text"
    return "mixed"


class PipelineRunner:
    def __init__(
        self,
        extractor: Extractor,
        prompt_template: str,
        prompt_id: str,
        model: str,
        run_dir: Path,
        settings: RunnerSettings,
    ) -> None:
        self.extractor = extractor
        self.prompt_template = prompt_template
        self.prompt_id = prompt_id
        self.model = model
        self.run_dir = run_dir
        self.settings = settings

    def process_document(
        self,
        document_id: str,
        source_path: Path,
        document_language: Optional[str],
        column_order: str,
        pages: Iterable[int],
        created_at: str,
    ) -> None:
        pages_dir = self.run_dir / "pages" / document_id
        raw_dir = self.run_dir / "raw" / document_id
        pages_dir.mkdir(parents=True, exist_ok=True)
        raw_dir.mkdir(parents=True, exist_ok=True)

        with fitz.open(source_path) as doc:
            for page_index in pages:
                output_path = pages_dir / f"page_{page_index + 1:04d}.json"
                raw_path = raw_dir / f"page_{page_index + 1:04d}_raw_response.json"
                if self.settings.resume and should_skip_existing_output(
                    output_path, self.settings.retry_errors
                ):
                    continue

                page = doc.load_page(page_index)
                native_text = page.get_text("text") or ""
                native_text = native_text.strip()

                page_type = classify_pdf_page_type(
                    native_text,
                    min_chars=self.settings.native_text_min_chars,
                    min_script_ratio=self.settings.native_text_min_script_ratio,
                )
                use_ocr = self.settings.force_ocr or page_type != "native_text"

                render_width = None
                render_height = None
                extraction_status = "ok"
                raw_response: Dict = {"source": "native_text"}

                if use_ocr:
                    image = render_page_to_image(page, self.settings.dpi)
                    orig_width, orig_height = image.size
                    logging.info(
                        "Page %s render size: %sx%s px",
                        page_index + 1,
                        orig_width,
                        orig_height,
                    )
                    image, did_resize = downscale_image_if_needed(
                        image, self.settings.max_image_pixels
                    )
                    if did_resize:
                        logging.info(
                            "Page %s downscaled to: %sx%s px",
                            page_index + 1,
                            image.size[0],
                            image.size[1],
                        )
                    render_width, render_height = image.size
                    prompt = build_prompt(self.prompt_template, column_order)
                    result = self.extractor.extract(image=image, prompt=prompt)
                    raw_response = result.raw_response or {"error": result.error}
                    if result.error:
                        extraction_status = result.error
                        text = ""
                    else:
                        text = (result.text or "").strip()
                        if not text:
                            extraction_status = "empty"
                        else:
                            quality_status = assess_extraction_quality(
                                text, char_threshold=self.settings.min_extracted_chars
                            )
                            extraction_status = (
                                "ok" if quality_status == "ok" else quality_status
                            )
                else:
                    text = native_text
                    extraction_status = "empty" if not text else "ok"

                normalized_text = None
                if self.settings.normalize_nfkc and text:
                    normalized_text = unicodedata.normalize("NFKC", text)
                text_for_detection = normalized_text if normalized_text else text
                detected_script = detect_script(text_for_detection)
                warning_presentation_forms = (
                    contains_presentation_forms(text) if text else False
                )
                page_payload = {
                    "document_id": document_id,
                    "source_path": str(source_path),
                    "document_language": document_language,
                    "model": self.model,
                    "extractor": self.extractor.name,
                    "prompt_id": self.prompt_id,
                    "created_at": created_at,
                    "page_index": page_index,
                    "text": text,
                    "char_count": len(text),
                    "empty": len(text.strip()) == 0,
                    "extraction_status": extraction_status,
                    "warning_presentation_forms": warning_presentation_forms,
                    "render_dpi": self.settings.dpi if use_ocr else None,
                    "render_width_px": render_width,
                    "render_height_px": render_height,
                    "pdf_page_type": page_type,
                    "detected_script": detected_script,
                    "raw_response_path": str(raw_path.relative_to(self.run_dir)),
                }

                if normalized_text is not None:
                    page_payload["text_normalized"] = normalized_text

                raw_path.write_text(
                    json.dumps(raw_response, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                output_path.write_text(
                    json.dumps(page_payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

        logging.info("Processed %s", document_id)
