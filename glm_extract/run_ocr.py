from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import fitz

from .constants import (
    DEFAULT_DPI,
    DEFAULT_GLM_OCR_DPI,
    DEFAULT_GLM_OCR_NUM_CTX,
    DEFAULT_INPUT_ROOT,
    DEFAULT_MAX_IMAGE_PIXELS,
    DEFAULT_MIN_EXTRACTED_CHARS,
    DEFAULT_NATIVE_TEXT_MIN_CHARS,
    DEFAULT_NATIVE_TEXT_MIN_SCRIPT_RATIO,
    DEFAULT_PAGES_PER_DOC,
    DEFAULT_RETRIES,
    DEFAULT_SKIP_FIRST_N_PAGES,
    DEFAULT_TIMEOUT_SECONDS,
)
from .extractors.ollama_glm_ocr import OllamaGlmOcrExtractor
from .pipeline import PipelineRunner, RunnerSettings
from .registry import ExtractorRegistry
from .sample_config import DocumentSpec, load_sample_config
from .sampling import compute_sample_indices
from .utils import setup_logging, sha256_text, slugify


def parse_pages_arg(value: Optional[str]) -> Optional[List[int]]:
    if not value:
        return None
    pages: List[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_str, end_str = part.split("-", 1)
            start = int(start_str)
            end = int(end_str)
            pages.extend(range(start, end + 1))
        else:
            pages.append(int(part))
    # Convert to 0-based and dedupe
    normalized = sorted({p - 1 for p in pages if p > 0})
    return normalized


def resolve_column_order(doc_value: Optional[str], cli_value: Optional[str]) -> str:
    if doc_value in {"auto", "rtl", "ltr"}:
        return doc_value
    if cli_value in {"auto", "rtl", "ltr"}:
        return cli_value
    return "auto"


def discover_documents(input_root: Path) -> List[DocumentSpec]:
    documents: List[DocumentSpec] = []
    for path in sorted(input_root.rglob("*.pdf")):
        document_id = slugify(path.stem)
        documents.append(
            DocumentSpec(
                document_id=document_id,
                source_path=path,
                document_language=None,
                column_order=None,
            )
        )
    return documents


def write_manifest(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run GLM-OCR extraction via Ollama.")
    parser.add_argument("--input-root", default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--sample-config", help="Path to YAML sample config.")
    parser.add_argument("--pages", help="1-based pages list (e.g. 1,3,5 or 1-3).")
    parser.add_argument("--dpi", type=int)
    parser.add_argument("--max-image-pixels", type=int, default=DEFAULT_MAX_IMAGE_PIXELS)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    parser.add_argument("--num-ctx", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--force-ocr", action="store_true")
    parser.add_argument(
        "--min-extracted-chars", type=int, default=DEFAULT_MIN_EXTRACTED_CHARS
    )
    parser.add_argument("--normalize-nfkc", action="store_true")
    parser.add_argument("--native-text-min-chars", type=int, default=DEFAULT_NATIVE_TEXT_MIN_CHARS)
    parser.add_argument(
        "--native-text-min-script-ratio",
        type=float,
        default=DEFAULT_NATIVE_TEXT_MIN_SCRIPT_RATIO,
    )
    parser.add_argument("--column-order", choices=["auto", "rtl", "ltr"])
    parser.add_argument("--model", default="glm-ocr")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--extractor", default="ollama_glm_ocr")
    parser.add_argument("--prompt", default="prompts/v1_base.txt")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging()

    if args.dpi is None:
        args.dpi = DEFAULT_GLM_OCR_DPI if args.model == "glm-ocr" else DEFAULT_DPI
    if args.num_ctx is None and args.model == "glm-ocr":
        args.num_ctx = DEFAULT_GLM_OCR_NUM_CTX

    input_root = Path(args.input_root)
    out_dir = Path(args.out_dir)
    if args.resume:
        run_dir = out_dir
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    prompt_path = Path(args.prompt)
    prompt_text = prompt_path.read_text(encoding="utf-8")
    prompt_id = prompt_path.stem
    prompt_sha = sha256_text(prompt_text)

    pages_override = parse_pages_arg(args.pages)

    sample_config = None
    documents: List[DocumentSpec]
    if args.sample_config:
        sample_config = load_sample_config(Path(args.sample_config), input_root)
        documents = sample_config.documents
    else:
        documents = discover_documents(input_root)

    if args.pages and args.sample_config:
        logging.warning("--pages overrides sample-config page selection.")

    registry = ExtractorRegistry()
    registry.register(
        "ollama_glm_ocr",
        lambda **kwargs: OllamaGlmOcrExtractor(**kwargs),
    )
    extractor = registry.create(
        args.extractor,
        base_url=args.base_url,
        model=args.model,
        timeout_seconds=args.timeout,
        retries=args.retries,
        num_ctx=args.num_ctx,
    )

    created_at = datetime.now(timezone.utc).isoformat()
    manifest_payload = {
        "run_id": run_dir.name,
        "created_at": created_at,
        "input_root": str(input_root),
        "run_dir": str(run_dir),
        "model": args.model,
        "extractor": extractor.name,
        "prompt_id": prompt_id,
        "prompt_sha256": prompt_sha,
        "settings": {
            "dpi": args.dpi,
            "max_image_pixels": args.max_image_pixels,
            "timeout": args.timeout,
            "retries": args.retries,
            "num_ctx": args.num_ctx,
            "min_extracted_chars": args.min_extracted_chars,
            "normalize_nfkc": args.normalize_nfkc,
            "native_text_min_chars": args.native_text_min_chars,
            "native_text_min_script_ratio": args.native_text_min_script_ratio,
            "force_ocr": args.force_ocr,
            "resume": args.resume,
            "retry_errors": args.retry_errors,
            "column_order_default": args.column_order or "auto",
            "pages_override": pages_override,
            "ollama_num_parallel_env": os.environ.get("OLLAMA_NUM_PARALLEL"),
        },
    }
    if sample_config:
        manifest_payload["sample_config"] = sample_config.raw

    write_manifest(run_dir / "run_manifest.json", manifest_payload)

    settings = RunnerSettings(
        dpi=args.dpi,
        max_image_pixels=args.max_image_pixels,
        force_ocr=args.force_ocr,
        native_text_min_chars=args.native_text_min_chars,
        native_text_min_script_ratio=args.native_text_min_script_ratio,
        min_extracted_chars=args.min_extracted_chars,
        normalize_nfkc=args.normalize_nfkc,
        retry_errors=args.retry_errors,
        resume=args.resume,
    )
    runner = PipelineRunner(
        extractor=extractor,
        prompt_template=prompt_text,
        prompt_id=prompt_id,
        model=args.model,
        run_dir=run_dir,
        settings=settings,
    )

    if not documents:
        logging.error("No documents found.")
        return

    for doc in documents:
        if not doc.source_path.exists():
            logging.warning("Missing PDF: %s", doc.source_path)
            continue

        with fitz.open(doc.source_path) as pdf_doc:
            total_pages = pdf_doc.page_count

        if pages_override is not None:
            pages = [p for p in pages_override if 0 <= p < total_pages]
            if not pages:
                logging.warning("No valid pages for %s, skipping.", doc.document_id)
                continue
        else:
            pages_per_doc = (
                sample_config.pages_per_doc
                if sample_config is not None
                else DEFAULT_PAGES_PER_DOC
            )
            skip_first_n_pages = (
                sample_config.skip_first_n_pages
                if sample_config is not None
                else DEFAULT_SKIP_FIRST_N_PAGES
            )
            pages = compute_sample_indices(
                total_pages=total_pages,
                pages_per_doc=pages_per_doc,
                skip_first_n_pages=skip_first_n_pages,
                doc_id=doc.document_id,
            )
            if not pages:
                logging.warning("No pages selected for %s, skipping.", doc.document_id)
                continue

        column_order = resolve_column_order(doc.column_order, args.column_order)

        runner.process_document(
            document_id=doc.document_id,
            source_path=doc.source_path,
            document_language=doc.document_language,
            column_order=column_order,
            pages=pages,
            created_at=created_at,
        )


if __name__ == "__main__":
    main()
