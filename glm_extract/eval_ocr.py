from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

from jiwer import cer, wer

from .utils import setup_logging


def normalize_arabic(text: str) -> str:
    # Alef variants -> ا
    # Yeh variants -> ی
    # Teh Marbuta -> ه
    # Remove tatweel U+0640
    translation = str.maketrans(
        {
            "آ": "ا",
            "أ": "ا",
            "إ": "ا",
            "ي": "ی",
            "ى": "ی",
            "ة": "ه",
        }
    )
    text = text.translate(translation)
    return text.replace("\u0640", "")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate OCR output with CER/WER.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--out", default="metrics.json")
    parser.add_argument("--gt-coverage-warning", type=float, default=0.1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging()
    run_dir = Path(args.run_dir)
    gt_dir = Path(args.gt_dir)

    page_files = sorted(run_dir.glob("pages/*/page_*.json"))
    if not page_files:
        logging.error("No pages found under %s", run_dir)
        return

    results: List[Dict] = []
    gt_count = 0

    for page_path in page_files:
        payload = json.loads(page_path.read_text(encoding="utf-8"))
        doc_id = payload["document_id"]
        gt_path = gt_dir / doc_id / page_path.name
        if not gt_path.exists():
            continue
        gt_payload = json.loads(gt_path.read_text(encoding="utf-8"))
        gt_text = gt_payload.get("text", "")
        pred_text = payload.get("text", "")
        gt_text = normalize_arabic(gt_text)
        pred_text = normalize_arabic(pred_text)
        page_metrics = {
            "document_id": doc_id,
            "page_index": payload.get("page_index"),
            "cer": cer(gt_text, pred_text),
            "wer": wer(gt_text, pred_text),
        }
        results.append(page_metrics)
        gt_count += 1

    coverage = gt_count / len(page_files)
    if coverage < args.gt_coverage_warning:
        logging.warning(
            "GT coverage %.2f%% below warning threshold %.2f%%",
            coverage * 100,
            args.gt_coverage_warning * 100,
        )

    output = {
        "run_dir": str(run_dir),
        "gt_dir": str(gt_dir),
        "coverage": coverage,
        "pages_with_gt": gt_count,
        "total_pages": len(page_files),
        "page_metrics": results,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("Wrote metrics to %s", out_path)


if __name__ == "__main__":
    main()
