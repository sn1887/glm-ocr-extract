from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from .constants import DEFAULT_PAGES_PER_DOC, DEFAULT_SKIP_FIRST_N_PAGES
from .utils import slugify


@dataclass
class DocumentSpec:
    document_id: str
    source_path: Path
    document_language: Optional[str]
    column_order: Optional[str]


@dataclass
class SampleConfig:
    strategy: str
    pages_per_doc: int
    skip_first_n_pages: int
    documents: List[DocumentSpec]
    raw: Dict[str, Any]


def _resolve_path(input_root: Path, path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return input_root / path


def load_sample_config(path: Path, input_root: Path) -> SampleConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    strategy = raw.get("strategy", "evenly_spaced")
    pages_per_doc = int(raw.get("pages_per_doc", DEFAULT_PAGES_PER_DOC))
    skip_first_n_pages = int(raw.get("skip_first_n_pages", DEFAULT_SKIP_FIRST_N_PAGES))
    documents: List[DocumentSpec] = []
    for item in raw.get("documents", []):
        doc_id = item.get("id") or slugify(Path(item["path"]).stem)
        source_path = _resolve_path(input_root, item["path"])
        documents.append(
            DocumentSpec(
                document_id=doc_id,
                source_path=source_path,
                document_language=item.get("document_language"),
                column_order=item.get("column_order"),
            )
        )
    return SampleConfig(
        strategy=strategy,
        pages_per_doc=pages_per_doc,
        skip_first_n_pages=skip_first_n_pages,
        documents=documents,
        raw=raw,
    )
