import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^\w\s-]", "", value)
    value = re.sub(r"[\s-]+", "_", value)
    return value or "document"


def safe_json_load(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return None


def should_skip_existing_output(path: Path, retry_errors: bool) -> bool:
    if not path.exists():
        return False
    data = safe_json_load(path)
    if data is None:
        return False
    if not retry_errors:
        return True
    status = data.get("extraction_status")
    if status in {"error", "timeout"}:
        return False
    return True
