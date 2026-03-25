from __future__ import annotations

import logging
from typing import List


def compute_sample_indices(
    total_pages: int,
    pages_per_doc: int,
    skip_first_n_pages: int,
    doc_id: str,
) -> List[int]:
    if total_pages <= 0:
        return []
    start = skip_first_n_pages
    end = total_pages - 1
    if start > end:
        logging.warning(
            "%s: skip_first_n_pages exceeds page count, using page 0", doc_id
        )
        return [0]
    if pages_per_doc <= 1:
        return [start + (end - start) // 2]
    indices = [
        round(start + i * (end - start) / (pages_per_doc - 1))
        for i in range(pages_per_doc)
    ]
    deduped = []
    for idx in indices:
        if 0 <= idx <= end and idx not in deduped:
            deduped.append(idx)
    if not deduped:
        return [min(start, end)]
    return deduped
