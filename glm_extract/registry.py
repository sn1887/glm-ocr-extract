from __future__ import annotations

from typing import Callable, Dict

from .extractors.base import Extractor


class ExtractorRegistry:
    def __init__(self) -> None:
        self._factories: Dict[str, Callable[..., Extractor]] = {}

    def register(self, name: str, factory: Callable[..., Extractor]) -> None:
        self._factories[name] = factory

    def create(self, name: str, **kwargs) -> Extractor:
        if name not in self._factories:
            raise ValueError(f"Unknown extractor: {name}")
        return self._factories[name](**kwargs)
