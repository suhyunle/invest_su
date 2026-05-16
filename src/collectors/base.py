from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class RawNews:
    url: str
    title: str
    source: str
    content: str | None = None
    published_at: datetime | None = None
    is_korean: bool = False
    category: str = "general"
    id: uuid.UUID = field(default_factory=uuid.uuid4)

    def text_for_scoring(self) -> str:
        """Combined text used for pre-scoring and embedding."""
        parts = [self.title]
        if self.content:
            # Limit content to first 500 chars — enough signal for scoring
            parts.append(self.content[:500])
        return " ".join(parts)


class BaseCollector(ABC):
    """All collectors must implement this interface."""

    @abstractmethod
    async def collect(self) -> list[RawNews]:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...
