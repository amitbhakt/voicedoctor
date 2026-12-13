"""Abstract base class for post-call trace ingestors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from voicedoctor.trace.models import CallTrace


class BaseTraceIngestor(ABC):
    """Converts a specific trace JSON payload into a normalized CallTrace."""

    @abstractmethod
    def can_ingest(self, payload: Any) -> bool:
        """Return True if `payload` matches this ingestor's format."""

    @abstractmethod
    def ingest(self, payload: Any) -> CallTrace:
        """Parse `payload` into a normalized CallTrace."""
