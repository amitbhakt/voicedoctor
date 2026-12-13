"""Ingestor for voicedoctor's native `.vdoc.json` live call trace format."""

from __future__ import annotations

from typing import Any

from voicedoctor.trace.ingestors.base import BaseTraceIngestor
from voicedoctor.trace.models import CallTrace


class VoiceDoctorLiveIngestor(BaseTraceIngestor):
    """Ingests CallTrace JSON emitted by LiveKitDoctor / runtime doctors."""

    def can_ingest(self, payload: Any) -> bool:
        return (
            isinstance(payload, dict)
            and payload.get("source_format") == "voicedoctor_live"
            and "turns" in payload
        )

    def ingest(self, payload: dict[str, Any]) -> CallTrace:
        return CallTrace.model_validate(payload)
