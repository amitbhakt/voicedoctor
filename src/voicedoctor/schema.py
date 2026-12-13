"""Core framework-agnostic report and finding schemas for voicedoctor."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Severity(str, Enum):
    """Severity level of a diagnostic finding."""

    CRITICAL = "critical"
    WARNING = "warning"
    INFO = "info"


class Category(str, Enum):
    """Voice pipeline subsystem category."""

    STT = "stt"
    TTS = "tts"
    LLM = "llm"
    VAD_TURN = "vad_turn"
    AUDIO = "audio"
    INFRA = "infra"
    OBSERVABILITY = "observability"


class EvidenceGrade(str, Enum):
    """How the evidence for a finding was obtained."""

    INFERRED_CONFIG = "inferred_config"
    PROBED_NETWORK = "probed_network"
    MEASURED_LIVE = "measured_live"


class Framework(str, Enum):
    """Voice AI framework detected in target project."""

    PIPECAT = "pipecat"
    LIVEKIT = "livekit"
    GENERIC = "generic"


class SourceLocation(BaseModel):
    """File and line reference for a finding or extracted component."""

    file: str
    line: int | None = None
    snippet: str | None = None

    def display(self) -> str:
        if self.line is not None:
            return f"{self.file}:{self.line}"
        return self.file


class Finding(BaseModel):
    """Single actionable diagnostic finding."""

    rule_id: str
    title: str
    severity: Severity
    category: Category
    evidence_grade: EvidenceGrade = EvidenceGrade.INFERRED_CONFIG
    framework: Framework = Framework.GENERIC
    location: SourceLocation | None = None
    impact: str
    fix: str
    estimated_latency_ms: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScanReport(BaseModel):
    """Top-level report returned by `voicedoctor scan`."""

    tool_version: str
    target_path: str
    files_scanned: int
    frameworks_detected: list[Framework] = Field(default_factory=list)
    providers_detected: list[str] = Field(default_factory=list)
    score: int = Field(ge=0, le=100)
    findings: list[Finding] = Field(default_factory=list)
    summary_counts: dict[str, int] = Field(default_factory=dict)


class TurnSummary(BaseModel):
    """Per-turn latency and event breakdown for an analyzed call."""

    turn_number: int
    user_text_preview: str | None = None
    user_to_bot_latency_ms: float | None = None
    stt_ttfb_ms: float | None = None
    llm_ttfb_ms_list: list[float] = Field(default_factory=list)
    tts_ttfb_ms: float | None = None
    tool_calls: list[str] = Field(default_factory=list)
    tool_duration_ms: float = 0.0
    bot_played_ms: float | None = None
    bot_interrupted: bool = False
    had_interim_transcript: bool = False


class AnalyzeReport(BaseModel):
    """Top-level report returned by `voicedoctor analyze`."""

    tool_version: str
    target_path: str
    source_format: str
    call_id: str | None = None
    mode: str | None = None
    duration_secs: float | None = None
    providers_detected: list[str] = Field(default_factory=list)
    models_detected: dict[str, str] = Field(default_factory=dict)
    stt_billed_secs: float | None = None
    tts_billed_chars: int | None = None
    p50_turn_latency_ms: float | None = None
    max_turn_latency_ms: float | None = None
    score: int = Field(ge=0, le=100)
    turns: list[TurnSummary] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    summary_counts: dict[str, int] = Field(default_factory=dict)
