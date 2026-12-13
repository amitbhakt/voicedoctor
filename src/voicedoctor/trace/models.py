"""Normalized post-call trace models for `voicedoctor analyze`."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from voicedoctor.schema import Framework


class LatencySample(BaseModel):
    """Single measured TTFB metric inside a call."""

    kind: str  # stt | llm | tts | other
    processor: str
    model: str | None = None
    ttfb_ms: float
    turn: int | None = None
    timestamp: str | None = None


class ToolCallRecord(BaseModel):
    """Measured tool/function execution inside a turn."""

    name: str
    duration_ms: float | None = None
    turn: int | None = None


class TranscriptionRecord(BaseModel):
    """Recorded user transcription event."""

    text: str
    is_final: bool = True
    duration_ms: float | None = None
    turn: int | None = None


class BotSpeechRecord(BaseModel):
    """Recorded bot speech playback lifecycle."""

    text: str = ""
    played_ms: float | None = None
    outcome: str | None = None
    interrupted: bool = False
    turn: int | None = None


class TurnTrace(BaseModel):
    """Aggregated telemetry for one conversational turn."""

    turn_number: int
    user_transcriptions: list[TranscriptionRecord] = Field(default_factory=list)
    bot_speeches: list[BotSpeechRecord] = Field(default_factory=list)
    user_to_bot_latency_ms: float | None = None
    stt_ttfb_ms: float | None = None
    llm_ttfb_ms_list: list[float] = Field(default_factory=list)
    tts_ttfb_ms: float | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    node_transitions: list[str] = Field(default_factory=list)
    had_interim_transcript: bool = False


class CallServiceSnapshot(BaseModel):
    """Service metadata extracted from the call trace or configuration snapshot."""

    role: str  # stt | llm | tts
    provider: str | None = None
    model: str | None = None
    language: str | None = None
    voice: str | None = None
    base_url: str | None = None


class CallTrace(BaseModel):
    """Framework-agnostic normalized representation of a completed voice call."""

    call_id: str | None = None
    source_format: str  # dograh_run | otlp | generic
    framework: Framework = Framework.GENERIC
    mode: str | None = None  # smallwebrtc | cloudonix | twilio | livekit | etc.
    duration_secs: float | None = None
    stt_billed_secs: float | None = None
    tts_billed_chars: int | None = None
    cost_info_present: bool = False
    services: dict[str, CallServiceSnapshot] = Field(default_factory=dict)
    turns: list[TurnTrace] = Field(default_factory=list)
    latency_samples: list[LatencySample] = Field(default_factory=list)
    raw_event_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
