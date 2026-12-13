"""Normalized framework-agnostic intermediate representation for extracted configs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from voicedoctor.schema import Framework, SourceLocation

TELEPHONY_8KHZ_SERIALIZERS: frozenset[str] = frozenset(
    {
        "TwilioFrameSerializer",
        "CloudonixFrameSerializer",
        "AsteriskFrameSerializer",
        "TelnyxFrameSerializer",
        "PlivoFrameSerializer",
        "ExotelFrameSerializer",
        "VobizFrameSerializer",
    }
)


class STTConfig(BaseModel):
    """Normalized Speech-to-Text service configuration."""

    provider: str
    class_name: str
    framework: Framework = Framework.GENERIC
    streaming_mode: str = "unknown"  # websocket | segmented | http | unknown
    interim_results: bool | None = None
    endpointing_ms: int | None = None
    utterance_end_ms: int | None = None
    max_delay_ms: int | None = None
    smart_format: bool | None = None
    model: str | None = None
    language: str | None = None
    base_url: str | None = None
    sample_rate: int | None = None
    encoding: str | None = None
    scope_key: str | None = None
    assigned_var: str | None = None
    location: SourceLocation | None = None
    raw_kwargs: dict[str, Any] = Field(default_factory=dict)


class TTSConfig(BaseModel):
    """Normalized Text-to-Speech service configuration."""

    provider: str
    class_name: str
    framework: Framework = Framework.GENERIC
    streaming_mode: str = "unknown"  # websocket | http | unknown
    model: str | None = None
    voice_id: str | None = None
    encoding: str | None = None
    sample_rate: int | None = None
    optimize_streaming_latency: int | None = None
    aggregate_sentences: bool | None = None
    base_url: str | None = None
    scope_key: str | None = None
    assigned_var: str | None = None
    location: SourceLocation | None = None
    raw_kwargs: dict[str, Any] = Field(default_factory=dict)


class LLMConfig(BaseModel):
    """Normalized LLM service configuration."""

    provider: str
    class_name: str
    framework: Framework = Framework.GENERIC
    model: str | None = None
    stream: bool | None = None
    reasoning_effort: str | None = None
    thinking_budget: int | None = None
    base_url: str | None = None
    scope_key: str | None = None
    assigned_var: str | None = None
    location: SourceLocation | None = None
    raw_kwargs: dict[str, Any] = Field(default_factory=dict)


class VADTurnConfig(BaseModel):
    """Normalized VAD and turn-handling configuration."""

    framework: Framework = Framework.GENERIC
    vad_class: str | None = None
    stop_secs: float | None = None
    start_secs: float | None = None
    confidence: float | None = None
    min_volume: float | None = None
    min_endpointing_delay_secs: float | None = None
    max_endpointing_delay_secs: float | None = None
    endpointing_mode: str | None = None  # dynamic | fixed | None
    interruption_enabled: bool | None = None
    interruption_mode: str | None = None  # adaptive | vad | None
    turn_detection_type: str | None = None
    preemptive_generation: bool | None = None
    uses_legacy_turn_kwargs: bool = False
    scope_key: str | None = None
    assigned_var: str | None = None
    location: SourceLocation | None = None
    raw_kwargs: dict[str, Any] = Field(default_factory=dict)


class PipelineRuntimeConfig(BaseModel):
    """Normalized pipeline / session runtime parameters."""

    framework: Framework = Framework.GENERIC
    worker_class: str | None = None
    uses_deprecated_pipeline_task: bool = False
    enable_metrics: bool | None = None
    enable_usage_metrics: bool | None = None
    report_only_initial_ttfb: bool | None = None
    audio_in_sample_rate: int | None = None
    audio_out_sample_rate: int | None = None
    transports: list[str] = Field(default_factory=list)
    serializers: list[str] = Field(default_factory=list)
    scope_key: str | None = None
    assigned_var: str | None = None
    location: SourceLocation | None = None


class PipelineCascade(BaseModel):
    """Scoped end-to-end voice pipeline wiring STT, LLM, TTS, VAD/Turn, and Runtime."""

    cascade_id: str
    framework: Framework = Framework.GENERIC
    scope_key: str
    location: SourceLocation | None = None
    stt_configs: list[STTConfig] = Field(default_factory=list)
    tts_configs: list[TTSConfig] = Field(default_factory=list)
    llm_configs: list[LLMConfig] = Field(default_factory=list)
    vad_turn_configs: list[VADTurnConfig] = Field(default_factory=list)
    pipeline_configs: list[PipelineRuntimeConfig] = Field(default_factory=list)


class AsyncAntiPattern(BaseModel):
    """Blocking or anti-pattern call found inside async code."""

    kind: str  # sync_http_in_async | time_sleep_in_async | sync_subprocess_in_async
    call_name: str
    function_name: str
    location: SourceLocation


class EnvConfig(BaseModel):
    """Non-secret environment, region, and endpoint metadata."""

    env_files: list[str] = Field(default_factory=list)
    providers_detected: set[str] = Field(default_factory=set)
    endpoint_urls: dict[str, tuple[str, SourceLocation]] = Field(default_factory=dict)
    present_keys: dict[str, SourceLocation] = Field(default_factory=dict)
    regions: dict[str, tuple[str, SourceLocation]] = Field(default_factory=dict)


class NormalizedProject(BaseModel):
    """Aggregated extracted configuration across all scanned files."""

    target_path: str
    files_scanned: int = 0
    frameworks_detected: set[Framework] = Field(default_factory=set)
    providers_detected: set[str] = Field(default_factory=set)
    stt_configs: list[STTConfig] = Field(default_factory=list)
    tts_configs: list[TTSConfig] = Field(default_factory=list)
    llm_configs: list[LLMConfig] = Field(default_factory=list)
    vad_turn_configs: list[VADTurnConfig] = Field(default_factory=list)
    pipeline_configs: list[PipelineRuntimeConfig] = Field(default_factory=list)
    cascades: list[PipelineCascade] = Field(default_factory=list)
    async_antipatterns: list[AsyncAntiPattern] = Field(default_factory=list)
    env: EnvConfig = Field(default_factory=EnvConfig)
    config_files: list[str] = Field(default_factory=list)
