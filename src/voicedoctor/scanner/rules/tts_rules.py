"""Text-to-Speech (TTS) configuration diagnostic rules."""

from __future__ import annotations

from voicedoctor.scanner.models import NormalizedProject
from voicedoctor.scanner.rules.base import DiagnosticRule
from voicedoctor.schema import Category, Finding, Severity

_SLOW_TTS_MODELS = frozenset(
    {
        "eleven_multilingual_v2",
        "eleven_monolingual_v1",
        "eleven_multilingual_v1",
    }
)
_COMPRESSED_FORMATS = ("mp3", "opus", "ogg", "aac")


class HttpTTSUsedRule(DiagnosticRule):
    """Flags HTTP TTS services used instead of WebSocket streaming TTS."""

    rule_id = "TTS_HTTP_INSTEAD_OF_WS"
    category = Category.TTS
    default_severity = Severity.CRITICAL

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title=f"HTTP TTS ({tts.class_name}) used instead of WebSocket streaming",
                framework=tts.framework,
                location=tts.location,
                impact=(
                    "HTTP TTS cannot stream incremental LLM tokens over a persistent socket, "
                    "adding per-sentence request overhead and delayed first audio byte."
                ),
                fix=(
                    "Switch to the WebSocket streaming TTS service (e.g., ElevenLabsTTSService, "
                    "CartesiaTTSService, or DeepgramTTSService)."
                ),
                estimated_latency_ms="+150 to +400 ms per sentence",
                metadata={"provider": tts.provider, "class": tts.class_name},
            )
            for tts in project.tts_configs
            if tts.streaming_mode == "http"
        ]


class SlowTTSModelTierRule(DiagnosticRule):
    """Flags non-flash/turbo TTS models in real-time voice loops."""

    rule_id = "TTS_SLOW_MODEL_TIER"
    category = Category.TTS
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title=f"High-latency TTS model configured ('{tts.model}')",
                framework=tts.framework,
                location=tts.location,
                impact="Non-flash/turbo TTS models add significant synthesis latency.",
                fix="Use `eleven_flash_v2_5` (or `eleven_turbo_v2_5`) for real-time voice.",
                estimated_latency_ms="+150 to +300 ms",
                metadata={"model": tts.model},
            )
            for tts in project.tts_configs
            if tts.model and tts.model.lower() in _SLOW_TTS_MODELS
        ]


class CompressedTTSFormatRule(DiagnosticRule):
    """Flags compressed TTS audio formats (MP3/Opus/Ogg) requiring decode buffering."""

    rule_id = "TTS_COMPRESSED_OUTPUT_FORMAT"
    category = Category.TTS
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title=f"Compressed TTS audio format ('{tts.encoding}')",
                framework=tts.framework,
                location=tts.location,
                impact=(
                    "Compressed formats require buffering and client-side decoding before "
                    "playback, adding latency and CPU load."
                ),
                fix="Configure raw PCM output (e.g., `pcm_16000` or `pcm_24000`) matching your transport.",
                estimated_latency_ms="+30 to +80 ms",
                metadata={"encoding": tts.encoding},
            )
            for tts in project.tts_configs
            if tts.encoding and any(fmt in tts.encoding.lower() for fmt in _COMPRESSED_FORMATS)
        ]


class TTSStreamingOptimizationOffRule(DiagnosticRule):
    """Flags TTS configurations with optimize_streaming_latency=0."""

    rule_id = "TTS_STREAMING_OPTIMIZATION_OFF"
    category = Category.TTS
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title="TTS streaming latency optimization disabled (optimize_streaming_latency=0)",
                framework=tts.framework,
                location=tts.location,
                impact="Provider buffers extra audio lookahead before sending the first audio chunk.",
                fix="Set `optimize_streaming_latency=3` or `4` (or use a flash model).",
                estimated_latency_ms="+100 to +250 ms",
            )
            for tts in project.tts_configs
            if tts.optimize_streaming_latency == 0
        ]


TTS_RULES: tuple[DiagnosticRule, ...] = (
    HttpTTSUsedRule(),
    SlowTTSModelTierRule(),
    CompressedTTSFormatRule(),
    TTSStreamingOptimizationOffRule(),
)
