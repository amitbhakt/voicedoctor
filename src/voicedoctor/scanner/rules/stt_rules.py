"""Speech-to-Text (STT) configuration diagnostic rules."""

from __future__ import annotations

from voicedoctor.scanner.models import NormalizedProject
from voicedoctor.scanner.rules.base import DiagnosticRule
from voicedoctor.schema import Category, Finding, Severity

_SLOW_STT_OPERATING_POINTS = frozenset({"enhanced"})


class InterimTranscriptDisabledRule(DiagnosticRule):
    """Flags STT configurations that disable live interim transcripts."""

    rule_id = "STT_INTERIM_DISABLED"
    category = Category.STT
    default_severity = Severity.CRITICAL

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title="Live interim transcripts are disabled",
                framework=stt.framework,
                location=stt.location,
                impact=(
                    "STT suppresses live partial words while the user speaks, forcing turn "
                    "detection and aggregation to wait for finalization after silence."
                ),
                fix="Set `interim_results=True` in your STT options.",
                estimated_latency_ms="+300 to +700 ms",
                metadata={"provider": stt.provider, "class": stt.class_name},
            )
            for stt in project.stt_configs
            if stt.interim_results is False
        ]


class SegmentedSTTUsedRule(DiagnosticRule):
    """Flags segmented/batch STT services used instead of live WebSocket streaming."""

    rule_id = "STT_SEGMENTED_INSTEAD_OF_STREAM"
    category = Category.STT
    default_severity = Severity.CRITICAL

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title=f"Segmented/batch STT used ({stt.class_name}) instead of live streaming",
                framework=stt.framework,
                location=stt.location,
                impact=(
                    "Audio is buffered until VAD declares end-of-speech and then uploaded as a "
                    "clip, rather than streamed live over WebSockets as the user speaks."
                ),
                fix=(
                    "Switch to a WebSocket streaming STT service (e.g. DeepgramSTTService, "
                    "ElevenLabsRealtimeSTTService, CartesiaSTTService, or SpeechmaticsSTTService)."
                ),
                estimated_latency_ms="+400 to +900 ms",
                metadata={"provider": stt.provider, "class": stt.class_name},
            )
            for stt in project.stt_configs
            if stt.streaming_mode in ("segmented", "http")
        ]


class HighSTTEndpointingRule(DiagnosticRule):
    """Flags overly conservative STT endpointing delays (>600ms)."""

    rule_id = "STT_HIGH_ENDPOINTING"
    category = Category.STT
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title=f"High STT endpointing delay ({stt.endpointing_ms} ms)",
                framework=stt.framework,
                location=stt.location,
                impact="STT waits longer in silence before emitting a final turn boundary.",
                fix="Lower `endpointing` to ~250–400 ms if paired with VAD/SmartTurn.",
                estimated_latency_ms=f"+{stt.endpointing_ms - 300} ms",
                metadata={"endpointing_ms": stt.endpointing_ms},
            )
            for stt in project.stt_configs
            if stt.endpointing_ms is not None and stt.endpointing_ms > 600
        ]


class HighSTTUtteranceEndRule(DiagnosticRule):
    """Flags high utterance_end_ms timers (>1200ms)."""

    rule_id = "STT_HIGH_UTTERANCE_END"
    category = Category.STT
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title=f"High STT utterance_end_ms ({stt.utterance_end_ms} ms)",
                framework=stt.framework,
                location=stt.location,
                impact="Fallback utterance-end timer keeps turns open over 1.2s in noisy calls.",
                fix="Reduce `utterance_end_ms` to ~800–1000 ms.",
                estimated_latency_ms=f"+{stt.utterance_end_ms - 900} ms",
                metadata={"utterance_end_ms": stt.utterance_end_ms},
            )
            for stt in project.stt_configs
            if stt.utterance_end_ms is not None and stt.utterance_end_ms > 1200
        ]


class HighSTTMaxDelayRule(DiagnosticRule):
    """Flags high STT max_delay lookahead (>1500ms)."""

    rule_id = "STT_HIGH_MAX_DELAY"
    category = Category.STT
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title=f"High STT max_delay ({stt.max_delay_ms} ms)",
                framework=stt.framework,
                location=stt.location,
                impact="Higher max_delay trades responsiveness for extra lookahead accuracy.",
                fix="Lower `max_delay` (e.g., 0.7–1.0s) for conversational agents.",
                estimated_latency_ms=f"+{stt.max_delay_ms - 900} ms",
                metadata={"max_delay_ms": stt.max_delay_ms},
            )
            for stt in project.stt_configs
            if stt.max_delay_ms is not None and stt.max_delay_ms > 1500
        ]


class HeavySTTOperatingPointRule(DiagnosticRule):
    """Flags heavy accuracy-tier STT operating points in real-time voice."""

    rule_id = "STT_HEAVY_OPERATING_POINT"
    category = Category.STT
    default_severity = Severity.INFO

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        findings: list[Finding] = []
        for stt in project.stt_configs:
            op_point = stt.raw_kwargs.get("operating_point")
            if isinstance(op_point, str) and op_point.lower() in _SLOW_STT_OPERATING_POINTS:
                findings.append(
                    self.build_finding(
                        title=f"STT using accuracy-heavy operating_point='{op_point}'",
                        framework=stt.framework,
                        location=stt.location,
                        impact="Higher transcription compute tier increases transcript emission delay.",
                        fix="Benchmark `operating_point='standard'` vs `'enhanced'` for your latency budget.",
                    )
                )
        return findings


STT_RULES: tuple[DiagnosticRule, ...] = (
    InterimTranscriptDisabledRule(),
    SegmentedSTTUsedRule(),
    HighSTTEndpointingRule(),
    HighSTTUtteranceEndRule(),
    HighSTTMaxDelayRule(),
    HeavySTTOperatingPointRule(),
)
