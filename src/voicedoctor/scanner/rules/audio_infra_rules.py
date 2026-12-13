"""Audio sample rate, observability, and async infrastructure diagnostic rules."""

from __future__ import annotations

from voicedoctor.scanner.models import TELEPHONY_8KHZ_SERIALIZERS, NormalizedProject
from voicedoctor.scanner.rules.base import DiagnosticRule
from voicedoctor.schema import Category, Finding, Framework, Severity


class PipecatMetricsDisabledRule(DiagnosticRule):
    """Flags Pipecat PipelineParams with enable_metrics disabled or omitted."""

    rule_id = "OBS_METRICS_DISABLED"
    category = Category.OBSERVABILITY
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title="Pipecat pipeline metrics disabled (enable_metrics=False)",
                framework=pipe.framework,
                location=pipe.location,
                impact="Services will not emit TTFB or processing metrics frames for latency tracking.",
                fix="Pass `PipelineParams(enable_metrics=True, enable_usage_metrics=True)`.",
            )
            for pipe in project.pipeline_configs
            if pipe.framework == Framework.PIPECAT
            and (
                pipe.enable_metrics is False
                or (pipe.worker_class == "PipelineParams" and pipe.enable_metrics is None)
            )
        ]


class OnlyInitialTTFBRule(DiagnosticRule):
    """Flags report_only_initial_ttfb=True hiding Turn 2+ latency."""

    rule_id = "OBS_ONLY_INITIAL_TTFB"
    category = Category.OBSERVABILITY
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title="PipelineParams(report_only_initial_ttfb=True) hides Turn 2+ latency",
                framework=pipe.framework,
                location=pipe.location,
                impact="You only see Turn 1 TTFB and remain blind to latency spikes later in the call.",
                fix="Set `report_only_initial_ttfb=False`.",
            )
            for pipe in project.pipeline_configs
            if pipe.framework == Framework.PIPECAT and pipe.report_only_initial_ttfb is True
        ]


class DeprecatedPipelineTaskRule(DiagnosticRule):
    """Flags deprecated PipelineTask usage (replaced by PipelineWorker in Pipecat 1.3+)."""

    rule_id = "INFRA_DEPRECATED_PIPELINE_TASK"
    category = Category.INFRA
    default_severity = Severity.INFO

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title="Using deprecated PipelineTask (replaced by PipelineWorker in Pipecat 1.3+)",
                framework=pipe.framework,
                location=pipe.location,
                impact="Scheduled for removal in Pipecat 2.0; misses newer worker lifecycle hooks.",
                fix="Migrate to `from pipecat.pipeline.worker import PipelineWorker` when on Pipecat 1.3+.",
            )
            for pipe in project.pipeline_configs
            if pipe.framework == Framework.PIPECAT and pipe.uses_deprecated_pipeline_task
        ]


class TelephonyResampleOverheadRule(DiagnosticRule):
    """Flags 8kHz telephony serializers paired with >=24kHz audio output."""

    rule_id = "AUDIO_TELEPHONY_RESAMPLE_OVERHEAD"
    category = Category.AUDIO
    default_severity = Severity.INFO

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        findings: list[Finding] = []
        for pipe in project.pipeline_configs:
            has_8k = any(s in TELEPHONY_8KHZ_SERIALIZERS for s in pipe.serializers)
            if has_8k and pipe.audio_out_sample_rate and pipe.audio_out_sample_rate >= 24000:
                findings.append(
                    self.build_finding(
                        title=(
                            f"8kHz telephony serializer paired with {pipe.audio_out_sample_rate}Hz "
                            "output sample rate"
                        ),
                        framework=pipe.framework,
                        location=pipe.location,
                        impact=(
                            "Synthesizing and transporting 24kHz+ audio only to downsample to 8kHz phone "
                            "bandwidth wastes TTS bandwidth and adds resampling CPU per frame."
                        ),
                        fix="Match `audio_out_sample_rate=8000` (or `16000` if using wideband) and TTS sample rate.",
                    )
                )
        return findings


class BlockingCallInAsyncRule(DiagnosticRule):
    """Flags synchronous blocking I/O or sleep calls inside async functions."""

    rule_id = "INFRA_BLOCKING_CALL_IN_ASYNC"
    category = Category.INFRA
    default_severity = Severity.CRITICAL

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title=f"Blocking `{anti.call_name}` inside async function `{anti.function_name}`",
                framework=Framework.GENERIC,
                location=anti.location,
                impact=(
                    "Synchronous I/O or sleep freezes the asyncio event loop, starving audio frames, "
                    "VAD, and concurrent calls across the entire worker."
                ),
                fix="Replace with async equivalents (`httpx.AsyncClient`, `aiohttp`, `asyncio.sleep`).",
                metadata={"call": anti.call_name, "function": anti.function_name},
            )
            for anti in project.async_antipatterns
        ]


AUDIO_INFRA_RULES: tuple[DiagnosticRule, ...] = (
    PipecatMetricsDisabledRule(),
    OnlyInitialTTFBRule(),
    DeprecatedPipelineTaskRule(),
    TelephonyResampleOverheadRule(),
    BlockingCallInAsyncRule(),
)
