"""TraceAnalyzer orchestrating trace ingestion, deterministic rules, and grading."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any, Sequence

from voicedoctor import __version__
from voicedoctor.scanner.rules import HealthGrader
from voicedoctor.schema import AnalyzeReport, Severity, TurnSummary
from voicedoctor.trace.ingestors import (
    BaseTraceIngestor,
    DograhRunIngestor,
    LangfuseIngestor,
    OTLPIngestor,
    VoiceDoctorLiveIngestor,
)
from voicedoctor.trace.models import CallTrace
from voicedoctor.trace.rules import TraceRuleRegistry


class UnsupportedTraceFormatError(ValueError):
    """Raised when no ingestor recognizes the supplied JSON trace structure."""


class TraceAnalyzer:
    """Analyzes completed call traces deterministically (zero LLM usage)."""

    def __init__(
        self,
        ingestors: Sequence[BaseTraceIngestor] | None = None,
        registry: TraceRuleRegistry | None = None,
        grader: HealthGrader | None = None,
    ) -> None:
        self._ingestors = tuple(
            ingestors
            if ingestors is not None
            else (VoiceDoctorLiveIngestor(), DograhRunIngestor(), LangfuseIngestor(), OTLPIngestor())
        )
        self._registry = registry or TraceRuleRegistry()
        self._grader = grader or HealthGrader()

    def analyze_file(self, path: str | Path) -> AnalyzeReport:
        resolved = Path(path).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Trace file does not exist: {resolved}")

        payload = json.loads(resolved.read_text(encoding="utf-8"))
        return self.analyze_payload(payload, source_path=str(resolved))

    def ingest_payload(self, payload: Any) -> CallTrace:
        """Normalize a raw JSON payload into a CallTrace without running rules."""
        ingestor = next((ing for ing in self._ingestors if ing.can_ingest(payload)), None)
        if ingestor is None:
            raise UnsupportedTraceFormatError(
                "Unrecognized trace JSON format. Supported: Dograh workflow_run / "
                "realtime_feedback_events JSON or OpenTelemetry OTLP JSON."
            )
        return ingestor.ingest(payload)

    def analyze_payload(self, payload: Any, source_path: str = "<memory>") -> AnalyzeReport:
        trace = self.ingest_payload(payload)
        return self.analyze_trace(trace, source_path=source_path)

    def analyze_trace(self, trace: CallTrace, source_path: str = "<memory>") -> AnalyzeReport:
        findings = self._registry.evaluate(trace, source_path)
        score = self._grader.score(findings)

        turn_latencies = [
            t.user_to_bot_latency_ms for t in trace.turns if t.user_to_bot_latency_ms is not None
        ]
        p50_ms = round(median(turn_latencies), 1) if turn_latencies else None
        max_ms = round(max(turn_latencies), 1) if turn_latencies else None

        turns = [
            TurnSummary(
                turn_number=t.turn_number,
                user_text_preview=(
                    t.user_transcriptions[-1].text[:40].replace("\n", " ")
                    if t.user_transcriptions
                    else None
                ),
                user_to_bot_latency_ms=(
                    round(t.user_to_bot_latency_ms, 1)
                    if t.user_to_bot_latency_ms is not None
                    else None
                ),
                stt_ttfb_ms=round(t.stt_ttfb_ms, 1) if t.stt_ttfb_ms is not None else None,
                llm_ttfb_ms_list=[round(v, 1) for v in t.llm_ttfb_ms_list],
                tts_ttfb_ms=round(t.tts_ttfb_ms, 1) if t.tts_ttfb_ms is not None else None,
                tool_calls=[tc.name for tc in t.tool_calls],
                tool_duration_ms=round(sum(tc.duration_ms or 0.0 for tc in t.tool_calls), 1),
                bot_played_ms=(
                    round(sum(b.played_ms or 0.0 for b in t.bot_speeches), 1)
                    if t.bot_speeches
                    else None
                ),
                bot_interrupted=any(b.interrupted for b in t.bot_speeches),
                had_interim_transcript=t.had_interim_transcript,
            )
            for t in trace.turns
        ]

        providers = sorted({s.provider for s in trace.services.values() if s.provider})
        models = {role: s.model for role, s in trace.services.items() if s.model}
        summary_counts = {
            Severity.CRITICAL.value: sum(1 for f in findings if f.severity == Severity.CRITICAL),
            Severity.WARNING.value: sum(1 for f in findings if f.severity == Severity.WARNING),
            Severity.INFO.value: sum(1 for f in findings if f.severity == Severity.INFO),
        }

        return AnalyzeReport(
            tool_version=__version__,
            target_path=source_path,
            source_format=trace.source_format,
            call_id=trace.call_id,
            mode=trace.mode,
            duration_secs=trace.duration_secs,
            providers_detected=providers,
            models_detected=models,
            stt_billed_secs=round(trace.stt_billed_secs, 2)
            if trace.stt_billed_secs is not None
            else None,
            tts_billed_chars=trace.tts_billed_chars,
            p50_turn_latency_ms=p50_ms,
            max_turn_latency_ms=max_ms,
            score=score,
            turns=turns,
            findings=findings,
            summary_counts=summary_counts,
        )
