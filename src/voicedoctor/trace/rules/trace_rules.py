"""Deterministic post-call diagnostic rules (no LLM required)."""

from __future__ import annotations

from statistics import median

from voicedoctor.schema import Category, EvidenceGrade, Finding, Severity
from voicedoctor.trace.models import CallTrace
from voicedoctor.trace.rules.base import BaseTraceRule


class TraceHighTurnLatencyRule(BaseTraceRule):
    """Flags turns where measured user-to-bot latency exceeds thresholds."""

    rule_id = "TRACE_HIGH_TURN_LATENCY"
    category = Category.VAD_TURN
    default_severity = Severity.CRITICAL

    def evaluate(self, trace: CallTrace, source_path: str) -> list[Finding]:
        findings: list[Finding] = []
        for turn in trace.turns:
            lat = turn.user_to_bot_latency_ms
            if lat is None or lat <= 1500:
                continue
            sev = Severity.CRITICAL if lat >= 3000 else Severity.WARNING
            llm_sum = sum(turn.llm_ttfb_ms_list)
            tts_ms = turn.tts_ttfb_ms or 0.0
            stt_ms = turn.stt_ttfb_ms or 0.0
            tool_ms = sum(tc.duration_ms or 0.0 for tc in turn.tool_calls)
            overhead_ms = max(0.0, lat - (llm_sum + tts_ms + tool_ms))
            findings.append(
                self.build_finding(
                    title=f"Turn {turn.turn_number} response latency spiked to {lat / 1000:.2f}s ({int(lat)} ms)",
                    severity=sev,
                    source_path=source_path,
                    trace=trace,
                    impact=(
                        f"Breakdown — LLM TTFB(s): {int(llm_sum)}ms, TTS TTFB: {int(tts_ms)}ms, "
                        f"Tool calls: {int(tool_ms)}ms, STT TTFB: {int(stt_ms)}ms, "
                        f"Endpointing/generation/aggregation gap: ~{int(overhead_ms)}ms."
                    ),
                    fix=(
                        "Target the largest stage above: reduce LLM TTFT/multi-call chaining, "
                        "enable STT interim transcripts, or lower VAD stop_secs."
                    ),
                    estimated_latency_ms=f"{int(lat)} ms measured",
                    metadata={"turn": turn.turn_number, "latency_ms": round(lat, 1)},
                )
            )
        return findings


class TraceLLMSpikeRule(BaseTraceRule):
    """Flags slow LLM TTFB (>800ms warning, >1500ms critical) or variance spikes."""

    rule_id = "TRACE_LLM_TTFB_SPIKE"
    category = Category.LLM
    default_severity = Severity.WARNING

    def evaluate(self, trace: CallTrace, source_path: str) -> list[Finding]:
        all_samples = [
            (turn.turn_number, val)
            for turn in trace.turns
            for val in turn.llm_ttfb_ms_list
        ]
        if not all_samples:
            return []

        slow = [(t, v) for t, v in all_samples if v > 800]
        if not slow:
            return []

        worst_turn, worst_ms = max(slow, key=lambda x: x[1])
        med_ms = median(v for _, v in all_samples)
        sev = Severity.CRITICAL if worst_ms >= 1500 else Severity.WARNING
        llm_model = trace.services.get("llm").model if "llm" in trace.services else "configured LLM"

        return [
            self.build_finding(
                title=f"LLM TTFB spiked to {int(worst_ms)} ms on Turn {worst_turn} ({llm_model})",
                severity=sev,
                source_path=source_path,
                trace=trace,
                impact=(
                    f"Median LLM TTFB was {int(med_ms)} ms, peaking at {int(worst_ms)} ms across "
                    f"{len(slow)} slow LLM invocation(s)."
                ),
                fix=(
                    "Switch to a faster low-TTFT model, enable prompt caching (keep system prompt "
                    "prefix static), or trim bloated conversation/tool context."
                ),
                estimated_latency_ms=f"{int(worst_ms)} ms peak LLM TTFB",
                metadata={"worst_turn": worst_turn, "worst_ms": round(worst_ms, 1), "median_ms": round(med_ms, 1)},
            )
        ]


class TraceTTSSpikeRule(BaseTraceRule):
    """Flags TTS TTFB exceeding 400ms or doubling over Turn 1 baseline."""

    rule_id = "TRACE_TTS_TTFB_SPIKE"
    category = Category.TTS
    default_severity = Severity.WARNING

    def evaluate(self, trace: CallTrace, source_path: str) -> list[Finding]:
        samples = [(t.turn_number, t.tts_ttfb_ms) for t in trace.turns if t.tts_ttfb_ms is not None]
        if not samples:
            return []

        worst_turn, worst_ms = max(samples, key=lambda x: x[1] or 0.0)
        assert worst_ms is not None
        baseline = samples[0][1] or worst_ms
        if worst_ms <= 400 and not (baseline > 0 and worst_ms >= 2.0 * baseline and worst_ms > 300):
            return []

        tts_model = trace.services.get("tts").model if "tts" in trace.services else "configured TTS"
        return [
            self.build_finding(
                title=f"TTS TTFB degraded to {int(worst_ms)} ms on Turn {worst_turn} ({tts_model})",
                source_path=source_path,
                trace=trace,
                impact=(
                    f"Turn 1 TTS TTFB was {int(baseline)} ms, degrading to {int(worst_ms)} ms "
                    "later in the call (possible provider throttling, cold reconnect, or long chunk)."
                ),
                fix="Verify persistent WebSocket connection reuse and regional TTS endpoint proximity.",
                estimated_latency_ms=f"{int(worst_ms)} ms TTS TTFB",
            )
        ]


class TraceDoubleLLMToolRule(BaseTraceRule):
    """Detects turns executing 2+ sequential LLM calls due to tool/node transitions."""

    rule_id = "TRACE_DOUBLE_LLM_TOOL_TAX"
    category = Category.LLM
    default_severity = Severity.WARNING

    def evaluate(self, trace: CallTrace, source_path: str) -> list[Finding]:
        findings: list[Finding] = []
        for turn in trace.turns:
            if len(turn.llm_ttfb_ms_list) >= 2 and (turn.tool_calls or turn.node_transitions):
                tools = ", ".join(tc.name for tc in turn.tool_calls) or "node transition"
                total_llm_ttfb = int(sum(turn.llm_ttfb_ms_list))
                findings.append(
                    self.build_finding(
                        title=f"Double-LLM tool round-trip on Turn {turn.turn_number} ({tools})",
                        source_path=source_path,
                        trace=trace,
                        impact=(
                            f"Turn {turn.turn_number} waited for {len(turn.llm_ttfb_ms_list)} sequential "
                            f"LLM calls (combined TTFB {total_llm_ttfb} ms + full tool-call generation) "
                            "before speaking."
                        ),
                        fix=(
                            "Play a brief spoken acknowledgment/filler while running tools, defer "
                            "non-blocking state transitions, or combine setup nodes."
                        ),
                        estimated_latency_ms=f"+{int(turn.llm_ttfb_ms_list[0])} ms extra LLM call",
                    )
                )
        return findings


class TraceNoInterimTranscriptsRule(BaseTraceRule):
    """Flags calls with final transcriptions but zero interim transcripts recorded."""

    rule_id = "TRACE_NO_INTERIM_TRANSCRIPTS"
    category = Category.STT
    default_severity = Severity.INFO

    def evaluate(self, trace: CallTrace, source_path: str) -> list[Finding]:
        total_finals = sum(
            1
            for turn in trace.turns
            for tr in turn.user_transcriptions
            if tr.is_final
        )
        any_interims = any(turn.had_interim_transcript for turn in trace.turns)
        if total_finals == 0 or any_interims:
            return []

        return [
            self.build_finding(
                title="Zero interim STT transcripts observed in call trace",
                source_path=source_path,
                trace=trace,
                evidence_grade=EvidenceGrade.MEASURED_LIVE,
                impact=(
                    f"Observed {total_finals} final user transcription(s) and 0 interim partials; "
                    "either STT interim_results is off or trace logging drops partial frames."
                ),
                fix="Ensure `interim_results=True` on STT and log partial timing to debug endpointing.",
            )
        ]


class TraceLanguageMismatchRule(BaseTraceRule):
    """Detects STT language='unknown'/'auto' paired with an explicit TTS language."""

    rule_id = "TRACE_LANGUAGE_CASCADE_MISMATCH"
    category = Category.STT
    default_severity = Severity.WARNING

    def evaluate(self, trace: CallTrace, source_path: str) -> list[Finding]:
        stt = trace.services.get("stt")
        tts = trace.services.get("tts")
        if not stt or not tts:
            return []

        stt_lang = (stt.language or "").strip().lower()
        tts_lang = (tts.language or "").strip()
        if stt_lang in ("unknown", "auto", "multi") and tts_lang and tts_lang.lower() not in ("unknown", "auto"):
            return [
                self.build_finding(
                    title=f"STT language='{stt.language}' while TTS is pinned to '{tts_lang}'",
                    source_path=source_path,
                    trace=trace,
                    evidence_grade=EvidenceGrade.INFERRED_CONFIG,
                    impact=(
                        "Leaving STT on auto/unknown forces per-utterance language identification, "
                        "adding latency and risking script/accent misrecognition."
                    ),
                    fix=f"Pin STT `language='{tts_lang}'` (if callers only speak that language) to skip detection.",
                )
            ]
        return []


class TraceSTTBillingRatioRule(BaseTraceRule):
    """Detects high STT audio billing during bot playback / silence."""

    rule_id = "TRACE_STT_BILLED_OVER_SILENCE"
    category = Category.INFRA
    default_severity = Severity.WARNING

    def evaluate(self, trace: CallTrace, source_path: str) -> list[Finding]:
        if not trace.duration_secs or trace.duration_secs < 10 or trace.stt_billed_secs is None:
            return []

        ratio = trace.stt_billed_secs / trace.duration_secs
        total_bot_ms = sum(
            b.played_ms or 0.0
            for turn in trace.turns
            for b in turn.bot_speeches
        )
        bot_ratio = (total_bot_ms / 1000.0) / trace.duration_secs

        if ratio > 0.6 and bot_ratio > 0.25:
            return [
                self.build_finding(
                    title=f"STT billed {trace.stt_billed_secs:.1f}s of a {trace.duration_secs:.0f}s call ({int(ratio * 100)}%)",
                    source_path=source_path,
                    trace=trace,
                    impact=(
                        f"Bot playback occupied ~{total_bot_ms / 1000:.1f}s ({int(bot_ratio * 100)}%) of the call, "
                        "yet STT kept billing continuous audio during bot speech/silence."
                    ),
                    fix="Evaluate VAD-gated STT muting during bot playback (if barge-in policy permits) or per-utterance billing.",
                )
            ]
        return []


class TraceInterruptedBotSpeechRule(BaseTraceRule):
    """Flags interrupted/unplayed TTS turns indicating wasted synthesized audio."""

    rule_id = "TRACE_UNPLAYED_TTS_WASTE"
    category = Category.TTS
    default_severity = Severity.WARNING

    def evaluate(self, trace: CallTrace, source_path: str) -> list[Finding]:
        interrupted = [
            (t.turn_number, b)
            for t in trace.turns
            for b in t.bot_speeches
            if b.interrupted or (b.outcome and b.outcome not in ("played",))
        ]
        if not interrupted:
            return []

        return [
            self.build_finding(
                title=f"{len(interrupted)} bot speech turn(s) interrupted or partially unplayed",
                source_path=source_path,
                trace=trace,
                impact=(
                    "Eagerly synthesized TTS characters beyond the interruption point are still billed "
                    "by character-metered TTS providers."
                ),
                fix="Stream shorter chunks/clauses into TTS or enable TTS phrase pacing.",
            )
        ]


class TraceMissingCostInfoRule(BaseTraceRule):
    """Flags completed calls missing cost breakdown telemetry."""

    rule_id = "TRACE_MISSING_COST_TELEMETRY"
    category = Category.OBSERVABILITY
    default_severity = Severity.INFO

    def evaluate(self, trace: CallTrace, source_path: str) -> list[Finding]:
        if trace.cost_info_present or (trace.stt_billed_secs is None and trace.tts_billed_chars is None):
            return []
        return [
            self.build_finding(
                title="Usage metrics recorded without computed cost_info",
                source_path=source_path,
                trace=trace,
                evidence_grade=EvidenceGrade.INFERRED_CONFIG,
                impact="Per-call unit economics cannot be audited when cost_info is empty.",
                fix="Attach provider pricing rates to calculate per-call STT/LLM/TTS cost breakdown.",
            )
        ]


TRACE_RULES: tuple[BaseTraceRule, ...] = (
    TraceHighTurnLatencyRule(),
    TraceLLMSpikeRule(),
    TraceTTSSpikeRule(),
    TraceDoubleLLMToolRule(),
    TraceNoInterimTranscriptsRule(),
    TraceLanguageMismatchRule(),
    TraceSTTBillingRatioRule(),
    TraceInterruptedBotSpeechRule(),
    TraceMissingCostInfoRule(),
)
