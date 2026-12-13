"""LLM configuration diagnostic rules."""

from __future__ import annotations

from voicedoctor.scanner.models import NormalizedProject
from voicedoctor.scanner.rules.base import DiagnosticRule
from voicedoctor.schema import Category, Finding, Severity


class LLMStreamingDisabledRule(DiagnosticRule):
    """Flags LLMs with token streaming explicitly disabled."""

    rule_id = "LLM_STREAMING_DISABLED"
    category = Category.LLM
    default_severity = Severity.CRITICAL

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title=f"LLM token streaming disabled ({llm.class_name})",
                framework=llm.framework,
                location=llm.location,
                impact="TTS cannot synthesize a single word until the entire LLM response finishes.",
                fix="Set `stream=True` so tokens flow immediately into sentence chunking and TTS.",
                estimated_latency_ms="+500 to +2000 ms",
            )
            for llm in project.llm_configs
            if llm.stream is False
        ]


class HighReasoningEffortRule(DiagnosticRule):
    """Flags medium/high reasoning_effort in real-time voice pipelines."""

    rule_id = "LLM_HIGH_REASONING_IN_VOICE"
    category = Category.LLM
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title=f"Heavy reasoning effort ('{llm.reasoning_effort}') in real-time voice",
                framework=llm.framework,
                location=llm.location,
                impact="Hidden chain-of-thought tokens delay time-to-first-spoken-token dramatically.",
                fix="Use `reasoning_effort='minimal'` or `'low'` (or a non-reasoning flash model) for voice turns.",
                estimated_latency_ms="+500 to +2500 ms",
            )
            for llm in project.llm_configs
            if llm.reasoning_effort and llm.reasoning_effort.lower() in ("medium", "high")
        ]


class HighThinkingBudgetRule(DiagnosticRule):
    """Flags large thinking_budget values (>1024) in voice pipelines."""

    rule_id = "LLM_HIGH_THINKING_BUDGET"
    category = Category.LLM
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title=f"Large thinking_budget ({llm.thinking_budget}) in voice pipeline",
                framework=llm.framework,
                location=llm.location,
                impact="High thinking budget stalls first audio byte on every conversational turn.",
                fix="Set `thinking_budget=0` (or <=512) for real-time voice responses.",
                estimated_latency_ms="+400 to +2000 ms",
            )
            for llm in project.llm_configs
            if llm.thinking_budget is not None and llm.thinking_budget > 1024
        ]


LLM_RULES: tuple[DiagnosticRule, ...] = (
    LLMStreamingDisabledRule(),
    HighReasoningEffortRule(),
    HighThinkingBudgetRule(),
)
