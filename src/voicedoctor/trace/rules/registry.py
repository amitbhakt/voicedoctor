"""TraceRuleRegistry composing deterministic trace diagnostic rules."""

from __future__ import annotations

from voicedoctor.schema import Finding, Severity
from voicedoctor.trace.models import CallTrace
from voicedoctor.trace.rules.base import BaseTraceRule
from voicedoctor.trace.rules.trace_rules import TRACE_RULES

_SEVERITY_ORDER = {
    Severity.CRITICAL: 0,
    Severity.WARNING: 1,
    Severity.INFO: 2,
}


class TraceRuleRegistry:
    """Evaluates deterministic trace rules over a CallTrace (zero LLM calls)."""

    def __init__(
        self,
        rules: tuple[BaseTraceRule, ...] | list[BaseTraceRule] = TRACE_RULES,
        disabled_rule_ids: set[str] | frozenset[str] | None = None,
    ) -> None:
        disabled = frozenset(disabled_rule_ids or ())
        self._rules = [r for r in rules if r.rule_id not in disabled]

    @property
    def rules(self) -> tuple[BaseTraceRule, ...]:
        return tuple(self._rules)

    def evaluate(self, trace: CallTrace, source_path: str) -> list[Finding]:
        findings: list[Finding] = []
        for rule in self._rules:
            findings.extend(rule.evaluate(trace, source_path))
        findings.sort(key=lambda f: (_SEVERITY_ORDER[f.severity], f.rule_id))
        return findings
