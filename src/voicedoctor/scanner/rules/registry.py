"""RuleRegistry and HealthGrader classes for evaluating diagnostic rules."""

from __future__ import annotations

from voicedoctor.scanner.models import NormalizedProject
from voicedoctor.scanner.rules.audio_infra_rules import AUDIO_INFRA_RULES
from voicedoctor.scanner.rules.base import DiagnosticRule
from voicedoctor.scanner.rules.cascade_rules import CASCADE_RULES
from voicedoctor.scanner.rules.llm_rules import LLM_RULES
from voicedoctor.scanner.rules.stt_rules import STT_RULES
from voicedoctor.scanner.rules.tts_rules import TTS_RULES
from voicedoctor.scanner.rules.turn_vad_rules import TURN_VAD_RULES
from voicedoctor.schema import Finding, Severity

DEFAULT_RULES: tuple[DiagnosticRule, ...] = (
    *STT_RULES,
    *TTS_RULES,
    *TURN_VAD_RULES,
    *LLM_RULES,
    *AUDIO_INFRA_RULES,
    *CASCADE_RULES,
)

_SEVERITY_ORDER = {
    Severity.CRITICAL: 0,
    Severity.WARNING: 1,
    Severity.INFO: 2,
}


class RuleRegistry:
    """Composable registry of DiagnosticRule instances."""

    def __init__(
        self,
        rules: tuple[DiagnosticRule, ...] | list[DiagnosticRule] = DEFAULT_RULES,
        disabled_rule_ids: set[str] | frozenset[str] | None = None,
    ) -> None:
        self._disabled = frozenset(disabled_rule_ids or ())
        self._rules: list[DiagnosticRule] = [
            r for r in rules if r.rule_id not in self._disabled
        ]

    @property
    def rules(self) -> tuple[DiagnosticRule, ...]:
        return tuple(self._rules)

    def register(self, rule: DiagnosticRule) -> None:
        if rule.rule_id not in self._disabled:
            self._rules.append(rule)

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        findings: list[Finding] = []
        for rule in self._rules:
            findings.extend(rule.evaluate(project))

        findings.sort(
            key=lambda f: (
                _SEVERITY_ORDER[f.severity],
                f.location.file if f.location else "",
                f.location.line or 0 if f.location else 0,
                f.rule_id,
            )
        )
        return findings


class HealthGrader:
    """Calculates a 0-100 configuration health score from Findings."""

    DEFAULT_PENALTIES: dict[Severity, int] = {
        Severity.CRITICAL: 18,
        Severity.WARNING: 8,
        Severity.INFO: 2,
    }

    def __init__(self, penalties: dict[Severity, int] | None = None) -> None:
        self._penalties = penalties or dict(self.DEFAULT_PENALTIES)

    def score(self, findings: list[Finding]) -> int:
        penalty = sum(self._penalties[f.severity] for f in findings)
        return max(0, 100 - penalty)


def evaluate_all_rules(project: NormalizedProject) -> list[Finding]:
    """Convenience wrapper evaluating all default rules."""
    return RuleRegistry().evaluate(project)


def compute_score(findings: list[Finding]) -> int:
    """Convenience wrapper computing a 0-100 health score."""
    return HealthGrader().score(findings)
