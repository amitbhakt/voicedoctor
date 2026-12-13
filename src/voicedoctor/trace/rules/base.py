"""Abstract base class for deterministic post-call trace rules (zero LLM usage)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from voicedoctor.schema import Category, EvidenceGrade, Finding, Severity, SourceLocation
from voicedoctor.trace.models import CallTrace


class BaseTraceRule(ABC):
    """Single-responsibility deterministic rule evaluating a CallTrace."""

    rule_id: str
    category: Category
    default_severity: Severity

    @abstractmethod
    def evaluate(self, trace: CallTrace, source_path: str) -> list[Finding]:
        """Return findings derived mathematically from `trace`."""

    def build_finding(
        self,
        *,
        title: str,
        impact: str,
        fix: str,
        source_path: str,
        trace: CallTrace,
        severity: Severity | None = None,
        evidence_grade: EvidenceGrade = EvidenceGrade.MEASURED_LIVE,
        estimated_latency_ms: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Finding:
        return Finding(
            rule_id=self.rule_id,
            title=title,
            severity=severity or self.default_severity,
            category=self.category,
            evidence_grade=evidence_grade,
            framework=trace.framework,
            location=SourceLocation(file=source_path, snippet=trace.call_id),
            impact=impact,
            fix=fix,
            estimated_latency_ms=estimated_latency_ms,
            metadata=metadata or {},
        )
