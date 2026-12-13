"""Abstract base class for deterministic diagnostic rules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from voicedoctor.scanner.models import NormalizedProject
from voicedoctor.schema import Category, EvidenceGrade, Finding, Framework, Severity, SourceLocation


class DiagnosticRule(ABC):
    """Single-responsibility rule evaluating a NormalizedProject."""

    rule_id: str
    category: Category
    default_severity: Severity

    @abstractmethod
    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        """Return all findings triggered by this rule."""

    def build_finding(
        self,
        *,
        title: str,
        impact: str,
        fix: str,
        framework: Framework = Framework.GENERIC,
        location: SourceLocation | None = None,
        severity: Severity | None = None,
        estimated_latency_ms: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Finding:
        """Construct a Finding bound to this rule's ID, category, and evidence grade."""
        return Finding(
            rule_id=self.rule_id,
            title=title,
            severity=severity or self.default_severity,
            category=self.category,
            evidence_grade=EvidenceGrade.INFERRED_CONFIG,
            framework=framework,
            location=location,
            impact=impact,
            fix=fix,
            estimated_latency_ms=estimated_latency_ms,
            metadata=metadata or {},
        )
