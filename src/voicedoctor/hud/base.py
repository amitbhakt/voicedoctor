"""Abstract base class for ScanReport HUD/output reporters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from voicedoctor.schema import Finding, ScanReport


class BaseReporter(ABC):
    """Base reporter contract for formatting and displaying ScanReports."""

    @abstractmethod
    def render(self, report: ScanReport) -> None:
        """Emit the formatted report."""

    @staticmethod
    def display_location(report: ScanReport, finding: Finding) -> str:
        if not finding.location:
            return "-"
        target = Path(report.target_path)
        loc_path = Path(finding.location.file)
        try:
            rel = loc_path.relative_to(target if target.is_dir() else target.parent)
            path_str = str(rel)
        except ValueError:
            path_str = finding.location.file
        if finding.location.line is not None:
            return f"{path_str}:{finding.location.line}"
        return path_str
