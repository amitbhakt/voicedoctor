"""OOP reporters for Terminal HUD, Markdown, and JSON outputs."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from voicedoctor.hud.base import BaseReporter
from voicedoctor.schema import ScanReport, Severity

_SEVERITY_STYLE = {
    Severity.CRITICAL: ("bold red", "CRITICAL"),
    Severity.WARNING: ("bold yellow", "WARNING"),
    Severity.INFO: ("bold cyan", "INFO"),
}


class TerminalHudReporter(BaseReporter):
    """Renders a colorized Rich terminal HUD scorecard."""

    def __init__(self, console: Console | None = None) -> None:
        self._console = console or Console()

    @staticmethod
    def _score_color(score: int) -> str:
        if score >= 85:
            return "bold green"
        if score >= 60:
            return "bold yellow"
        return "bold red"

    def render(self, report: ScanReport) -> None:
        frameworks = ", ".join(f.value for f in report.frameworks_detected) or "none detected"
        providers = ", ".join(report.providers_detected) or "none detected"
        counts = report.summary_counts

        header = Text()
        header.append("Target: ", style="bold")
        header.append(f"{report.target_path}\n")
        header.append("Files scanned: ", style="bold")
        header.append(f"{report.files_scanned}   ")
        header.append("Frameworks: ", style="bold")
        header.append(f"{frameworks}   ")
        header.append("Providers: ", style="bold")
        header.append(f"{providers}\n")
        header.append("Health Score: ", style="bold")
        header.append(f"{report.score}/100", style=self._score_color(report.score))
        header.append(
            f"   (Critical: {counts.get('critical', 0)} | "
            f"Warning: {counts.get('warning', 0)} | "
            f"Info: {counts.get('info', 0)})"
        )

        self._console.print(
            Panel(header, title="[bold cyan]voicedoctor • Settings Health HUD[/bold cyan]", expand=False)
        )

        if not report.findings:
            self._console.print("\n[bold green]No configuration issues detected.[/bold green]")
            return

        self._console.print()
        for idx, finding in enumerate(report.findings, start=1):
            style, label = _SEVERITY_STYLE[finding.severity]
            area = finding.category.value.upper()
            loc = self.display_location(report, finding)

            body = Text()
            body.append(f"[{label}] ", style=style)
            body.append(f"{finding.title}\n", style="bold")
            body.append("Rule: ", style="dim")
            body.append(f"{finding.rule_id}", style="dim")
            body.append("  •  Area: ", style="dim")
            body.append(area, style="dim")
            body.append("  •  At: ", style="dim")
            body.append(f"{loc}\n", style="cyan")
            if finding.estimated_latency_ms:
                body.append("Est. impact: ", style="bold magenta")
                body.append(f"{finding.estimated_latency_ms}\n", style="magenta")
            body.append("Why: ", style="bold")
            body.append(f"{finding.impact}\n")
            body.append("Fix: ", style="bold green")
            body.append(finding.fix)

            self._console.print(Panel(body, title=f"#{idx}", title_align="left", border_style="dim"))


class MarkdownReporter(BaseReporter):
    """Formats a ScanReport as shareable Markdown."""

    def format(self, report: ScanReport) -> str:
        frameworks = ", ".join(f.value for f in report.frameworks_detected) or "none detected"
        providers = ", ".join(report.providers_detected) or "none detected"
        lines = [
            "# voicedoctor Settings Health Report",
            "",
            f"- **Target:** `{report.target_path}`",
            f"- **Files scanned:** {report.files_scanned}",
            f"- **Frameworks:** {frameworks}",
            f"- **Providers:** {providers}",
            f"- **Health Score:** **{report.score}/100**",
            "",
        ]

        if not report.findings:
            lines.append("No configuration issues detected.")
            return "\n".join(lines)

        lines.append("## Findings")
        lines.append("")
        for f in report.findings:
            loc = self.display_location(report, f)
            lat = f" ({f.estimated_latency_ms})" if f.estimated_latency_ms else ""
            lines.append(f"### [{f.severity.value.upper()}] {f.title}{lat}")
            lines.append(
                f"- **Rule:** `{f.rule_id}` | **Category:** `{f.category.value}` | **Location:** `{loc}`"
            )
            lines.append(f"- **Impact:** {f.impact}")
            lines.append(f"- **Fix:** {f.fix}")
            lines.append("")

        return "\n".join(lines)

    def render(self, report: ScanReport) -> None:
        print(self.format(report))


class JsonReporter(BaseReporter):
    """Formats a ScanReport as indented JSON."""

    def format(self, report: ScanReport) -> str:
        return report.model_dump_json(indent=2)

    def render(self, report: ScanReport) -> None:
        print(self.format(report))


def render_terminal_report(report: ScanReport, console: Console | None = None) -> None:
    """Convenience wrapper rendering a terminal HUD report."""
    TerminalHudReporter(console=console).render(report)


def render_markdown_report(report: ScanReport) -> str:
    """Convenience wrapper returning Markdown report string."""
    return MarkdownReporter().format(report)
