"""Terminal HUD, Markdown, and JSON reporters for AnalyzeReport."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from voicedoctor.schema import AnalyzeReport, Severity

_SEVERITY_STYLE = {
    Severity.CRITICAL: ("bold red", "CRITICAL"),
    Severity.WARNING: ("bold yellow", "WARNING"),
    Severity.INFO: ("bold cyan", "INFO"),
}


class TraceTerminalHudReporter:
    """Renders a turn-by-turn call latency waterfall and findings HUD."""

    def __init__(self, console: Console | None = None) -> None:
        self._console = console or Console()

    @staticmethod
    def _score_color(score: int) -> str:
        if score >= 85:
            return "bold green"
        if score >= 60:
            return "bold yellow"
        return "bold red"

    @staticmethod
    def _latency_verdict(p50_ms: float | None) -> tuple[str, str]:
        if p50_ms is None:
            return ("", "dim")
        if p50_ms <= 900:
            return ("FAST (<1s target)", "bold green")
        if p50_ms <= 1500:
            return ("NOTICEABLE DELAY (target <1s)", "bold yellow")
        if p50_ms <= 3000:
            return ("SLOW (target <1s)", "bold yellow")
        return ("VERY SLOW (callers will notice dead air)", "bold red")

    def render(self, report: AnalyzeReport) -> None:
        providers = ", ".join(report.providers_detected) or "unknown"
        models = ", ".join(f"{k}={v}" for k, v in report.models_detected.items()) or "unknown"
        dur = f"{report.duration_secs:.0f}s" if report.duration_secs is not None else "-"
        p50 = f"{report.p50_turn_latency_ms / 1000:.2f}s ({int(report.p50_turn_latency_ms)}ms)" if report.p50_turn_latency_ms is not None else "-"
        peak = f"{report.max_turn_latency_ms / 1000:.2f}s ({int(report.max_turn_latency_ms)}ms)" if report.max_turn_latency_ms is not None else "-"
        verdict_text, verdict_style = self._latency_verdict(report.p50_turn_latency_ms)
        counts = report.summary_counts

        header = Text()
        header.append("Call: ", style="bold")
        header.append(f"{report.call_id or '-'}   ")
        header.append("Format: ", style="bold")
        header.append(f"{report.source_format}   ")
        header.append("Mode: ", style="bold")
        header.append(f"{report.mode or '-'}   ")
        header.append("Duration: ", style="bold")
        header.append(f"{dur}\n")
        header.append("Providers: ", style="bold")
        header.append(f"{providers}   ")
        header.append("Models: ", style="bold")
        header.append(f"{models}\n")
        header.append("Reply Speed: ", style="bold")
        header.append(f"typical={p50}, slowest={peak}")
        if verdict_text:
            header.append("  •  ")
            header.append(verdict_text, style=verdict_style)
        header.append("\n")
        if report.stt_billed_secs is not None or report.tts_billed_chars is not None:
            header.append("Usage: ", style="bold")
            header.append(
                f"STT={report.stt_billed_secs or 0:.1f}s, TTS={report.tts_billed_chars or 0} chars\n"
            )
        header.append("Health Score: ", style="bold")
        header.append(f"{report.score}/100", style=self._score_color(report.score))
        header.append(
            f"   (Critical: {counts.get('critical', 0)} | "
            f"Warning: {counts.get('warning', 0)} | "
            f"Info: {counts.get('info', 0)})"
        )

        self._console.print(
            Panel(header, title="[bold cyan]voicedoctor • Call Trace HUD[/bold cyan]", expand=False)
        )

        if report.turns:
            table = Table(title="Turn-by-Turn Waterfall", show_header=True, header_style="bold")
            table.add_column("Turn", justify="right", no_wrap=True)
            table.add_column("User Utterance", max_width=28)
            table.add_column("Total Lat.", justify="right", no_wrap=True)
            table.add_column("STT TTFB", justify="right", no_wrap=True)
            table.add_column("LLM TTFB(s)", justify="right")
            table.add_column("Tools", justify="right")
            table.add_column("TTS TTFB", justify="right", no_wrap=True)
            table.add_column("Bot Played", justify="right", no_wrap=True)

            for t in report.turns:
                llm_str = (
                    " + ".join(f"{int(v)}ms" for v in t.llm_ttfb_ms_list)
                    if t.llm_ttfb_ms_list
                    else "-"
                )
                tool_str = (
                    f"{', '.join(t.tool_calls)} ({int(t.tool_duration_ms)}ms)"
                    if t.tool_calls
                    else "-"
                )
                table.add_row(
                    str(t.turn_number),
                    t.user_text_preview or "-",
                    f"{t.user_to_bot_latency_ms / 1000:.2f}s"
                    if t.user_to_bot_latency_ms is not None
                    else "-",
                    f"{int(t.stt_ttfb_ms)}ms" if t.stt_ttfb_ms is not None else "-",
                    llm_str,
                    tool_str,
                    f"{int(t.tts_ttfb_ms)}ms" if t.tts_ttfb_ms is not None else "-",
                    f"{int(t.bot_played_ms)}ms" if t.bot_played_ms is not None else "-",
                )
            self._console.print(table)

        if not report.findings:
            self._console.print("\n[bold green]No latency or cost issues detected in call trace.[/bold green]")
            return

        self._console.print()
        for idx, finding in enumerate(report.findings, start=1):
            style, label = _SEVERITY_STYLE[finding.severity]
            body = Text()
            body.append(f"[{label}] ", style=style)
            body.append(f"{finding.title}\n", style="bold")
            body.append("Rule: ", style="dim")
            body.append(f"{finding.rule_id}  •  Evidence: {finding.evidence_grade.value}\n", style="dim")
            if finding.estimated_latency_ms:
                body.append("Measured/Est.: ", style="bold magenta")
                body.append(f"{finding.estimated_latency_ms}\n", style="magenta")
            body.append("Why: ", style="bold")
            body.append(f"{finding.impact}\n")
            body.append("Fix: ", style="bold green")
            body.append(finding.fix)
            self._console.print(Panel(body, title=f"#{idx}", title_align="left", border_style="dim"))


class TraceMarkdownReporter:
    """Formats AnalyzeReport as shareable Markdown."""

    def format(self, report: AnalyzeReport) -> str:
        lines = [
            f"# voicedoctor Call Trace Report ({report.call_id or 'call'})",
            "",
            f"- **Format:** `{report.source_format}` | **Mode:** `{report.mode or '-'}` | **Duration:** {report.duration_secs or '-'}s",
            f"- **Health Score:** **{report.score}/100**",
            f"- **Turn Latency:** p50={report.p50_turn_latency_ms or '-'} ms, max={report.max_turn_latency_ms or '-'} ms",
            "",
        ]
        if report.turns:
            lines.append("## Turns")
            lines.append("| Turn | Total Latency | STT TTFB | LLM TTFB(s) | TTS TTFB | Tools |")
            lines.append("|---:|---:|---:|---:|---:|---|")
            for t in report.turns:
                tot = f"{int(t.user_to_bot_latency_ms)} ms" if t.user_to_bot_latency_ms is not None else "-"
                stt = f"{int(t.stt_ttfb_ms)} ms" if t.stt_ttfb_ms is not None else "-"
                llm = " + ".join(f"{int(v)} ms" for v in t.llm_ttfb_ms_list) or "-"
                tts = f"{int(t.tts_ttfb_ms)} ms" if t.tts_ttfb_ms is not None else "-"
                tools = ", ".join(t.tool_calls) or "-"
                lines.append(f"| {t.turn_number} | {tot} | {stt} | {llm} | {tts} | {tools} |")
            lines.append("")

        if report.findings:
            lines.append("## Findings")
            lines.append("")
            for f in report.findings:
                lines.append(f"### [{f.severity.value.upper()}] {f.title}")
                lines.append(f"- **Rule:** `{f.rule_id}` | **Evidence:** `{f.evidence_grade.value}`")
                lines.append(f"- **Why:** {f.impact}")
                lines.append(f"- **Fix:** {f.fix}")
                lines.append("")
        return "\n".join(lines)
