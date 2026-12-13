"""Human-friendly Terminal HUD and Markdown reporters for AnalyzeReport."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from voicedoctor.schema import AnalyzeReport, Finding, Severity, TurnSummary

_SEVERITY_STYLE = {
    Severity.CRITICAL: ("bold red", "CRITICAL"),
    Severity.WARNING: ("bold yellow", "WARNING"),
    Severity.INFO: ("bold cyan", "INFO"),
}

_COST_RULE_IDS = frozenset({"TRACE_STT_BILLED_OVER_SILENCE", "TRACE_UNPLAYED_TTS_WASTE"})


def _truncate(text: str | None, limit: int = 26) -> str:
    if not text:
        return "-"
    cleaned = " ".join(text.split())
    return cleaned if len(cleaned) <= limit else f"{cleaned[: limit - 1]}…"


def _turn_bottleneck_and_note(t: TurnSummary) -> tuple[str, str]:
    """Summarize which stage slowed down a turn and why, in plain English."""
    candidates: list[tuple[float, str]] = []
    if t.llm_ttfb_ms_list:
        llm_sum = sum(t.llm_ttfb_ms_list)
        label = (
            f"AI Brain x{len(t.llm_ttfb_ms_list)} ({int(llm_sum)}ms)"
            if len(t.llm_ttfb_ms_list) > 1
            else f"AI Brain ({int(llm_sum)}ms)"
        )
        candidates.append((llm_sum, label))
    if t.stt_ttfb_ms is not None:
        candidates.append((t.stt_ttfb_ms, f"Listening/STT ({int(t.stt_ttfb_ms)}ms)"))
    if t.tts_ttfb_ms is not None:
        candidates.append((t.tts_ttfb_ms, f"Voice/TTS ({int(t.tts_ttfb_ms)}ms)"))
    if t.tool_duration_ms > 0:
        candidates.append((t.tool_duration_ms, f"Tools ({int(t.tool_duration_ms)}ms)"))

    slowest = max(candidates, key=lambda x: x[0])[1] if candidates else "-"

    notes: list[str] = []
    if t.tool_calls:
        notes.append(f"Ran {', '.join(t.tool_calls)}")
    if t.bot_interrupted:
        notes.append("Interrupted")
    if t.user_to_bot_latency_ms is None and t.bot_played_ms:
        notes.append("Opening greeting")
    elif not notes:
        if t.user_to_bot_latency_ms is not None and t.user_to_bot_latency_ms >= 1800:
            notes.append("Noticeable pause")
        else:
            notes.append("Smooth")

    return slowest, " • ".join(notes)


class TraceTerminalHudReporter:
    """Renders a non-tech-friendly call summary (or raw engineering waterfall with `detailed=True`)."""

    def __init__(self, console: Console | None = None, *, detailed: bool = False) -> None:
        self._console = console or Console()
        self._detailed = detailed

    @staticmethod
    def _score_color(score: int) -> str:
        if score >= 85:
            return "bold green"
        if score >= 60:
            return "bold yellow"
        return "bold red"

    @staticmethod
    def _latency_verdict(p50_ms: float | None, max_ms: float | None) -> tuple[str, str]:
        if p50_ms is None:
            return ("", "dim")
        if p50_ms <= 1050 and (max_ms is None or max_ms < 1800):
            return ("FAST (<1s target)", "bold green")
        if p50_ms <= 1050 and max_ms is not None and max_ms >= 1800:
            return ("USUALLY FAST, WITH SPIKES", "bold yellow")
        if p50_ms <= 1500:
            return ("NOTICEABLE DELAY (target <1s)", "bold yellow")
        if p50_ms <= 3000:
            return ("SLOW (target <1s)", "bold yellow")
        return ("VERY SLOW (callers will hear dead air)", "bold red")

    def render(self, report: AnalyzeReport) -> None:
        providers = ", ".join(report.providers_detected) or "unknown"
        dur = f"{report.duration_secs:.0f}s" if report.duration_secs is not None else "-"
        p50 = f"{report.p50_turn_latency_ms / 1000:.2f}s" if report.p50_turn_latency_ms is not None else "-"
        peak = f"{report.max_turn_latency_ms / 1000:.2f}s" if report.max_turn_latency_ms is not None else "-"
        verdict_text, verdict_style = self._latency_verdict(report.p50_turn_latency_ms, report.max_turn_latency_ms)

        header = Text()
        header.append("Call: ", style="bold")
        header.append(f"{report.call_id or '-'}   ")
        header.append("Duration: ", style="bold")
        header.append(f"{dur}   ")
        header.append("Stack: ", style="bold")
        header.append(f"{providers}\n")

        header.append("Reply Speed: ", style="bold")
        header.append(f"typical {p50}, slowest {peak}")
        if verdict_text:
            header.append("  •  ")
            header.append(verdict_text, style=verdict_style)
        header.append("\n")

        header.append("Health Score: ", style="bold")
        header.append(f"{report.score}/100", style=self._score_color(report.score))

        if self._detailed:
            models = ", ".join(f"{k}={v}" for k, v in report.models_detected.items()) or "unknown"
            counts = report.summary_counts
            header.append(
                f"   (Critical: {counts.get('critical', 0)} | "
                f"Warning: {counts.get('warning', 0)} | "
                f"Info: {counts.get('info', 0)})\n"
            )
            header.append("Format: ", style="bold")
            header.append(f"{report.source_format} ({report.mode or '-'})   Models: {models}")
        elif report.stt_billed_secs is not None or report.tts_billed_chars is not None:
            header.append(
                f"   •   Billed: STT {report.stt_billed_secs or 0:.0f}s, TTS {report.tts_billed_chars or 0} chars",
                style="dim",
            )

        self._console.print(
            Panel(header, title="[bold cyan]voicedoctor • Call Trace HUD[/bold cyan]", expand=False)
        )

        if report.turns:
            if self._detailed:
                self._render_detailed_table(report)
            else:
                self._render_simple_table(report)

        if not report.findings:
            self._console.print("\n[bold green]This call sounded fast and had no cost leaks.[/bold green]")
            if not self._detailed:
                self._console.print("[dim]Tip: Pass --details for raw STT/LLM/TTS millisecond metrics.[/dim]")
            return

        if self._detailed:
            self._render_detailed_findings(report.findings)
        else:
            self._render_simple_findings(report.findings)

    def _render_simple_table(self, report: AnalyzeReport) -> None:
        table = Table(title="Call Timeline (Turn by Turn)", show_header=True, header_style="bold")
        table.add_column("#", justify="right", no_wrap=True)
        table.add_column("Caller Said", min_width=18, max_width=28)
        table.add_column("Reply Speed", justify="right", no_wrap=True)
        table.add_column("Slowest Part", min_width=16)
        table.add_column("What Happened")

        for t in report.turns:
            if t.user_to_bot_latency_ms is None:
                speed_txt = Text("-", style="dim")
            elif t.user_to_bot_latency_ms >= 1800:
                speed_txt = Text(f"{t.user_to_bot_latency_ms / 1000:.2f}s SLOW", style="bold red")
            elif t.user_to_bot_latency_ms >= 1100:
                speed_txt = Text(f"{t.user_to_bot_latency_ms / 1000:.2f}s", style="bold yellow")
            else:
                speed_txt = Text(f"{t.user_to_bot_latency_ms / 1000:.2f}s", style="bold green")

            slowest, note = _turn_bottleneck_and_note(t)
            table.add_row(
                str(t.turn_number),
                _truncate(t.user_text_preview, 26),
                speed_txt,
                slowest,
                note,
            )
        self._console.print()
        self._console.print(table)

    def _render_detailed_table(self, report: AnalyzeReport) -> None:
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
            llm_str = " + ".join(f"{int(v)}ms" for v in t.llm_ttfb_ms_list) if t.llm_ttfb_ms_list else "-"
            tool_str = f"{', '.join(t.tool_calls)} ({int(t.tool_duration_ms)}ms)" if t.tool_calls else "-"
            table.add_row(
                str(t.turn_number),
                t.user_text_preview or "-",
                f"{t.user_to_bot_latency_ms / 1000:.2f}s" if t.user_to_bot_latency_ms is not None else "-",
                f"{int(t.stt_ttfb_ms)}ms" if t.stt_ttfb_ms is not None else "-",
                llm_str,
                tool_str,
                f"{int(t.tts_ttfb_ms)}ms" if t.tts_ttfb_ms is not None else "-",
                f"{int(t.bot_played_ms)}ms" if t.bot_played_ms is not None else "-",
            )
        self._console.print(table)

    def _render_simple_findings(self, findings: list[Finding]) -> None:
        speed_items = [f for f in findings if f.rule_id not in _COST_RULE_IDS]
        cost_items = [f for f in findings if f.rule_id in _COST_RULE_IDS]

        if speed_items:
            self._console.print("\n[bold]Why Replies Felt Slow (Speed Fixes)[/bold]")
            for idx, f in enumerate(speed_items, start=1):
                style, label = _SEVERITY_STYLE[f.severity]
                line = Text(f"  {idx}. ")
                line.append(f"[{label}] ", style=style)
                line.append(f.title, style="bold")
                self._console.print(line)
                self._console.print(f"     {f.impact}", style="dim")
                self._console.print(f"     [bold green]→ Fix:[/bold green] {f.fix}\n")

        if cost_items:
            self._console.print("[bold]Extra Cost Leaks[/bold]")
            for idx, f in enumerate(cost_items, start=1):
                line = Text(f"  {idx}. ")
                line.append(f.title, style="bold yellow")
                self._console.print(line)
                self._console.print(f"     {f.impact}", style="dim")
                self._console.print(f"     [bold green]→ Fix:[/bold green] {f.fix}\n")

        self._console.print(
            "[dim]Tip: Pass --details for raw STT/LLM/TTS millisecond breakdowns and rule IDs.[/dim]"
        )

    def _render_detailed_findings(self, findings: list[Finding]) -> None:
        self._console.print()
        for idx, finding in enumerate(findings, start=1):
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
