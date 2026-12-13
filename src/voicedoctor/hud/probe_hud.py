"""Rich Terminal HUD and Markdown reporters for Phase 2 `ProbeReport`."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from voicedoctor.schema import EndpointProbeResult, ProbeReport, Severity

_SEVERITY_STYLE = {
    Severity.CRITICAL: ("bold red", "CRITICAL"),
    Severity.WARNING: ("bold yellow", "WARNING"),
    Severity.INFO: ("bold cyan", "INFO"),
}


def _fmt_ms(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val:.1f} ms" if val < 10.0 else f"{val:.0f} ms"


def _rtt_style(ms: float | None) -> str:
    if ms is None:
        return "dim"
    if ms >= 220.0:
        return "bold red"
    if ms >= 120.0:
        return "bold yellow"
    return "bold green"


class ProbeTerminalHudReporter:
    """Renders a colorized Rich terminal HUD for `ProbeReport`."""

    def __init__(self, console: Console | None = None) -> None:
        self._console = console or Console()

    @staticmethod
    def _score_color(score: int) -> str:
        if score >= 85:
            return "bold green"
        if score >= 60:
            return "bold yellow"
        return "bold red"

    def render(self, report: ProbeReport) -> None:
        counts = report.summary_counts
        header = Text()
        if report.target_path:
            header.append("Target: ", style="bold")
            header.append(f"{report.target_path}   ")
        header.append("Samples/endpoint: ", style="bold")
        header.append(f"{report.samples_per_endpoint}   ")
        header.append("Endpoints: ", style="bold")
        header.append(f"{len(report.endpoints)}\n")

        if report.cascade_warm_rtt_ms is not None:
            header.append("Cascade Wire RTT (STT+LLM+TTS): ", style="bold")
            header.append(
                f"{report.cascade_warm_rtt_ms:.0f} ms warm",
                style="bold yellow" if report.cascade_warm_rtt_ms >= 180.0 else "bold green",
            )
            if report.cascade_cold_setup_ms is not None:
                header.append(f"  /  {report.cascade_cold_setup_ms:.0f} ms cold setup", style="dim")
            header.append("\n")

        header.append("Network Health Score: ", style="bold")
        header.append(f"{report.score}/100", style=self._score_color(report.score))
        header.append(
            f"   (Critical: {counts.get('critical', 0)} | "
            f"Warning: {counts.get('warning', 0)} | "
            f"Info: {counts.get('info', 0)})"
        )

        self._console.print(
            Panel(header, title="[bold cyan]voicedoctor • Live Network RTT Probe HUD[/bold cyan]", expand=False)
        )

        if report.endpoints:
            table = Table(title="Endpoint Handshake & Steady-State RTT Breakdown", show_header=True)
            table.add_column("Role", style="bold", no_wrap=True)
            table.add_column("Provider / Host", min_width=18)
            table.add_column("DNS", justify="right", no_wrap=True)
            table.add_column("TCP", justify="right", no_wrap=True)
            table.add_column("TLS", justify="right", no_wrap=True)
            table.add_column("WS/HTTP", justify="right", no_wrap=True)
            table.add_column("Cold", justify="right", no_wrap=True)
            table.add_column("Warm p50 / p95", justify="right", no_wrap=True)
            table.add_column("Jitter", justify="right", no_wrap=True)

            for ep in report.endpoints:
                host_line = ep.host if not ep.edge_hint else f"{ep.host} ({ep.edge_hint})"
                target_label = f"[bold]{ep.provider}[/bold]\n[dim]{host_line}[/dim]"
                if not ep.reachable:
                    table.add_row(
                        ep.role.upper(),
                        target_label,
                        _fmt_ms(ep.dns_ms),
                        "[bold red]FAIL[/bold red]",
                        "-",
                        "-",
                        "-",
                        f"[red]{(ep.error or 'unreachable')[:28]}[/red]",
                        "-",
                    )
                    continue

                warm_cell = Text()
                warm_cell.append(_fmt_ms(ep.warm_p50_ms), style=_rtt_style(ep.warm_p50_ms))
                warm_cell.append(" / ", style="dim")
                warm_cell.append(_fmt_ms(ep.warm_p95_ms))

                table.add_row(
                    ep.role.upper(),
                    target_label,
                    _fmt_ms(ep.dns_ms),
                    _fmt_ms(ep.tcp_ms),
                    _fmt_ms(ep.tls_ms),
                    _fmt_ms(ep.handshake_ms),
                    _fmt_ms(ep.cold_total_ms),
                    warm_cell,
                    _fmt_ms(ep.jitter_ms),
                )

            self._console.print()
            self._console.print(table)

        if not report.findings:
            self._console.print("\n[bold green]Network RTT & handshakes look healthy across all probed endpoints.[/bold green]")
            return

        self._console.print()
        for idx, finding in enumerate(report.findings, start=1):
            style, label = _SEVERITY_STYLE[finding.severity]
            body = Text()
            body.append(f"[{label}] ", style=style)
            body.append(f"{finding.title}\n", style="bold")
            body.append("Rule: ", style="dim")
            body.append(f"{finding.rule_id}", style="dim")
            if finding.location:
                body.append("  •  Endpoint: ", style="dim")
                body.append(finding.location.display(), style="cyan")
            body.append("\n")
            if finding.estimated_latency_ms:
                body.append("Measured impact: ", style="bold magenta")
                body.append(f"{finding.estimated_latency_ms}\n", style="magenta")
            body.append("Impact: ", style="bold")
            body.append(f"{finding.impact}\n")
            body.append("Fix: ", style="bold green")
            body.append(finding.fix)
            self._console.print(Panel(body, title=f"Finding #{idx}", border_style="dim"))


class ProbeMarkdownReporter:
    """Formats a `ProbeReport` as Markdown."""

    def format(self, report: ProbeReport) -> str:
        lines: list[str] = [
            f"# voicedoctor Live Network Probe Report (`{report.tool_version}`)",
            "",
            f"- **Score:** {report.score}/100",
            f"- **Endpoints probed:** {len(report.endpoints)} ({report.samples_per_endpoint} samples each)",
        ]
        if report.target_path:
            lines.append(f"- **Target project:** `{report.target_path}`")
        if report.cascade_warm_rtt_ms is not None:
            lines.append(f"- **Cascade wire RTT (STT+LLM+TTS):** {report.cascade_warm_rtt_ms:.0f} ms warm")
        lines.append("")
        lines.append("| Role | Provider | Host | DNS | TCP | TLS | Handshake | Cold Total | Warm p50 | Warm p95 |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for ep in report.endpoints:
            lines.append(
                f"| {ep.role.upper()} | {ep.provider} | `{ep.host}` | "
                f"{_fmt_ms(ep.dns_ms)} | {_fmt_ms(ep.tcp_ms)} | {_fmt_ms(ep.tls_ms)} | "
                f"{_fmt_ms(ep.handshake_ms)} | {_fmt_ms(ep.cold_total_ms)} | "
                f"{_fmt_ms(ep.warm_p50_ms)} | {_fmt_ms(ep.warm_p95_ms)} |"
            )
        lines.append("")
        if not report.findings:
            lines.append("No network latency bottlenecks detected.")
        else:
            for f in report.findings:
                lines.append(f"### [{f.severity.value.upper()}] {f.title} (`{f.rule_id}`)")
                lines.append(f"- **Impact:** {f.impact}")
                lines.append(f"- **Fix:** {f.fix}")
                lines.append("")
        return "\n".join(lines)
