"""Human-friendly Terminal HUD and Markdown reporters for Phase 2 `ProbeReport`."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from voicedoctor.schema import EndpointProbeResult, Finding, ProbeReport, Severity

_SEVERITY_STYLE = {
    Severity.CRITICAL: ("bold red", "CRITICAL"),
    Severity.WARNING: ("bold yellow", "WARNING"),
    Severity.INFO: ("bold cyan", "INFO"),
}

_ROLE_HUMAN = {
    "stt": "Listening (STT)",
    "llm": "AI Brain (LLM)",
    "tts": "Voice (TTS)",
    "transport": "Voice Server",
    "custom": "Endpoint",
}


def _fmt_ms(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val:.1f}ms" if val < 10.0 else f"{val:.0f}ms"


def _speed_badge(ep: EndpointProbeResult) -> tuple[str, str]:
    if not ep.reachable:
        return "UNREACHABLE", "bold red"
    ms = ep.warm_p50_ms or 0.0
    if ms >= 200.0:
        return "SLOW / FAR", "bold red"
    if ms >= 100.0:
        return "FAR", "bold yellow"
    return "FAST", "bold green"


def _location_text(ep: EndpointProbeResult) -> str:
    loc = ep.region_label or ep.host
    if ep.edge_hint and ep.edge_hint not in loc:
        if ep.region_label:
            return f"{ep.host} • {ep.region_label}"
        return f"{ep.host} ({ep.edge_hint})"
    if ep.region_label:
        return f"{ep.host} • {ep.region_label}"
    return ep.host


class ProbeTerminalHudReporter:
    """Renders a clean, non-tech-friendly network & region hop HUD (with `--details` option)."""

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
    def _verdict(report: ProbeReport) -> tuple[str, str]:
        if any(not ep.reachable for ep in report.endpoints):
            return ("CONNECTION ISSUE", "bold red")
        if report.topology_mode == "managed_cloud":
            if any("different continents" in f.title for f in report.findings):
                return ("AI STACK ACROSS CONTINENTS", "bold red")
            if report.score >= 85:
                return ("FAST & CLOSE", "bold green")
            return ("SERVER FAR FROM YOUR LOCATION", "bold yellow")
        if report.score >= 85:
            return ("FAST & CLOSE", "bold green")
        if report.score >= 60:
            return ("USABLE (SOME FAR SERVERS)", "bold yellow")
        return ("SLOW (SERVERS FAR AWAY)", "bold red")

    def render(self, report: ProbeReport) -> None:
        verdict_label, verdict_style = self._verdict(report)
        from_place = report.origin_label or report.target_path or "this machine"

        header = Text()
        header.append("From:    ", style="bold")
        header.append(f"{from_place}\n")
        if report.topology_mode == "managed_cloud" and report.server_location:
            header.append("Server:  ", style="bold")
            header.append(f"{report.server_location}  ")
            header.append("(managed cloud worker)\n", style="dim")
        header.append("Verdict: ", style="bold")
        header.append(verdict_label, style=verdict_style)
        header.append("  •  Score: ", style="dim")
        header.append(f"{report.score}/100\n", style=self._score_color(report.score))

        if report.topology_mode == "managed_cloud" and report.server_location:
            header.append("Note:    ", style="bold")
            header.append(
                f"Your callers in {from_place} hit this server in {report.server_location}; "
                "AI calls (STT/LLM/TTS) run from inside that cloud.",
                style="dim",
            )
        elif report.cascade_warm_rtt_ms is not None:
            header.append("Transit: ", style="bold")
            header.append(
                f"~{report.cascade_warm_rtt_ms:.0f} ms network delay per reply",
                style="bold yellow" if report.cascade_warm_rtt_ms >= 180.0 else "green",
            )
            slowest = max(
                (ep for ep in report.endpoints if ep.reachable and ep.warm_p50_ms is not None),
                key=lambda e: e.warm_p50_ms or 0.0,
                default=None,
            )
            if slowest is not None and (slowest.warm_p50_ms or 0.0) >= 100.0:
                header.append(
                    f"  (slowest: {slowest.provider} at {slowest.warm_p50_ms:.0f}ms)",
                    style="dim",
                )

        self._console.print(
            Panel(header, title="[bold cyan]voicedoctor • Live Network RTT Probe HUD[/bold cyan]", expand=False)
        )

        if report.endpoints:
            if self._detailed:
                self._render_detailed_table(report.endpoints)
            else:
                self._render_simple_hop_map(report)

        self._render_recommendations(report)

    def _render_simple_hop_map(self, report: ProbeReport) -> None:
        if report.topology_mode == "managed_cloud":
            self._render_managed_cloud_map(report)
            return

        self._console.print("\n[bold]Where Your Voice Data Travels[/bold]")
        for ep in report.endpoints:
            role_txt = _ROLE_HUMAN.get(ep.role, ep.role.title())
            badge_txt, badge_style = _speed_badge(ep)
            loc_str = _location_text(ep)

            line = Text("  ● ")
            line.append(f"{role_txt:<18}", style="bold")
            line.append(f"{ep.provider:<12}", style="cyan")
            if not ep.reachable:
                line.append("FAILED   ", style="bold red")
                line.append(f"{ep.host} ({ep.error or 'unreachable'})", style="red")
                self._console.print(line)
                continue

            line.append(f"{_fmt_ms(ep.warm_p50_ms):>7}  ", style=badge_style)
            line.append(f"{badge_txt:<12}", style=badge_style)
            line.append(f" {loc_str}", style="dim")

            if (
                report.origin_continent_code
                and ep.continent_code
                and ep.continent_code != report.origin_continent_code
                and (ep.warm_p50_ms or 0.0) >= 80.0
            ):
                line.append("  ⚠ cross-continent", style="yellow")
            elif ep.reconnect_tax_ms and ep.reconnect_tax_ms >= 250.0:
                line.append(f"  (+{ep.reconnect_tax_ms:.0f}ms 1st-turn setup)", style="yellow")
            self._console.print(line)

    def _render_managed_cloud_map(self, report: ProbeReport) -> None:
        server_eps = [ep for ep in report.endpoints if ep.role in ("transport", "custom")]
        ai_eps = [ep for ep in report.endpoints if ep.role in ("stt", "llm", "tts")]
        origin_place = report.origin_label or "your location"

        for ep in server_eps:
            srv_loc = ep.region_label or ep.host
            if not ep.reachable:
                self._console.print(
                    f"\n[bold]Leg 1 • {origin_place} ── [red]UNREACHABLE[/red] ──► {ep.provider} Server ({ep.host})[/bold]"
                )
            else:
                rtt = _fmt_ms(ep.warm_p50_ms)
                badge_style = _speed_badge(ep)[1]
                tag = " (far)" if (ep.warm_p50_ms or 0.0) >= 120.0 else " (fast)"
                self._console.print(
                    f"\n[bold]Leg 1 • Callers ({origin_place}) ── [{badge_style}]{rtt}{tag}[/{badge_style}] ──► "
                    f"{ep.provider.title()} Server ({srv_loc})[/bold]"
                )

        if not ai_eps:
            return

        srv_label = report.server_location or "Managed Server"
        self._console.print(f"\n[bold]Leg 2 • {srv_label} ──► AI Providers[/bold]")
        for ep in ai_eps:
            role_txt = _ROLE_HUMAN.get(ep.role, ep.role.title())
            line = Text("  ")
            if not ep.reachable:
                line.append("✗ ", style="bold red")
                line.append(f"{role_txt:<17} {ep.provider:<12} ", style="bold")
                line.append(f"Unreachable ({ep.host})", style="red")
            elif ep.cloud_provider and "Edge" in ep.cloud_provider:
                line.append("✓ ", style="green")
                line.append(f"{role_txt:<17} {ep.provider:<12} ", style="bold")
                line.append(f"Global edge ({ep.cloud_provider})", style="dim")
            elif (
                report.server_continent_code
                and ep.continent_code
                and ep.continent_code == report.server_continent_code
            ):
                line.append("✓ ", style="bold green")
                line.append(f"{role_txt:<17} {ep.provider:<12} ", style="bold")
                line.append(f"Same region as Server  ({ep.region_label or ep.host})", style="green")
            elif (
                report.server_continent_code
                and ep.continent_code
                and ep.continent_code != report.server_continent_code
            ):
                line.append("✗ ", style="bold red")
                line.append(f"{role_txt:<17} {ep.provider:<12} ", style="bold")
                line.append(f"Cross-continent ({ep.region_label or ep.host})", style="bold red")
            else:
                line.append("• ", style="dim")
                line.append(f"{role_txt:<17} {ep.provider:<12} ", style="bold")
                line.append(f"{ep.region_label or ep.host}", style="dim")
            self._console.print(line)

    def _render_detailed_table(self, endpoints: list[EndpointProbeResult]) -> None:
        table = Table(title="Endpoint Handshake & Steady-State RTT Breakdown", show_header=True)
        table.add_column("Role", style="bold")
        table.add_column("Provider / Host", min_width=18)
        table.add_column("DNS", justify="right")
        table.add_column("TCP", justify="right")
        table.add_column("TLS", justify="right")
        table.add_column("WS/HTTP", justify="right")
        table.add_column("Cold", justify="right")
        table.add_column("Warm p50/p95", justify="right")
        table.add_column("Jitter", justify="right")

        for ep in endpoints:
            loc_bits = [b for b in (ep.region_label, ep.edge_hint) if b]
            sub = f"{ep.host}" + (f" ({', '.join(loc_bits)})" if loc_bits else "")
            target_label = f"[bold]{ep.provider}[/bold]\n[dim]{sub}[/dim]"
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
            warm_cell.append(_fmt_ms(ep.warm_p50_ms), style=_speed_badge(ep)[1])
            warm_cell.append("/", style="dim")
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

    def _render_recommendations(self, report: ProbeReport) -> None:
        if not report.findings:
            self._console.print("\n[bold green]All checked servers are close and responsive.[/bold green]")
            if not self._detailed:
                self._console.print("[dim]Tip: Pass --details to see raw DNS / TCP / TLS timings.[/dim]")
            return

        if self._detailed:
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
            return

        if report.topology_mode == "managed_cloud":
            self._render_managed_cloud_takeaways(report)
            return

        # Simple mode: deduplicate repetitive findings per host and keep plain-English actions
        selected: list[Finding] = []
        seen_keys: set[str] = set()
        for f in report.findings:
            host = (f.metadata.get("url") or f.location.file if f.location else f.rule_id)
            if f.rule_id in ("PROBE_HIGH_TCP_RTT", "PROBE_CROSS_REGION_HOP"):
                dedup_key = f"dist:{host}"
            else:
                dedup_key = f"{f.rule_id}:{host}"
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            selected.append(f)
            if len(selected) >= 4:
                break

        self._console.print("\n[bold]What To Fix Next[/bold]")
        for idx, f in enumerate(selected, start=1):
            style, label = _SEVERITY_STYLE[f.severity]
            item = Text(f"  {idx}. ")
            item.append(f"[{label}] ", style=style)
            item.append(f.title, style="bold")
            self._console.print(item)
            self._console.print(f"     {f.impact}", style="dim")
            self._console.print(f"     [bold green]→ Fix:[/bold green] {f.fix}\n")

        self._console.print(
            "[dim]Tip: Pass --details for raw DNS / TCP / TLS timings & engineering rule IDs.[/dim]"
        )

    def _render_managed_cloud_takeaways(self, report: ProbeReport) -> None:
        server_ep = next((e for e in report.endpoints if e.role == "transport" and e.reachable), None)
        ai_eps = [e for e in report.endpoints if e.role in ("stt", "llm", "tts")]
        misaligned = [
            e
            for e in ai_eps
            if e.reachable
            and report.server_continent_code
            and e.continent_code
            and e.continent_code != report.server_continent_code
            and not (e.cloud_provider and "Edge" in e.cloud_provider)
        ]
        caller_far = bool(
            server_ep
            and report.origin_continent_code
            and server_ep.continent_code
            and server_ep.continent_code != report.origin_continent_code
            and (server_ep.warm_p50_ms or 0.0) >= 80.0
        )

        srv_loc = report.server_location or "the managed server"
        origin_loc = report.origin_label or "your location"
        unreachable = [e for e in report.endpoints if not e.reachable]

        self._console.print("\n[bold]What This Means For You[/bold]")
        for ep in unreachable:
            self._console.print(
                f"  • [bold red]{ep.provider} ({ep.role.upper()}) could not be reached[/bold red] ({ep.host})."
            )

        if misaligned and caller_far and server_ep is not None:
            bad = ", ".join(f"{e.provider} ({e.region_label or e.country_code})" for e in misaligned)
            self._console.print(
                f"  • [bold]If callers are near {srv_loc}:[/bold] Caller speed is fast, "
                f"[bold red]EXCEPT {bad} crosses continents every turn[/bold red].\n"
                f"    [bold green]→ Fix:[/bold green] Swap {misaligned[0].provider} for a model/provider in {srv_loc}."
            )
            self._console.print(
                f"  • [bold]If callers are in {origin_loc} (like you):[/bold] Calls pay BOTH "
                f"{_fmt_ms(server_ep.warm_p50_ms)} to {srv_loc} AND the cross-continent AI hop.\n"
                f"    [bold green]→ Fix:[/bold green] Host your voice server closer to {origin_loc} if keeping {misaligned[0].provider}."
            )
        elif misaligned:
            bad = ", ".join(f"{e.provider} ({e.region_label or e.country_code})" for e in misaligned)
            self._console.print(
                f"  • [bold red]{bad} is across the ocean from your server in {srv_loc}.[/bold red]\n"
                f"    [bold green]→ Fix:[/bold green] Move or swap {misaligned[0].role.upper()} into {srv_loc}."
            )
        elif caller_far and server_ep is not None:
            self._console.print(
                f"  • [bold]Good AI alignment:[/bold] Your STT/LLM/TTS sit cleanly near {srv_loc}.\n"
                f"  • [bold]Caller distance:[/bold] Callers in {origin_loc} add {_fmt_ms(server_ep.warm_p50_ms)} reaching {srv_loc} "
                "(callers local to the server won't have this)."
            )
        else:
            self._console.print("  • [bold green]Everything is close and aligned.[/bold green]")

        self._console.print(
            "\n[dim]Tip: Pass --details for raw DNS / TCP / TLS timings & engineering rule IDs.[/dim]"
        )


class ProbeMarkdownReporter:
    """Formats a `ProbeReport` as Markdown."""

    def format(self, report: ProbeReport) -> str:
        lines: list[str] = [
            f"# voicedoctor Live Network Probe Report (`{report.tool_version}`)",
            "",
            f"- **Score:** {report.score}/100",
            f"- **Origin:** {report.origin_label or 'unknown'}",
            f"- **Endpoints probed:** {len(report.endpoints)} ({report.samples_per_endpoint} samples each)",
        ]
        if report.target_path:
            lines.append(f"- **Target project:** `{report.target_path}`")
        if report.cascade_warm_rtt_ms is not None:
            lines.append(f"- **Cascade wire RTT (STT+LLM+TTS):** {report.cascade_warm_rtt_ms:.0f} ms warm")
        lines.append("")
        lines.append("| Role | Provider | Region | Host | DNS | TCP | TLS | Handshake | Cold | Warm p50 | Warm p95 |")
        lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for ep in report.endpoints:
            lines.append(
                f"| {ep.role.upper()} | {ep.provider} | {ep.region_label or '-'} | `{ep.host}` | "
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
