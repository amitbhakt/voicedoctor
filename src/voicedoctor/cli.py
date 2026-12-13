"""CLI entrypoint for voicedoctor."""

from __future__ import annotations

import sys
from enum import Enum
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel

from voicedoctor import __version__
from voicedoctor.hud import (
    BaseReporter,
    JsonReporter,
    MarkdownReporter,
    ProbeMarkdownReporter,
    ProbeTerminalHudReporter,
    TerminalHudReporter,
    TraceMarkdownReporter,
    TraceTerminalHudReporter,
)
from voicedoctor.probe import InteractiveProbeSession, NetworkProbeRunner
from voicedoctor.remote import CredentialStore, InteractiveCloudSession, RemoteClientError
from voicedoctor.runtime import RuntimePatcher
from voicedoctor.scanner import ProjectScanner
from voicedoctor.schema import AnalyzeReport, ProbeReport, Severity
from voicedoctor.trace import TraceAnalyzer, UnsupportedTraceFormatError

app = typer.Typer(
    name="voicedoctor",
    help="Framework-agnostic Voice AI diagnostic CLI & HUD (Pipecat, LiveKit Agents, custom stacks).",
    no_args_is_help=False,
)


class OutputFormat(str, Enum):
    TERMINAL = "terminal"
    JSON = "json"
    MD = "md"


def _build_reporter(output_format: OutputFormat, console: Console) -> BaseReporter:
    reporters: dict[OutputFormat, BaseReporter] = {
        OutputFormat.TERMINAL: TerminalHudReporter(console=console),
        OutputFormat.JSON: JsonReporter(),
        OutputFormat.MD: MarkdownReporter(),
    }
    return reporters[output_format]


def _render_analyze_report(
    report: AnalyzeReport,
    output_format: OutputFormat,
    console: Console,
    strict: bool,
    detailed: bool = False,
) -> None:
    if output_format == OutputFormat.JSON:
        typer.echo(report.model_dump_json(indent=2))
    elif output_format == OutputFormat.MD:
        typer.echo(TraceMarkdownReporter().format(report))
    else:
        TraceTerminalHudReporter(console=console, detailed=detailed).render(report)

    if strict and any(f.severity == Severity.CRITICAL for f in report.findings):
        raise typer.Exit(code=1)


def _render_probe_report(
    report: ProbeReport,
    output_format: OutputFormat,
    console: Console,
    strict: bool,
    detailed: bool = False,
) -> None:
    if output_format == OutputFormat.JSON:
        typer.echo(report.model_dump_json(indent=2))
    elif output_format == OutputFormat.MD:
        typer.echo(ProbeMarkdownReporter().format(report))
    else:
        ProbeTerminalHudReporter(console=console, detailed=detailed).render(report)

    if strict and any(f.severity == Severity.CRITICAL for f in report.findings):
        raise typer.Exit(code=1)


def _run_welcome_wizard(console: Console) -> None:
    while True:
        console.print(
            Panel(
                "[bold cyan]Voice Doctor — Universal Voice AI Diagnostics[/bold cyan]\n"
                "Where do you want to diagnose?\n\n"
                "  [bold]1.[/bold] Local project / codebase   [dim](Pipecat, LiveKit Agents, custom Python/YAML)[/dim]\n"
                "  [bold]2.[/bold] Cloud / Hosted platform    [dim](Dograh Cloud, LiveKit Cloud, Langfuse Cloud)[/dim]\n"
                "  [bold]3.[/bold] Self-hosted server         [dim](Custom Dograh or Langfuse URL)[/dim]\n"
                "  [bold]4.[/bold] Saved call trace file      [dim](.json — Dograh, LiveKit, Langfuse, or OpenTelemetry)[/dim]\n"
                "  [bold]5.[/bold] Live network RTT probe     [dim](Measure DNS/TCP/TLS/WS latency to STT, LLM, TTS)[/dim]\n"
                "  [bold]q.[/bold] Quit",
                border_style="cyan",
                expand=False,
            )
        )
        choice = typer.prompt("Enter 1, 2, 3, 4, 5, or q", default="1").strip().lower()
        if choice in ("q", "quit", "exit"):
            return

        if choice == "1":
            folder_str = typer.prompt("Path to project folder (or q to go back)", default=".").strip()
            if folder_str.lower() in ("q", "quit"):
                continue
            try:
                report = ProjectScanner().scan(Path(folder_str))
            except FileNotFoundError as exc:
                console.print(f"[bold red]Not found:[/bold red] {exc}")
                continue
            TerminalHudReporter(console=console).render(report)
            if not typer.confirm("Do another check?", default=False):
                return

        elif choice in ("2", "3"):
            try:
                InteractiveCloudSession(console=console).run(
                    self_hosted=(choice == "3"),
                    interactive=True,
                )
            except (RemoteClientError, UnsupportedTraceFormatError) as exc:
                console.print(f"[bold red]Error:[/bold red] {exc}")
                continue
            if not typer.confirm("Return to main menu?", default=False):
                return

        elif choice == "4":
            file_str = typer.prompt("Path to call trace .json file (or q to go back)").strip()
            if file_str.lower() in ("q", "quit"):
                continue
            try:
                report = TraceAnalyzer().analyze_file(Path(file_str))
            except (FileNotFoundError, UnsupportedTraceFormatError) as exc:
                console.print(f"[bold red]Error:[/bold red] {exc}")
                continue
            TraceTerminalHudReporter(console=console).render(report)
            if not typer.confirm("Do another check?", default=False):
                return

        elif choice == "5":
            try:
                InteractiveProbeSession(console=console).run(interactive=True)
            except (RemoteClientError, UnsupportedTraceFormatError) as exc:
                console.print(f"[bold red]Error:[/bold red] {exc}")
                continue
            if not typer.confirm("Do another check?", default=False):
                return

        else:
            console.print(f"[yellow]Please enter 1, 2, 3, 4, 5, or q (got '{choice}').[/yellow]")


@app.callback(invoke_without_command=True)
def default_entry(ctx: typer.Context) -> None:
    """Launch guided interactive wizard when run with no subcommand in a terminal."""
    if ctx.invoked_subcommand is not None:
        return
    if sys.stdin.isatty():
        _run_welcome_wizard(Console())
    else:
        typer.echo(ctx.get_help())


@app.command()
def scan(
    path: Path = typer.Argument(
        Path("."),
        help="Path to Voice AI project directory or Python file.",
    ),
    format: OutputFormat = typer.Option(
        OutputFormat.TERMINAL,
        "--format",
        "-f",
        help="Output format: terminal, json, or md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit with code 1 if any critical issues are found (useful for CI).",
    ),
    include_tests: bool = typer.Option(
        False,
        "--include-tests",
        help="Include test files when scanning a directory.",
    ),
) -> None:
    """Scan any local Voice AI codebase (Pipecat, LiveKit, custom) for settings bugs."""
    console = Console()
    scanner = ProjectScanner()
    try:
        report = scanner.scan(path, include_tests=include_tests)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    reporter = _build_reporter(format, console)
    reporter.render(report)

    if strict and any(f.severity == Severity.CRITICAL for f in report.findings):
        raise typer.Exit(code=1)


@app.command()
def analyze(
    trace_file: Optional[Path] = typer.Argument(
        None,
        help="Local call trace JSON file (Dograh, Langfuse, or OTLP). Omit to connect to Cloud.",
    ),
    format: OutputFormat = typer.Option(
        OutputFormat.TERMINAL,
        "--format",
        "-f",
        help="Output format: terminal, json, or md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit with code 1 if any critical issues are found.",
    ),
    details: bool = typer.Option(
        False,
        "--details",
        help="Show full raw millisecond waterfall & rule IDs.",
    ),
) -> None:
    """Analyze a call trace file, or omit the file to connect to a cloud platform."""
    console = Console()
    if trace_file is None:
        try:
            InteractiveCloudSession(console=console).run(
                output_format=format.value,
                strict=strict,
                interactive=sys.stdin.isatty(),
                detailed=details,
            )
        except (RemoteClientError, UnsupportedTraceFormatError) as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=2) from exc
        return

    analyzer = TraceAnalyzer()
    try:
        report = analyzer.analyze_file(trace_file)
    except (FileNotFoundError, UnsupportedTraceFormatError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    _render_analyze_report(report, format, console, strict, detailed=details)


@app.command()
def cloud(
    platform: Optional[str] = typer.Option(
        None,
        "--platform",
        "-p",
        help="Cloud platform: 'dograh', 'livekit', or 'langfuse' (omit for interactive menu).",
    ),
    self_hosted: bool = typer.Option(
        False,
        "--self-hosted",
        help="Connect to a self-hosted Dograh or Langfuse server URL.",
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        "-k",
        help="Dograh API key, LiveKit Session Token, or Langfuse Public Key.",
    ),
    secret_key: Optional[str] = typer.Option(
        None,
        "--secret-key",
        "-s",
        help="Langfuse Secret Key (or optional LiveKit Project ID).",
    ),
    url: Optional[str] = typer.Option(
        None,
        "--url",
        "-u",
        help="Custom server URL (defaults to Dograh Cloud or Langfuse Cloud).",
    ),
    workflow_id: Optional[int] = typer.Option(
        None,
        "--workflow-id",
        "-w",
        help="Skip workflow selection by passing a workflow ID.",
    ),
    run_id: Optional[str] = typer.Option(
        None,
        "--run-id",
        "-r",
        help="Skip call selection by passing a run/trace ID.",
    ),
    latest: bool = typer.Option(
        False,
        "--latest",
        help="Automatically analyze the most recent completed call without prompts.",
    ),
    format: OutputFormat = typer.Option(
        OutputFormat.TERMINAL,
        "--format",
        "-f",
        help="Output format: terminal, json, or md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit with code 1 if any critical issues are found.",
    ),
    details: bool = typer.Option(
        False,
        "--details",
        help="Show full raw millisecond waterfall & rule IDs.",
    ),
) -> None:
    """One-command interactive analyzer for Dograh Cloud, Langfuse (Pipecat/LiveKit), or self-hosted."""
    console = Console()
    try:
        InteractiveCloudSession(console=console).run(
            platform=platform,
            self_hosted=self_hosted,
            api_key=api_key,
            secret_key=secret_key,
            url=url,
            workflow_id=workflow_id,
            run_id=run_id,
            latest=latest,
            output_format=format.value,
            strict=strict,
            interactive=(format == OutputFormat.TERMINAL and not latest),
            detailed=details,
        )
    except (RemoteClientError, UnsupportedTraceFormatError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc


def _run_platform_shortcut(
    platform_name: str,
    *,
    probe_mode: bool,
    self_hosted: bool,
    api_key: Optional[str],
    secret_key: Optional[str],
    url: Optional[str],
    workflow_id: Optional[int],
    run_id: Optional[str],
    latest: bool,
    output_format: OutputFormat,
    strict: bool,
    details: bool,
    samples: int = 5,
) -> None:
    """Shared handler for `voicedoctor dograh`, `voicedoctor livekit`, and `voicedoctor langfuse`."""
    console = Console()
    interactive = sys.stdin.isatty() and output_format == OutputFormat.TERMINAL and not latest and run_id is None

    action = "probe" if probe_mode else "cloud"
    if not probe_mode and interactive:
        menu = (
            f"[bold cyan]{platform_name.title()} Diagnostics[/bold cyan]\n"
            "  [cyan]1.[/cyan] Inspect call traces    [dim](turn latency, tools & cost leaks)[/dim]\n"
            "  [cyan]2.[/cyan] Probe server & AI RTT  [dim](region hops & network speed)[/dim]\n"
        )
        valid = "1, 2, or q"
        if platform_name == "livekit":
            menu += "  [cyan]3.[/cyan] Run local agent live   [dim](free LiveKitDoctor — no cloud plan needed)[/dim]\n"
            valid = "1, 2, 3, or q"
        menu += "  [cyan]q.[/cyan] Quit"
        console.print(Panel(menu, border_style="cyan", expand=False))
        choice = typer.prompt(f"Choose {valid}", default="1").strip().lower()
        if choice in ("q", "quit", "exit"):
            return
        if choice == "2":
            action = "probe"
        elif choice == "3" and platform_name == "livekit":
            script_str = typer.prompt("Path to your LiveKit agent script (e.g. agent.py)").strip()
            if not script_str or script_str.lower() in ("q", "quit"):
                return
            try:
                code = RuntimePatcher.run_script(Path(script_str), [])
            except FileNotFoundError as exc:
                console.print(f"[bold red]Error:[/bold red] {exc}")
                raise typer.Exit(code=2) from exc
            if code != 0:
                raise typer.Exit(code=code)
            return

    try:
        if action == "probe":
            InteractiveProbeSession(console=console).run(
                platform=platform_name,
                self_hosted=self_hosted,
                api_key=api_key,
                secret_key=secret_key,
                url=url,
                workflow_id=workflow_id,
                samples=samples,
                output_format=output_format.value,
                strict=strict,
                interactive=(sys.stdin.isatty() and output_format == OutputFormat.TERMINAL),
                detailed=details,
            )
        else:
            InteractiveCloudSession(console=console).run(
                platform=platform_name,
                self_hosted=self_hosted,
                api_key=api_key,
                secret_key=secret_key,
                url=url,
                workflow_id=workflow_id,
                run_id=run_id,
                latest=latest,
                output_format=output_format.value,
                strict=strict,
                interactive=interactive,
                detailed=details,
            )
    except (RemoteClientError, UnsupportedTraceFormatError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc


@app.command()
def dograh(
    probe_mode: bool = typer.Option(False, "--probe", help="Probe Dograh server & AI RTT directly."),
    self_hosted: bool = typer.Option(False, "--self-hosted", help="Connect to self-hosted Dograh."),
    api_key: Optional[str] = typer.Option(None, "--api-key", "-k", help="Dograh API key."),
    url: Optional[str] = typer.Option(None, "--url", "-u", help="Custom Dograh server URL."),
    workflow_id: Optional[int] = typer.Option(None, "--workflow-id", "-w", help="Workflow ID."),
    run_id: Optional[str] = typer.Option(None, "--run-id", "-r", help="Specific call run ID."),
    latest: bool = typer.Option(False, "--latest", help="Inspect latest completed call without prompts."),
    samples: int = typer.Option(5, "--samples", "-n", min=1, max=30, help="Warm RTT samples when using --probe."),
    format: OutputFormat = typer.Option(OutputFormat.TERMINAL, "--format", "-f", help="Output: terminal, json, or md."),
    strict: bool = typer.Option(False, "--strict", help="Exit 1 if critical issues are found."),
    details: bool = typer.Option(False, "--details", help="Show full raw metrics & rule IDs."),
) -> None:
    """Quick shortcut for Dograh diagnostics (call traces or network/region probe)."""
    _run_platform_shortcut(
        "dograh",
        probe_mode=probe_mode,
        self_hosted=self_hosted,
        api_key=api_key,
        secret_key=None,
        url=url,
        workflow_id=workflow_id,
        run_id=run_id,
        latest=latest,
        output_format=format,
        strict=strict,
        details=details,
        samples=samples,
    )


@app.command()
def livekit(
    probe_mode: bool = typer.Option(False, "--probe", help="Probe LiveKit server & AI RTT directly."),
    api_key: Optional[str] = typer.Option(None, "--api-key", "-k", help="LiveKit Session Token (optional if `lk` installed)."),
    project_id: Optional[str] = typer.Option(None, "--secret-key", "-s", help="Optional LiveKit Project ID."),
    url: Optional[str] = typer.Option(None, "--url", "-u", help="Custom LiveKit server URL."),
    run_id: Optional[str] = typer.Option(None, "--run-id", "-r", help="Specific LiveKit session ID."),
    latest: bool = typer.Option(False, "--latest", help="Inspect latest session without prompts."),
    samples: int = typer.Option(5, "--samples", "-n", min=1, max=30, help="Warm RTT samples when using --probe."),
    format: OutputFormat = typer.Option(OutputFormat.TERMINAL, "--format", "-f", help="Output: terminal, json, or md."),
    strict: bool = typer.Option(False, "--strict", help="Exit 1 if critical issues are found."),
    details: bool = typer.Option(False, "--details", help="Show full raw metrics & rule IDs."),
) -> None:
    """Quick shortcut for LiveKit diagnostics (cloud traces, RTT probe, or local LiveKitDoctor)."""
    _run_platform_shortcut(
        "livekit",
        probe_mode=probe_mode,
        self_hosted=False,
        api_key=api_key,
        secret_key=project_id,
        url=url,
        workflow_id=None,
        run_id=run_id,
        latest=latest,
        output_format=format,
        strict=strict,
        details=details,
        samples=samples,
    )


@app.command()
def langfuse(
    probe_mode: bool = typer.Option(False, "--probe", help="Probe Langfuse endpoints directly."),
    self_hosted: bool = typer.Option(False, "--self-hosted", help="Connect to self-hosted Langfuse."),
    public_key: Optional[str] = typer.Option(None, "--api-key", "-k", help="Langfuse Public Key."),
    secret_key: Optional[str] = typer.Option(None, "--secret-key", "-s", help="Langfuse Secret Key."),
    url: Optional[str] = typer.Option(None, "--url", "-u", help="Custom Langfuse server URL."),
    run_id: Optional[str] = typer.Option(None, "--run-id", "-r", help="Specific trace ID."),
    latest: bool = typer.Option(False, "--latest", help="Inspect latest trace without prompts."),
    samples: int = typer.Option(5, "--samples", "-n", min=1, max=30, help="Warm RTT samples when using --probe."),
    format: OutputFormat = typer.Option(OutputFormat.TERMINAL, "--format", "-f", help="Output: terminal, json, or md."),
    strict: bool = typer.Option(False, "--strict", help="Exit 1 if critical issues are found."),
    details: bool = typer.Option(False, "--details", help="Show full raw metrics & rule IDs."),
) -> None:
    """Quick shortcut for Langfuse diagnostics (OTel traces or network RTT probe)."""
    _run_platform_shortcut(
        "langfuse",
        probe_mode=probe_mode,
        self_hosted=self_hosted,
        api_key=public_key,
        secret_key=secret_key,
        url=url,
        workflow_id=None,
        run_id=run_id,
        latest=latest,
        output_format=format,
        strict=strict,
        details=details,
        samples=samples,
    )


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def run(
    ctx: typer.Context,
    script: Path = typer.Argument(
        ...,
        help="Path to your LiveKit agent script (e.g. agent.py).",
    ),
    export_dir: Path = typer.Option(
        Path(".voicedoctor/runs"),
        "--export-dir",
        help="Directory where .vdoc.json call traces are saved.",
    ),
    python: Optional[str] = typer.Option(
        None,
        "--python",
        help="Optional Python executable path (auto-detects .venv by default).",
    ),
) -> None:
    """Run a LiveKit agent script with LiveKitDoctor auto-attached (zero code edits)."""
    console = Console()
    try:
        code = RuntimePatcher.run_script(
            script,
            list(ctx.args),
            python_executable=python,
            export_dir=export_dir,
        )
    except FileNotFoundError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc
    if code != 0:
        raise typer.Exit(code=code)


@app.command()
def probe(
    path: Optional[Path] = typer.Argument(
        None,
        help="Optional project path to auto-discover endpoints. Omit interactively to pick Dograh, LiveKit, Langfuse, or Local.",
    ),
    platform: Optional[str] = typer.Option(
        None,
        "--platform",
        "-p",
        help="Platform to connect & probe: 'dograh', 'livekit', or 'langfuse'.",
    ),
    self_hosted: bool = typer.Option(
        False,
        "--self-hosted",
        help="Connect to a self-hosted Dograh or Langfuse server.",
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        "-k",
        help="Dograh API key, LiveKit Session Token, or Langfuse Public Key.",
    ),
    secret_key: Optional[str] = typer.Option(
        None,
        "--secret-key",
        "-s",
        help="Langfuse Secret Key (or optional LiveKit Project ID).",
    ),
    server_url: Optional[str] = typer.Option(
        None,
        "--server-url",
        help="Custom Dograh or Langfuse server URL when using --platform.",
    ),
    stt: list[str] = typer.Option([], "--stt", help="Explicit STT endpoint URL(s) to probe."),
    llm: list[str] = typer.Option([], "--llm", help="Explicit LLM endpoint URL(s) to probe."),
    tts: list[str] = typer.Option([], "--tts", help="Explicit TTS endpoint URL(s) to probe."),
    url: list[str] = typer.Option([], "--url", help="Additional custom endpoint URL(s) to probe."),
    samples: int = typer.Option(5, "--samples", "-n", min=1, max=30, help="Warm RTT samples per endpoint."),
    timeout: float = typer.Option(5.0, "--timeout", help="Per-probe network timeout in seconds."),
    format: OutputFormat = typer.Option(
        OutputFormat.TERMINAL,
        "--format",
        "-f",
        help="Output format: terminal, json, or md.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit with code 1 if any critical network issues are found.",
    ),
    details: bool = typer.Option(
        False,
        "--details",
        help="Show raw DNS / TCP / TLS / jitter table and rule IDs.",
    ),
) -> None:
    """Measure real DNS/TCP/TLS/WebSocket latency to Dograh, LiveKit, or STT/LLM/TTS endpoints."""
    console = Console()
    status_console = console if format == OutputFormat.TERMINAL else Console(stderr=True)
    has_explicit_urls = bool(stt or llm or tts or url)

    if platform is not None or (path is None and not has_explicit_urls and sys.stdin.isatty()):
        try:
            InteractiveProbeSession(console=console).run(
                platform=platform,
                self_hosted=self_hosted,
                api_key=api_key,
                secret_key=secret_key,
                url=server_url,
                samples=samples,
                timeout=timeout,
                output_format=format.value,
                strict=strict,
                interactive=sys.stdin.isatty() and format == OutputFormat.TERMINAL,
                detailed=details,
            )
        except (RemoteClientError, UnsupportedTraceFormatError) as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=2) from exc
        return

    if path is None and not has_explicit_urls and Path.cwd().resolve() == Path.home().resolve():
        status_console.print(
            "[dim]Running in home directory (~) — probing common STT/LLM/TTS endpoints "
            "(pass a project folder to auto-discover your app's exact stack).[/dim]"
        )
        scan_target: Path | None = None
        stt = ["wss://api.deepgram.com/v1/listen"]
        llm = ["https://api.openai.com/v1/models"]
        tts = ["wss://api.cartesia.ai/tts/websocket"]
    else:
        scan_target = path if path is not None else (None if has_explicit_urls else Path("."))

    runner = NetworkProbeRunner()
    try:
        with status_console.status("[cyan]Discovering Voice AI endpoints...[/cyan]"):
            resolved_path, targets = runner.resolve_targets(
                scan_target,
                stt_urls=stt,
                llm_urls=llm,
                tts_urls=tts,
                custom_urls=url,
            )
    except FileNotFoundError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    if not targets:
        console.print(
            "[yellow]No Voice AI endpoints discovered.[/yellow] Pass a project path or explicit URLs, e.g.:\n"
            "  [cyan]voicedoctor probe --stt wss://api.deepgram.com --llm https://api.openai.com --tts wss://api.cartesia.ai[/cyan]"
        )
        raise typer.Exit(code=2)

    with status_console.status(
        f"[cyan]Probing {len(targets)} endpoint(s) ({samples} warm RTT samples each)...[/cyan]"
    ):
        report = runner.probe_targets_sync(
            targets,
            target_path=resolved_path,
            samples=samples,
            timeout_secs=timeout,
        )

    _render_probe_report(report, format, console, strict, detailed=details)


@app.command()
def logout(
    platform: Optional[str] = typer.Option(
        None,
        "--platform",
        "-p",
        help="Clear credentials for a specific platform ('dograh' or 'langfuse'), or all if omitted.",
    ),
) -> None:
    """Remove saved cloud credentials from this computer."""
    store = CredentialStore()
    if store.clear(platform=platform):
        typer.echo(f"Removed saved credentials from {store.path}")
    else:
        typer.echo("No saved credentials found.")


@app.command()
def version() -> None:
    """Print the installed voicedoctor version."""
    typer.echo(f"voicedoctor {__version__}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
