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
    TerminalHudReporter,
    TraceMarkdownReporter,
    TraceTerminalHudReporter,
)
from voicedoctor.remote import CredentialStore, InteractiveCloudSession, RemoteClientError
from voicedoctor.scanner import ProjectScanner
from voicedoctor.schema import AnalyzeReport, Severity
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
) -> None:
    if output_format == OutputFormat.JSON:
        typer.echo(report.model_dump_json(indent=2))
    elif output_format == OutputFormat.MD:
        typer.echo(TraceMarkdownReporter().format(report))
    else:
        TraceTerminalHudReporter(console=console).render(report)

    if strict and any(f.severity == Severity.CRITICAL for f in report.findings):
        raise typer.Exit(code=1)


def _run_welcome_wizard(console: Console) -> None:
    console.print(
        Panel(
            "[bold cyan]Welcome to Voice Doctor![/bold cyan]\n"
            "Pick what you want to diagnose:\n\n"
            "  [bold]1.[/bold] Check a call from Dograh Cloud  [dim](only needs your API key)[/dim]\n"
            "  [bold]2.[/bold] Check a saved call trace file on this computer  [dim](.json)[/dim]\n"
            "  [bold]3.[/bold] Check a Voice AI project folder for settings/latency bugs",
            border_style="cyan",
            expand=False,
        )
    )
    choice = typer.prompt("Enter 1, 2, or 3", default="1").strip()
    if choice == "1":
        try:
            InteractiveCloudSession(console=console).run(interactive=True)
        except (RemoteClientError, UnsupportedTraceFormatError) as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=2) from exc
    elif choice == "2":
        file_str = typer.prompt("Path to call trace .json file").strip()
        try:
            report = TraceAnalyzer().analyze_file(Path(file_str))
        except (FileNotFoundError, UnsupportedTraceFormatError) as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=2) from exc
        TraceTerminalHudReporter(console=console).render(report)
    elif choice == "3":
        folder_str = typer.prompt("Path to project folder", default=".").strip()
        try:
            report = ProjectScanner().scan(Path(folder_str))
        except FileNotFoundError as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=2) from exc
        TerminalHudReporter(console=console).render(report)
    else:
        console.print(f"[red]Unknown choice '{choice}'. Run `voicedoctor --help` for options.[/red]")
        raise typer.Exit(code=2)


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
    """Scan any Voice AI codebase for latency, streaming, audio, and settings bugs."""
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
        help="Local call trace JSON file. Omit to pick a call from Dograh Cloud interactively.",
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
) -> None:
    """Analyze a call trace file, or omit the file to connect to Dograh Cloud."""
    console = Console()
    if trace_file is None:
        try:
            InteractiveCloudSession(console=console).run(
                output_format=format.value,
                strict=strict,
                interactive=sys.stdin.isatty(),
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

    _render_analyze_report(report, format, console, strict)


@app.command()
def cloud(
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        "-k",
        help="Dograh API key (or set DOGRAH_API_KEY, or enter when prompted).",
    ),
    url: Optional[str] = typer.Option(
        None,
        "--url",
        "-u",
        help="Dograh URL (defaults to https://app.dograh.com).",
    ),
    workflow_id: Optional[int] = typer.Option(
        None,
        "--workflow-id",
        "-w",
        help="Skip workflow prompt by passing a workflow ID.",
    ),
    run_id: Optional[int] = typer.Option(
        None,
        "--run-id",
        "-r",
        help="Skip call selection by passing a run ID.",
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
) -> None:
    """One-command interactive Dograh Cloud / self-hosted call analyzer."""
    console = Console()
    try:
        InteractiveCloudSession(console=console).run(
            api_key=api_key,
            url=url,
            workflow_id=workflow_id,
            run_id=run_id,
            latest=latest,
            output_format=format.value,
            strict=strict,
            interactive=(format == OutputFormat.TERMINAL and not latest),
        )
    except (RemoteClientError, UnsupportedTraceFormatError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc


@app.command()
def logout() -> None:
    """Remove saved Dograh credentials from this computer."""
    store = CredentialStore()
    if store.clear():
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
