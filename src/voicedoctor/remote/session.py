"""Interactive guided workflow for Dograh Cloud / self-hosted call diagnostics."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from voicedoctor.hud import TraceMarkdownReporter, TraceTerminalHudReporter
from voicedoctor.remote.base import BaseRemoteClient, RemoteAgent, RemoteClientError, RemoteRunSummary
from voicedoctor.remote.config_store import CredentialStore, SavedProfile
from voicedoctor.remote.dograh import DEFAULT_DOGRAH_URL, DograhCloudClient
from voicedoctor.schema import AnalyzeReport, Severity
from voicedoctor.trace import TraceAnalyzer


def _short_timestamp(iso_str: str | None) -> str:
    if not iso_str:
        return "-"
    # Turn 2026-10-19T14:58:51.860318+00:00 -> 2026-10-19 14:58 UTC
    cleaned = iso_str.replace("T", " ")
    if "." in cleaned:
        cleaned = cleaned.split(".")[0]
    elif "+" in cleaned:
        cleaned = cleaned.split("+")[0]
    return f"{cleaned[:16]} UTC"


class InteractiveCloudSession:
    """Guided non-dev-friendly flow for connecting to Dograh Cloud and analyzing calls."""

    def __init__(
        self,
        *,
        console: Console | None = None,
        store: CredentialStore | None = None,
        client_factory: Callable[[str, str], BaseRemoteClient] | None = None,
        analyzer: TraceAnalyzer | None = None,
    ) -> None:
        self._console = console or Console()
        self._store = store or CredentialStore()
        self._client_factory = client_factory or (
            lambda key, url: DograhCloudClient(api_key=key, base_url=url)
        )
        self._analyzer = analyzer or TraceAnalyzer()

    def run(
        self,
        *,
        api_key: str | None = None,
        url: str | None = None,
        workflow_id: int | None = None,
        run_id: int | None = None,
        latest: bool = False,
        output_format: str = "terminal",
        strict: bool = False,
        interactive: bool = True,
    ) -> AnalyzeReport | None:
        resolved_key, resolved_url, should_offer_save = self._resolve_credentials(
            api_key=api_key,
            url=url,
            non_interactive=(not interactive) or latest or (workflow_id is not None and run_id is not None),
        )

        client = self._client_factory(resolved_key, resolved_url)
        status_console = self._console if output_format == "terminal" else Console(stderr=True)

        with status_console.status("[cyan]Connecting to Dograh...[/cyan]"):
            agents = client.list_agents()

        if not agents:
            status_console.print("[yellow]No voice agents/workflows found for this API key.[/yellow]")
            return None

        if should_offer_save and interactive and not latest:
            if typer.confirm("Save this API key locally so you don't have to paste it next time?", default=True):
                self._store.save(SavedProfile(base_url=resolved_url, api_key=resolved_key))
                status_console.print(
                    f"[dim]Saved securely to {self._store.path} (run `voicedoctor logout` anytime to clear).[/dim]"
                )

        agent = self._pick_agent(
            agents,
            workflow_id=workflow_id,
            latest=latest,
            quiet=(output_format != "terminal"),
        )

        last_report: AnalyzeReport | None = None
        while True:
            selected_run_id: int | str
            if run_id is not None:
                selected_run_id = run_id
            else:
                with status_console.status(f"[cyan]Loading recent calls for '{agent.name}'...[/cyan]"):
                    runs = client.list_runs(agent.id, limit=10)
                if not runs:
                    status_console.print(f"[yellow]No calls found yet for '{agent.name}'.[/yellow]")
                    return last_report
                selected_run = self._pick_run(runs, latest=latest)
                selected_run_id = selected_run.id

            with status_console.status(f"[cyan]Analyzing call {selected_run_id}...[/cyan]"):
                payload = client.fetch_run(agent.id, selected_run_id)
                report = self._analyzer.analyze_payload(
                    payload,
                    source_path=f"{resolved_url.rstrip('/')}/workflow/{agent.id}/runs/{selected_run_id}",
                )
            last_report = report

            self._emit_report(report, output_format=output_format)

            if strict and any(f.severity == Severity.CRITICAL for f in report.findings):
                raise typer.Exit(code=1)

            if not interactive or latest or run_id is not None or output_format != "terminal":
                break

            self._offer_save_report(report)
            if not typer.confirm("Check another call from this workflow?", default=False):
                break

        return last_report

    def _resolve_credentials(
        self,
        *,
        api_key: str | None,
        url: str | None,
        non_interactive: bool,
    ) -> tuple[str, str, bool]:
        env_key = os.environ.get("DOGRAH_API_KEY")
        env_url = os.environ.get("DOGRAH_API_URL")

        if api_key or env_key:
            return (
                (api_key or env_key or "").strip(),
                (url or env_url or DEFAULT_DOGRAH_URL).strip(),
                False,
            )

        saved = self._store.load()
        if saved is not None:
            if non_interactive:
                return saved.api_key, url or saved.base_url, False
            self._console.print(
                f"[dim]Found saved Dograh login: {saved.base_url} (key {saved.masked_key})[/dim]"
            )
            if typer.confirm("Continue with this saved account?", default=True):
                return saved.api_key, url or saved.base_url, False

        if non_interactive:
            raise RemoteClientError(
                "No Dograh API key found. Pass --api-key, set DOGRAH_API_KEY, or run `voicedoctor cloud` interactively."
            )

        chosen_url = url or env_url
        if not chosen_url:
            self._console.print(
                Panel(
                    "[bold]Step 1/2 — Where does your Dograh run?[/bold]\n"
                    "  [cyan]1.[/cyan] Dograh Cloud (https://app.dograh.com)\n"
                    "  [cyan]2.[/cyan] Self-hosted / Local server",
                    border_style="cyan",
                    expand=False,
                )
            )
            loc_choice = typer.prompt("Choose 1 or 2", default="1").strip()
            if loc_choice == "2":
                chosen_url = typer.prompt("Enter your server URL", default="http://localhost:8000").strip()
            else:
                chosen_url = DEFAULT_DOGRAH_URL

        key_page = f"{chosen_url.rstrip('/')}/api-keys"
        if chosen_url == "http://localhost:8000":
            key_page = "http://localhost:3010/api-keys"

        self._console.print(f"[dim]Step 2/2 — Get your API key from: {key_page}[/dim]")
        entered_key = typer.prompt("Paste your Dograh API key", hide_input=True).strip()
        return entered_key, chosen_url, True

    def _pick_agent(
        self,
        agents: list[RemoteAgent],
        *,
        workflow_id: int | None,
        latest: bool,
        quiet: bool = False,
    ) -> RemoteAgent:
        if workflow_id is not None:
            match = next((a for a in agents if str(a.id) == str(workflow_id)), None)
            if match is None:
                raise RemoteClientError(f"Workflow ID {workflow_id} was not found in your account.")
            return match

        if len(agents) == 1:
            if not quiet:
                self._console.print(f"[green]Selected workflow:[/green] {agents[0].name}")
            return agents[0]

        if latest:
            return agents[0]

        table = Table(title="Your Voice Agents (Workflows)", show_header=True, header_style="bold")
        table.add_column("#", justify="right", no_wrap=True)
        table.add_column("ID", justify="right", no_wrap=True)
        table.add_column("Name")
        for idx, agent in enumerate(agents, start=1):
            table.add_row(str(idx), str(agent.id), agent.name)
        self._console.print(table)

        choice = typer.prompt("Which workflow do you want to check? (number)", default="1").strip()
        try:
            return agents[int(choice) - 1]
        except (ValueError, IndexError) as exc:
            raise RemoteClientError(f"Invalid workflow choice '{choice}'.") from exc

    def _pick_run(self, runs: list[RemoteRunSummary], *, latest: bool) -> RemoteRunSummary:
        if latest:
            completed = [r for r in runs if r.is_completed]
            return completed[0] if completed else runs[0]

        table = Table(title="Recent Calls", show_header=True, header_style="bold")
        table.add_column("#", justify="right", no_wrap=True)
        table.add_column("Call", no_wrap=True)
        table.add_column("Type", no_wrap=True)
        table.add_column("Length", justify="right", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("When")

        for idx, r in enumerate(runs, start=1):
            dur = f"{int(r.duration_secs)}s" if r.duration_secs is not None else "-"
            status = "[green]completed[/green]" if r.is_completed else "[dim]no audio/incomplete[/dim]"
            table.add_row(str(idx), r.name, r.mode or "-", dur, status, _short_timestamp(r.created_at))
        self._console.print(table)

        default_idx = next((i for i, r in enumerate(runs, start=1) if r.is_completed), 1)
        choice = typer.prompt("Pick a call number (press Enter for latest)", default=str(default_idx)).strip()
        try:
            return runs[int(choice) - 1]
        except (ValueError, IndexError) as exc:
            raise RemoteClientError(f"Invalid call choice '{choice}'.") from exc

    def _emit_report(self, report: AnalyzeReport, *, output_format: str) -> None:
        if output_format == "json":
            typer.echo(report.model_dump_json(indent=2))
        elif output_format == "md":
            typer.echo(TraceMarkdownReporter().format(report))
        else:
            TraceTerminalHudReporter(console=self._console).render(report)

    def _offer_save_report(self, report: AnalyzeReport) -> None:
        save_choice = (
            typer.prompt("Save a shareable report? [no / md / json]", default="no")
            .strip()
            .lower()
        )
        if save_choice not in ("md", "json"):
            return
        safe_name = (report.call_id or "call").replace("/", "_")
        out_path = Path(f"voicedoctor_{safe_name}.{save_choice}")
        if save_choice == "md":
            out_path.write_text(TraceMarkdownReporter().format(report), encoding="utf-8")
        else:
            out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        self._console.print(f"[green]Saved report to {out_path.resolve()}[/green]")
