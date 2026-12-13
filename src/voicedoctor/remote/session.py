"""Interactive, platform-neutral guided flow for cloud Voice AI diagnostics."""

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
from voicedoctor.remote.langfuse import DEFAULT_LANGFUSE_URL, LangfuseCloudClient
from voicedoctor.schema import AnalyzeReport, Severity
from voicedoctor.trace import TraceAnalyzer


def _short_timestamp(iso_str: str | None) -> str:
    if not iso_str:
        return "-"
    cleaned = iso_str.replace("T", " ")
    if "." in cleaned:
        cleaned = cleaned.split(".")[0]
    elif "+" in cleaned:
        cleaned = cleaned.split("+")[0]
    return f"{cleaned[:16]} UTC"


class InteractiveCloudSession:
    """Platform-neutral interactive session for Dograh, Langfuse (Pipecat/LiveKit/OTel), etc."""

    def __init__(
        self,
        *,
        console: Console | None = None,
        store: CredentialStore | None = None,
        dograh_factory: Callable[[str, str], BaseRemoteClient] | None = None,
        langfuse_factory: Callable[[str, str, str], BaseRemoteClient] | None = None,
        analyzer: TraceAnalyzer | None = None,
    ) -> None:
        self._console = console or Console()
        self._store = store or CredentialStore()
        self._dograh_factory = dograh_factory or (
            lambda key, url: DograhCloudClient(api_key=key, base_url=url)
        )
        self._langfuse_factory = langfuse_factory or (
            lambda pk, sk, url: LangfuseCloudClient(public_key=pk, secret_key=sk, base_url=url)
        )
        self._analyzer = analyzer or TraceAnalyzer()

    def run(
        self,
        *,
        platform: str | None = None,
        api_key: str | None = None,
        secret_key: str | None = None,
        url: str | None = None,
        workflow_id: int | None = None,
        run_id: str | int | None = None,
        latest: bool = False,
        output_format: str = "terminal",
        strict: bool = False,
        interactive: bool = True,
    ) -> AnalyzeReport | None:
        status_console = self._console if output_format == "terminal" else Console(stderr=True)
        non_interactive = (not interactive) or latest or (workflow_id is not None and run_id is not None)

        chosen_platform = self._resolve_platform(
            platform=platform,
            api_key=api_key,
            secret_key=secret_key,
            non_interactive=non_interactive,
        )
        if chosen_platform is None:
            return None

        client, resolved_url = self._connect_with_retry(
            platform=chosen_platform,
            api_key=api_key,
            secret_key=secret_key,
            url=url,
            non_interactive=non_interactive,
            interactive=interactive,
            latest=latest,
            status_console=status_console,
        )
        if client is None:
            return None

        with status_console.status(f"[cyan]Loading {chosen_platform.title()} agents...[/cyan]"):
            agents = client.list_agents()

        if not agents:
            status_console.print(f"[yellow]No agents or traces found on {chosen_platform.title()}.[/yellow]")
            return None

        return self._browse_and_analyze_loop(
            client=client,
            platform=chosen_platform,
            resolved_url=resolved_url,
            agents=agents,
            workflow_id=workflow_id,
            run_id=run_id,
            latest=latest,
            output_format=output_format,
            strict=strict,
            interactive=interactive,
            status_console=status_console,
        )

    def _resolve_platform(
        self,
        *,
        platform: str | None,
        api_key: str | None,
        secret_key: str | None,
        non_interactive: bool,
    ) -> str | None:
        if platform:
            return platform.lower().strip()
        if api_key and secret_key:
            return "langfuse"
        if api_key or non_interactive:
            return "dograh"

        while True:
            self._console.print(
                Panel(
                    "[bold]Which cloud platform has your voice call logs?[/bold]\n"
                    "  [cyan]1.[/cyan] Dograh          [dim](Cloud or self-hosted)[/dim]\n"
                    "  [cyan]2.[/cyan] Langfuse        [dim](Pipecat, LiveKit Agents, or custom OTel traces)[/dim]\n"
                    "  [cyan]q.[/cyan] Go back",
                    border_style="cyan",
                    expand=False,
                )
            )
            choice = typer.prompt("Choose 1, 2, or q", default="1").strip().lower()
            if choice in ("q", "quit", "exit"):
                return None
            if choice == "1":
                return "dograh"
            if choice == "2":
                return "langfuse"
            self._console.print(f"[yellow]Please enter 1, 2, or q (got '{choice}').[/yellow]")

    def _connect_with_retry(
        self,
        *,
        platform: str,
        api_key: str | None,
        secret_key: str | None,
        url: str | None,
        non_interactive: bool,
        interactive: bool,
        latest: bool,
        status_console: Console,
    ) -> tuple[BaseRemoteClient | None, str]:
        while True:
            key1, key2, chosen_url, should_offer_save = self._resolve_credentials(
                platform=platform,
                api_key=api_key,
                secret_key=secret_key,
                url=url,
                non_interactive=non_interactive,
            )
            if not key1:
                return None, chosen_url

            try:
                if platform == "langfuse":
                    client: BaseRemoteClient = self._langfuse_factory(key1, key2 or "", chosen_url)
                else:
                    client = self._dograh_factory(key1, chosen_url)

                with status_console.status(f"[cyan]Verifying {platform.title()} connection...[/cyan]"):
                    client.list_agents()

                if should_offer_save and interactive and not latest:
                    if typer.confirm(
                        "Save these credentials on this computer for next time?",
                        default=True,
                    ):
                        self._store.save(
                            SavedProfile(
                                platform=platform,
                                base_url=chosen_url,
                                api_key=key1,
                                secondary_key=key2,
                            )
                        )
                        status_console.print(
                            f"[dim]Saved to {self._store.path} (run `voicedoctor logout` to clear).[/dim]"
                        )
                return client, chosen_url
            except RemoteClientError as exc:
                if non_interactive:
                    raise
                self._console.print(f"[bold red]Connection failed:[/bold red] {exc}")
                if not typer.confirm("Try another key?", default=True):
                    return None, chosen_url
                api_key = None
                secret_key = None

    def _resolve_credentials(
        self,
        *,
        platform: str,
        api_key: str | None,
        secret_key: str | None,
        url: str | None,
        non_interactive: bool,
    ) -> tuple[str, str | None, str, bool]:
        if platform == "langfuse":
            env_pk = os.environ.get("LANGFUSE_PUBLIC_KEY")
            env_sk = os.environ.get("LANGFUSE_SECRET_KEY")
            env_url = os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_URL")
            if api_key and secret_key:
                return api_key.strip(), secret_key.strip(), (url or env_url or DEFAULT_LANGFUSE_URL).strip(), False
            if env_pk and env_sk:
                return env_pk.strip(), env_sk.strip(), (url or env_url or DEFAULT_LANGFUSE_URL).strip(), False

            saved = self._store.load("langfuse")
            if saved is not None:
                if non_interactive:
                    return saved.api_key, saved.secondary_key, url or saved.base_url, False
                self._console.print(
                    f"[dim]Saved Langfuse: {saved.base_url} (key {saved.masked_key})[/dim]"
                )
                if typer.confirm("Use this saved Langfuse account?", default=True):
                    return saved.api_key, saved.secondary_key, url or saved.base_url, False

            if non_interactive:
                raise RemoteClientError(
                    "No Langfuse keys found. Set LANGFUSE_PUBLIC_KEY & LANGFUSE_SECRET_KEY or run interactively."
                )

            chosen_url = url or env_url or self._ask_hosting_url(
                "Langfuse",
                DEFAULT_LANGFUSE_URL,
                "http://localhost:3000",
            )
            self._console.print(f"[dim]Get your keys from {chosen_url.rstrip('/')}[/dim]")
            pk = typer.prompt("Paste Langfuse Public Key (or q to go back)").strip()
            if pk.lower() in ("q", "quit"):
                return "", None, chosen_url, False
            sk = typer.prompt("Paste Langfuse Secret Key").strip()
            return pk, sk, chosen_url, True

        # Dograh
        env_key = os.environ.get("DOGRAH_API_KEY")
        env_url = os.environ.get("DOGRAH_API_URL")
        if api_key or env_key:
            return (api_key or env_key or "").strip(), None, (url or env_url or DEFAULT_DOGRAH_URL).strip(), False

        saved = self._store.load("dograh")
        if saved is not None:
            if non_interactive:
                return saved.api_key, None, url or saved.base_url, False
            self._console.print(
                f"[dim]Saved Dograh account: {saved.base_url} (key {saved.masked_key})[/dim]"
            )
            if typer.confirm("Continue with this saved account?", default=True):
                return saved.api_key, None, url or saved.base_url, False

        if non_interactive:
            raise RemoteClientError(
                "No Dograh API key found. Pass --api-key, set DOGRAH_API_KEY, or run `voicedoctor cloud` interactively."
            )

        chosen_url = url or env_url or self._ask_hosting_url(
            "Dograh",
            DEFAULT_DOGRAH_URL,
            "http://localhost:8000",
        )
        key_page = (
            "http://localhost:3010/api-keys"
            if chosen_url == "http://localhost:8000"
            else f"{chosen_url.rstrip('/')}/api-keys"
        )
        self._console.print(f"[dim]Get your API key from: {key_page}[/dim]")
        entered_key = typer.prompt("Paste your Dograh API key (or q to go back)").strip()
        if entered_key.lower() in ("q", "quit"):
            return "", None, chosen_url, False
        return entered_key, None, chosen_url, True

    def _ask_hosting_url(self, name: str, cloud_url: str, local_default: str) -> str:
        self._console.print(
            Panel(
                f"[bold]Where does your {name} run?[/bold]\n"
                f"  [cyan]1.[/cyan] {name} Cloud ({cloud_url})\n"
                f"  [cyan]2.[/cyan] Self-hosted / Local server",
                border_style="cyan",
                expand=False,
            )
        )
        while True:
            loc = typer.prompt("Choose 1 or 2", default="1").strip()
            if loc == "1":
                return cloud_url
            if loc == "2":
                return typer.prompt("Enter server URL", default=local_default).strip()
            self._console.print(f"[yellow]Please enter 1 or 2 (got '{loc}').[/yellow]")

    def _browse_and_analyze_loop(
        self,
        *,
        client: BaseRemoteClient,
        platform: str,
        resolved_url: str,
        agents: list[RemoteAgent],
        workflow_id: int | None,
        run_id: str | int | None,
        latest: bool,
        output_format: str,
        strict: bool,
        interactive: bool,
        status_console: Console,
    ) -> AnalyzeReport | None:
        last_report: AnalyzeReport | None = None

        while True:
            agent = self._pick_agent(
                agents,
                workflow_id=workflow_id,
                latest=latest,
                quiet=(output_format != "terminal"),
                allow_quit=interactive and not latest,
            )
            if agent is None:
                return last_report

            if run_id is not None:
                selected_run_id: str | int = run_id
            else:
                with status_console.status(f"[cyan]Loading recent calls for '{agent.name}'...[/cyan]"):
                    runs = client.list_runs(agent.id, limit=10)
                if not runs:
                    self._console.print(
                        f"[yellow]No calls found yet for '{agent.name}'.[/yellow]"
                    )
                    if not interactive or latest or workflow_id is not None or len(agents) <= 1:
                        return last_report
                    self._console.print("[dim]Pick another workflow that has calls, or type q to exit.[/dim]")
                    continue

                selected_run = self._pick_run(runs, latest=latest, allow_back=interactive and not latest)
                if selected_run is None:
                    if len(agents) == 1:
                        return last_report
                    continue
                selected_run_id = selected_run.id

            with status_console.status(f"[cyan]Downloading & analyzing call {selected_run_id}...[/cyan]"):
                payload = client.fetch_run(agent.id, selected_run_id)
                report = self._analyzer.analyze_payload(
                    payload,
                    source_path=f"{resolved_url.rstrip('/')}/{platform}/{agent.id}/runs/{selected_run_id}",
                )
            last_report = report
            self._emit_report(report, output_format=output_format)

            if strict and any(f.severity == Severity.CRITICAL for f in report.findings):
                raise typer.Exit(code=1)

            if not interactive or latest or run_id is not None or output_format != "terminal":
                return last_report

            self._offer_save_report(report)
            if not typer.confirm("Check another call?", default=False):
                return last_report
            # Clear pinned workflow_id if looping so user can pick any call/workflow
            if len(agents) > 1 and typer.confirm("Pick from a different workflow?", default=False):
                workflow_id = None

    def _pick_agent(
        self,
        agents: list[RemoteAgent],
        *,
        workflow_id: int | None,
        latest: bool,
        quiet: bool = False,
        allow_quit: bool = True,
    ) -> RemoteAgent | None:
        if workflow_id is not None:
            match = next((a for a in agents if str(a.id) == str(workflow_id)), None)
            if match is None:
                raise RemoteClientError(f"Workflow ID {workflow_id} was not found in your account.")
            return match

        if len(agents) == 1:
            if not quiet:
                self._console.print(f"[green]Selected:[/green] {agents[0].name}")
            return agents[0]

        if latest:
            with_calls = [a for a in agents if (a.total_runs or 0) > 0]
            return with_calls[0] if with_calls else agents[0]

        has_counts = any(a.total_runs is not None for a in agents)
        table = Table(title="Your Voice Agents (Workflows)", show_header=True, header_style="bold")
        table.add_column("#", justify="right", no_wrap=True)
        table.add_column("ID", justify="right", no_wrap=True)
        if has_counts:
            table.add_column("Calls", justify="right", no_wrap=True)
        table.add_column("Name")

        for idx, agent in enumerate(agents, start=1):
            row = [str(idx), str(agent.id)]
            if has_counts:
                cnt = agent.total_runs or 0
                row.append(f"[green]{cnt}[/green]" if cnt > 0 else "[dim]0[/dim]")
            row.append(agent.name)
            table.add_row(*row)
        self._console.print(table)

        default_idx = next((i for i, a in enumerate(agents, start=1) if (a.total_runs or 0) > 0), 1)
        while True:
            prompt_text = (
                "Pick workflow # (or q to go back)"
                if allow_quit
                else "Pick workflow #"
            )
            choice = typer.prompt(prompt_text, default=str(default_idx)).strip()
            if allow_quit and choice.lower() in ("q", "quit", "back"):
                return None
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(agents):
                    return agents[idx]
            except ValueError:
                pass
            self._console.print(f"[yellow]Please enter a number between 1 and {len(agents)}.[/yellow]")

    def _pick_run(
        self,
        runs: list[RemoteRunSummary],
        *,
        latest: bool,
        allow_back: bool = True,
    ) -> RemoteRunSummary | None:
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
            status = "[green]completed[/green]" if r.is_completed else "[dim]no audio[/dim]"
            table.add_row(str(idx), r.name, r.mode or "-", dur, status, _short_timestamp(r.created_at))
        self._console.print(table)

        default_idx = next((i for i, r in enumerate(runs, start=1) if r.is_completed), 1)
        while True:
            prompt_text = (
                "Pick call # (press Enter for latest, or b for workflows)"
                if allow_back
                else "Pick call #"
            )
            choice = typer.prompt(prompt_text, default=str(default_idx)).strip()
            if allow_back and choice.lower() in ("b", "back", "q", "quit"):
                return None
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(runs):
                    return runs[idx]
            except ValueError:
                pass
            self._console.print(f"[yellow]Please enter a number between 1 and {len(runs)}.[/yellow]")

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
