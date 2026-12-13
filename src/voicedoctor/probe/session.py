"""Interactive platform-aware orchestrator for `voicedoctor probe`."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import typer
from rich.console import Console
from rich.panel import Panel

from voicedoctor.hud import ProbeMarkdownReporter, ProbeTerminalHudReporter
from voicedoctor.probe.endpoints import (
    EndpointResolver,
    EndpointTarget,
    parse_endpoint_url,
    provider_default_url,
)
from voicedoctor.probe.runner import NetworkProbeRunner
from voicedoctor.remote.base import RemoteAgent, RemoteClientError
from voicedoctor.remote.livekit import LiveKitCloudClient
from voicedoctor.remote.session import InteractiveCloudSession
from voicedoctor.schema import ProbeReport, Severity
from voicedoctor.trace import TraceAnalyzer

_QUICK_CLOUD_URLS: tuple[tuple[str, str, str], ...] = (
    ("stt", "deepgram", "wss://api.deepgram.com/v1/listen"),
    ("llm", "openai", "https://api.openai.com/v1/models"),
    ("tts", "cartesia", "wss://api.cartesia.ai/tts/websocket"),
)


class InteractiveProbeSession:
    """Guides users through probing Dograh, LiveKit, Langfuse, Local projects, or Custom URLs."""

    def __init__(
        self,
        *,
        console: Console | None = None,
        cloud_session: InteractiveCloudSession | None = None,
        runner: NetworkProbeRunner | None = None,
        analyzer: TraceAnalyzer | None = None,
    ) -> None:
        self._console = console or Console()
        self._cloud_session = cloud_session or InteractiveCloudSession(console=self._console)
        self._runner = runner or NetworkProbeRunner()
        self._resolver = EndpointResolver()
        self._analyzer = analyzer or TraceAnalyzer()

    def run(
        self,
        *,
        platform: str | None = None,
        self_hosted: bool = False,
        api_key: str | None = None,
        secret_key: str | None = None,
        url: str | None = None,
        workflow_id: int | None = None,
        samples: int = 5,
        timeout: float = 5.0,
        output_format: str = "terminal",
        strict: bool = False,
        interactive: bool = True,
        detailed: bool = False,
    ) -> ProbeReport | None:
        status_console = self._console if output_format == "terminal" else Console(stderr=True)
        non_interactive = (not interactive) or (platform is not None and not interactive)

        mode = self._resolve_mode(
            platform=platform,
            self_hosted=self_hosted,
            api_key=api_key,
            secret_key=secret_key,
            interactive=interactive,
        )
        if mode is None:
            return None

        topology_mode = "worker"
        if mode in ("dograh", "livekit", "langfuse"):
            source_label, targets, topology_mode = self._resolve_platform_targets(
                platform=mode,
                self_hosted=self_hosted,
                api_key=api_key,
                secret_key=secret_key,
                url=url,
                workflow_id=workflow_id,
                interactive=interactive,
                non_interactive=non_interactive,
                status_console=status_console,
            )
        elif mode == "local":
            source_label, targets = self._resolve_local_targets(status_console=status_console)
        else:
            source_label, targets = self._resolve_quick_or_custom_targets()

        if not targets:
            if source_label is not None:
                status_console.print(
                    "[yellow]No probeable endpoints found for that selection.[/yellow]"
                )
            return None

        with status_console.status(
            f"[cyan]Probing {len(targets)} endpoint(s) ({samples} warm RTT samples each)...[/cyan]"
        ):
            report = self._runner.probe_targets_sync(
                targets,
                target_path=source_label,
                samples=samples,
                timeout_secs=timeout,
                topology_mode=topology_mode,
            )

        self._emit_report(report, output_format=output_format, detailed=detailed)
        if strict and any(f.severity == Severity.CRITICAL for f in report.findings):
            raise typer.Exit(code=1)
        return report

    def _resolve_mode(
        self,
        *,
        platform: str | None,
        self_hosted: bool,
        api_key: str | None,
        secret_key: str | None,
        interactive: bool,
    ) -> str | None:
        if platform:
            return platform.lower().strip()
        if api_key and secret_key:
            return "langfuse"
        if api_key or self_hosted:
            return "dograh"
        if not interactive:
            return "quick"

        while True:
            self._console.print(
                Panel(
                    "[bold cyan]Live Network RTT Probe — Choose what to probe[/bold cyan]\n"
                    "Measure real DNS, TCP, TLS & WebSocket latency from this host:\n\n"
                    "  [cyan]1.[/cyan] Dograh          [dim](Cloud or self-hosted server + agent's STT/LLM/TTS)[/dim]\n"
                    "  [cyan]2.[/cyan] LiveKit         [dim](LiveKit Cloud project wss://... + STT/LLM/TTS)[/dim]\n"
                    "  [cyan]3.[/cyan] Langfuse        [dim](Auto-extract STT/LLM/TTS from recent OTel trace)[/dim]\n"
                    "  [cyan]4.[/cyan] Local project   [dim](Auto-discover from a codebase folder / .env)[/dim]\n"
                    "  [cyan]5.[/cyan] Quick / Custom  [dim](Default cloud stack or enter your own URLs)[/dim]\n"
                    "  [cyan]q.[/cyan] Go back",
                    border_style="cyan",
                    expand=False,
                )
            )
            choice = typer.prompt("Choose 1, 2, 3, 4, 5, or q", default="1").strip().lower()
            mapping = {
                "1": "dograh",
                "2": "livekit",
                "3": "langfuse",
                "4": "local",
                "5": "quick",
            }
            if choice in ("q", "quit", "exit"):
                return None
            if choice in mapping:
                return mapping[choice]
            self._console.print(f"[yellow]Please enter 1, 2, 3, 4, 5, or q (got '{choice}').[/yellow]")

    def _resolve_platform_targets(
        self,
        *,
        platform: str,
        self_hosted: bool,
        api_key: str | None,
        secret_key: str | None,
        url: str | None,
        workflow_id: int | None,
        interactive: bool,
        non_interactive: bool,
        status_console: Console,
    ) -> tuple[str | None, list[EndpointTarget], str]:
        _, client, resolved_url, agents = self._cloud_session.connect(
            platform=platform,
            self_hosted=self_hosted,
            api_key=api_key,
            secret_key=secret_key,
            url=url,
            non_interactive=non_interactive,
            interactive=interactive,
            latest=False,
            output_format="terminal" if status_console is self._console else "json",
        )
        if client is None:
            return None, [], "worker"

        targets: list[EndpointTarget] = []
        seen: set[tuple[str, str, int, str]] = set()
        topology_mode = "worker"

        def _add_unique(items: Iterable[EndpointTarget]) -> None:
            for t in items:
                key = (t.role, t.host.lower(), t.port, t.scheme)
                if key not in seen:
                    seen.add(key)
                    targets.append(t)

        # 1. Server / transport URLs from platform itself
        if platform == "livekit" and isinstance(client, LiveKitCloudClient):
            lk_urls = client.get_probe_urls()
            for lk_url in lk_urls:
                if ".livekit.cloud" in lk_url.lower():
                    topology_mode = "managed_cloud"
                parsed = parse_endpoint_url(lk_url, role="transport", provider="livekit", source="platform")
                if parsed:
                    _add_unique([parsed])
        else:
            server_info_getter = getattr(client, "get_server_probe_info", None)
            if callable(server_info_getter):
                backend_url, is_managed = server_info_getter()
                if is_managed:
                    topology_mode = "managed_cloud"
                parsed = parse_endpoint_url(backend_url, role="transport", provider=platform, source="platform")
                if parsed:
                    _add_unique([parsed])
            elif resolved_url:
                if "cloud.langfuse.com" in resolved_url:
                    topology_mode = "managed_cloud"
                parsed = parse_endpoint_url(resolved_url, role="transport", provider=platform, source="platform")
                if parsed:
                    _add_unique([parsed])

        # 2. Discover ALL configured STT/LLM/TTS services once credentials are provided
        agents_to_check: list[RemoteAgent] = []
        if agents:
            if workflow_id is not None:
                matched = [a for a in agents if str(a.id) == str(workflow_id)]
                agents_to_check = matched or agents[:3]
            else:
                agents_to_check = agents[:3]

        with status_console.status(
            f"[cyan]Inspecting {platform.title()} account, workflows & recent calls for all STT/LLM/TTS endpoints...[/cyan]"
        ):
            # 2a. Account / workflow configuration (e.g. Dograh /user/configurations/user & /workflow/fetch/{id})
            spec_getter = getattr(client, "get_probe_service_specs", None)
            if callable(spec_getter):
                try:
                    for role, provider, custom_url in spec_getter(agents_to_check):
                        raw = custom_url or provider_default_url(role, provider)
                        if raw:
                            src = "platform" if custom_url else "default"
                            parsed = parse_endpoint_url(raw, role=role, provider=provider, source=src)
                            if parsed:
                                _add_unique([parsed])
                except RemoteClientError:
                    pass

            # 2b. Recent call traces across active agents/workflows
            for agent_item in agents_to_check:
                try:
                    runs = client.list_runs(agent_item.id, limit=2)
                except RemoteClientError:
                    continue
                for run_summary in runs:
                    try:
                        payload = client.fetch_run(agent_item.id, run_summary.id)
                        trace = self._analyzer.ingest_payload(payload)
                        trace_targets = self._resolver.resolve_from_trace(trace)
                        if trace_targets:
                            _add_unique(trace_targets)
                    except Exception:
                        continue

        # 3. If platform didn't yield STT/LLM/TTS (e.g., 0 calls or expired Free traces), help user supplement cleanly
        has_pipeline_roles = any(t.role in ("stt", "llm", "tts") for t in targets)
        if interactive and not has_pipeline_roles:
            found_summary = ", ".join(f"{t.provider} ({t.host})" for t in targets) or "server"
            self._console.print(
                f"[dim]Discovered {found_summary}, but no recent call trace spans had STT/LLM/TTS provider info.[/dim]"
            )
            self._console.print(
                Panel(
                    "[bold]Add your STT / LLM / TTS stack to probe?[/bold]\n"
                    "  [cyan]1.[/cyan] Include standard cloud stack  [dim](Deepgram STT + OpenAI LLM + Cartesia TTS)[/dim]\n"
                    "  [cyan]2.[/cyan] Scan a local project folder   [dim](to pull exact STT/LLM/TTS from code/.env)[/dim]\n"
                    "  [cyan]3.[/cyan] Enter custom URLs\n"
                    "  [cyan]4.[/cyan] Probe only the server URL     [dim](skip STT/LLM/TTS)[/dim]",
                    border_style="cyan",
                    expand=False,
                )
            )
            extra = typer.prompt("Choose 1, 2, 3, or 4", default="1").strip().lower()
            if extra == "1":
                _add_unique(self._default_stack_targets())
            elif extra == "2":
                _, local_targets = self._resolve_local_targets(status_console=status_console)
                _add_unique(local_targets)
            elif extra == "3":
                _, custom_targets = self._prompt_custom_urls()
                _add_unique(custom_targets)

        label = resolved_url or f"{platform}://cloud"
        return label, targets, topology_mode

    def _resolve_local_targets(self, *, status_console: Console) -> tuple[str | None, list[EndpointTarget]]:
        default_dir = "." if Path.cwd().resolve() != Path.home().resolve() else ""
        prompt_msg = "Path to Voice AI project folder (or q to go back)"
        folder_str = (
            typer.prompt(prompt_msg, default=default_dir).strip()
            if default_dir
            else typer.prompt(prompt_msg).strip()
        )
        if folder_str.lower() in ("q", "quit"):
            return None, []
        try:
            with status_console.status("[cyan]Discovering Voice AI endpoints...[/cyan]"):
                return self._runner.resolve_targets(Path(folder_str))
        except FileNotFoundError as exc:
            self._console.print(f"[bold red]Not found:[/bold red] {exc}")
            return None, []

    def _resolve_quick_or_custom_targets(self) -> tuple[str, list[EndpointTarget]]:
        self._console.print(
            Panel(
                "[bold]Quick / Custom Network Probe[/bold]\n"
                "  [cyan]1.[/cyan] Standard Cloud Stack  [dim](Deepgram STT + OpenAI LLM + Cartesia TTS)[/dim]\n"
                "  [cyan]2.[/cyan] Enter custom URLs     [dim](your own STT, LLM, TTS, or server URLs)[/dim]",
                border_style="cyan",
                expand=False,
            )
        )
        choice = typer.prompt("Choose 1 or 2", default="1").strip().lower()
        if choice == "2":
            return self._prompt_custom_urls()
        return "quick-cloud-stack", self._default_stack_targets()

    def _prompt_custom_urls(self) -> tuple[str, list[EndpointTarget]]:
        targets: list[EndpointTarget] = []
        for role, example in (
            ("stt", "wss://api.deepgram.com/v1/listen"),
            ("llm", "https://api.openai.com/v1/models"),
            ("tts", "wss://api.cartesia.ai/tts/websocket"),
            ("transport", ""),
        ):
            hint = f" (blank to skip)" if not example else f" (e.g. {example}, or blank to skip)"
            val = typer.prompt(f"Enter {role.upper()} URL{hint}", default="").strip()
            if val:
                parsed = parse_endpoint_url(val, role=role, source="cli")
                if parsed:
                    targets.append(parsed)
        return "custom-endpoints", targets

    @staticmethod
    def _default_stack_targets() -> list[EndpointTarget]:
        out: list[EndpointTarget] = []
        for role, provider, raw_url in _QUICK_CLOUD_URLS:
            parsed = parse_endpoint_url(raw_url, role=role, provider=provider, source="default")
            if parsed is not None:
                out.append(parsed)
        return out

    def _emit_report(
        self,
        report: ProbeReport,
        *,
        output_format: str,
        detailed: bool = False,
    ) -> None:
        if output_format == "json":
            typer.echo(report.model_dump_json(indent=2))
        elif output_format == "md":
            typer.echo(ProbeMarkdownReporter().format(report))
        else:
            ProbeTerminalHudReporter(console=self._console, detailed=detailed).render(report)
