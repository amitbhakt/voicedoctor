"""Exhaustive tests for Phase 2 live network probing (`voicedoctor probe`)."""

from __future__ import annotations

import asyncio
import json
from io import StringIO
from pathlib import Path
import socket

from typing import Any

import pytest
import typer
from rich.console import Console
from typer.testing import CliRunner

from voicedoctor.cli import app
from voicedoctor.hud import ProbeMarkdownReporter, ProbeTerminalHudReporter
from voicedoctor.probe import (
    AsyncNetworkProber,
    EndpointResolver,
    EndpointTarget,
    InteractiveProbeSession,
    NetworkProbeRunner,
    ProbeRuleRegistry,
    parse_endpoint_url,
    provider_default_url,
)
from voicedoctor.probe.prober import BaseEndpointProber
from voicedoctor.remote import CredentialStore, InteractiveCloudSession, LiveKitCloudClient
from voicedoctor.remote.base import BaseRemoteClient, RemoteAgent, RemoteRunSummary
from voicedoctor.schema import EndpointProbeResult, EvidenceGrade, ProbeReport, Severity
from voicedoctor.trace.models import CallServiceSnapshot, CallTrace


def test_parse_endpoint_url_and_resolver_from_project_and_cli(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "OPENAI_BASE_URL=https://custom-llm.internal:8443/v1\n"
        "LIVEKIT_URL=wss://demo-proj.livekit.cloud\n"
        "GROQ_API_KEY=gsk_test_ignored\n",
        encoding="utf-8",
    )
    (tmp_path / "bot.py").write_text(
        "from pipecat.services.deepgram.stt import DeepgramSTTService\n"
        "from pipecat.services.cartesia.tts import CartesiaTTSService\n"
        "stt = DeepgramSTTService(api_key='x')\n"
        "tts = CartesiaTTSService(api_key='y')\n",
        encoding="utf-8",
    )

    runner = NetworkProbeRunner()
    resolved_path, targets = runner.resolve_targets(tmp_path)
    assert resolved_path == str(tmp_path.resolve())

    by_role = {(t.role, t.provider): t for t in targets}
    assert ("stt", "deepgram") in by_role
    assert by_role[("stt", "deepgram")].source == "default"
    assert ("tts", "cartesia") in by_role
    assert by_role[("tts", "cartesia")].scheme == "wss"
    assert ("llm", "openai") in by_role
    assert by_role[("llm", "openai")].host == "custom-llm.internal"
    assert by_role[("llm", "openai")].port == 8443
    assert ("transport", "livekit") in by_role
    # Env-only Groq LLM should also be resolved since no CLI --llm override was given
    assert ("llm", "groq") in by_role

    # CLI --llm override suppresses project LLM targets for that role
    _, cli_targets = runner.resolve_targets(tmp_path, llm_urls=["http://127.0.0.1:9000/v1"])
    llm_hosts = [t.host for t in cli_targets if t.role == "llm"]
    assert llm_hosts == ["127.0.0.1"]

    # Unexpanded env templates and 0.0.0.0 bind addresses are ignored safely
    assert parse_endpoint_url("https://${PUBLIC_HOST}/ws") is None
    assert parse_endpoint_url("http://0.0.0.0:8000/v1") is None


def test_async_network_prober_loopback_http_ws_and_unreachable() -> None:
    async def _run() -> tuple[EndpointProbeResult, EndpointProbeResult, EndpointProbeResult]:
        async def handle_conn(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                req = await reader.readuntil(b"\r\n\r\n")
            except Exception:
                writer.close()
                return
            if b"Upgrade: websocket" in req or b"upgrade: websocket" in req:
                writer.write(
                    b"HTTP/1.1 101 Switching Protocols\r\n"
                    b"Upgrade: websocket\r\n"
                    b"Connection: Upgrade\r\n"
                    b"fly-region: iad\r\n\r\n"
                )
            else:
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Length: 0\r\n"
                    b"cf-ray: 8abc123456-SJC\r\n"
                    b"Connection: close\r\n\r\n"
                )
            await writer.drain()
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), timeout=0.5)
            except Exception:
                pass

        server = await asyncio.start_server(handle_conn, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]

        # Reserve an unused port for the unreachable failure test
        unused_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        unused_sock.bind(("127.0.0.1", 0))
        unused_port = unused_sock.getsockname()[1]
        unused_sock.close()

        try:
            prober = AsyncNetworkProber()
            http_target = parse_endpoint_url(f"http://127.0.0.1:{port}/v1/models", role="llm", provider="openai")
            ws_target = parse_endpoint_url(f"ws://127.0.0.1:{port}/v1/listen", role="stt", provider="deepgram")
            dead_target = EndpointTarget(
                role="tts",
                provider="cartesia",
                url=f"http://127.0.0.1:{unused_port}/",
                host="127.0.0.1",
                port=unused_port,
                scheme="http",
                path="/",
                source="cli",
            )
            assert http_target is not None and ws_target is not None
            res_http, res_ws, res_dead = await prober.probe_all(
                [http_target, ws_target, dead_target],
                samples=3,
                timeout_secs=2.0,
            )
            return res_http, res_ws, res_dead
        finally:
            await asyncio.sleep(0.02)
            server.close()
            await server.wait_closed()

    res_http, res_ws, res_dead = asyncio.run(_run())

    assert res_http.reachable is True
    assert res_http.status_code == 200
    assert res_http.edge_hint == "cf:SJC"
    assert len(res_http.warm_rtts_ms) == 3
    assert res_http.cold_total_ms is not None and res_http.warm_p50_ms is not None

    assert res_ws.reachable is True
    assert res_ws.status_code == 101
    assert res_ws.edge_hint == "fly-region=iad"

    assert res_dead.reachable is False
    assert res_dead.error is not None


def test_probe_rule_registry_all_rules_and_probed_evidence_grade() -> None:
    endpoints = [
        EndpointProbeResult(
            role="stt",
            provider="deepgram",
            url="wss://api.deepgram.com/v1/listen",
            host="api.deepgram.com",
            port=443,
            scheme="wss",
            source="default",
            dns_ms=10.0,
            tcp_ms=250.0,
            tls_ms=220.0,
            handshake_ms=180.0,
            cold_total_ms=660.0,
            warm_rtts_ms=[240.0, 250.0, 320.0],
            warm_p50_ms=250.0,
            warm_p95_ms=320.0,
            jitter_ms=70.0,
            reconnect_tax_ms=410.0,
            reachable=True,
        ),
        EndpointProbeResult(
            role="llm",
            provider="openai",
            url="https://api.openai.com/v1/models",
            host="api.openai.com",
            port=443,
            scheme="https",
            source="default",
            dns_ms=5.0,
            tcp_ms=50.0,
            tls_ms=130.0,
            handshake_ms=90.0,
            cold_total_ms=275.0,
            warm_rtts_ms=[50.0, 52.0],
            warm_p50_ms=50.0,
            warm_p95_ms=52.0,
            jitter_ms=2.0,
            reconnect_tax_ms=225.0,
            reachable=True,
        ),
        EndpointProbeResult(
            role="tts",
            provider="cartesia",
            url="wss://bad.local:9999/tts",
            host="bad.local",
            port=9999,
            scheme="wss",
            source="cli",
            reachable=False,
            error="ConnectionRefusedError",
        ),
    ]

    findings = ProbeRuleRegistry().evaluate(endpoints)
    rule_ids = {f.rule_id for f in findings}
    assert {
        "PROBE_ENDPOINT_UNREACHABLE",
        "PROBE_HIGH_TCP_RTT",
        "PROBE_COLD_RECONNECT_PENALTY",
        "PROBE_HIGH_NETWORK_JITTER",
        "PROBE_TLS_PROXY_OVERHEAD",
        "PROBE_CASCADE_NETWORK_BUDGET",
    }.issubset(rule_ids)
    assert all(f.evidence_grade == EvidenceGrade.PROBED_NETWORK for f in findings)


def test_probe_hud_and_cli_end_to_end_json_md_and_strict(tmp_path: Path) -> None:
    report = ProbeReport(
        tool_version="1.0.0",
        target_path=str(tmp_path),
        samples_per_endpoint=3,
        cascade_warm_rtt_ms=35.0,
        cascade_cold_setup_ms=110.0,
        endpoints=[
            EndpointProbeResult(
                role="stt",
                provider="deepgram",
                url="wss://127.0.0.1:443",
                host="127.0.0.1",
                port=443,
                scheme="wss",
                dns_ms=0.0,
                tcp_ms=15.0,
                tls_ms=25.0,
                handshake_ms=20.0,
                cold_total_ms=60.0,
                warm_rtts_ms=[14.0, 15.0, 16.0],
                warm_p50_ms=15.0,
                warm_p95_ms=16.0,
                jitter_ms=1.0,
                reconnect_tax_ms=45.0,
                edge_hint="cf:DEL",
                reachable=True,
            )
        ],
        score=100,
        findings=[],
        summary_counts={"critical": 0, "warning": 0, "info": 0},
    )

    buf = StringIO()
    ProbeTerminalHudReporter(console=Console(file=buf, force_terminal=False, width=120)).render(report)
    rendered = buf.getvalue()
    assert "Live Network RTT Probe HUD" in rendered
    assert "127.0.0.1 (cf:DEL)" in rendered

    md = ProbeMarkdownReporter().format(report)
    assert "voicedoctor Live Network Probe Report" in md
    assert "deepgram" in md

    # Run CLI against a dead loopback port to verify JSON + --strict exit code 1 offline
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    dead_port = sock.getsockname()[1]
    sock.close()

    runner = CliRunner()
    res_json = runner.invoke(
        app,
        ["probe", "--llm", f"http://127.0.0.1:{dead_port}", "--samples", "1", "--format", "json", "--strict"],
    )
    assert res_json.exit_code == 1
    parsed = json.loads(res_json.output)
    assert parsed["endpoints"][0]["reachable"] is False
    assert parsed["findings"][0]["rule_id"] == "PROBE_ENDPOINT_UNREACHABLE"
    assert parsed["findings"][0]["evidence_grade"] == EvidenceGrade.PROBED_NETWORK.value


class _StubProber(BaseEndpointProber):
    def __init__(self) -> None:
        self.probed_targets: list[EndpointTarget] = []

    async def probe_all(
        self,
        targets: Any,
        *,
        samples: int = 5,
        timeout_secs: float = 5.0,
    ) -> list[EndpointProbeResult]:
        t_list = list(targets)
        self.probed_targets.extend(t_list)
        return [
            EndpointProbeResult(
                role=t.role,
                provider=t.provider,
                url=t.url,
                host=t.host,
                port=t.port,
                scheme=t.scheme,
                source=t.source,
                dns_ms=2.0,
                tcp_ms=12.0,
                tls_ms=18.0,
                handshake_ms=15.0,
                cold_total_ms=47.0,
                warm_rtts_ms=[12.0] * samples,
                warm_p50_ms=12.0,
                warm_p95_ms=12.0,
                jitter_ms=0.0,
                reconnect_tax_ms=35.0,
                reachable=True,
            )
            for t in t_list
        ]


class _FakePlatformClient(BaseRemoteClient):
    def __init__(self, agents: list[RemoteAgent], runs: list[RemoteRunSummary], payload: dict[str, Any]) -> None:
        self._agents = agents
        self._runs = runs
        self._payload = payload

    def list_agents(self) -> list[RemoteAgent]:
        return self._agents

    def list_runs(self, agent_id: int | str = 1, limit: int = 10) -> list[RemoteRunSummary]:
        return self._runs

    def fetch_run(self, agent_id: int | str, run_id: int | str) -> dict[str, Any]:
        return self._payload


def test_resolve_from_trace_and_provider_default_url() -> None:
    assert provider_default_url("stt", "deepgram-nova") == "wss://api.deepgram.com/v1/listen"
    trace = CallTrace(
        call_id="c1",
        source_format="dograh_run",
        services={
            "stt": CallServiceSnapshot(role="stt", provider="deepgram"),
            "llm": CallServiceSnapshot(role="llm", provider="openai", base_url="https://vllm.mycorp.com/v1"),
            "tts": CallServiceSnapshot(role="tts", provider="cartesia"),
        },
    )
    targets = EndpointResolver().resolve_from_trace(
        trace,
        transport_url="https://app.dograh.com",
        transport_provider="dograh",
    )
    by_role = {t.role: t for t in targets}
    assert by_role["transport"].host == "app.dograh.com"
    assert by_role["stt"].host == "api.deepgram.com"
    assert by_role["llm"].host == "vllm.mycorp.com"
    assert by_role["tts"].host == "api.cartesia.ai"


def test_interactive_probe_session_dograh_and_livekit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Interactive Dograh choice: connects, saves key, pulls STT/LLM/TTS, and second run reuses key with ZERO key prompt
    dograh_payload = {
        "id": 99,
        "mode": "smallwebrtc",
        "is_completed": True,
        "realtime_feedback_events": [],
        "model_configuration_snapshot": {
            "services": {
                "stt": {"provider": "deepgram"},
                "llm": {"provider": "openai"},
                "tts": {"provider": "cartesia"},
            }
        },
    }
    fake_dograh = _FakePlatformClient(
        agents=[RemoteAgent(id=1, name="Support Bot", total_runs=1)],
        runs=[RemoteRunSummary(id=99, name="WR-99", agent_id=1, is_completed=True)],
        payload=dograh_payload,
    )
    prober_dograh = _StubProber()
    store_dograh = CredentialStore(path=tmp_path / "cfg1.json")
    cloud_dograh = InteractiveCloudSession(
        console=Console(file=StringIO(), force_terminal=False),
        store=store_dograh,
        dograh_factory=lambda k, u: fake_dograh,
    )
    # First run: mode='1' (Dograh), paste api_key='dg_k' ; Confirm: save key=True
    prompts = iter(["1", "dg_k"])
    monkeypatch.setattr(typer, "prompt", lambda *a, **kw: next(prompts))
    monkeypatch.setattr(typer, "confirm", lambda *a, **kw: True)

    probe_sess = InteractiveProbeSession(
        console=Console(file=StringIO(), force_terminal=False),
        cloud_session=cloud_dograh,
        runner=NetworkProbeRunner(prober=prober_dograh),
    )
    report = probe_sess.run(samples=2, interactive=True)
    assert report is not None
    assert store_dograh.load("dograh") is not None
    roles = {t.role for t in prober_dograh.probed_targets}
    assert {"transport", "stt", "llm", "tts"}.issubset(roles)

    # Second run: only chooses mode='1' (Dograh) — NO key prompt and NO confirm prompt!
    prompts_second = iter(["1"])
    monkeypatch.setattr(typer, "prompt", lambda *a, **kw: next(prompts_second))
    monkeypatch.setattr(
        typer,
        "confirm",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should not confirm saved key")),
    )
    probe_sess_2 = InteractiveProbeSession(
        console=Console(file=StringIO(), force_terminal=False),
        cloud_session=InteractiveCloudSession(
            console=Console(file=StringIO(), force_terminal=False),
            store=store_dograh,
            dograh_factory=lambda k, u: fake_dograh,
        ),
        runner=NetworkProbeRunner(prober=_StubProber()),
    )
    assert probe_sess_2.run(samples=2, interactive=True) is not None

    # 2. Interactive LiveKit choice: pulls project wss:// URL from `lk project list`, supplements stack when traces empty
    def fake_lk_cli(args: list[str]) -> str:
        if "project" in args:
            return json.dumps([{"name": "amit", "url": "wss://amit-demo.livekit.cloud"}])
        if "session" in args and "list" in args:
            return json.dumps({"items": [], "pageInfo": {}})
        return json.dumps([])

    lk_client = LiveKitCloudClient(use_cli=True, cli_runner=fake_lk_cli)
    prober_lk = _StubProber()
    cloud_lk = InteractiveCloudSession(
        console=Console(file=StringIO(), force_terminal=False),
        store=CredentialStore(path=tmp_path / "cfg2.json"),
        livekit_factory=lambda pid, tok, url, use_cli: lk_client,
        lk_available_fn=lambda: True,
    )
    # Prompts: mode='2' (LiveKit), connect mode='1' (lk CLI), extra stack='1' (standard STT/LLM/TTS)
    prompts_lk = iter(["2", "1", "1"])
    monkeypatch.setattr(typer, "prompt", lambda *a, **kw: next(prompts_lk))

    probe_lk = InteractiveProbeSession(
        console=Console(file=StringIO(), force_terminal=False),
        cloud_session=cloud_lk,
        runner=NetworkProbeRunner(prober=prober_lk),
    )
    report_lk = probe_lk.run(samples=2, interactive=True)
    assert report_lk is not None
    assert any(t.host == "amit-demo.livekit.cloud" and t.role == "transport" for t in prober_lk.probed_targets)
    assert any(t.role == "stt" for t in prober_lk.probed_targets)

    # 3. `voicedoctor probe --platform dograh --api-key ... --format json` CLI path
    monkeypatch.setattr(
        "voicedoctor.remote.session.DograhCloudClient",
        lambda api_key, base_url: fake_dograh,
    )
    monkeypatch.setattr(
        NetworkProbeRunner,
        "probe_targets_sync",
        lambda self, targets, **kw: NetworkProbeRunner(prober=prober_dograh).build_report(
            results=[
                EndpointProbeResult(
                    role=t.role,
                    provider=t.provider,
                    url=t.url,
                    host=t.host,
                    port=t.port,
                    scheme=t.scheme,
                    dns_ms=1.0,
                    tcp_ms=10.0,
                    tls_ms=15.0,
                    handshake_ms=12.0,
                    cold_total_ms=38.0,
                    warm_rtts_ms=[10.0],
                    warm_p50_ms=10.0,
                    warm_p95_ms=10.0,
                    jitter_ms=0.0,
                    reconnect_tax_ms=28.0,
                    reachable=True,
                )
                for t in targets
            ],
            target_path=kw.get("target_path"),
            samples=kw.get("samples", 5),
        ),
    )
    res = CliRunner().invoke(
        app,
        ["probe", "--platform", "dograh", "--api-key", "dg_cli", "--format", "json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert any(ep["role"] == "transport" and ep["provider"] == "dograh" for ep in data["endpoints"])


def test_dograh_auto_discovers_user_config_workflow_overrides_and_cost_info() -> None:
    from voicedoctor.remote import DograhCloudClient
    from voicedoctor.trace.ingestors import DograhRunIngestor

    def fake_get(url: str, headers: dict[str, str], timeout: float) -> Any:
        if "/user/configurations/user" in url:
            return {
                "stt": {"provider": "deepgram", "model": "nova-2"},
                "llm": {"provider": "openai", "model": "gpt-4o-mini"},
                "tts": {"provider": "cartesia", "model": "sonic-2"},
            }
        if "/workflow/fetch/10641" in url:
            return {
                "id": 10641,
                "workflow_configurations": {
                    "model_configuration_override": {
                        "llm": {"provider": "groq", "base_url": "https://api.groq.com/openai/v1"}
                    }
                },
            }
        return []

    client = DograhCloudClient(api_key="dg_test", http_get=fake_get)
    specs = client.get_probe_service_specs([RemoteAgent(id=10641, name="Easytraveldeal", total_runs=45)])
    assert ("stt", "deepgram", None) in specs
    assert ("llm", "openai", None) in specs
    assert ("tts", "cartesia", None) in specs
    assert ("llm", "groq", "https://api.groq.com/openai/v1") in specs

    # Even when model_configuration_snapshot is missing in old runs, cost_info & processor names resolve services
    trace = DograhRunIngestor().ingest(
        {
            "id": 500,
            "realtime_feedback_events": [
                {
                    "type": "rtf-ttfb-metric",
                    "turn": 1,
                    "payload": {"kind": "stt", "processor": "DeepgramSTTService", "ttfb_seconds": 0.15},
                }
            ],
            "cost_info": {
                "llm": {"provider": "anthropic"},
                "tts": {"provider": "elevenlabs"},
            },
        }
    )
    assert trace.services["stt"].provider == "deepgram"
    assert trace.services["llm"].provider == "anthropic"
    assert trace.services["tts"].provider == "elevenlabs"


def test_geo_resolver_cross_continent_rule_and_simple_vs_detailed_huds() -> None:
    from voicedoctor.hud import TraceTerminalHudReporter
    from voicedoctor.probe import GeoLocation, GeoResolver, infer_edge_pop_location
    from voicedoctor.schema import AnalyzeReport, Category, Finding, TurnSummary

    pop = infer_edge_pop_location("cf:DEL", "api.openai.com")
    assert pop is not None and pop.country_code == "IN" and "Delhi" in pop.label

    def fake_geo_fetch(url: str, body: bytes | None, timeout: float) -> Any:
        if body is None:
            return {
                "status": "success",
                "city": "Delhi",
                "country": "India",
                "countryCode": "IN",
                "continentCode": "AS",
                "isp": "Reliance Jio",
                "org": "",
            }
        return [
            {
                "query": "104.18.1.2",
                "status": "success",
                "city": "Ashburn",
                "country": "United States",
                "countryCode": "US",
                "continentCode": "NA",
                "isp": "Amazon Technologies",
                "org": "AWS",
            }
        ]

    geo = GeoResolver(enabled=True, fetcher=fake_geo_fetch)
    endpoints = [
        EndpointProbeResult(
            role="stt",
            provider="deepgram",
            url="wss://api.deepgram.com",
            host="api.deepgram.com",
            port=443,
            scheme="wss",
            resolved_ip="104.18.1.2",
            dns_ms=10.0,
            tcp_ms=250.0,
            tls_ms=250.0,
            handshake_ms=250.0,
            cold_total_ms=760.0,
            warm_rtts_ms=[250.0, 260.0],
            warm_p50_ms=250.0,
            warm_p95_ms=260.0,
            jitter_ms=10.0,
            reconnect_tax_ms=510.0,
            reachable=True,
        ),
        EndpointProbeResult(
            role="llm",
            provider="openai",
            url="https://api.openai.com",
            host="api.openai.com",
            port=443,
            scheme="https",
            resolved_ip="127.0.0.1",
            edge_hint="cf:DEL",
            dns_ms=5.0,
            tcp_ms=7.0,
            tls_ms=14.0,
            handshake_ms=100.0,
            cold_total_ms=126.0,
            warm_rtts_ms=[7.0],
            warm_p50_ms=7.0,
            warm_p95_ms=7.0,
            jitter_ms=0.0,
            reconnect_tax_ms=119.0,
            reachable=True,
        ),
    ]
    runner = NetworkProbeRunner(geo_resolver=geo)
    report = runner.build_report(results=endpoints, target_path="probe://test", samples=2)
    assert report.origin_label == "Delhi, India"
    assert report.endpoints[0].region_label == "Ashburn, United States (AWS)"
    assert any(f.rule_id == "PROBE_CROSS_REGION_HOP" for f in report.findings)

    # Default simple HUD vs --details HUD
    buf_simple = StringIO()
    ProbeTerminalHudReporter(console=Console(file=buf_simple, force_terminal=False, width=100), detailed=False).render(report)
    out_simple = buf_simple.getvalue()
    assert "Where Your Voice Data Travels" in out_simple
    assert "What To Fix Next" in out_simple
    assert "Ashburn, United States (AWS)" in out_simple

    buf_detail = StringIO()
    ProbeTerminalHudReporter(console=Console(file=buf_detail, force_terminal=False, width=120), detailed=True).render(report)
    assert "Endpoint Handshake & Steady-State RTT Breakdown" in buf_detail.getvalue()

    # Trace HUD simple vs detailed
    trace_rep = AnalyzeReport(
        tool_version="1.0.0",
        target_path="call.json",
        source_format="dograh_run",
        call_id="WR-9",
        duration_secs=52.0,
        providers_detected=["deepgram", "openai"],
        p50_turn_latency_ms=990.0,
        max_turn_latency_ms=2180.0,
        score=70,
        turns=[
            TurnSummary(
                turn_number=1,
                user_text_preview="Hello there",
                user_to_bot_latency_ms=2180.0,
                stt_ttfb_ms=1400.0,
                llm_ttfb_ms_list=[605.0],
                tts_ttfb_ms=120.0,
            )
        ],
        findings=[
            Finding(
                rule_id="TRACE_HIGH_TURN_LATENCY",
                title="Turn 1 response latency spiked to 2.18s",
                severity=Severity.WARNING,
                category=Category.INFRA,
                evidence_grade=EvidenceGrade.MEASURED_LIVE,
                impact="STT wait delayed response",
                fix="Enable interim transcripts",
            ),
            Finding(
                rule_id="TRACE_STT_BILLED_OVER_SILENCE",
                title="STT billed 50.9s of a 52s call",
                severity=Severity.WARNING,
                category=Category.STT,
                evidence_grade=EvidenceGrade.MEASURED_LIVE,
                impact="Continuous audio billed",
                fix="Mute STT during bot speech",
            ),
        ],
        summary_counts={"critical": 0, "warning": 2, "info": 0},
    )
    t_simple = StringIO()
    TraceTerminalHudReporter(console=Console(file=t_simple, force_terminal=False, width=100), detailed=False).render(trace_rep)
    s_txt = t_simple.getvalue()
    assert "Call Timeline" in s_txt
    assert "Why Replies Felt Slow" in s_txt
    assert "Extra Cost Leaks" in s_txt

    t_det = StringIO()
    TraceTerminalHudReporter(console=Console(file=t_det, force_terminal=False, width=120), detailed=True).render(trace_rep)
    assert "Turn-by-Turn Waterfall" in t_det.getvalue()


def test_managed_cloud_topology_and_dograh_health_discovery() -> None:
    from voicedoctor.probe import GeoResolver
    from voicedoctor.remote import DograhCloudClient

    def fake_get(url: str, headers: dict[str, str], timeout: float) -> Any:
        if url.endswith("/health"):
            return {
                "status": "ok",
                "deployment_mode": "saas",
                "backend_api_endpoint": "https://api.dograh.com",
            }
        return []

    client = DograhCloudClient(api_key="dg_k", base_url="https://app.dograh.com", http_get=fake_get)
    backend_url, is_managed = client.get_server_probe_info()
    assert backend_url == "https://api.dograh.com"
    assert is_managed is True

    def fake_geo(url: str, body: bytes | None, timeout: float) -> Any:
        if body is None:
            return {
                "status": "success",
                "city": "New Delhi",
                "country": "India",
                "countryCode": "IN",
                "continentCode": "AS",
                "isp": "Jio",
                "org": "",
            }
        return [
            {
                "query": "18.221.249.165",
                "status": "success",
                "city": "Columbus",
                "country": "United States",
                "countryCode": "US",
                "continentCode": "NA",
                "isp": "Amazon",
                "org": "AWS EC2 (us-east-2)",
            },
            {
                "query": "104.18.1.2",
                "status": "success",
                "city": "Sacramento",
                "country": "United States",
                "countryCode": "US",
                "continentCode": "NA",
                "isp": "Deepgram",
                "org": "",
            },
        ]

    eps = [
        EndpointProbeResult(
            role="transport",
            provider="dograh",
            url="https://api.dograh.com",
            host="api.dograh.com",
            port=443,
            scheme="https",
            resolved_ip="18.221.249.165",
            dns_ms=6.0,
            tcp_ms=260.0,
            tls_ms=300.0,
            handshake_ms=200.0,
            cold_total_ms=766.0,
            warm_rtts_ms=[260.0],
            warm_p50_ms=260.0,
            warm_p95_ms=260.0,
            jitter_ms=0.0,
            reconnect_tax_ms=506.0,
            reachable=True,
        ),
        EndpointProbeResult(
            role="stt",
            provider="deepgram",
            url="wss://api.deepgram.com",
            host="api.deepgram.com",
            port=443,
            scheme="wss",
            resolved_ip="104.18.1.2",
            dns_ms=10.0,
            tcp_ms=250.0,
            tls_ms=250.0,
            handshake_ms=250.0,
            cold_total_ms=760.0,
            warm_rtts_ms=[250.0],
            warm_p50_ms=250.0,
            warm_p95_ms=250.0,
            jitter_ms=0.0,
            reconnect_tax_ms=510.0,
            reachable=True,
        ),
    ]
    report = NetworkProbeRunner(geo_resolver=GeoResolver(enabled=True, fetcher=fake_geo)).build_report(
        results=eps,
        target_path="https://app.dograh.com",
        samples=2,
        topology_mode="managed_cloud",
    )
    assert report.topology_mode == "managed_cloud"
    assert report.server_location == "Columbus, United States (AWS)"
    # Must NOT emit false laptop->Deepgram RTT/cold/cascade findings in managed_cloud mode
    assert not any(
        f.metadata.get("provider") == "deepgram" and f.rule_id in ("PROBE_HIGH_TCP_RTT", "PROBE_COLD_RECONNECT_PENALTY")
        for f in report.findings
    )
    buf = StringIO()
    ProbeTerminalHudReporter(console=Console(file=buf, force_terminal=False, width=110)).render(report)
    rendered = buf.getvalue()
    assert "Leg 1" in rendered and "Leg 2" in rendered
    assert "Same region as Server" in rendered
