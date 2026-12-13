"""Exhaustive tests for Phase 2 live network probing (`voicedoctor probe`)."""

from __future__ import annotations

import asyncio
import json
from io import StringIO
from pathlib import Path
import socket

from rich.console import Console
from typer.testing import CliRunner

from voicedoctor.cli import app
from voicedoctor.hud import ProbeMarkdownReporter, ProbeTerminalHudReporter
from voicedoctor.probe import (
    AsyncNetworkProber,
    EndpointResolver,
    EndpointTarget,
    NetworkProbeRunner,
    ProbeRuleRegistry,
    parse_endpoint_url,
)
from voicedoctor.schema import EndpointProbeResult, EvidenceGrade, ProbeReport, Severity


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
        tool_version="0.1.0",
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
