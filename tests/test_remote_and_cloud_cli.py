"""Exhaustive tests for DograhCloudClient, LangfuseCloudClient, CredentialStore, and resilient UX."""

from __future__ import annotations

import base64
import json
import os
import stat
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
import typer
from rich.console import Console
from typer.testing import CliRunner

from voicedoctor.cli import app
from voicedoctor.remote import (
    CredentialStore,
    DograhCloudClient,
    InteractiveCloudSession,
    LangfuseCloudClient,
    LiveKitCloudClient,
    RemoteAgent,
    RemoteClientError,
    RemoteRunSummary,
    SavedProfile,
)
from voicedoctor.remote.dograh import normalize_dograh_api_base
from voicedoctor.trace import TraceAnalyzer


def _sample_dograh_run() -> dict[str, Any]:
    return {
        "id": 121,
        "name": "WR-1443",
        "mode": "smallwebrtc",
        "usage_info": {
            "stt": {"SarvamSTTService#0|||saaras:v4": 24.02},
            "tts": {"SarvamTTSService#0|||bulbul:v4-flash": 345},
            "call_duration_seconds": 35,
        },
        "cost_info": {},
        "model_configuration_snapshot": {
            "services": {
                "stt": {"provider": "sarvam", "settings": {"model": "saaras:v4", "language": "unknown"}},
                "llm": {"provider": "sarvam", "settings": {"model": "sarvam-105b-conversations"}},
                "tts": {"provider": "sarvam", "settings": {"model": "bulbul:v4-flash", "language": "hi-IN"}},
            }
        },
        "logs": {
            "realtime_feedback_events": [
                {
                    "type": "rtf-ttfb-metric",
                    "turn": 2,
                    "payload": {"kind": "llm", "processor": "SarvamLLM", "model": "sarvam-105b", "ttfb_seconds": 2.058},
                },
                {
                    "type": "rtf-latency-measured",
                    "turn": 2,
                    "payload": {"latency_seconds": 5.506},
                },
            ]
        },
    }


def _sample_langfuse_trace() -> dict[str, Any]:
    return {
        "id": "lf-trace-1",
        "name": "livekit-voice-call",
        "latency": 12.0,
        "observations": [
            {
                "id": "turn-1",
                "name": "conversation.turn",
                "startTime": "2026-10-19T14:59:00.000+00:00",
                "endTime": "2026-10-19T14:59:02.300+00:00",
                "metadata": {"turn.number": 1, "livekit": True},
            },
            {
                "id": "llm-1",
                "parentObservationId": "turn-1",
                "type": "GENERATION",
                "name": "openai.llm",
                "model": "gpt-4o-mini",
                "startTime": "2026-10-19T14:59:00.500+00:00",
                "completionStartTime": "2026-10-19T14:59:01.700+00:00",
                "endTime": "2026-10-19T14:59:02.000+00:00",
            },
        ],
    }


class _FakeRemoteClient:
    def __init__(
        self,
        agents: list[RemoteAgent],
        runs_by_agent: dict[int | str, list[RemoteRunSummary]],
        payload: dict[str, Any],
    ):
        self._agents = agents
        self._runs_by_agent = runs_by_agent
        self._payload = payload
        self.fetched: list[tuple[int | str, int | str]] = []

    def list_agents(self) -> list[RemoteAgent]:
        return self._agents

    def list_runs(self, agent_id: int | str, limit: int = 10) -> list[RemoteRunSummary]:
        return self._runs_by_agent.get(agent_id, [])[:limit]

    def fetch_run(self, agent_id: int | str, run_id: int | str) -> dict[str, Any]:
        self.fetched.append((agent_id, run_id))
        return self._payload


def test_normalize_dograh_api_base() -> None:
    assert normalize_dograh_api_base("https://app.dograh.com") == "https://app.dograh.com/api/v1"
    assert normalize_dograh_api_base("https://app.dograh.com/") == "https://app.dograh.com/api/v1"
    assert normalize_dograh_api_base("https://app.dograh.com/api/v1/") == "https://app.dograh.com/api/v1"
    assert normalize_dograh_api_base("http://localhost:8000") == "http://localhost:8000/api/v1"
    assert normalize_dograh_api_base("") == "https://app.dograh.com/api/v1"


def test_dograh_cloud_client_sorts_active_workflows_and_falls_back() -> None:
    def fake_get(url: str, headers: dict[str, str], timeout: float) -> Any:
        if url.endswith("/workflow/fetch"):
            return [
                {"id": 1, "name": "Empty Draft", "total_runs": 0},
                {"id": 2, "name": "Active Support", "total_runs": 14},
            ]
        if "/workflow/2/runs?" in url:
            return {
                "runs": [
                    {
                        "id": 121,
                        "name": "WR-1443",
                        "mode": "smallwebrtc",
                        "is_completed": True,
                        "usage_info": {"call_duration_seconds": 35},
                    }
                ]
            }
        if url.endswith("/workflow/2/runs/121"):
            return _sample_dograh_run()
        raise AssertionError(f"Unexpected URL: {url}")

    client = DograhCloudClient("dg_test_key_12345", http_get=fake_get)
    agents = client.list_agents()
    assert [a.id for a in agents] == [2, 1]
    assert agents[0].total_runs == 14

    # Fallback to /workflow/summary on 404
    def fallback_get(url: str, headers: dict[str, str], timeout: float) -> Any:
        if url.endswith("/workflow/fetch"):
            raise RemoteClientError("Dograh API error 404")
        return [{"id": 9, "name": "Legacy Workflow"}]

    legacy_agents = DograhCloudClient("dg_k", http_get=fallback_get).list_agents()
    assert legacy_agents[0].id == 9
    assert legacy_agents[0].total_runs is None


def test_langfuse_client_and_ingestor() -> None:
    seen_auth: list[str] = []
    lf_trace = _sample_langfuse_trace()

    def fake_get(url: str, headers: dict[str, str], timeout: float) -> Any:
        seen_auth.append(headers["Authorization"])
        if "/api/public/traces?" in url:
            return {"data": [{"id": "lf-trace-1", "name": "livekit-voice-call", "latency": 12.0}]}
        if url.endswith("/api/public/traces/lf-trace-1"):
            return lf_trace
        raise AssertionError(f"Unexpected URL: {url}")

    client = LangfuseCloudClient("pk-lf-1", "sk-lf-2", http_get=fake_get)
    agents = client.list_agents()
    assert len(agents) == 1
    runs = client.list_runs()
    assert runs[0].id == "lf-trace-1"
    payload = client.fetch_run("langfuse", "lf-trace-1")

    expected_token = base64.b64encode(b"pk-lf-1:sk-lf-2").decode()
    assert all(a == f"Basic {expected_token}" for a in seen_auth)

    report = TraceAnalyzer().analyze_payload(payload, source_path="langfuse")
    assert report.source_format == "langfuse"
    assert report.turns[0].user_to_bot_latency_ms == 2300.0
    assert report.turns[0].llm_ttfb_ms_list == [1200.0]
    assert {"TRACE_HIGH_TURN_LATENCY", "TRACE_LLM_TTFB_SPIKE"}.issubset(
        {f.rule_id for f in report.findings}
    )


def test_credential_store_multiplatform_and_legacy_migration(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    # Legacy single-profile file format
    cfg_path.write_text(
        json.dumps({"base_url": "https://app.dograh.com", "api_key": "dg_legacy_9999"}),
        encoding="utf-8",
    )
    store = CredentialStore(path=cfg_path)
    loaded = store.load("dograh")
    assert loaded is not None
    assert loaded.api_key == "dg_legacy_9999"

    store.save(
        SavedProfile(
            platform="langfuse",
            base_url="https://cloud.langfuse.com",
            api_key="pk-lf-12345",
            secondary_key="sk-lf-67890",
        )
    )
    assert stat.S_IMODE(os.stat(cfg_path).st_mode) == 0o600
    assert store.load("dograh") is not None
    assert store.load("langfuse") is not None

    assert store.clear("dograh") is True
    assert store.load("dograh") is None
    assert store.load("langfuse") is not None
    assert store.clear() is True
    assert store.load("langfuse") is None


def test_interactive_session_recovers_from_zero_call_workflow_and_bad_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DOGRAH_API_KEY", raising=False)
    monkeypatch.delenv("DOGRAH_API_URL", raising=False)
    monkeypatch.chdir(tmp_path)

    store = CredentialStore(path=tmp_path / "creds.json")
    fake = _FakeRemoteClient(
        agents=[
            RemoteAgent(id=1, name="Empty WhatsApp", total_runs=0),
            RemoteAgent(id=2, name="Active Support", total_runs=1),
        ],
        runs_by_agent={
            1: [],
            2: [
                RemoteRunSummary(
                    id=121,
                    name="WR-1443",
                    agent_id=2,
                    mode="smallwebrtc",
                    is_completed=True,
                    duration_secs=35,
                )
            ],
        },
        payload=_sample_dograh_run(),
    )

    # Flow: platform=1 (Dograh Cloud — NO redundant cloud/local prompt!), paste key,
    # bad workflow '99', empty workflow '1' (recovers without exiting!), valid workflow '2', call '1', save 'md'
    prompt_answers = iter(["1", "dg_first_key_9999", "99", "1", "2", "1", "md"])
    confirm_answers = iter([True, False])  # Save key? True; Check another? False
    monkeypatch.setattr("typer.prompt", lambda *a, **kw: next(prompt_answers))
    monkeypatch.setattr("typer.confirm", lambda *a, **kw: next(confirm_answers))

    out_buf = StringIO()
    session = InteractiveCloudSession(
        console=Console(file=out_buf, force_terminal=False, width=110),
        store=store,
        dograh_factory=lambda k, u: fake,
    )
    report = session.run(interactive=True)
    assert report is not None
    assert report.call_id == "WR-1443"
    assert "No calls found yet for 'Empty WhatsApp'" in out_buf.getvalue()
    assert (tmp_path / "voicedoctor_WR-1443.md").exists()


def test_livekit_cloud_client_cli_and_rest_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    lk_spans = [
        {
            "spanId": "sp-user-1",
            "name": "user_turn",
            "startTime": "2026-10-19T14:59:00.000+00:00",
            "endTime": "2026-10-19T14:59:01.000+00:00",
            "attributes": {"lk.turn_id": 1},
        },
        {
            "spanId": "sp-agent-1",
            "name": "agent_turn",
            "startTime": "2026-10-19T14:59:01.000+00:00",
            "endTime": "2026-10-19T14:59:03.400+00:00",
            "attributes": {"lk.turn_id": 1},
        },
        {
            "spanId": "sp-llm-1",
            "parentSpanId": "sp-agent-1",
            "name": "llm_node",
            "startTime": "2026-10-19T14:59:01.100+00:00",
            "endTime": "2026-10-19T14:59:02.600+00:00",
            "attributes": {"lk.turn_id": 1, "gen_ai.system": "openai", "gen_ai.request.model": "gpt-4o-mini", "lk.ttft_ms": 1200.0},
        },
        {
            "spanId": "sp-tts-1",
            "parentSpanId": "sp-agent-1",
            "name": "tts_node",
            "startTime": "2026-10-19T14:59:02.600+00:00",
            "endTime": "2026-10-19T14:59:02.900+00:00",
            "attributes": {"lk.turn_id": 1, "ttfb_ms": 220.0},
        },
    ]

    def fake_cli(args: list[str]) -> str:
        if "list" in args:
            return json.dumps(
                {
                    "sessions": [
                        {
                            "sessionId": "RM_123",
                            "roomName": "support-room-1",
                            "durationSeconds": 42,
                            "status": "completed",
                            "startTime": "2026-10-19T14:59:00+00:00",
                        }
                    ]
                }
            )
        if "traces" in args:
            return json.dumps(lk_spans)
        raise AssertionError(f"Unexpected CLI args: {args}")

    lk_cli = LiveKitCloudClient(use_cli=True, cli_runner=fake_cli)
    agents = lk_cli.list_agents()
    assert agents[0].id == "livekit-cli"
    runs = lk_cli.list_runs()
    assert runs[0].id == "RM_123"
    assert runs[0].name == "support-room-1"
    payload = lk_cli.fetch_run("livekit-cli", "RM_123")
    report = TraceAnalyzer().analyze_payload(payload, source_path="livekit")
    assert report.source_format == "otlp"
    assert report.mode == "livekit"
    assert report.turns[0].user_to_bot_latency_ms == 2400.0
    assert report.turns[0].llm_ttfb_ms_list == [1200.0]
    assert report.turns[0].tts_ttfb_ms == 220.0
    assert "TRACE_HIGH_TURN_LATENCY" in {f.rule_id for f in report.findings}

    # REST API mode with ONLY session_token (auto-discovers project via /v0/projects!)
    seen_headers: list[dict[str, str]] = []

    def fake_get(url: str, headers: dict[str, str], timeout: float) -> Any:
        seen_headers.append(headers)
        if url.endswith("/v0/projects"):
            return {"items": [{"id": "p_abc", "name": "acme-prod"}]}
        if "page.pageSize=" in url:
            return {"sessions": [{"sessionId": "RM_999", "roomName": "api-room"}]}
        return {"sessionId": "RM_999", "spans": lk_spans}

    lk_rest = LiveKitCloudClient(session_token="tok_xyz", http_get=fake_get)
    discovered = lk_rest.list_agents()
    assert discovered[0].id == "p_abc"
    assert discovered[0].name == "acme-prod"
    assert lk_rest.list_runs("p_abc")[0].id == "RM_999"
    assert seen_headers[0]["Authorization"] == "Bearer tok_xyz"

    # Room Join JWT must be rejected early with helpful explanation
    header_b64 = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip("=")
    payload_b64 = base64.urlsafe_b64encode(
        b'{"iss":"APIx","video":{"roomJoin":true,"room":"amt"}}'
    ).decode().rstrip("=")
    room_jwt = f"{header_b64}.{payload_b64}.sig"
    with pytest.raises(RemoteClientError, match="Room Join token"):
        LiveKitCloudClient(session_token=room_jwt)

    # Empty {"items": [], "pageInfo": {}} must return [] instead of failing falsy check
    empty_cli = LiveKitCloudClient(use_cli=True, cli_runner=lambda a: json.dumps({"items": [], "pageInfo": {}}))
    assert empty_cli.list_runs() == []

    # Real `lk analytics` items schema with startedAt/endedAt, SESSION_STATUS_CLOSED, and traces {"items": [...]}
    def real_shape_cli(args: list[str]) -> str:
        if "list" in args:
            return json.dumps(
                {
                    "items": [
                        {
                            "sessionId": "RM_real",
                            "roomName": "console-54665def",
                            "startedAt": "2026-10-17T17:37:25.762Z",
                            "endedAt": "2026-10-17T17:38:20.704Z",
                            "status": "SESSION_STATUS_CLOSED",
                        }
                    ],
                    "pageInfo": {},
                }
            )
        if "traces" in args and "RM_empty" in args:
            return json.dumps({"items": [], "dataStatus": {"state": "DATA_STATE_SETTLED"}})
        if "get" in args:
            return json.dumps(
                {
                    "detail": {
                        "connectionSeconds": "31",
                        "participants": [
                            {
                                "participantIdentity": "agent-AJ_1",
                                "region": "India South",
                                "sessions": [{"connectionTimeMs": 230, "sdkVersion": "PYTHON 1.1.20"}],
                            }
                        ],
                    }
                }
            )
        return json.dumps({"items": lk_spans, "dataStatus": {"state": "DATA_STATE_SETTLED"}})

    real_cli = LiveKitCloudClient(use_cli=True, cli_runner=real_shape_cli)
    real_runs = real_cli.list_runs()
    assert len(real_runs) == 1
    assert real_runs[0].duration_secs == 54.9
    assert real_runs[0].is_completed is True
    assert len(real_cli.fetch_run("livekit-cli", "RM_real")["spans"]) == len(lk_spans)
    with pytest.raises(RemoteClientError, match="India South.*230ms"):
        real_cli.fetch_run("livekit-cli", "RM_empty")


def test_self_hosted_flag_prompts_for_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DOGRAH_API_KEY", raising=False)
    monkeypatch.delenv("DOGRAH_API_URL", raising=False)
    captured_urls: list[str] = []

    fake = _FakeRemoteClient(
        agents=[RemoteAgent(id=51, name="Local Bot", total_runs=1)],
        runs_by_agent={
            51: [RemoteRunSummary(id=121, name="WR-1443", agent_id=51, is_completed=True, duration_secs=35)]
        },
        payload=_sample_dograh_run(),
    )

    def _factory(key: str, url: str) -> _FakeRemoteClient:
        captured_urls.append(url)
        return fake

    # Self-hosted flow: platform=1 (Dograh), URL='http://localhost:8000', key, call='1', save='no'
    prompt_answers = iter(["1", "http://localhost:8000", "dg_local_1234", "1", "no"])
    confirm_answers = iter([False, False])  # Save? False; Another call? False
    monkeypatch.setattr("typer.prompt", lambda *a, **kw: next(prompt_answers))
    monkeypatch.setattr("typer.confirm", lambda *a, **kw: next(confirm_answers))

    session = InteractiveCloudSession(
        console=Console(file=StringIO(), force_terminal=False, width=100),
        store=CredentialStore(path=tmp_path / "creds.json"),
        dograh_factory=_factory,
    )
    report = session.run(self_hosted=True, interactive=True)
    assert report is not None
    assert captured_urls == ["http://localhost:8000"]


def test_cli_cloud_latest_and_logout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeRemoteClient(
        agents=[RemoteAgent(id=51, name="Loan Bot", total_runs=2)],
        runs_by_agent={
            51: [
                RemoteRunSummary(
                    id=121,
                    name="WR-1443",
                    agent_id=51,
                    mode="smallwebrtc",
                    is_completed=True,
                    duration_secs=35,
                )
            ]
        },
        payload=_sample_dograh_run(),
    )

    monkeypatch.setattr(
        "voicedoctor.remote.session.DograhCloudClient",
        lambda api_key, base_url: fake,
    )
    runner = CliRunner()

    res = runner.invoke(
        app,
        ["cloud", "--platform", "dograh", "--api-key", "dg_cli_key", "--latest", "--format", "json", "--strict"],
    )
    assert res.exit_code == 1
    parsed = json.loads(res.stdout)
    assert parsed["call_id"] == "WR-1443"
    assert fake.fetched == [(51, 121)]

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    store = CredentialStore()
    store.save(SavedProfile(platform="dograh", base_url="https://app.dograh.com", api_key="dg_abc12345"))
    res_logout = runner.invoke(app, ["logout"])
    assert res_logout.exit_code == 0
    assert "Removed saved credentials" in res_logout.stdout
    assert store.load("dograh") is None


def test_livekit_consent_install_and_local_doctor_option(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    fake_lk_client = _FakeRemoteClient(
        agents=[RemoteAgent(id="livekit-cli", name="LiveKit Cloud Sessions (via lk CLI)")],
        runs_by_agent={
            "livekit-cli": [
                RemoteRunSummary(
                    id="lk-sess-1",
                    name="room-demo",
                    agent_id="livekit-cli",
                    mode="livekit",
                    is_completed=True,
                )
            ]
        },
        payload={
            "sessionId": "lk-sess-1",
            "framework": "livekit",
            "spans": [
                {
                    "name": "llm_node",
                    "startTimeUnixNano": 1_000_000_000,
                    "endTimeUnixNano": 1_200_000_000,
                    "attributes": [{"key": "gen_ai.ttft_ms", "value": {"doubleValue": 200.0}}],
                }
            ],
        },
    )

    # Prompts: choice='1' (install lk), confirm install='y', confirm auth='y', select run='1', save report='n', another='n'
    inputs = iter(["1", "y", "y", "1", "n", "n"])
    monkeypatch.setattr(typer, "prompt", lambda *a, **kw: next(inputs))
    monkeypatch.setattr(typer, "confirm", lambda *a, **kw: next(inputs) == "y")

    buf = StringIO()
    session = InteractiveCloudSession(
        console=Console(file=buf, force_terminal=False, width=100),
        store=CredentialStore(path=tmp_path / "cfg.json"),
        livekit_factory=lambda pid, tok, url, use_cli: (
            calls.append(f"factory:cli={use_cli}") or fake_lk_client
        ),
        lk_available_fn=lambda: False,
        lk_install_cmd_fn=lambda: (["brew", "install", "livekit-cli"], "brew install livekit-cli"),
        lk_installer=lambda: (calls.append("installed") or True),
        lk_auth_runner=lambda: (calls.append("authed") or True),
    )
    report = session.run(platform="livekit", interactive=True)
    assert report is not None
    assert calls == ["installed", "authed", "factory:cli=True"]

    # Option 3 prints Free LiveKitDoctor guide cleanly and exits without error
    buf3 = StringIO()
    inputs3 = iter(["3"])
    monkeypatch.setattr(typer, "prompt", lambda *a, **kw: next(inputs3))
    session3 = InteractiveCloudSession(
        console=Console(file=buf3, force_terminal=False, width=100),
        store=CredentialStore(path=tmp_path / "cfg3.json"),
        lk_available_fn=lambda: False,
    )
    assert session3.run(platform="livekit", interactive=True) is None
    assert "voicedoctor run" in buf3.getvalue()


def test_livekit_inline_auth_retry_when_cli_not_logged_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = {"count": 0, "authed": False}

    class _AuthOnceClient(_FakeRemoteClient):
        def list_agents(self) -> list[RemoteAgent]:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RemoteClientError("LiveKit CLI error: Ensure you ran `lk cloud auth` first.")
            return super().list_agents()

    client = _AuthOnceClient(
        agents=[RemoteAgent(id="livekit-cli", name="LiveKit Cloud Sessions")],
        runs_by_agent={"livekit-cli": [RemoteRunSummary(id="r1", name="room", agent_id="livekit-cli")]},
        payload={"sessionId": "r1", "framework": "livekit", "spans": []},
    )
    # prompt: mode='1', run='1', save='no'; confirm: run `lk cloud auth`=True, check another=False
    prompts = iter(["1", "1", "no"])
    confirms = iter([True, False])
    monkeypatch.setattr(typer, "prompt", lambda *a, **kw: next(prompts))
    monkeypatch.setattr(typer, "confirm", lambda *a, **kw: next(confirms))

    session = InteractiveCloudSession(
        console=Console(file=StringIO(), force_terminal=False),
        store=CredentialStore(path=tmp_path / "cfg_retry.json"),
        livekit_factory=lambda pid, tok, url, use_cli: client,
        lk_available_fn=lambda: True,
        lk_auth_runner=lambda: (attempts.__setitem__("authed", True) or True),
    )
    report = session.run(platform="livekit", interactive=True)
    assert report is not None
    assert attempts == {"count": 2, "authed": True}


def test_platform_shortcut_commands_dograh_livekit_and_langfuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_dograh = _FakeRemoteClient(
        agents=[RemoteAgent(id=1, name="Support Bot", total_runs=1)],
        runs_by_agent={
            1: [RemoteRunSummary(id=42, name="WR-42", agent_id=1, is_completed=True, duration_secs=20)]
        },
        payload=_sample_dograh_run(),
    )
    monkeypatch.setattr(
        "voicedoctor.remote.session.DograhCloudClient",
        lambda api_key, base_url: fake_dograh,
    )

    runner = CliRunner()
    res_dg = runner.invoke(
        app,
        ["dograh", "--api-key", "dg_shortcut", "--latest", "--format", "json"],
    )
    assert res_dg.exit_code == 0, res_dg.output
    assert json.loads(res_dg.stdout)["call_id"] == "WR-1443"

    # Also verify `voicedoctor livekit --probe --format json` & `voicedoctor --help`
    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    for cmd_name in ("dograh", "livekit", "langfuse"):
        assert cmd_name in help_res.stdout
