"""Exhaustive tests for DograhCloudClient, CredentialStore, and interactive Cloud UX."""

from __future__ import annotations

import json
import os
import stat
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from voicedoctor.cli import app
from voicedoctor.remote import (
    CredentialStore,
    DograhCloudClient,
    InteractiveCloudSession,
    RemoteAgent,
    RemoteClientError,
    RemoteRunSummary,
    SavedProfile,
)
from voicedoctor.remote.dograh import normalize_dograh_api_base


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


class _FakeRemoteClient:
    def __init__(self, agents: list[RemoteAgent], runs: list[RemoteRunSummary], payload: dict[str, Any]):
        self._agents = agents
        self._runs = runs
        self._payload = payload
        self.fetched: list[tuple[int | str, int | str]] = []

    def list_agents(self) -> list[RemoteAgent]:
        return self._agents

    def list_runs(self, agent_id: int | str, limit: int = 10) -> list[RemoteRunSummary]:
        return [r for r in self._runs if str(r.agent_id) == str(agent_id)][:limit]

    def fetch_run(self, agent_id: int | str, run_id: int | str) -> dict[str, Any]:
        self.fetched.append((agent_id, run_id))
        return self._payload


def test_normalize_dograh_api_base() -> None:
    assert normalize_dograh_api_base("https://app.dograh.com") == "https://app.dograh.com/api/v1"
    assert normalize_dograh_api_base("https://app.dograh.com/") == "https://app.dograh.com/api/v1"
    assert normalize_dograh_api_base("https://app.dograh.com/api/v1/") == "https://app.dograh.com/api/v1"
    assert normalize_dograh_api_base("http://localhost:8000") == "http://localhost:8000/api/v1"
    assert normalize_dograh_api_base("") == "https://app.dograh.com/api/v1"


def test_dograh_cloud_client_endpoints_and_headers() -> None:
    seen_calls: list[tuple[str, dict[str, str]]] = []
    sample_run = _sample_dograh_run()

    def fake_get(url: str, headers: dict[str, str], timeout: float) -> Any:
        seen_calls.append((url, headers))
        if url.endswith("/workflow/summary"):
            return [{"id": 51, "name": "Loan Bot"}]
        if "/workflow/51/runs?" in url:
            return {
                "runs": [
                    {
                        "id": 121,
                        "name": "WR-1443",
                        "mode": "smallwebrtc",
                        "is_completed": True,
                        "usage_info": {"call_duration_seconds": 35},
                        "created_at": "2026-10-19T14:58:51+00:00",
                    }
                ]
            }
        if url.endswith("/workflow/51/runs/121"):
            return sample_run
        raise AssertionError(f"Unexpected URL: {url}")

    client = DograhCloudClient("dg_test_key_12345", base_url="https://app.dograh.com", http_get=fake_get)
    agents = client.list_agents()
    assert len(agents) == 1
    assert agents[0].id == 51
    assert agents[0].name == "Loan Bot"

    runs = client.list_runs(51, limit=5)
    assert len(runs) == 1
    assert runs[0].duration_secs == 35.0
    assert runs[0].is_completed is True

    run_json = client.fetch_run(51, 121)
    assert run_json["name"] == "WR-1443"
    assert all(hdrs["X-API-Key"] == "dg_test_key_12345" for _, hdrs in seen_calls)

    with pytest.raises(RemoteClientError):
        DograhCloudClient("   ")


def test_credential_store_save_load_mask_and_clear(tmp_path: Path) -> None:
    store = CredentialStore(path=tmp_path / "config.json")
    assert store.load() is None

    profile = SavedProfile(base_url="https://app.dograh.com", api_key="dg_secret_abcd1234")
    assert profile.masked_key == "dg_s...1234"
    store.save(profile)

    mode = stat.S_IMODE(os.stat(store.path).st_mode)
    assert mode == 0o600

    loaded = store.load()
    assert loaded is not None
    assert loaded.base_url == "https://app.dograh.com"
    assert loaded.api_key == "dg_secret_abcd1234"

    assert store.clear() is True
    assert store.load() is None
    assert store.clear() is False


def test_interactive_session_first_time_and_saved_user_flows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DOGRAH_API_KEY", raising=False)
    monkeypatch.delenv("DOGRAH_API_URL", raising=False)
    monkeypatch.chdir(tmp_path)

    store = CredentialStore(path=tmp_path / "creds.json")
    fake = _FakeRemoteClient(
        agents=[RemoteAgent(id=51, name="Loan Bot")],
        runs=[
            RemoteRunSummary(
                id=122,
                name="WR-6563",
                agent_id=51,
                mode="smallwebrtc",
                is_completed=False,
            ),
            RemoteRunSummary(
                id=121,
                name="WR-1443",
                agent_id=51,
                mode="smallwebrtc",
                is_completed=True,
                duration_secs=35,
                created_at="2026-10-19T14:58:51+00:00",
            ),
        ],
        payload=_sample_dograh_run(),
    )

    # First-time flow: choose Cloud (1), paste key, save key (y), pick default call (#2 completed), skip save report, exit
    prompt_answers = iter(["1", "dg_first_key_9999", "2", "no"])
    confirm_answers = iter([True, False])  # Save API key? True; Check another call? False
    monkeypatch.setattr("typer.prompt", lambda *a, **kw: next(prompt_answers))
    monkeypatch.setattr("typer.confirm", lambda *a, **kw: next(confirm_answers))

    out_buf = StringIO()
    session = InteractiveCloudSession(
        console=Console(file=out_buf, force_terminal=False, width=110),
        store=store,
        client_factory=lambda k, u: fake,
    )
    report = session.run(interactive=True)
    assert report is not None
    assert report.call_id == "WR-1443"
    assert "VERY SLOW" in out_buf.getvalue()
    assert store.load() is not None

    # Returning-user flow: continue with saved key (True), pick call 2, save Markdown report, exit
    prompt_answers_2 = iter(["2", "md"])
    confirm_answers_2 = iter([True, False])  # Continue saved account? True; Check another? False
    monkeypatch.setattr("typer.prompt", lambda *a, **kw: next(prompt_answers_2))
    monkeypatch.setattr("typer.confirm", lambda *a, **kw: next(confirm_answers_2))

    report2 = session.run(interactive=True)
    assert report2 is not None
    saved_md = tmp_path / "voicedoctor_WR-1443.md"
    assert saved_md.exists()
    assert "WR-1443" in saved_md.read_text(encoding="utf-8")


def test_cli_cloud_latest_and_logout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeRemoteClient(
        agents=[RemoteAgent(id=51, name="Loan Bot")],
        runs=[
            RemoteRunSummary(
                id=121,
                name="WR-1443",
                agent_id=51,
                mode="smallwebrtc",
                is_completed=True,
                duration_secs=35,
            )
        ],
        payload=_sample_dograh_run(),
    )

    monkeypatch.setattr(
        "voicedoctor.remote.session.DograhCloudClient",
        lambda api_key, base_url: fake,
    )
    runner = CliRunner()

    res = runner.invoke(
        app,
        ["cloud", "--api-key", "dg_cli_key", "--latest", "--format", "json", "--strict"],
    )
    assert res.exit_code == 1  # WR-1443 has critical findings
    parsed = json.loads(res.stdout)
    assert parsed["call_id"] == "WR-1443"
    assert fake.fetched == [(51, 121)]

    # Test logout against isolated HOME
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    store = CredentialStore()
    store.save(SavedProfile(base_url="https://app.dograh.com", api_key="dg_abc12345"))
    res_logout = runner.invoke(app, ["logout"])
    assert res_logout.exit_code == 0
    assert "Removed saved credentials" in res_logout.stdout
    assert store.load() is None
