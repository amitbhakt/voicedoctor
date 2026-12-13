"""Tests for LiveKitDoctor, VoiceDoctorLiveIngestor, RuntimePatcher, and `voicedoctor run`."""

from __future__ import annotations

import importlib
import json
import sys
import types
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any, Callable

import pytest
from rich.console import Console
from typer.testing import CliRunner

from voicedoctor import LiveKitDoctor, __version__
from voicedoctor.cli import app
from voicedoctor.runtime import BaseRuntimeDoctor, RuntimePatcher, patch_livekit_session_class
from voicedoctor.trace.analyzer import TraceAnalyzer
from voicedoctor.trace.ingestors.voicedoctor_live import VoiceDoctorLiveIngestor


class FakeAgentSession:
    """Minimal duck-typed AgentSession stand-in (no livekit-agents dependency)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs
        self._handlers: dict[str, list[Callable[[Any], None]]] = {}

    def on(self, event_name: str, callback: Callable[[Any], None] | None = None) -> Any:
        if callback is not None:
            self._handlers.setdefault(event_name, []).append(callback)
            return callback

        def decorator(fn: Callable[[Any], None]) -> Callable[[Any], None]:
            self._handlers.setdefault(event_name, []).append(fn)
            return fn

        return decorator

    def emit(self, event_name: str, payload: Any = None) -> None:
        for cb in list(self._handlers.get(event_name, [])):
            cb(payload)


@dataclass
class _TranscriptEvent:
    transcript: str
    is_final: bool


@dataclass
class _SpeechHandle:
    id: str


@dataclass
class _SpeechCreatedEvent:
    speech_handle: _SpeechHandle


@dataclass
class _FunctionCall:
    name: str


@dataclass
class _FunctionToolsExecutedEvent:
    function_calls: list[_FunctionCall]


class EOUMetrics:
    def __init__(self, end_of_utterance_delay: float, speech_id: str = "") -> None:
        self.end_of_utterance_delay = end_of_utterance_delay
        self.speech_id = speech_id


class STTMetrics:
    def __init__(self, audio_duration: float, duration: float = 0.0, streamed: bool = True) -> None:
        self.audio_duration = audio_duration
        self.duration = duration
        self.streamed = streamed


class LLMMetrics:
    def __init__(self, ttft: float, speech_id: str = "") -> None:
        self.ttft = ttft
        self.speech_id = speech_id


class TTSMetrics:
    def __init__(
        self,
        ttfb: float,
        characters_count: int = 0,
        audio_duration: float = 0.0,
        cancelled: bool = False,
        speech_id: str = "",
    ) -> None:
        self.ttfb = ttfb
        self.characters_count = characters_count
        self.audio_duration = audio_duration
        self.cancelled = cancelled
        self.speech_id = speech_id


@dataclass
class _MetricsCollectedEvent:
    metrics: Any


def _finding_ids(report: Any) -> set[str]:
    findings = getattr(report, "findings", None) or getattr(report, "issues", None) or []
    ids: set[str] = set()
    for item in findings:
        rid = getattr(item, "rule_id", None) or getattr(item, "id", None)
        if rid:
            ids.add(str(rid))
    return ids


def test_package_exports_and_inheritance() -> None:
    assert isinstance(__version__, str) and __version__
    assert issubclass(LiveKitDoctor, BaseRuntimeDoctor)


def test_livekit_doctor_attach_captures_multi_turn_events_and_findings(tmp_path: Path) -> None:
    session = FakeAgentSession()
    buf = StringIO()
    console = Console(file=buf, force_terminal=False, width=120)

    doctor = LiveKitDoctor.attach(
        session,
        call_id="lk-call-001",
        export_dir=tmp_path,
        auto_print=True,
        console=console,
    )

    # Turn 1: fast healthy turn with interim + final transcript, EOU, STT, LLM, TTS
    session.emit("user_input_transcribed", _TranscriptEvent("hel", is_final=False))
    session.emit("user_input_transcribed", _TranscriptEvent("hello there", is_final=True))
    session.emit("speech_created", _SpeechCreatedEvent(_SpeechHandle("sp-1")))
    session.emit("metrics_collected", _MetricsCollectedEvent(STTMetrics(audio_duration=2.0, duration=0.15, streamed=True)))
    session.emit("metrics_collected", _MetricsCollectedEvent(EOUMetrics(end_of_utterance_delay=0.25, speech_id="sp-1")))
    session.emit("metrics_collected", _MetricsCollectedEvent(LLMMetrics(ttft=0.30, speech_id="sp-1")))
    session.emit(
        "metrics_collected",
        _MetricsCollectedEvent(
            TTSMetrics(ttfb=0.18, characters_count=24, audio_duration=1.6, cancelled=False, speech_id="sp-1")
        ),
    )

    # Turn 2: slow turn with tool calls + cancelled TTS barge-in waste + high LLM TTFT
    session.emit("user_input_transcribed", _TranscriptEvent("book a flight to nyc", is_final=True))
    session.emit("speech_created", _SpeechCreatedEvent(_SpeechHandle("sp-2")))
    session.emit(
        "function_tools_executed",
        _FunctionToolsExecutedEvent([_FunctionCall("search_flights"), _FunctionCall("check_policy")]),
    )
    session.emit("metrics_collected", _MetricsCollectedEvent(STTMetrics(audio_duration=3.5, duration=0.2, streamed=True)))
    session.emit("metrics_collected", _MetricsCollectedEvent(EOUMetrics(end_of_utterance_delay=0.95, speech_id="sp-2")))
    session.emit("metrics_collected", _MetricsCollectedEvent(LLMMetrics(ttft=1.85, speech_id="sp-2")))
    session.emit(
        "metrics_collected",
        _MetricsCollectedEvent(
            TTSMetrics(ttfb=0.45, characters_count=180, audio_duration=6.0, cancelled=True, speech_id="sp-2")
        ),
    )

    # Close triggers export + report
    session.emit("close", None)

    vdoc_file = tmp_path / "lk-call-001.vdoc.json"
    assert vdoc_file.exists()
    payload = json.loads(vdoc_file.read_text(encoding="utf-8"))
    assert payload["source_format"] == "voicedoctor_live"
    assert payload["call_id"] == "lk-call-001"

    # Calling finish() again should be idempotent / return report cleanly
    report = doctor.finish()
    assert report is not None
    assert len(buf.getvalue()) > 0

    rule_ids = _finding_ids(report)
    # Slow turn & LLM spike & double LLM tool tax should surface; interim false-positive should NOT
    assert "TRACE_HIGH_TURN_LATENCY" in rule_ids or "TRACE_LLM_TTFB_SPIKE" in rule_ids
    assert "TRACE_NO_INTERIM_TRANSCRIPT" not in rule_ids


def test_voicedoctor_live_ingestor_round_trip_and_cli_analyze(tmp_path: Path) -> None:
    session = FakeAgentSession()
    doctor = LiveKitDoctor.attach(
        session,
        call_id="lk-roundtrip",
        export_dir=tmp_path,
        auto_print=False,
    )
    session.emit("user_input_transcribed", _TranscriptEvent("hi", is_final=False))
    session.emit("user_input_transcribed", _TranscriptEvent("hi agent", is_final=True))
    session.emit("metrics_collected", _MetricsCollectedEvent(EOUMetrics(end_of_utterance_delay=0.2, speech_id="s1")))
    session.emit("metrics_collected", _MetricsCollectedEvent(LLMMetrics(ttft=0.25, speech_id="s1")))
    session.emit(
        "metrics_collected",
        _MetricsCollectedEvent(TTSMetrics(ttfb=0.15, characters_count=12, audio_duration=1.0, speech_id="s1")),
    )
    doctor.finish()

    vdoc_file = tmp_path / "lk-roundtrip.vdoc.json"
    raw = json.loads(vdoc_file.read_text(encoding="utf-8"))

    ingestor = VoiceDoctorLiveIngestor()
    assert ingestor.can_ingest(raw) is True
    assert ingestor.can_ingest({"source_format": "something_else"}) is False

    trace = ingestor.ingest(raw)
    assert trace.call_id == "lk-roundtrip"
    assert len(trace.turns) >= 1

    analyzed = TraceAnalyzer().analyze_file(vdoc_file)
    assert analyzed is not None

    runner = CliRunner()
    res = runner.invoke(app, ["analyze", str(vdoc_file)])
    assert res.exit_code == 0, res.output


def test_patch_livekit_session_class_auto_attaches(tmp_path: Path) -> None:
    class LocalSession(FakeAgentSession):
        pass

    patch_livekit_session_class(LocalSession, export_dir=tmp_path)
    sess = LocalSession()

    # Should have handlers attached immediately by __init__ wrapper
    assert "metrics_collected" in sess._handlers
    assert "close" in sess._handlers

    sess.emit("user_input_transcribed", _TranscriptEvent("test ping", is_final=True))
    sess.emit("metrics_collected", _MetricsCollectedEvent(LLMMetrics(ttft=0.22, speech_id="p1")))
    sess.emit("metrics_collected", _MetricsCollectedEvent(TTSMetrics(ttfb=0.14, speech_id="p1")))
    sess.emit("close", None)

    vdoc_files = list(tmp_path.glob("*.vdoc.json"))
    assert len(vdoc_files) == 1


def test_runtime_patcher_install_preloaded_and_lazy_imports(tmp_path: Path) -> None:
    # 1) Pre-loaded fake livekit.agents module in sys.modules
    fake_livekit = types.ModuleType("livekit")
    fake_agents = types.ModuleType("livekit.agents")

    class PreloadedAgentSession(FakeAgentSession):
        pass

    fake_agents.AgentSession = PreloadedAgentSession
    fake_livekit.agents = fake_agents

    saved_modules = {k: sys.modules[k] for k in list(sys.modules) if k == "livekit" or k.startswith("livekit.")}
    saved_meta_path = list(sys.meta_path)
    saved_sys_path = list(sys.path)
    try:
        for k in list(saved_modules):
            sys.modules.pop(k, None)
        sys.modules["livekit"] = fake_livekit
        sys.modules["livekit.agents"] = fake_agents

        RuntimePatcher.install(export_dir=tmp_path / "preloaded")
        s1 = PreloadedAgentSession()
        assert "close" in s1._handlers
        s1.emit("metrics_collected", _MetricsCollectedEvent(LLMMetrics(ttft=0.2, speech_id="a")))
        s1.emit("metrics_collected", _MetricsCollectedEvent(TTSMetrics(ttfb=0.1, speech_id="a")))
        s1.emit("close", None)
        assert len(list((tmp_path / "preloaded").glob("*.vdoc.json"))) == 1

        # 2) Lazy import via sys.meta_path finder from tmp_path/livekit/agents/__init__.py
        for k in list(sys.modules):
            if k == "livekit" or k.startswith("livekit."):
                sys.modules.pop(k, None)

        pkg_dir = tmp_path / "fake_site" / "livekit" / "agents"
        pkg_dir.mkdir(parents=True)
        (tmp_path / "fake_site" / "livekit" / "__init__.py").write_text("", encoding="utf-8")
        (pkg_dir / "__init__.py").write_text(
            "class AgentSession:\n"
            "    def __init__(self):\n"
            "        self._handlers = {}\n"
            "    def on(self, name, fn):\n"
            "        self._handlers.setdefault(name, []).append(fn)\n"
            "    def emit(self, name, payload=None):\n"
            "        for fn in self._handlers.get(name, []):\n"
            "            fn(payload)\n",
            encoding="utf-8",
        )
        sys.path.insert(0, str(tmp_path / "fake_site"))
        importlib.invalidate_caches()
        RuntimePatcher.install(export_dir=tmp_path / "lazy")

        lazy_agents = importlib.import_module("livekit.agents")
        s2 = lazy_agents.AgentSession()
        assert "close" in s2._handlers
        s2.emit("close", None)
        assert len(list((tmp_path / "lazy").glob("*.vdoc.json"))) == 1
    finally:
        sys.meta_path[:] = saved_meta_path
        sys.path[:] = saved_sys_path
        for k in list(sys.modules):
            if k == "livekit" or k.startswith("livekit."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)


def test_resolve_python_executable_prefers_local_venv(tmp_path: Path) -> None:
    venv_python = tmp_path / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    venv_python.chmod(0o755)

    resolved = RuntimePatcher.resolve_python_executable(explicit_python=None, cwd=tmp_path)
    assert Path(resolved) == venv_python

    explicit = RuntimePatcher.resolve_python_executable(explicit_python="/usr/bin/python3", cwd=tmp_path)
    assert explicit == "/usr/bin/python3"


def test_voicedoctor_run_cli_executes_script_with_args_and_exports_trace(tmp_path: Path) -> None:
    # Build a fake livekit package alongside a runnable user script
    fake_site = tmp_path / "site"
    (fake_site / "livekit" / "agents").mkdir(parents=True)
    (fake_site / "livekit" / "__init__.py").write_text("", encoding="utf-8")
    (fake_site / "livekit" / "agents" / "__init__.py").write_text(
        "class AgentSession:\n"
        "    def __init__(self):\n"
        "        self._handlers = {}\n"
        "    def on(self, name, fn=None):\n"
        "        if fn is not None:\n"
        "            self._handlers.setdefault(name, []).append(fn)\n"
        "            return fn\n"
        "        def dec(f):\n"
        "            self._handlers.setdefault(name, []).append(f)\n"
        "            return f\n"
        "        return dec\n"
        "    def emit(self, name, payload=None):\n"
        "        for fn in list(self._handlers.get(name, [])):\n"
        "            fn(payload)\n",
        encoding="utf-8",
    )

    script_path = tmp_path / "my_agent.py"
    arg_marker = tmp_path / "seen_args.txt"
    script_path.write_text(
        f"import sys\n"
        f"sys.path.insert(0, {str(fake_site)!r})\n"
        f"from pathlib import Path\n"
        f"Path({str(arg_marker)!r}).write_text(' '.join(sys.argv[1:]), encoding='utf-8')\n"
        f"from livekit.agents import AgentSession\n"
        f"class Transcript:\n"
        f"    def __init__(self, t, f): self.transcript, self.is_final = t, f\n"
        f"class LLMMetrics:\n"
        f"    def __init__(self, ttft, speech_id=''): self.ttft, self.speech_id = ttft, speech_id\n"
        f"class TTSMetrics:\n"
        f"    def __init__(self, ttfb, speech_id=''): self.ttfb, self.speech_id = ttfb, speech_id\n"
        f"class Evt:\n"
        f"    def __init__(self, m): self.metrics = m\n"
        f"s = AgentSession()\n"
        f"s.emit('user_input_transcribed', Transcript('hello', False))\n"
        f"s.emit('user_input_transcribed', Transcript('hello world', True))\n"
        f"s.emit('metrics_collected', Evt(LLMMetrics(0.28, 'sp1')))\n"
        f"s.emit('metrics_collected', Evt(TTSMetrics(0.16, 'sp1')))\n"
        f"s.emit('close', None)\n",
        encoding="utf-8",
    )

    export_dir = tmp_path / "runs"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "run",
            str(script_path),
            "console",
            "--custom-flag",
            "--export-dir",
            str(export_dir),
            "--python",
            sys.executable,
        ],
    )
    assert res.exit_code == 0, res.output
    assert arg_marker.read_text(encoding="utf-8") == "console --custom-flag"
    vdocs = list(export_dir.glob("*.vdoc.json"))
    assert len(vdocs) == 1
