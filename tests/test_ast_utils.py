"""Exhaustive tests for AST parsing, symbol resolution, and async blocking detection."""

from __future__ import annotations

from voicedoctor.scanner.ast_utils import (
    UNKNOWN,
    extract_calls,
    find_blocking_calls_in_async,
    parse_python_file,
)


def test_parse_handles_syntax_errors_gracefully() -> None:
    assert parse_python_file("broken.py", "def bad(:\n  pass") is None


def test_import_resolution_aliases_and_wildcards() -> None:
    src = """
import deepgram as dg
from pipecat.services.deepgram.stt import DeepgramSTTService as DGSTT
from pipecat.services.openai import *

s1 = DGSTT(api_key="k")
s2 = dg.DeepgramClient()
"""
    parsed = parse_python_file("app.py", src)
    assert parsed is not None
    assert parsed.imports["dg"] == "deepgram"
    assert parsed.imports["DGSTT"] == "pipecat.services.deepgram.stt.DeepgramSTTService"

    calls = extract_calls(parsed)
    resolved = {c.resolved_name for c in calls}
    assert "pipecat.services.deepgram.stt.DeepgramSTTService" in resolved
    assert "deepgram.DeepgramClient" in resolved


def test_local_variable_and_negative_literal_evaluation() -> None:
    src = """
from pipecat.audio.vad.vad_analyzer import SileroVADAnalyzer, VADParams
vad_params = VADParams(stop_secs=0.75, min_volume=-0.5)
analyzer = SileroVADAnalyzer(params=vad_params)
"""
    parsed = parse_python_file("vad.py", src)
    assert parsed is not None
    calls = {c.name: c for c in extract_calls(parsed)}
    assert calls["VADParams"].kwargs["stop_secs"] == 0.75
    assert calls["VADParams"].kwargs["min_volume"] == -0.5
    assert calls["SileroVADAnalyzer"].kwargs["params"]["stop_secs"] == 0.75


def test_dynamic_expressions_do_not_leak_unknown_sentinel() -> None:
    src = """
from pipecat.services.deepgram.stt import DeepgramSTTService
stt = DeepgramSTTService(
    api_key=get_key(),
    extra={"url": unresolved_var, "static": "ok"},
    tags=[unresolved_tag, "prod"],
)
"""
    parsed = parse_python_file("dyn.py", src)
    assert parsed is not None
    call = [c for c in extract_calls(parsed) if c.name == "DeepgramSTTService"][0]
    assert call.kwargs["api_key"] == {"__call__": "get_key"}
    assert call.kwargs["extra"] == {"static": "ok"}
    assert call.kwargs["tags"] == ["prod"]
    assert UNKNOWN not in call.kwargs.values()


def test_blocking_calls_in_async_and_nested_sync_exemption() -> None:
    src = """
import os
import subprocess
import time
import requests
import httpx

async def handler():
    time.sleep(0.2)
    requests.post("https://api.example.com")
    httpx.get("https://api.example.com")
    subprocess.run(["echo", "hi"])
    os.system("ls")

    def sync_helper():
        # Should NOT be flagged as blocking async directly when inside nested sync def
        time.sleep(0.1)

    # Local list named `requests` must NOT false-positive as requests HTTP library
    requests_list = []
    requests_list.append("ok")

async def list_named_requests():
    requests = []
    requests.append("item")

def normal_sync():
    time.sleep(1.0)
    requests.get("https://api.example.com")
"""
    parsed = parse_python_file("async_check.py", src)
    assert parsed is not None
    findings = find_blocking_calls_in_async(parsed)
    kinds_and_calls = {(kind, call_name, fn) for kind, call_name, fn, _ in findings}

    assert ("time_sleep_in_async", "time.sleep", "handler") in kinds_and_calls
    assert ("sync_http_in_async", "requests.post", "handler") in kinds_and_calls
    assert ("sync_http_in_async", "httpx.get", "handler") in kinds_and_calls
    assert ("sync_subprocess_in_async", "subprocess.run", "handler") in kinds_and_calls
    assert ("sync_subprocess_in_async", "os.system", "handler") in kinds_and_calls
    # Ensure normal_sync wasn't flagged and nested sync_helper wasn't flagged
    assert all(fn == "handler" for _, _, fn, _ in findings)
    assert len(findings) == 5
