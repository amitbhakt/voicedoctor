"""Exhaustive tests for deterministic post-call trace analysis (`voicedoctor analyze`)."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from voicedoctor.cli import app
from voicedoctor.trace import TraceAnalyzer, UnsupportedTraceFormatError
from voicedoctor.trace.ingestors import DograhRunIngestor, OTLPIngestor
from voicedoctor.trace.rules import TRACE_RULES, TraceRuleRegistry


def _sample_dograh_run() -> dict:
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
                "llm": {
                    "provider": "sarvam",
                    "connection_settings": {"base_url": "https://api.sarvam.ai/v1"},
                    "settings": {"model": "sarvam-105b-conversations"},
                },
                "tts": {
                    "provider": "sarvam",
                    "settings": {"model": "bulbul:v4-flash", "language": "hi-IN"},
                },
            }
        },
        "logs": {
            "realtime_feedback_events": [
                {
                    "type": "rtf-ttfb-metric",
                    "turn": 1,
                    "timestamp": "2026-10-19T14:59:00.506+00:00",
                    "payload": {"kind": "tts", "processor": "SarvamTTS", "model": "bulbul:v4-flash", "ttfb_seconds": 0.232},
                },
                {
                    "type": "rtf-bot-text",
                    "turn": 1,
                    "payload": {"text": "Namaste", "played_ms": 5240, "outcome": "played", "interrupted": False},
                },
                {
                    "type": "rtf-user-transcription",
                    "turn": 2,
                    "payload": {"text": "Haan batao", "final": True},
                },
                {
                    "type": "rtf-ttfb-metric",
                    "turn": 2,
                    "payload": {"kind": "llm", "processor": "SarvamLLM", "model": "sarvam-105b", "ttfb_seconds": 0.996},
                },
                {
                    "type": "rtf-function-call-start",
                    "turn": 2,
                    "timestamp": "2026-10-19T14:59:11.927+00:00",
                    "payload": {"function_name": "start_qualification", "tool_call_id": "t1"},
                },
                {
                    "type": "rtf-function-call-end",
                    "turn": 2,
                    "timestamp": "2026-10-19T14:59:11.943+00:00",
                    "payload": {"function_name": "start_qualification", "tool_call_id": "t1"},
                },
                {
                    "type": "rtf-ttfb-metric",
                    "turn": 2,
                    "payload": {"kind": "llm", "processor": "SarvamLLM", "model": "sarvam-105b", "ttfb_seconds": 0.286},
                },
                {
                    "type": "rtf-ttfb-metric",
                    "turn": 2,
                    "payload": {"kind": "tts", "processor": "SarvamTTS", "model": "bulbul:v4-flash", "ttfb_seconds": 0.204},
                },
                {
                    "type": "rtf-latency-measured",
                    "turn": 2,
                    "payload": {"latency_seconds": 5.506},
                },
                {
                    "type": "rtf-bot-text",
                    "turn": 2,
                    "payload": {"text": "Loan info", "played_ms": 4950, "outcome": "interrupted", "interrupted": True},
                },
                {
                    "type": "rtf-user-transcription",
                    "turn": 3,
                    "payload": {"text": "Suno to", "final": True},
                },
                {
                    "type": "rtf-ttfb-metric",
                    "turn": 3,
                    "payload": {"kind": "llm", "processor": "SarvamLLM", "model": "sarvam-105b", "ttfb_seconds": 2.058},
                },
                {
                    "type": "rtf-ttfb-metric",
                    "turn": 3,
                    "payload": {"kind": "tts", "processor": "SarvamTTS", "model": "bulbul:v4-flash", "ttfb_seconds": 0.460},
                },
                {
                    "type": "rtf-latency-measured",
                    "turn": 3,
                    "payload": {"latency_seconds": 3.746},
                },
            ]
        },
    }


def _sample_otlp_trace() -> dict:
    return {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "abc123",
                                "spanId": "turn-1",
                                "name": "turn",
                                "startTimeUnixNano": 1_000_000_000,
                                "endTimeUnixNano": 3_200_000_000,
                                "attributes": [
                                    {"key": "conversation.id", "value": {"stringValue": "call-otlp-1"}},
                                    {"key": "turn.number", "value": {"intValue": 1}},
                                    {"key": "pipecat.version", "value": {"stringValue": "1.3.0"}},
                                ],
                            },
                            {
                                "traceId": "abc123",
                                "spanId": "stt-1",
                                "parentSpanId": "turn-1",
                                "name": "stt.deepgram",
                                "startTimeUnixNano": 1_000_000_000,
                                "endTimeUnixNano": 1_250_000_000,
                                "attributes": [
                                    {"key": "stt.transcript", "value": {"stringValue": "hello"}},
                                    {"key": "stt.is_final", "value": {"boolValue": False}},
                                ],
                            },
                            {
                                "traceId": "abc123",
                                "spanId": "llm-1",
                                "parentSpanId": "turn-1",
                                "name": "llm.openai",
                                "startTimeUnixNano": 1_250_000_000,
                                "endTimeUnixNano": 2_450_000_000,
                                "attributes": [
                                    {"key": "gen_ai.system", "value": {"stringValue": "openai"}},
                                    {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o-mini"}},
                                    {"key": "ttfb_ms", "value": {"doubleValue": 950.0}},
                                ],
                            },
                            {
                                "traceId": "abc123",
                                "spanId": "tts-1",
                                "parentSpanId": "turn-1",
                                "name": "tts.cartesia",
                                "startTimeUnixNano": 2_450_000_000,
                                "endTimeUnixNano": 2_650_000_000,
                                "attributes": [{"key": "ttfb_ms", "value": {"doubleValue": 200.0}}],
                            },
                        ]
                    }
                ]
            }
        ]
    }


def test_dograh_run_ingestor_and_all_trace_rules() -> None:
    payload = _sample_dograh_run()
    assert DograhRunIngestor().can_ingest(payload)
    report = TraceAnalyzer().analyze_payload(payload, source_path="wr1443.json")

    assert report.call_id == "WR-1443"
    assert report.mode == "smallwebrtc"
    assert report.duration_secs == 35.0
    assert report.p50_turn_latency_ms == 4626.0
    assert report.max_turn_latency_ms == 5506.0
    assert len(report.turns) == 3

    rule_ids = {f.rule_id for f in report.findings}
    assert rule_ids == {
        "TRACE_HIGH_TURN_LATENCY",
        "TRACE_LLM_TTFB_SPIKE",
        "TRACE_TTS_TTFB_SPIKE",
        "TRACE_DOUBLE_LLM_TOOL_TAX",
        "TRACE_NO_INTERIM_TRANSCRIPTS",
        "TRACE_LANGUAGE_CASCADE_MISMATCH",
        "TRACE_STT_BILLED_OVER_SILENCE",
        "TRACE_UNPLAYED_TTS_WASTE",
        "TRACE_MISSING_COST_TELEMETRY",
    }
    assert len(TRACE_RULES) == 9


def test_otlp_ingestor_and_clean_turn() -> None:
    payload = _sample_otlp_trace()
    assert OTLPIngestor().can_ingest(payload)
    report = TraceAnalyzer().analyze_payload(payload, source_path="otlp.json")

    assert report.source_format == "otlp"
    assert report.call_id == "call-otlp-1"
    assert report.turns[0].had_interim_transcript is True
    assert report.turns[0].user_to_bot_latency_ms == 2200.0
    ids = {f.rule_id for f in report.findings}
    assert "TRACE_HIGH_TURN_LATENCY" in ids
    assert "TRACE_LLM_TTFB_SPIKE" in ids
    assert "TRACE_NO_INTERIM_TRANSCRIPTS" not in ids


def test_unsupported_trace_raises_and_registry_filters(tmp_path: Path) -> None:
    bad_file = tmp_path / "weird.json"
    bad_file.write_text('{"hello": "world"}', encoding="utf-8")

    try:
        TraceAnalyzer().analyze_file(bad_file)
        assert False, "Expected UnsupportedTraceFormatError"
    except UnsupportedTraceFormatError:
        pass

    filtered = TraceRuleRegistry(disabled_rule_ids={"TRACE_MISSING_COST_TELEMETRY"}).evaluate(
        DograhRunIngestor().ingest(_sample_dograh_run()), "wr.json"
    )
    assert all(f.rule_id != "TRACE_MISSING_COST_TELEMETRY" for f in filtered)


def test_cli_analyze_terminal_json_md_and_strict(tmp_path: Path) -> None:
    trace_path = tmp_path / "wr1443.json"
    trace_path.write_text(json.dumps(_sample_dograh_run()), encoding="utf-8")

    runner = CliRunner()

    res_term = runner.invoke(app, ["analyze", str(trace_path)])
    assert res_term.exit_code == 0
    assert "Call Trace HUD" in res_term.stdout
    assert "WR-1443" in res_term.stdout

    res_json = runner.invoke(app, ["analyze", str(trace_path), "--format", "json", "--strict"])
    assert res_json.exit_code == 1
    data = json.loads(res_json.stdout)
    assert data["summary_counts"]["critical"] >= 1

    res_md = runner.invoke(app, ["analyze", str(trace_path), "--format", "md"])
    assert res_md.exit_code == 0
    assert "# voicedoctor Call Trace Report (WR-1443)" in res_md.stdout

    res_missing = runner.invoke(app, ["analyze", str(tmp_path / "missing.json")])
    assert res_missing.exit_code == 2
