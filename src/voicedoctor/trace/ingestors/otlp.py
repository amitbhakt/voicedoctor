"""Ingestor for OpenTelemetry OTLP JSON and LiveKit Agent trace exports."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from voicedoctor.schema import Framework
from voicedoctor.trace.ingestors.base import BaseTraceIngestor
from voicedoctor.trace.models import (
    CallServiceSnapshot,
    CallTrace,
    LatencySample,
    ToolCallRecord,
    TranscriptionRecord,
    TurnTrace,
)


def _otlp_attrs(raw_attrs: Any) -> dict[str, Any]:
    """Decode OTLP attribute list [{key, value: {stringValue|intValue|...}}] or flat dict."""
    if isinstance(raw_attrs, dict):
        return raw_attrs
    if not isinstance(raw_attrs, list):
        return {}
    out: dict[str, Any] = {}
    for item in raw_attrs:
        if not isinstance(item, dict) or "key" not in item:
            continue
        val_obj = item.get("value")
        if isinstance(val_obj, dict):
            for k in ("stringValue", "intValue", "doubleValue", "boolValue"):
                if k in val_obj:
                    val = val_obj[k]
                    if k == "intValue":
                        try:
                            val = int(val)
                        except (TypeError, ValueError):
                            pass
                    out[str(item["key"])] = val
                    break
        else:
            out[str(item["key"])] = val_obj
    return out


def _span_duration_ms(span: dict[str, Any]) -> float | None:
    start_ns = span.get("startTimeUnixNano")
    end_ns = span.get("endTimeUnixNano")
    if start_ns is not None and end_ns is not None:
        try:
            return max(0.0, (int(end_ns) - int(start_ns)) / 1_000_000.0)
        except (TypeError, ValueError):
            pass

    start_iso = span.get("startTime") or span.get("start_time")
    end_iso = span.get("endTime") or span.get("end_time")
    if isinstance(start_iso, str) and isinstance(end_iso, str):
        try:
            s = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
            e = datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
            return max(0.0, (e - s).total_seconds() * 1000.0)
        except ValueError:
            pass
    return None


def _is_turn_span(name: str) -> bool:
    return (
        name in ("turn", "conversation.turn", "user_turn", "agent_turn")
        or name.startswith("turn.")
    )


class OTLPIngestor(BaseTraceIngestor):
    """Ingests standard OpenTelemetry OTLP JSON and LiveKit analytics trace JSON."""

    def can_ingest(self, payload: Any) -> bool:
        if isinstance(payload, dict):
            if "resourceSpans" in payload:
                return True
            if isinstance(payload.get("spans"), list):
                return True
            if isinstance(payload.get("traces"), list):
                return True
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            return any(
                k in payload[0]
                for k in ("spanId", "startTimeUnixNano", "startTime", "span_id")
            )
        return False

    def ingest(self, payload: Any) -> CallTrace:
        spans: list[dict[str, Any]] = []
        call_id: str | None = None
        framework = Framework.GENERIC
        mode: str | None = None

        if isinstance(payload, dict):
            call_id = payload.get("sessionId") or payload.get("session_id")
            if payload.get("framework") == "livekit":
                framework = Framework.LIVEKIT
                mode = "livekit"
            for res in payload.get("resourceSpans") or []:
                for scope in res.get("scopeSpans") or []:
                    spans.extend(scope.get("spans") or [])
            if not spans and isinstance(payload.get("spans"), list):
                spans = [s for s in payload["spans"] if isinstance(s, dict)]
            if not spans and isinstance(payload.get("traces"), list):
                spans = [s for s in payload["traces"] if isinstance(s, dict)]
        elif isinstance(payload, list):
            spans = [s for s in payload if isinstance(s, dict)]

        turns_map: dict[int, TurnTrace] = {}
        span_id_to_turn: dict[str, int] = {}
        latency_samples: list[LatencySample] = []
        services: dict[str, CallServiceSnapshot] = {}

        def _turn(num: int) -> TurnTrace:
            if num not in turns_map:
                turns_map[num] = TurnTrace(turn_number=num)
            return turns_map[num]

        # Pass 1: Identify turn spans and build span_id -> turn map
        auto_turn = 0
        for sp in spans:
            name = str(sp.get("name") or "").lower()
            attrs = _otlp_attrs(sp.get("attributes"))
            attrs_lower = str(attrs).lower()
            if "pipecat" in attrs_lower:
                framework = Framework.PIPECAT
            elif "lk." in attrs_lower or "livekit" in attrs_lower or name in ("agent_session", "agent_turn", "eou_detection"):
                framework = Framework.LIVEKIT
                mode = mode or "livekit"

            if call_id is None:
                call_id = (
                    attrs.get("conversation.id")
                    or attrs.get("call.id")
                    or attrs.get("lk.room_name")
                    or sp.get("traceId")
                )

            if _is_turn_span(name):
                t_idx = attrs.get("turn.number") or attrs.get("turn") or attrs.get("lk.turn_id")
                if isinstance(t_idx, int):
                    turn_num = t_idx
                elif name == "agent_turn" and auto_turn > 0:
                    # Pair LiveKit agent_turn with preceding user_turn if explicit turn ID absent
                    turn_num = auto_turn
                else:
                    auto_turn += 1
                    turn_num = auto_turn
                sid = sp.get("spanId") or sp.get("span_id")
                if sid:
                    span_id_to_turn[str(sid)] = turn_num
                t_rec = _turn(turn_num)
                lat = (
                    attrs.get("turn.latency_ms")
                    or attrs.get("user_bot_latency_ms")
                    or (_span_duration_ms(sp) if name != "user_turn" else None)
                )
                if isinstance(lat, (int, float)):
                    t_rec.user_to_bot_latency_ms = float(lat)

        # Pass 2: Assign child STT / LLM / TTS / Tool spans to turns
        for sp in spans:
            name = str(sp.get("name") or "").lower()
            attrs = _otlp_attrs(sp.get("attributes"))
            parent_id = str(sp.get("parentSpanId") or sp.get("parent_span_id") or "")
            explicit_turn = attrs.get("turn.number") or attrs.get("turn") or attrs.get("lk.turn_id")
            turn_num = (
                int(explicit_turn)
                if isinstance(explicit_turn, int)
                else span_id_to_turn.get(parent_id, 1)
            )
            t_rec = _turn(turn_num)
            dur_ms = _span_duration_ms(sp)
            ttfb_ms = attrs.get("ttfb_ms") or attrs.get("lk.ttft_ms") or attrs.get("lk.ttfb_ms")
            if ttfb_ms is None and isinstance(attrs.get("ttfb_seconds"), (int, float)):
                ttfb_ms = float(attrs["ttfb_seconds"]) * 1000.0
            if ttfb_ms is None and isinstance(attrs.get("ttft"), (int, float)):
                ttfb_ms = float(attrs["ttft"]) * (1000.0 if attrs["ttft"] < 20 else 1.0)
            metric_ms = float(ttfb_ms) if isinstance(ttfb_ms, (int, float)) else dur_ms

            if "stt" in name or attrs.get("service.type") == "stt":
                model = attrs.get("gen_ai.request.model") or attrs.get("stt.model") or attrs.get("model")
                services.setdefault(
                    "stt",
                    CallServiceSnapshot(
                        role="stt",
                        provider=attrs.get("gen_ai.system") or attrs.get("provider"),
                        model=model,
                        language=attrs.get("stt.language") or attrs.get("language"),
                    ),
                )
                if metric_ms is not None:
                    t_rec.stt_ttfb_ms = metric_ms
                    latency_samples.append(
                        LatencySample(kind="stt", processor=name, model=model, ttfb_ms=metric_ms, turn=turn_num)
                    )
                transcript = attrs.get("stt.transcript") or attrs.get("transcript") or attrs.get("lk.user_transcript")
                if transcript:
                    is_final = bool(attrs.get("stt.is_final", True))
                    if not is_final:
                        t_rec.had_interim_transcript = True
                    t_rec.user_transcriptions.append(
                        TranscriptionRecord(text=str(transcript), is_final=is_final, turn=turn_num)
                    )

            elif (
                "llm" in name
                or attrs.get("service.type") == "llm"
                or "gen_ai.system" in attrs
            ):
                model = attrs.get("gen_ai.request.model") or attrs.get("llm.model") or attrs.get("model")
                services.setdefault(
                    "llm",
                    CallServiceSnapshot(
                        role="llm",
                        provider=attrs.get("gen_ai.system") or attrs.get("provider"),
                        model=model,
                    ),
                )
                if metric_ms is not None:
                    t_rec.llm_ttfb_ms_list.append(metric_ms)
                    latency_samples.append(
                        LatencySample(kind="llm", processor=name, model=model, ttfb_ms=metric_ms, turn=turn_num)
                    )

            elif "tts" in name or attrs.get("service.type") == "tts":
                model = attrs.get("gen_ai.request.model") or attrs.get("tts.model") or attrs.get("model")
                services.setdefault(
                    "tts",
                    CallServiceSnapshot(
                        role="tts",
                        provider=attrs.get("gen_ai.system") or attrs.get("provider"),
                        model=model,
                        language=attrs.get("tts.language") or attrs.get("language"),
                    ),
                )
                if metric_ms is not None:
                    t_rec.tts_ttfb_ms = metric_ms
                    latency_samples.append(
                        LatencySample(kind="tts", processor=name, model=model, ttfb_ms=metric_ms, turn=turn_num)
                    )

            elif "tool" in name or "function" in name:
                fn_name = str(
                    attrs.get("tool.name")
                    or attrs.get("function.name")
                    or attrs.get("lk.function_tool.name")
                    or name
                )
                t_rec.tool_calls.append(
                    ToolCallRecord(name=fn_name, duration_ms=dur_ms, turn=turn_num)
                )

        return CallTrace(
            call_id=call_id or "otlp-trace",
            source_format="otlp",
            framework=framework,
            mode=mode,
            services=services,
            turns=[turns_map[k] for k in sorted(turns_map)],
            latency_samples=latency_samples,
            raw_event_count=len(spans),
        )
