"""Ingestor for Langfuse trace JSON exports (API /api/public/traces/{id} or UI export)."""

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
    TurnTrace,
)


def _iso_diff_ms(start_iso: str | None, end_iso: str | None) -> float | None:
    if not start_iso or not end_iso:
        return None
    try:
        s = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
        e = datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
        diff = (e - s).total_seconds() * 1000.0
        return diff if diff >= 0 else None
    except ValueError:
        return None


class LangfuseIngestor(BaseTraceIngestor):
    """Ingests Langfuse trace JSON containing `observations`."""

    def can_ingest(self, payload: Any) -> bool:
        return (
            isinstance(payload, dict)
            and isinstance(payload.get("observations"), list)
            and ("id" in payload or "timestamp" in payload)
        )

    def ingest(self, payload: dict[str, Any]) -> CallTrace:
        observations = [o for o in (payload.get("observations") or []) if isinstance(o, dict)]
        observations.sort(key=lambda o: str(o.get("startTime") or ""))

        turns_map: dict[int, TurnTrace] = {}
        obs_id_to_turn: dict[str, int] = {}
        latency_samples: list[LatencySample] = []
        services: dict[str, CallServiceSnapshot] = {}

        raw_str = str(payload).lower()
        framework = (
            Framework.PIPECAT
            if "pipecat" in raw_str
            else (Framework.LIVEKIT if "livekit" in raw_str else Framework.GENERIC)
        )

        def _turn(num: int) -> TurnTrace:
            if num not in turns_map:
                turns_map[num] = TurnTrace(turn_number=num)
            return turns_map[num]

        auto_turn = 0
        for obs in observations:
            name = str(obs.get("name") or "").lower()
            meta = obs.get("metadata") if isinstance(obs.get("metadata"), dict) else {}
            if name in ("turn", "conversation.turn", "user_turn", "agent_turn") or name.startswith("turn."):
                t_val = meta.get("turn.number") or meta.get("turn") or meta.get("lk.turn_id")
                if isinstance(t_val, int):
                    turn_num = t_val
                elif name == "agent_turn" and auto_turn > 0:
                    turn_num = auto_turn
                else:
                    auto_turn += 1
                    turn_num = auto_turn
                if obs.get("id"):
                    obs_id_to_turn[str(obs["id"])] = turn_num
                t_rec = _turn(turn_num)
                dur = _iso_diff_ms(obs.get("startTime"), obs.get("endTime"))
                if dur is not None and name != "user_turn":
                    t_rec.user_to_bot_latency_ms = dur

        for obs in observations:
            name = str(obs.get("name") or "").lower()
            meta = obs.get("metadata") if isinstance(obs.get("metadata"), dict) else {}
            parent_id = str(obs.get("parentObservationId") or "")
            explicit_turn = meta.get("turn.number") or meta.get("turn")
            turn_num = (
                int(explicit_turn)
                if isinstance(explicit_turn, int)
                else obs_id_to_turn.get(parent_id, 1)
            )
            t_rec = _turn(turn_num)

            dur_ms = _iso_diff_ms(obs.get("startTime"), obs.get("endTime"))
            ttfb_ms = _iso_diff_ms(obs.get("startTime"), obs.get("completionStartTime"))
            if ttfb_ms is None and isinstance(meta.get("ttfb_ms"), (int, float)):
                ttfb_ms = float(meta["ttfb_ms"])
            if ttfb_ms is None and isinstance(meta.get("ttfb_seconds"), (int, float)):
                ttfb_ms = float(meta["ttfb_seconds"]) * 1000.0
            metric_ms = ttfb_ms if ttfb_ms is not None else dur_ms

            model = obs.get("model") or meta.get("model")
            obs_type = str(obs.get("type") or "").upper()

            if "stt" in name or meta.get("service.type") == "stt":
                services.setdefault(
                    "stt",
                    CallServiceSnapshot(role="stt", provider=meta.get("provider"), model=model),
                )
                if metric_ms is not None:
                    t_rec.stt_ttfb_ms = metric_ms
                    latency_samples.append(
                        LatencySample(kind="stt", processor=name, model=model, ttfb_ms=metric_ms, turn=turn_num)
                    )
            elif "llm" in name or obs_type == "GENERATION" or meta.get("service.type") == "llm":
                services.setdefault(
                    "llm",
                    CallServiceSnapshot(role="llm", provider=meta.get("provider"), model=model),
                )
                if metric_ms is not None:
                    t_rec.llm_ttfb_ms_list.append(metric_ms)
                    latency_samples.append(
                        LatencySample(kind="llm", processor=name, model=model, ttfb_ms=metric_ms, turn=turn_num)
                    )
            elif "tts" in name or meta.get("service.type") == "tts":
                services.setdefault(
                    "tts",
                    CallServiceSnapshot(role="tts", provider=meta.get("provider"), model=model),
                )
                if metric_ms is not None:
                    t_rec.tts_ttfb_ms = metric_ms
                    latency_samples.append(
                        LatencySample(kind="tts", processor=name, model=model, ttfb_ms=metric_ms, turn=turn_num)
                    )
            elif "tool" in name or "function" in name:
                t_rec.tool_calls.append(
                    ToolCallRecord(name=str(obs.get("name") or "tool"), duration_ms=dur_ms, turn=turn_num)
                )

        trace_dur = payload.get("latency")
        return CallTrace(
            call_id=str(payload.get("name") or payload.get("id") or "langfuse-trace"),
            source_format="langfuse",
            framework=framework,
            mode="langfuse",
            duration_secs=float(trace_dur) if isinstance(trace_dur, (int, float)) else None,
            cost_info_present=bool(payload.get("totalCost")),
            services=services,
            turns=[turns_map[k] for k in sorted(turns_map)],
            latency_samples=latency_samples,
            raw_event_count=len(observations),
        )
