"""Ingestor for Dograh workflow_run / realtime_feedback_events JSON exports."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from voicedoctor.scanner.adapters.base import ProviderClassifier
from voicedoctor.schema import Framework
from voicedoctor.trace.ingestors.base import BaseTraceIngestor
from voicedoctor.trace.models import (
    BotSpeechRecord,
    CallServiceSnapshot,
    CallTrace,
    LatencySample,
    ToolCallRecord,
    TranscriptionRecord,
    TurnTrace,
)


def _parse_iso_ms(start_iso: str | None, end_iso: str | None) -> float | None:
    if not start_iso or not end_iso:
        return None
    try:
        s = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
        e = datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
        diff = (e - s).total_seconds() * 1000.0
        return diff if diff >= 0 else None
    except ValueError:
        return None


class DograhRunIngestor(BaseTraceIngestor):
    """Ingests Dograh workflow_run JSON (or logs dict with realtime_feedback_events)."""

    def can_ingest(self, payload: Any) -> bool:
        if not isinstance(payload, dict):
            return False
        if "realtime_feedback_events" in payload:
            return True
        logs = payload.get("logs")
        return isinstance(logs, dict) and "realtime_feedback_events" in logs

    def ingest(self, payload: dict[str, Any]) -> CallTrace:
        logs = payload.get("logs") if isinstance(payload.get("logs"), dict) else payload
        events = logs.get("realtime_feedback_events") or []

        snapshot = payload.get("model_configuration_snapshot")
        if not isinstance(snapshot, dict):
            disposition = (logs.get("final_extraction") or {}).get("disposition") or {}
            snapshot = disposition.get("model_configuration_snapshot")

        services = self._extract_services(snapshot)
        usage = payload.get("usage_info") if isinstance(payload.get("usage_info"), dict) else {}

        stt_billed = self._sum_numeric_dict(usage.get("stt"))
        tts_billed = self._sum_int_dict(usage.get("tts"))
        duration_secs = usage.get("call_duration_seconds")
        cost_info = payload.get("cost_info")

        turns_map: dict[int, TurnTrace] = {}
        latency_samples: list[LatencySample] = []
        open_tools: dict[str, tuple[str, str | None]] = {}

        def _turn(num: int) -> TurnTrace:
            if num not in turns_map:
                turns_map[num] = TurnTrace(turn_number=num)
            return turns_map[num]

        for ev in events:
            if not isinstance(ev, dict):
                continue
            ev_type = ev.get("type")
            ev_payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
            turn_num = ev.get("turn")
            turn_int = int(turn_num) if isinstance(turn_num, int) else 1
            t_rec = _turn(turn_int)
            ts = ev.get("timestamp")

            if ev_type == "rtf-ttfb-metric":
                ttfb_secs = ev_payload.get("ttfb_seconds")
                if isinstance(ttfb_secs, (int, float)):
                    ttfb_ms = float(ttfb_secs) * 1000.0
                    kind = str(ev_payload.get("kind") or "other").lower()
                    sample = LatencySample(
                        kind=kind,
                        processor=str(ev_payload.get("processor") or "unknown"),
                        model=ev_payload.get("model"),
                        ttfb_ms=ttfb_ms,
                        turn=turn_int,
                        timestamp=ts,
                    )
                    latency_samples.append(sample)
                    if kind == "stt":
                        t_rec.stt_ttfb_ms = ttfb_ms
                    elif kind == "llm":
                        t_rec.llm_ttfb_ms_list.append(ttfb_ms)
                    elif kind == "tts":
                        t_rec.tts_ttfb_ms = ttfb_ms

            elif ev_type == "rtf-latency-measured":
                lat_secs = ev_payload.get("latency_seconds")
                if isinstance(lat_secs, (int, float)):
                    t_rec.user_to_bot_latency_ms = float(lat_secs) * 1000.0

            elif ev_type == "rtf-user-transcription":
                text = str(ev_payload.get("text") or "")
                is_final = bool(ev_payload.get("final", True))
                if not is_final:
                    t_rec.had_interim_transcript = True
                dur = _parse_iso_ms(ev_payload.get("timestamp"), ev_payload.get("end_timestamp"))
                t_rec.user_transcriptions.append(
                    TranscriptionRecord(text=text, is_final=is_final, duration_ms=dur, turn=turn_int)
                )

            elif ev_type == "rtf-bot-text":
                played = ev_payload.get("played_ms")
                if not isinstance(played, (int, float)):
                    played = _parse_iso_ms(ev_payload.get("timestamp"), ev_payload.get("end_timestamp"))
                t_rec.bot_speeches.append(
                    BotSpeechRecord(
                        text=str(ev_payload.get("text") or ""),
                        played_ms=float(played) if isinstance(played, (int, float)) else None,
                        outcome=ev_payload.get("outcome"),
                        interrupted=bool(ev_payload.get("interrupted", False)),
                        turn=turn_int,
                    )
                )

            elif ev_type == "rtf-function-call-start":
                cid = str(ev_payload.get("tool_call_id") or ev_payload.get("function_name") or "")
                fn_name = str(ev_payload.get("function_name") or "tool")
                open_tools[cid] = (fn_name, ts)

            elif ev_type == "rtf-function-call-end":
                cid = str(ev_payload.get("tool_call_id") or ev_payload.get("function_name") or "")
                fn_name = str(ev_payload.get("function_name") or "tool")
                start_ts = open_tools.pop(cid, (fn_name, None))[1]
                dur_ms = _parse_iso_ms(start_ts, ts)
                t_rec.tool_calls.append(
                    ToolCallRecord(name=fn_name, duration_ms=dur_ms, turn=turn_int)
                )

            elif ev_type == "rtf-node-transition":
                prev_n = ev_payload.get("previous_node_name")
                cur_n = ev_payload.get("node_name")
                if prev_n and cur_n:
                    t_rec.node_transitions.append(f"{prev_n} -> {cur_n}")

        ordered_turns = [turns_map[k] for k in sorted(turns_map)]

        # Backfill missing services from cost_info or latency_samples processor names
        if isinstance(cost_info, dict):
            for role in ("stt", "llm", "tts"):
                if role in services:
                    continue
                entry = cost_info.get(role)
                if isinstance(entry, dict) and entry.get("provider"):
                    services[role] = CallServiceSnapshot(
                        role=role,
                        provider=str(entry["provider"]),
                        model=entry.get("model"),
                    )

        for sample in latency_samples:
            if sample.kind in ("stt", "llm", "tts") and sample.kind not in services:
                inferred = ProviderClassifier.infer(sample.processor, sample.model)
                if inferred != "unknown":
                    services[sample.kind] = CallServiceSnapshot(
                        role=sample.kind,
                        provider=inferred,
                        model=sample.model,
                    )

        return CallTrace(
            call_id=str(payload.get("name") or payload.get("id") or "dograh-run"),
            source_format="dograh_run",
            framework=Framework.PIPECAT,
            mode=payload.get("mode"),
            duration_secs=float(duration_secs) if isinstance(duration_secs, (int, float)) else None,
            stt_billed_secs=stt_billed,
            tts_billed_chars=tts_billed,
            cost_info_present=bool(cost_info),
            services=services,
            turns=ordered_turns,
            latency_samples=latency_samples,
            raw_event_count=len(events),
        )

    @staticmethod
    def _extract_services(snapshot: Any) -> dict[str, CallServiceSnapshot]:
        if not isinstance(snapshot, dict):
            return {}
        raw_services = snapshot.get("services")
        if not isinstance(raw_services, dict):
            return {}
        out: dict[str, CallServiceSnapshot] = {}
        for role in ("stt", "llm", "tts"):
            svc = raw_services.get(role)
            if not isinstance(svc, dict):
                continue
            settings = svc.get("settings") if isinstance(svc.get("settings"), dict) else {}
            conn = (
                svc.get("connection_settings")
                if isinstance(svc.get("connection_settings"), dict)
                else {}
            )
            out[role] = CallServiceSnapshot(
                role=role,
                provider=svc.get("provider"),
                model=settings.get("model"),
                language=settings.get("language"),
                voice=settings.get("voice") or settings.get("voice_id"),
                base_url=conn.get("base_url"),
            )
        return out

    @staticmethod
    def _sum_numeric_dict(data: Any) -> float | None:
        if not isinstance(data, dict) or not data:
            return None
        vals = [float(v) for v in data.values() if isinstance(v, (int, float))]
        return sum(vals) if vals else None

    @staticmethod
    def _sum_int_dict(data: Any) -> int | None:
        if not isinstance(data, dict) or not data:
            return None
        vals = [int(v) for v in data.values() if isinstance(v, (int, float))]
        return sum(vals) if vals else None
