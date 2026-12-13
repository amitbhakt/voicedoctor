"""Zero-dependency runtime doctor for LiveKit Agents (`AgentSession`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.console import Console

from voicedoctor.runtime.base import BaseRuntimeDoctor
from voicedoctor.schema import Framework
from voicedoctor.trace.models import (
    BotSpeechRecord,
    CallServiceSnapshot,
    ToolCallRecord,
    TranscriptionRecord,
)


def _metric_name(obj: Any) -> str:
    return type(obj).__name__.lower()


class LiveKitDoctor(BaseRuntimeDoctor):
    """Attaches to a LiveKit `AgentSession` via event hooks without blocking audio."""

    def __init__(
        self,
        *,
        call_id: str | None = None,
        export_dir: str | Path | None = ".voicedoctor/runs",
        auto_print: bool = True,
        console: Console | None = None,
    ) -> None:
        super().__init__(
            call_id=call_id,
            framework=Framework.LIVEKIT,
            mode="livekit_live",
            export_dir=export_dir,
            auto_print=auto_print,
            console=console,
        )
        self._current_turn = 1
        self._speech_to_turn: dict[str, int] = {}
        self._turn_eou_delay_ms: dict[int, float] = {}
        self._last_speech_interrupted: bool = False

    @classmethod
    def attach(
        cls,
        session: Any,
        *,
        call_id: str | None = None,
        export_dir: str | Path | None = ".voicedoctor/runs",
        auto_print: bool = True,
        console: Console | None = None,
    ) -> "LiveKitDoctor":
        """Attach LiveKitDoctor to any `livekit.agents.AgentSession` instance."""
        doctor = cls(
            call_id=call_id,
            export_dir=export_dir,
            auto_print=auto_print,
            console=console,
        )
        doctor._inspect_session_config(session)
        doctor._bind_events(session)
        return doctor

    def _inspect_session_config(self, session: Any) -> None:
        for role in ("stt", "llm", "tts"):
            svc = getattr(session, role, None)
            if svc is None:
                continue
            model = getattr(svc, "model", None)
            lang = getattr(svc, "language", None)
            prov = type(svc).__module__.split(".")[2] if "livekit.plugins." in type(svc).__module__ else None
            self._services[role] = CallServiceSnapshot(
                role=role,
                provider=prov,
                model=str(model) if isinstance(model, str) else None,
                language=str(lang) if isinstance(lang, str) else None,
            )

    def _bind_events(self, session: Any) -> None:
        on_fn = getattr(session, "on", None)
        if not callable(on_fn):
            raise TypeError("LiveKitDoctor.attach requires an object with an `.on(event, fn)` method.")

        on_fn("user_input_transcribed", self.on_user_input_transcribed)
        on_fn("metrics_collected", self.on_metrics_collected)
        on_fn("speech_created", self.on_speech_created)
        on_fn("function_tools_executed", self.on_function_tools_executed)
        on_fn("close", self.on_close)

    def _resolve_turn(self, obj: Any) -> int:
        speech_id = getattr(obj, "speech_id", None)
        if isinstance(speech_id, str) and speech_id:
            if speech_id not in self._speech_to_turn:
                self._speech_to_turn[speech_id] = self._current_turn
            return self._speech_to_turn[speech_id]
        return self._current_turn

    def on_user_input_transcribed(self, event: Any) -> None:
        self._raw_event_count += 1
        transcript = str(getattr(event, "transcript", "") or "")
        is_final = bool(getattr(event, "is_final", True))
        turn_rec = self._get_or_create_turn(self._current_turn)
        if not is_final:
            turn_rec.had_interim_transcript = True
        if transcript:
            turn_rec.user_transcriptions.append(
                TranscriptionRecord(
                    text=transcript,
                    is_final=is_final,
                    turn=self._current_turn,
                )
            )
        if is_final:
            # Prepare next turn boundary only when speech_id changes or after bot completes
            pass

    def on_speech_created(self, event: Any) -> None:
        self._raw_event_count += 1
        handle = getattr(event, "speech_handle", None) or event
        speech_id = getattr(handle, "id", None) or getattr(event, "speech_id", None)
        if isinstance(speech_id, str) and speech_id and speech_id not in self._speech_to_turn:
            self._speech_to_turn[speech_id] = self._current_turn

    def on_function_tools_executed(self, event: Any) -> None:
        self._raw_event_count += 1
        calls = getattr(event, "function_calls", None) or []
        turn_rec = self._get_or_create_turn(self._current_turn)
        for call in calls:
            name = getattr(call, "name", None) or "tool"
            turn_rec.tool_calls.append(ToolCallRecord(name=str(name), turn=self._current_turn))

    def on_metrics_collected(self, event: Any) -> None:
        self._raw_event_count += 1
        metrics = getattr(event, "metrics", event)
        mname = _metric_name(metrics)
        turn_num = self._resolve_turn(metrics)
        turn_rec = self._get_or_create_turn(turn_num)

        if "eou" in mname or hasattr(metrics, "end_of_utterance_delay"):
            eou_s = getattr(metrics, "end_of_utterance_delay", None)
            if isinstance(eou_s, (int, float)):
                self._turn_eou_delay_ms[turn_num] = float(eou_s) * 1000.0
                self._recompute_turn_latency(turn_num)

        elif "stt" in mname or (hasattr(metrics, "audio_duration") and hasattr(metrics, "streamed")):
            audio_dur = getattr(metrics, "audio_duration", None)
            if isinstance(audio_dur, (int, float)):
                self._stt_billed_secs += float(audio_dur)
            stt_dur = getattr(metrics, "duration", None)
            if isinstance(stt_dur, (int, float)) and stt_dur > 0:
                turn_rec.stt_ttfb_ms = float(stt_dur) * 1000.0

        elif "llm" in mname or hasattr(metrics, "ttft"):
            ttft_s = getattr(metrics, "ttft", None)
            if isinstance(ttft_s, (int, float)):
                turn_rec.llm_ttfb_ms_list.append(float(ttft_s) * 1000.0)
                self._recompute_turn_latency(turn_num)

        elif "tts" in mname or hasattr(metrics, "ttfb"):
            ttfb_s = getattr(metrics, "ttfb", None)
            if isinstance(ttfb_s, (int, float)):
                turn_rec.tts_ttfb_ms = float(ttfb_s) * 1000.0
                self._recompute_turn_latency(turn_num)
            chars = getattr(metrics, "characters_count", None)
            if isinstance(chars, int):
                self._tts_billed_chars += chars
            audio_dur = getattr(metrics, "audio_duration", None)
            if isinstance(audio_dur, (int, float)):
                interrupted = bool(getattr(metrics, "cancelled", False))
                turn_rec.bot_speeches.append(
                    BotSpeechRecord(
                        played_ms=float(audio_dur) * 1000.0,
                        outcome="interrupted" if interrupted else "played",
                        interrupted=interrupted,
                        turn=turn_num,
                    )
                )
            # Advance turn counter after TTS finishes a spoken turn
            self._current_turn = max(self._current_turn, turn_num + 1)

    def _recompute_turn_latency(self, turn_num: int) -> None:
        turn_rec = self._get_or_create_turn(turn_num)
        eou_ms = self._turn_eou_delay_ms.get(turn_num, 0.0)
        llm_ms = sum(turn_rec.llm_ttfb_ms_list)
        tts_ms = turn_rec.tts_ttfb_ms or 0.0
        if llm_ms > 0 or tts_ms > 0:
            turn_rec.user_to_bot_latency_ms = eou_ms + llm_ms + tts_ms

    def on_close(self, _event: Any = None) -> None:
        self.finish()
