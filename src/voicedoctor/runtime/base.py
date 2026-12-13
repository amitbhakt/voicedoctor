"""Abstract base class for lightweight, non-blocking runtime Voice AI doctors."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from rich.console import Console

from voicedoctor.hud import TraceTerminalHudReporter
from voicedoctor.schema import AnalyzeReport, Framework
from voicedoctor.trace import TraceAnalyzer
from voicedoctor.trace.models import CallServiceSnapshot, CallTrace, TurnTrace


class BaseRuntimeDoctor(ABC):
    """Collects non-blocking in-memory call telemetry and produces deterministic diagnostics."""

    def __init__(
        self,
        *,
        call_id: str | None = None,
        framework: Framework = Framework.GENERIC,
        mode: str = "live",
        export_dir: str | Path | None = None,
        auto_print: bool = True,
        console: Console | None = None,
    ) -> None:
        self._call_id = call_id or f"{framework.value}-{int(time.time())}"
        self._framework = framework
        self._mode = mode
        self._export_dir = Path(export_dir) if export_dir else None
        self._auto_print = auto_print
        self._console = console or Console()
        self._started_at = time.monotonic()
        self._finalized = False

        self._turns: dict[int, TurnTrace] = {}
        self._services: dict[str, CallServiceSnapshot] = {}
        self._stt_billed_secs = 0.0
        self._tts_billed_chars = 0
        self._raw_event_count = 0

    def _get_or_create_turn(self, turn_num: int) -> TurnTrace:
        if turn_num not in self._turns:
            self._turns[turn_num] = TurnTrace(turn_number=turn_num)
        return self._turns[turn_num]

    def build_trace(self) -> CallTrace:
        """Build a normalized CallTrace snapshot of collected runtime telemetry."""
        dur = round(max(0.0, time.monotonic() - self._started_at), 2)
        return CallTrace(
            call_id=self._call_id,
            source_format="voicedoctor_live",
            framework=self._framework,
            mode=self._mode,
            duration_secs=dur,
            stt_billed_secs=round(self._stt_billed_secs, 3) if self._stt_billed_secs > 0 else None,
            tts_billed_chars=self._tts_billed_chars if self._tts_billed_chars > 0 else None,
            cost_info_present=False,
            services=dict(self._services),
            turns=[self._turns[k] for k in sorted(self._turns)],
            raw_event_count=self._raw_event_count,
        )

    def finish(self) -> AnalyzeReport:
        """Finalize telemetry, optionally export `.vdoc.json`, and render HUD."""
        trace = self.build_trace()
        export_path_str = "<live>"
        if self._export_dir is not None and not self._finalized:
            self._export_dir.mkdir(parents=True, exist_ok=True)
            out_file = self._export_dir / f"{self._call_id}.vdoc.json"
            out_file.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
            export_path_str = str(out_file)

        report = TraceAnalyzer().analyze_trace(trace, source_path=export_path_str)
        if self._auto_print and not self._finalized:
            TraceTerminalHudReporter(console=self._console).render(report)
            if export_path_str != "<live>":
                self._console.print(f"[dim]Saved live trace: {export_path_str}[/dim]")
        self._finalized = True
        return report

    @classmethod
    @abstractmethod
    def attach(cls, target: Any, **kwargs: Any) -> "BaseRuntimeDoctor":
        """Attach this doctor to a framework session or pipeline."""
