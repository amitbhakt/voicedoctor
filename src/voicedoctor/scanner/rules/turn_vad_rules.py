"""VAD and turn-handling configuration diagnostic rules."""

from __future__ import annotations

from voicedoctor.scanner.models import NormalizedProject
from voicedoctor.scanner.rules.base import DiagnosticRule
from voicedoctor.schema import Category, Finding, Severity


class HighVADStopSecsRule(DiagnosticRule):
    """Flags high VAD stop_secs (>0.6s)."""

    rule_id = "TURN_HIGH_VAD_STOP_SECS"
    category = Category.VAD_TURN
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title=f"High VAD stop_secs ({vad.stop_secs}s)",
                framework=vad.framework,
                location=vad.location,
                impact=(
                    f"Pipeline waits {int(vad.stop_secs * 1000)} ms of silence after every user "
                    "utterance before triggering downstream turn processing."
                ),
                fix="Tune `VADParams(stop_secs=0.2)`–`0.4` (pair with SmartTurn if cutting off mid-thought).",
                estimated_latency_ms=f"+{int((vad.stop_secs - 0.3) * 1000)} ms",
                metadata={"stop_secs": vad.stop_secs},
            )
            for vad in project.vad_turn_configs
            if vad.stop_secs is not None and vad.stop_secs > 0.6
        ]


class DoubleWaitingTurnRule(DiagnosticRule):
    """Flags stacking conservative VAD stop_secs and high STT endpointing."""

    rule_id = "TURN_DOUBLE_WAITING"
    category = Category.VAD_TURN
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        if project.cascades:
            findings: list[Finding] = []
            for cascade in project.cascades:
                max_ep = max(
                    (s.endpointing_ms for s in cascade.stt_configs if s.endpointing_ms is not None),
                    default=None,
                )
                if max_ep is None or max_ep < 400:
                    continue
                for vad in cascade.vad_turn_configs:
                    if vad.stop_secs is not None and vad.stop_secs >= 0.4:
                        findings.append(
                            self._build(vad.framework, vad.location, vad.stop_secs, max_ep)
                        )
            return findings

        max_stt_ep = max(
            (s.endpointing_ms for s in project.stt_configs if s.endpointing_ms is not None),
            default=None,
        )
        if max_stt_ep is None or max_stt_ep < 400:
            return []

        return [
            self._build(vad.framework, vad.location, vad.stop_secs, max_stt_ep)
            for vad in project.vad_turn_configs
            if vad.stop_secs is not None and vad.stop_secs >= 0.4
        ]

    def _build(self, framework, location, stop_secs: float, endpointing_ms: int) -> Finding:
        return self.build_finding(
            title="Potential VAD + STT double-waiting silence timers",
            framework=framework,
            location=location,
            impact=(
                f"Both VAD stop_secs ({stop_secs}s) and STT endpointing ({endpointing_ms} ms) "
                "are set conservatively, which can stack silence wait times."
            ),
            fix=(
                "Let one mechanism own turn-end (e.g., short VAD `stop_secs=0.2` + SmartTurn, "
                "or low STT endpointing) rather than two competing high timers."
            ),
            estimated_latency_ms="+250 to +500 ms",
        )


class HighEndpointingDelayRule(DiagnosticRule):
    """Flags high LiveKit min_endpointing_delay / min_delay (>0.6s)."""

    rule_id = "TURN_HIGH_ENDPOINTING_DELAY"
    category = Category.VAD_TURN
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title=f"High endpointing min_delay ({vad.min_endpointing_delay_secs}s)",
                framework=vad.framework,
                location=vad.location,
                impact="Agent waits longer before claiming the floor after user finishes speaking.",
                fix="Lower `min_delay` to ~0.3–0.45s or enable `endpointing={'mode': 'dynamic'}`.",
                estimated_latency_ms=f"+{int((vad.min_endpointing_delay_secs - 0.35) * 1000)} ms",
            )
            for vad in project.vad_turn_configs
            if vad.min_endpointing_delay_secs is not None and vad.min_endpointing_delay_secs > 0.6
        ]


class InterruptionsDisabledRule(DiagnosticRule):
    """Flags disabled barge-in / user interruptions."""

    rule_id = "TURN_INTERRUPTIONS_DISABLED"
    category = Category.VAD_TURN
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title="User barge-in / interruptions disabled",
                framework=vad.framework,
                location=vad.location,
                impact="Callers cannot interrupt the agent mid-sentence, hurting conversational UX.",
                fix="Enable interruptions (`interruption={'enabled': True}` in LiveKit or pipeline interruptions).",
            )
            for vad in project.vad_turn_configs
            if vad.interruption_enabled is False
        ]


class PreemptiveGenerationDisabledRule(DiagnosticRule):
    """Flags explicitly disabled preemptive generation."""

    rule_id = "TURN_PREEMPTIVE_DISABLED"
    category = Category.VAD_TURN
    default_severity = Severity.INFO

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title="Preemptive generation explicitly disabled",
                framework=vad.framework,
                location=vad.location,
                impact="Skips speculative LLM/TTS warm generation on likely turn end.",
                fix="Consider enabling `preemptive_generation` to shave 150–300ms on clean turns.",
            )
            for vad in project.vad_turn_configs
            if vad.preemptive_generation is False
        ]


class LegacyLiveKitTurnKwargsRule(DiagnosticRule):
    """Flags deprecated top-level LiveKit AgentSession turn kwargs."""

    rule_id = "TURN_LEGACY_LIVEKIT_KWARGS"
    category = Category.VAD_TURN
    default_severity = Severity.INFO

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        return [
            self.build_finding(
                title="Deprecated top-level turn kwargs on LiveKit AgentSession",
                framework=vad.framework,
                location=vad.location,
                impact="Legacy kwargs prevent using dynamic endpointing and adaptive interruption modes.",
                fix="Migrate to `TurnHandlingOptions(endpointing=..., interruption=...)`.",
            )
            for vad in project.vad_turn_configs
            if vad.uses_legacy_turn_kwargs
        ]


TURN_VAD_RULES: tuple[DiagnosticRule, ...] = (
    HighVADStopSecsRule(),
    DoubleWaitingTurnRule(),
    HighEndpointingDelayRule(),
    InterruptionsDisabledRule(),
    PreemptiveGenerationDisabledRule(),
    LegacyLiveKitTurnKwargsRule(),
)
