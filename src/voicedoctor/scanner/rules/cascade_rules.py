"""End-to-end cascading infrastructure and cross-component diagnostic rules."""

from __future__ import annotations

import re

from voicedoctor.scanner.models import (
    TELEPHONY_8KHZ_SERIALIZERS,
    NormalizedProject,
    PipelineCascade,
    TTSConfig,
)
from voicedoctor.scanner.rules.base import DiagnosticRule
from voicedoctor.schema import Category, Finding, Framework, Severity

_RATE_IN_ENCODING_RE = re.compile(r"(\d{4,5})")

_REGION_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(^|[.\-/])(eu|eu-west|eu-central|eu-north|europe|fra|ams|lhr|cdg)([.\-/\d]|$)", "eu"),
    (r"(^|[.\-/])(us|us-east|us-west|us-central|iad|sjc|ord|dfw)([.\-/\d]|$)", "us"),
    (r"(^|[.\-/])(ap-south|in|india|mumbai|bom|maa|blr|sarvam)([.\-/\d]|$)", "in"),
    (r"(^|[.\-/])(uae|me-central|me-south|dubai|dxb)([.\-/\d]|$)", "me"),
    (r"(^|[.\-/])(au|ap-southeast-2|syd|mel)([.\-/\d]|$)", "au"),
    (r"(^|[.\-/])(ap-northeast|ap-southeast-1|tok|sin|hnd)([.\-/\d]|$)", "apac"),
)


def _infer_tts_sample_rate(tts: TTSConfig) -> int | None:
    if tts.sample_rate is not None:
        return tts.sample_rate
    if tts.encoding:
        match = _RATE_IN_ENCODING_RE.search(tts.encoding)
        if match:
            rate = int(match.group(1))
            if rate in (8000, 16000, 22050, 24000, 32000, 44100, 48000):
                return rate
    return None


def _classify_macro_region(value: str) -> str | None:
    lower = value.lower()
    if "api.eu." in lower or ".eu." in lower:
        return "eu"
    if "api.au." in lower or ".au." in lower:
        return "au"
    if "api.us." in lower or ".us." in lower:
        return "us"
    for pattern, region in _REGION_PATTERNS:
        if re.search(pattern, lower):
            return region
    return None


def _iter_effective_cascades(project: NormalizedProject) -> list[PipelineCascade]:
    if project.cascades:
        return project.cascades
    # Fallback only if the project appears to describe a single unlinked pipeline
    if (
        len(project.stt_configs) <= 2
        and len(project.tts_configs) <= 2
        and len(project.llm_configs) <= 2
        and (project.stt_configs or project.tts_configs or project.llm_configs)
    ):
        return [
            PipelineCascade(
                cascade_id="project-fallback",
                framework=next(iter(project.frameworks_detected), Framework.GENERIC),
                scope_key=project.target_path,
                stt_configs=project.stt_configs,
                tts_configs=project.tts_configs,
                llm_configs=project.llm_configs,
                vad_turn_configs=project.vad_turn_configs,
                pipeline_configs=project.pipeline_configs,
            )
        ]
    return []


class CascadeAudioSampleRateRule(DiagnosticRule):
    """Detects sample-rate mismatches across Transport <-> STT <-> Pipeline <-> TTS."""

    rule_id = "CASCADE_AUDIO_SAMPLE_RATE_MISMATCH"
    category = Category.AUDIO
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        findings: list[Finding] = []
        for cascade in _iter_effective_cascades(project):
            has_8k_telephony = any(
                s in TELEPHONY_8KHZ_SERIALIZERS
                for p in cascade.pipeline_configs
                for s in p.serializers
            )
            in_rates = {
                p.audio_in_sample_rate
                for p in cascade.pipeline_configs
                if p.audio_in_sample_rate is not None
            }
            out_rates = {
                p.audio_out_sample_rate
                for p in cascade.pipeline_configs
                if p.audio_out_sample_rate is not None
            }

            if has_8k_telephony:
                for stt in cascade.stt_configs:
                    if stt.sample_rate and stt.sample_rate >= 16000:
                        findings.append(
                            self.build_finding(
                                title=f"8kHz telephony paired with {stt.sample_rate}Hz STT ({stt.class_name})",
                                framework=cascade.framework,
                                location=stt.location or cascade.location,
                                impact=(
                                    "Phone audio arrives at 8kHz; configuring STT for higher rates "
                                    "forces continuous upsampling without adding audio fidelity."
                                ),
                                fix="Align STT `sample_rate=8000` (or `audio_in_sample_rate=8000`) for 8kHz PSTN.",
                            )
                        )
                if any(r >= 16000 for r in in_rates):
                    findings.append(
                        self.build_finding(
                            title="8kHz telephony serializer paired with >=16kHz audio_in_sample_rate",
                            framework=cascade.framework,
                            location=cascade.location,
                            impact="Pipeline upsamples every incoming 8kHz phone frame unnecessarily.",
                            fix="Set `audio_in_sample_rate=8000` for standard PSTN telephony calls.",
                        )
                    )

            for tts in cascade.tts_configs:
                tts_rate = _infer_tts_sample_rate(tts)
                if tts_rate is None:
                    continue
                if out_rates and tts_rate not in out_rates:
                    target_rate = sorted(out_rates)[0]
                    findings.append(
                        self.build_finding(
                            title=f"TTS rate ({tts_rate}Hz) mismatches pipeline audio_out_sample_rate ({target_rate}Hz)",
                            framework=cascade.framework,
                            location=tts.location or cascade.location,
                            impact=(
                                "Every TTS audio chunk must be resampled in Python on the hot audio "
                                "loop, burning CPU and adding frame jitter."
                            ),
                            fix=f"Set TTS `sample_rate={target_rate}` / `pcm_{target_rate}` to match output.",
                        )
                    )
                elif has_8k_telephony and tts_rate >= 24000 and not out_rates:
                    findings.append(
                        self.build_finding(
                            title=f"High-rate TTS ({tts_rate}Hz) feeding 8kHz telephony stream",
                            framework=cascade.framework,
                            location=tts.location or cascade.location,
                            impact="Synthesizing 24kHz+ audio for an 8kHz phone call wastes bandwidth and CPU.",
                            fix="Configure TTS to `8000`Hz or `16000`Hz PCM for telephony.",
                        )
                    )
        return findings


class CascadeTurnStarvationRule(DiagnosticRule):
    """Detects turn detectors or preemptive generation starved by non-interim STT."""

    rule_id = "CASCADE_TURN_STARVATION"
    category = Category.VAD_TURN
    default_severity = Severity.CRITICAL

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        findings: list[Finding] = []
        for cascade in _iter_effective_cascades(project):
            smart_turn = [
                v
                for v in cascade.vad_turn_configs
                if v.vad_class == "LocalSmartTurnAnalyzer"
                or v.turn_detection_type is not None
                or v.preemptive_generation is True
                or v.endpointing_mode == "dynamic"
            ]
            if not smart_turn:
                continue

            starving_stts = [
                s
                for s in cascade.stt_configs
                if s.interim_results is False or s.streaming_mode in ("segmented", "http")
            ]
            for stt in starving_stts:
                findings.append(
                    self.build_finding(
                        title=f"Turn detection / preemptive generation starved by STT ({stt.class_name})",
                        framework=cascade.framework,
                        location=stt.location or smart_turn[0].location,
                        impact=(
                            "Smart turn detection or preemptive LLM generation relies on live partial "
                            "transcripts, which are blocked by `interim_results=False` or segmented STT."
                        ),
                        fix="Enable `interim_results=True` and use a streaming WebSocket STT service.",
                        estimated_latency_ms="+300 to +800 ms",
                    )
                )
        return findings


class CascadeStreamingAsymmetryRule(DiagnosticRule):
    """Detects streaming mismatches across the LLM -> TTS boundary."""

    rule_id = "CASCADE_STREAMING_ASYMMETRY"
    category = Category.LLM
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        findings: list[Finding] = []
        for cascade in _iter_effective_cascades(project):
            has_ws_tts = any(t.streaming_mode == "websocket" for t in cascade.tts_configs)
            has_http_tts = any(t.streaming_mode == "http" for t in cascade.tts_configs)

            if has_ws_tts:
                for llm in cascade.llm_configs:
                    if llm.stream is False or (
                        llm.reasoning_effort and llm.reasoning_effort.lower() in ("medium", "high")
                    ):
                        findings.append(
                            self.build_finding(
                                title=f"Streaming TTS starved by blocking/heavy LLM ({llm.class_name})",
                                framework=cascade.framework,
                                location=llm.location or cascade.location,
                                impact=(
                                    "You are running low-latency WebSocket TTS, but the upstream LLM "
                                    "is configured non-streaming or with heavy reasoning delay."
                                ),
                                fix="Ensure `stream=True` and low/minimal reasoning effort on the LLM.",
                                estimated_latency_ms="+500 to +2000 ms",
                            )
                        )

            if has_http_tts and cascade.llm_configs:
                http_tts = next(t for t in cascade.tts_configs if t.streaming_mode == "http")
                findings.append(
                    self.build_finding(
                        title=f"LLM token stream bottlenecked by HTTP TTS ({http_tts.class_name})",
                        framework=cascade.framework,
                        location=http_tts.location or cascade.location,
                        impact=(
                            "LLM streams tokens incrementally, but HTTP TTS forces per-sentence "
                            "request round-trips instead of piping tokens directly over WebSocket."
                        ),
                        fix="Pair your streaming LLM with WebSocket TTS (`ElevenLabsTTSService` / `CartesiaTTSService`).",
                        estimated_latency_ms="+150 to +400 ms per sentence",
                    )
                )
        return findings


class CascadeCrossRegionRule(DiagnosticRule):
    """Detects conflicting deployment and provider regions across env, YAML, and services."""

    rule_id = "CASCADE_CROSS_REGION_ENDPOINTS"
    category = Category.INFRA
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        observed: list[tuple[str, str, str]] = []  # (label, macro_region, location)

        for key, (reg_val, loc) in project.env.regions.items():
            macro = _classify_macro_region(reg_val)
            if macro:
                observed.append((f"{key}={reg_val}", macro, loc.display()))

        for key, (url, loc) in project.env.endpoint_urls.items():
            macro = _classify_macro_region(url)
            if macro:
                observed.append((f"{key}={url}", macro, loc.display()))

        for svc in (*project.stt_configs, *project.tts_configs, *project.llm_configs):
            if svc.base_url:
                macro = _classify_macro_region(svc.base_url)
                if macro:
                    loc_str = svc.location.display() if svc.location else svc.class_name
                    observed.append((f"{svc.provider}:{svc.base_url}", macro, loc_str))

        distinct_regions = sorted({r for _, r, _ in observed})
        if len(distinct_regions) <= 1:
            return []

        details = ", ".join(f"{lbl} [{reg}]" for lbl, reg, _ in observed)
        first_loc = next(
            (loc for _, (_, loc) in list(project.env.regions.items()) + list(project.env.endpoint_urls.items())),
            None,
        )
        return [
            self.build_finding(
                title=f"Cross-region infrastructure mismatch detected ({' vs '.join(distinct_regions)})",
                framework=next(iter(project.frameworks_detected), Framework.GENERIC),
                location=first_loc,
                impact=(
                    f"Components span multiple geographic regions ({details}), adding inter-continental "
                    "network RTT on every turn and risking data-residency violations."
                ),
                fix="Co-locate your voice worker, telephony ingress, and STT/LLM/TTS endpoints in the same region.",
                estimated_latency_ms="+120 to +400 ms per hop",
                metadata={"regions": distinct_regions, "sources": [d for d, _, _ in observed]},
            )
        ]


class CascadeLanguageMismatchRule(DiagnosticRule):
    """Detects STT language='unknown'/'auto' paired with pinned TTS language in a cascade."""

    rule_id = "CASCADE_LANGUAGE_MISMATCH"
    category = Category.STT
    default_severity = Severity.WARNING

    def evaluate(self, project: NormalizedProject) -> list[Finding]:
        findings: list[Finding] = []
        for cascade in _iter_effective_cascades(project):
            tts_langs = [
                t.raw_kwargs.get("language")
                for t in cascade.tts_configs
                if isinstance(t.raw_kwargs.get("language"), str)
                and str(t.raw_kwargs.get("language")).strip().lower() not in ("unknown", "auto", "")
            ]
            if not tts_langs:
                continue
            target_lang = str(tts_langs[0])
            for stt in cascade.stt_configs:
                stt_lang = (stt.language or "").strip().lower()
                if stt_lang in ("unknown", "auto", "multi"):
                    findings.append(
                        self.build_finding(
                            title=f"STT language='{stt.language}' while TTS is pinned to '{target_lang}'",
                            framework=cascade.framework,
                            location=stt.location or cascade.location,
                            impact=(
                                "Auto-detecting language on every utterance adds STT delay and risks "
                                "wrong-script recognition when callers only speak one target language."
                            ),
                            fix=f"Pin STT `language='{target_lang}'` if your callers speak {target_lang}.",
                        )
                    )
        return findings


CASCADE_RULES: tuple[DiagnosticRule, ...] = (
    CascadeAudioSampleRateRule(),
    CascadeTurnStarvationRule(),
    CascadeStreamingAsymmetryRule(),
    CascadeCrossRegionRule(),
    CascadeLanguageMismatchRule(),
)
