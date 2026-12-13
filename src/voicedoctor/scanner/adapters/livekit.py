"""LiveKit Agents configuration extractor."""

from __future__ import annotations

from voicedoctor.scanner.adapters.base import BaseFrameworkAdapter
from voicedoctor.scanner.ast_utils import ExtractedCall, ParsedFile
from voicedoctor.scanner.models import (
    LLMConfig,
    NormalizedProject,
    PipelineCascade,
    PipelineRuntimeConfig,
    STTConfig,
    TTSConfig,
    VADTurnConfig,
)
from voicedoctor.schema import Framework

_LEGACY_TURN_KWARGS = frozenset(
    {"min_endpointing_delay", "max_endpointing_delay", "allow_interruptions"}
)


class LiveKitAdapter(BaseFrameworkAdapter):
    """Extracts LiveKit AgentSession, TurnHandlingOptions, and plugin configs."""

    def matches(self, parsed: ParsedFile) -> bool:
        return any(sym.startswith("livekit.") for sym in parsed.imports.values())

    def extract(
        self,
        parsed: ParsedFile,
        calls: list[ExtractedCall],
        project: NormalizedProject,
    ) -> None:
        project.frameworks_detected.add(Framework.LIVEKIT)

        session_calls: list[ExtractedCall] = []
        local_stts: list[STTConfig] = []
        local_ttss: list[TTSConfig] = []
        local_llms: list[LLMConfig] = []

        for call in calls:
            short = call.resolved_name.split(".")[-1]
            resolved = call.resolved_name

            if short in ("AgentSession", "VoicePipelineAgent"):
                session_calls.append(call)
                self._extract_session(call, short, local_stts, local_ttss, local_llms, project)
            elif "livekit.plugins." in resolved and short == "STT":
                local_stts.append(self._extract_plugin_stt(call, resolved, project))
            elif "livekit.plugins." in resolved and short == "TTS":
                local_ttss.append(self._extract_plugin_tts(call, resolved, project))
            elif "livekit.plugins." in resolved and short == "LLM":
                local_llms.append(self._extract_plugin_llm(call, resolved, project))

        for idx, scall in enumerate(session_calls, start=1):
            scope = scall.scope_key
            arg_vars = set(scall.raw_arg_names)
            project.cascades.append(
                PipelineCascade(
                    cascade_id=f"livekit:{parsed.path}:{idx}",
                    framework=Framework.LIVEKIT,
                    scope_key=scope,
                    location=scall.location,
                    stt_configs=[
                        s
                        for s in local_stts
                        if (s.assigned_var and s.assigned_var in arg_vars) or s.scope_key == scope
                    ],
                    tts_configs=[
                        t
                        for t in local_ttss
                        if (t.assigned_var and t.assigned_var in arg_vars) or t.scope_key == scope
                    ],
                    llm_configs=[
                        l
                        for l in local_llms
                        if (l.assigned_var and l.assigned_var in arg_vars) or l.scope_key == scope
                    ],
                    vad_turn_configs=[v for v in project.vad_turn_configs if v.location == scall.location],
                    pipeline_configs=[p for p in project.pipeline_configs if p.location == scall.location],
                )
            )

    def _extract_session(
        self,
        call: ExtractedCall,
        short: str,
        local_stts: list[STTConfig],
        local_ttss: list[TTSConfig],
        local_llms: list[LLMConfig],
        project: NormalizedProject,
    ) -> None:
        project.pipeline_configs.append(
            PipelineRuntimeConfig(
                framework=Framework.LIVEKIT,
                worker_class=short,
                scope_key=call.scope_key,
                assigned_var=call.assigned_var,
                location=call.location,
            )
        )

        th_dict = call.kwargs.get("turn_handling")
        th = th_dict if isinstance(th_dict, dict) else {}
        endpointing = th.get("endpointing") if isinstance(th.get("endpointing"), dict) else {}
        interruption = th.get("interruption") if isinstance(th.get("interruption"), dict) else {}

        preemptive = th.get("preemptive_generation")
        preemptive_flag: bool | None = None
        if isinstance(preemptive, bool):
            preemptive_flag = preemptive
        elif isinstance(preemptive, dict):
            preemptive_flag = self.coercer.as_bool(preemptive.get("preemptive_tts"))
        else:
            preemptive_flag = self.coercer.as_bool(call.kwargs.get("preemptive_generation"))

        min_delay = self.coercer.as_float(endpointing.get("min_delay"))
        if min_delay is None:
            min_delay = self.coercer.as_float(call.kwargs.get("min_endpointing_delay"))

        max_delay = self.coercer.as_float(endpointing.get("max_delay"))
        if max_delay is None:
            max_delay = self.coercer.as_float(call.kwargs.get("max_endpointing_delay"))

        interruption_enabled = self.coercer.as_bool(interruption.get("enabled"))
        if interruption_enabled is None:
            interruption_enabled = self.coercer.as_bool(call.kwargs.get("allow_interruptions"))

        turn_det = th.get("turn_detection") or call.kwargs.get("turn_detection")
        turn_det_str = self.coercer.as_str(turn_det)
        if turn_det_str is None and isinstance(turn_det, dict) and "__call__" in turn_det:
            turn_det_str = self.coercer.as_str(turn_det["__call__"])

        project.vad_turn_configs.append(
            VADTurnConfig(
                framework=Framework.LIVEKIT,
                vad_class=short,
                min_endpointing_delay_secs=min_delay,
                max_endpointing_delay_secs=max_delay,
                endpointing_mode=self.coercer.as_str(endpointing.get("mode")),
                interruption_enabled=interruption_enabled,
                interruption_mode=self.coercer.as_str(interruption.get("mode")),
                turn_detection_type=turn_det_str,
                preemptive_generation=preemptive_flag,
                uses_legacy_turn_kwargs=any(k in call.kwargs for k in _LEGACY_TURN_KWARGS),
                scope_key=call.scope_key,
                assigned_var=call.assigned_var,
                location=call.location,
                raw_kwargs=call.kwargs,
            )
        )

        self._extract_inference_strings(call, local_stts, local_ttss, local_llms, project)

    def _extract_inference_strings(
        self,
        call: ExtractedCall,
        local_stts: list[STTConfig],
        local_ttss: list[TTSConfig],
        local_llms: list[LLMConfig],
        project: NormalizedProject,
    ) -> None:
        for role in ("stt", "tts", "llm"):
            spec = self.coercer.as_str(call.kwargs.get(role))
            if not spec:
                continue
            prov = self.providers.infer(spec)
            project.providers_detected.add(prov)
            if role == "stt":
                cfg = STTConfig(
                    provider=prov,
                    class_name="LiveKitInferenceSTT",
                    framework=Framework.LIVEKIT,
                    streaming_mode="websocket",
                    model=spec,
                    scope_key=call.scope_key,
                    location=call.location,
                )
                project.stt_configs.append(cfg)
                local_stts.append(cfg)
            elif role == "tts":
                cfg_t = TTSConfig(
                    provider=prov,
                    class_name="LiveKitInferenceTTS",
                    framework=Framework.LIVEKIT,
                    streaming_mode="websocket",
                    model=spec,
                    scope_key=call.scope_key,
                    location=call.location,
                )
                project.tts_configs.append(cfg_t)
                local_ttss.append(cfg_t)
            elif role == "llm":
                cfg_l = LLMConfig(
                    provider=prov,
                    class_name="LiveKitInferenceLLM",
                    framework=Framework.LIVEKIT,
                    model=spec,
                    scope_key=call.scope_key,
                    location=call.location,
                )
                project.llm_configs.append(cfg_l)
                local_llms.append(cfg_l)

    def _extract_plugin_stt(
        self,
        call: ExtractedCall,
        resolved: str,
        project: NormalizedProject,
    ) -> STTConfig:
        prov = self.providers.infer(resolved)
        project.providers_detected.add(prov)
        cfg = STTConfig(
            provider=prov,
            class_name=resolved,
            framework=Framework.LIVEKIT,
            streaming_mode="websocket",
            interim_results=self.coercer.as_bool(call.kwargs.get("interim_results")),
            endpointing_ms=self.coercer.as_int(call.kwargs.get("endpointing_ms")),
            model=self.coercer.as_str(call.kwargs.get("model")),
            language=self.coercer.as_str(call.kwargs.get("language")),
            sample_rate=self.coercer.as_int(call.kwargs.get("sample_rate")),
            scope_key=call.scope_key,
            assigned_var=call.assigned_var,
            location=call.location,
            raw_kwargs=call.kwargs,
        )
        project.stt_configs.append(cfg)
        return cfg

    def _extract_plugin_tts(
        self,
        call: ExtractedCall,
        resolved: str,
        project: NormalizedProject,
    ) -> TTSConfig:
        prov = self.providers.infer(resolved)
        project.providers_detected.add(prov)
        cfg = TTSConfig(
            provider=prov,
            class_name=resolved,
            framework=Framework.LIVEKIT,
            streaming_mode="websocket",
            model=self.coercer.as_str(call.kwargs.get("model")),
            encoding=self.coercer.as_str(call.kwargs.get("encoding"))
            or self.coercer.as_str(call.kwargs.get("output_format")),
            sample_rate=self.coercer.as_int(call.kwargs.get("sample_rate")),
            scope_key=call.scope_key,
            assigned_var=call.assigned_var,
            location=call.location,
            raw_kwargs=call.kwargs,
        )
        project.tts_configs.append(cfg)
        return cfg

    def _extract_plugin_llm(
        self,
        call: ExtractedCall,
        resolved: str,
        project: NormalizedProject,
    ) -> LLMConfig:
        prov = self.providers.infer(resolved)
        project.providers_detected.add(prov)
        cfg = LLMConfig(
            provider=prov,
            class_name=resolved,
            framework=Framework.LIVEKIT,
            model=self.coercer.as_str(call.kwargs.get("model")),
            scope_key=call.scope_key,
            assigned_var=call.assigned_var,
            location=call.location,
            raw_kwargs=call.kwargs,
        )
        project.llm_configs.append(cfg)
        return cfg
