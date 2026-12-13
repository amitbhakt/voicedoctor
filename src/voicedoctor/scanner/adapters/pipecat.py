"""Pipecat framework configuration extractor."""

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

_SEGMENTED_STT_CLASSES = frozenset(
    {
        "ElevenLabsSTTService",
        "OpenAISTTService",
        "WhisperSTTService",
        "GroqSTTService",
        "FalSTTService",
    }
)

_WS_STT_CLASSES = frozenset(
    {
        "DeepgramSTTService",
        "DeepgramFluxSTTService",
        "DeepgramSageMakerSTTService",
        "SpeechmaticsSTTService",
        "CartesiaSTTService",
        "CartesiaTurnsSTTService",
        "ElevenLabsRealtimeSTTService",
        "GoogleSTTService",
        "GladiaSTTService",
        "AssemblyAISTTService",
        "SonioxSTTService",
        "AzureSTTService",
        "SarvamSTTService",
    }
)

_HTTP_TTS_CLASSES = frozenset(
    {
        "ElevenLabsHttpTTSService",
        "CartesiaHttpTTSService",
        "DeepgramHttpTTSService",
        "GoogleHttpTTSService",
        "OpenAITTSService",
        "PlayHTHttpTTSService",
    }
)

_WS_TTS_CLASSES = frozenset(
    {
        "ElevenLabsTTSService",
        "ElevenLabsDialogueTTSService",
        "CartesiaTTSService",
        "DeepgramTTSService",
        "DeepgramFluxTTSService",
        "GoogleTTSService",
        "RimeTTSService",
        "LMNTTTSService",
        "SpeechifyTTSService",
        "SarvamTTSService",
        "MurfTTSService",
        "MiniMaxTTSService",
    }
)

_VAD_CLASSES = frozenset({"VADParams", "SileroVADAnalyzer", "LocalSmartTurnAnalyzer"})
_RUNTIME_CLASSES = frozenset({"PipelineParams", "PipelineTask", "PipelineWorker"})


class PipecatAdapter(BaseFrameworkAdapter):
    """Extracts Pipecat STT, TTS, LLM, VAD, Transport, and PipelineParams configs."""

    def matches(self, parsed: ParsedFile) -> bool:
        return any(sym.startswith("pipecat.") for sym in parsed.imports.values())

    def extract(
        self,
        parsed: ParsedFile,
        calls: list[ExtractedCall],
        project: NormalizedProject,
    ) -> None:
        project.frameworks_detected.add(Framework.PIPECAT)
        transports: list[str] = []
        serializers: list[str] = []
        runtimes: list[PipelineRuntimeConfig] = []
        local_stts: list[STTConfig] = []
        local_ttss: list[TTSConfig] = []
        local_llms: list[LLMConfig] = []
        local_vads: list[VADTurnConfig] = []
        pipeline_calls: list[ExtractedCall] = []

        for call in calls:
            short = call.resolved_name.split(".")[-1]
            resolved = call.resolved_name

            if "Transport" in short and "pipecat." in resolved:
                transports.append(short)
            if "Serializer" in short and "pipecat." in resolved:
                serializers.append(short)
                for tel_prov in (
                    "twilio",
                    "cloudonix",
                    "asterisk",
                    "telnyx",
                    "plivo",
                    "exotel",
                    "vobiz",
                    "vonage",
                ):
                    if tel_prov in short.lower():
                        project.providers_detected.add(tel_prov)
                reg = self.coercer.as_str(call.kwargs.get("region"))
                if reg:
                    project.env.regions[f"{short}.region"] = (reg, call.location)

            if self._is_stt_call(short, resolved):
                local_stts.append(self._extract_stt(call, short, resolved, project))
            elif self._is_tts_call(short, resolved):
                local_ttss.append(self._extract_tts(call, short, resolved, project))
            elif short.endswith("LLMService") and "pipecat." in resolved:
                local_llms.append(self._extract_llm(call, short, resolved, project))
            elif short in _VAD_CLASSES:
                local_vads.append(self._extract_vad(call, short, project))
            elif short in _RUNTIME_CLASSES:
                runtimes.append(self._extract_runtime(call, short, project))
            elif short == "Pipeline":
                pipeline_calls.append(call)

        unique_transports = list(dict.fromkeys(transports))
        unique_serializers = list(dict.fromkeys(serializers))
        for cfg in runtimes:
            cfg.transports = unique_transports
            cfg.serializers = unique_serializers

        self._link_cascades(
            parsed.path,
            pipeline_calls,
            local_stts,
            local_ttss,
            local_llms,
            local_vads,
            runtimes,
            project,
        )

    @staticmethod
    def _is_stt_call(short: str, resolved: str) -> bool:
        return (
            short in _WS_STT_CLASSES
            or short in _SEGMENTED_STT_CLASSES
            or (short.endswith("STTService") and "pipecat." in resolved)
        )

    @staticmethod
    def _is_tts_call(short: str, resolved: str) -> bool:
        return (
            short in _HTTP_TTS_CLASSES
            or short in _WS_TTS_CLASSES
            or (short.endswith("TTSService") and "pipecat." in resolved)
        )

    def _extract_stt(
        self,
        call: ExtractedCall,
        short: str,
        resolved: str,
        project: NormalizedProject,
    ) -> None:
        flat = self.merge_nested_kwargs(call.kwargs)
        provider = self.providers.infer(resolved)
        project.providers_detected.add(provider)

        if short in _SEGMENTED_STT_CLASSES:
            mode = "segmented"
        elif short in _WS_STT_CLASSES:
            mode = "websocket"
        else:
            mode = "unknown"

        raw_max_delay = self.coercer.as_float(flat.get("max_delay"))
        max_delay_ms = (
            int(raw_max_delay * 1000)
            if raw_max_delay is not None and raw_max_delay < 20
            else self.coercer.as_ms(flat.get("max_delay"))
        )

        cfg = STTConfig(
            provider=provider,
            class_name=short,
            framework=Framework.PIPECAT,
            streaming_mode=mode,
            interim_results=self.coercer.as_bool(flat.get("interim_results")),
            endpointing_ms=self.coercer.as_ms(flat.get("endpointing")),
            utterance_end_ms=self.coercer.as_ms(flat.get("utterance_end_ms")),
            max_delay_ms=max_delay_ms,
            smart_format=self.coercer.as_bool(flat.get("smart_format")),
            model=self.coercer.as_str(flat.get("model")),
            language=self.coercer.as_str(flat.get("language")),
            base_url=self.coercer.as_str(flat.get("base_url"))
            or self.coercer.as_str(flat.get("url")),
            sample_rate=self.coercer.as_int(flat.get("sample_rate")),
            encoding=self.coercer.as_str(flat.get("encoding")),
            scope_key=call.scope_key,
            assigned_var=call.assigned_var,
            location=call.location,
            raw_kwargs=flat,
        )
        project.stt_configs.append(cfg)
        return cfg

    def _extract_tts(
        self,
        call: ExtractedCall,
        short: str,
        resolved: str,
        project: NormalizedProject,
    ) -> TTSConfig:
        flat = self.merge_nested_kwargs(call.kwargs)
        provider = self.providers.infer(resolved)
        project.providers_detected.add(provider)

        if short in _HTTP_TTS_CLASSES:
            mode = "http"
        elif short in _WS_TTS_CLASSES:
            mode = "websocket"
        else:
            mode = "unknown"

        cfg = TTSConfig(
            provider=provider,
            class_name=short,
            framework=Framework.PIPECAT,
            streaming_mode=mode,
            model=self.coercer.as_str(flat.get("model")),
            voice_id=self.coercer.as_str(flat.get("voice_id")),
            encoding=(
                self.coercer.as_str(flat.get("output_format"))
                or self.coercer.as_str(flat.get("encoding"))
                or self.coercer.as_str(flat.get("container"))
            ),
            sample_rate=self.coercer.as_int(flat.get("sample_rate")),
            optimize_streaming_latency=self.coercer.as_int(
                flat.get("optimize_streaming_latency")
            ),
            aggregate_sentences=self.coercer.as_bool(flat.get("aggregate_sentences")),
            base_url=self.coercer.as_str(flat.get("base_url"))
            or self.coercer.as_str(flat.get("url")),
            scope_key=call.scope_key,
            assigned_var=call.assigned_var,
            location=call.location,
            raw_kwargs=flat,
        )
        project.tts_configs.append(cfg)
        return cfg

    def _extract_llm(
        self,
        call: ExtractedCall,
        short: str,
        resolved: str,
        project: NormalizedProject,
    ) -> LLMConfig:
        flat = self.merge_nested_kwargs(call.kwargs)
        provider = self.providers.infer(resolved)
        project.providers_detected.add(provider)

        cfg = LLMConfig(
            provider=provider,
            class_name=short,
            framework=Framework.PIPECAT,
            model=self.coercer.as_str(flat.get("model")),
            stream=self.coercer.as_bool(flat.get("stream")),
            reasoning_effort=self.coercer.as_str(flat.get("reasoning_effort")),
            thinking_budget=self.coercer.as_int(flat.get("thinking_budget")),
            base_url=self.coercer.as_str(flat.get("base_url")),
            scope_key=call.scope_key,
            assigned_var=call.assigned_var,
            location=call.location,
            raw_kwargs=flat,
        )
        project.llm_configs.append(cfg)
        return cfg

    def _extract_vad(
        self,
        call: ExtractedCall,
        short: str,
        project: NormalizedProject,
    ) -> VADTurnConfig:
        flat = self.merge_nested_kwargs(call.kwargs)
        cfg = VADTurnConfig(
            framework=Framework.PIPECAT,
            vad_class=short,
            stop_secs=self.coercer.as_float(flat.get("stop_secs")),
            start_secs=self.coercer.as_float(flat.get("start_secs")),
            confidence=self.coercer.as_float(flat.get("confidence")),
            min_volume=self.coercer.as_float(flat.get("min_volume")),
            scope_key=call.scope_key,
            assigned_var=call.assigned_var,
            location=call.location,
            raw_kwargs=flat,
        )
        project.vad_turn_configs.append(cfg)
        return cfg

    def _extract_runtime(
        self,
        call: ExtractedCall,
        short: str,
        project: NormalizedProject,
    ) -> PipelineRuntimeConfig:
        params = (
            call.kwargs["params"]
            if isinstance(call.kwargs.get("params"), dict)
            else call.kwargs
        )
        cfg = PipelineRuntimeConfig(
            framework=Framework.PIPECAT,
            worker_class=short,
            uses_deprecated_pipeline_task=(short == "PipelineTask"),
            enable_metrics=self.coercer.as_bool(params.get("enable_metrics")),
            enable_usage_metrics=self.coercer.as_bool(params.get("enable_usage_metrics")),
            report_only_initial_ttfb=self.coercer.as_bool(params.get("report_only_initial_ttfb")),
            audio_in_sample_rate=self.coercer.as_int(params.get("audio_in_sample_rate")),
            audio_out_sample_rate=self.coercer.as_int(params.get("audio_out_sample_rate")),
            scope_key=call.scope_key,
            assigned_var=call.assigned_var,
            location=call.location,
        )
        project.pipeline_configs.append(cfg)
        return cfg

    @staticmethod
    def _link_cascades(
        file_path: str,
        pipeline_calls: list[ExtractedCall],
        stts: list[STTConfig],
        ttss: list[TTSConfig],
        llms: list[LLMConfig],
        vads: list[VADTurnConfig],
        runtimes: list[PipelineRuntimeConfig],
        project: NormalizedProject,
    ) -> None:
        """Link components into PipelineCascade instances by Pipeline([...]) or function scope."""
        covered_scopes: set[str] = set()

        for idx, pcall in enumerate(pipeline_calls, start=1):
            arg_vars = set(pcall.raw_arg_names)
            scope = pcall.scope_key
            covered_scopes.add(scope)

            matched_stts = [
                s for s in stts if (s.assigned_var and s.assigned_var in arg_vars) or s.scope_key == scope
            ]
            matched_ttss = [
                t for t in ttss if (t.assigned_var and t.assigned_var in arg_vars) or t.scope_key == scope
            ]
            matched_llms = [
                l for l in llms if (l.assigned_var and l.assigned_var in arg_vars) or l.scope_key == scope
            ]
            matched_vads = [v for v in vads if v.scope_key == scope]
            matched_runtimes = [r for r in runtimes if r.scope_key == scope]

            project.cascades.append(
                PipelineCascade(
                    cascade_id=f"pipecat:{file_path}:{idx}",
                    framework=Framework.PIPECAT,
                    scope_key=scope,
                    location=pcall.location,
                    stt_configs=matched_stts,
                    tts_configs=matched_ttss,
                    llm_configs=matched_llms,
                    vad_turn_configs=matched_vads,
                    pipeline_configs=matched_runtimes,
                )
            )

        # Fallback: group components in any function/module scope with >= 2 distinct pipeline roles
        all_scopes = {
            c.scope_key
            for c in (*stts, *ttss, *llms, *vads, *runtimes)
            if c.scope_key and c.scope_key not in covered_scopes
        }
        for scope in sorted(all_scopes):
            s_stts = [s for s in stts if s.scope_key == scope]
            s_ttss = [t for t in ttss if t.scope_key == scope]
            s_llms = [l for l in llms if l.scope_key == scope]
            s_vads = [v for v in vads if v.scope_key == scope]
            s_runtimes = [r for r in runtimes if r.scope_key == scope]

            distinct_roles = sum(bool(x) for x in (s_stts, s_ttss, s_llms, s_vads, s_runtimes))
            if distinct_roles >= 2:
                project.cascades.append(
                    PipelineCascade(
                        cascade_id=f"pipecat:{scope}",
                        framework=Framework.PIPECAT,
                        scope_key=scope,
                        location=(s_stts or s_ttss or s_llms or s_vads or s_runtimes)[0].location,
                        stt_configs=s_stts,
                        tts_configs=s_ttss,
                        llm_configs=s_llms,
                        vad_turn_configs=s_vads,
                        pipeline_configs=s_runtimes,
                    )
                )
