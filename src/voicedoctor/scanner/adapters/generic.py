"""Generic Voice AI SDK configuration extractor for custom codebases."""

from __future__ import annotations

from voicedoctor.scanner.adapters.base import BaseFrameworkAdapter
from voicedoctor.scanner.ast_utils import ExtractedCall, ParsedFile
from voicedoctor.scanner.models import LLMConfig, NormalizedProject, STTConfig, TTSConfig
from voicedoctor.schema import Framework

_DIRECT_SDK_PREFIXES = (
    "deepgram",
    "elevenlabs",
    "cartesia",
    "openai",
    "anthropic",
    "google.genai",
)


class GenericSDKAdapter(BaseFrameworkAdapter):
    """Extracts direct Deepgram, ElevenLabs, Cartesia, OpenAI, and Anthropic SDK patterns."""

    def matches(self, parsed: ParsedFile) -> bool:
        return any(sym.startswith(_DIRECT_SDK_PREFIXES) for sym in parsed.imports.values())

    def extract(
        self,
        parsed: ParsedFile,
        calls: list[ExtractedCall],
        project: NormalizedProject,
    ) -> None:
        is_framework_file = any(
            sym.startswith(("pipecat.", "livekit.")) for sym in parsed.imports.values()
        )
        if not is_framework_file:
            project.frameworks_detected.add(Framework.GENERIC)

        for call in calls:
            lower = call.resolved_name.lower()
            if (
                "deepgram" in lower
                and not lower.endswith(".v")
                and ("live" in lower or "listen" in lower or "liveoptions" in lower)
            ):
                self._extract_deepgram(call, lower, project)
            elif "text_to_speech.convert" in lower and "stream" not in lower:
                self._extract_elevenlabs_http(call, project)
            elif "chat.completions.create" in lower or "messages.create" in lower:
                self._extract_llm(call, lower, project)

    def _extract_deepgram(
        self,
        call: ExtractedCall,
        lower: str,
        project: NormalizedProject,
    ) -> None:
        project.providers_detected.add("deepgram")
        project.stt_configs.append(
            STTConfig(
                provider="deepgram",
                class_name=call.name,
                framework=Framework.GENERIC,
                streaming_mode="http" if "prerecorded" in lower else "websocket",
                interim_results=self.coercer.as_bool(call.kwargs.get("interim_results")),
                endpointing_ms=self.coercer.as_ms(call.kwargs.get("endpointing")),
                model=self.coercer.as_str(call.kwargs.get("model")),
                location=call.location,
                raw_kwargs=call.kwargs,
            )
        )

    def _extract_elevenlabs_http(self, call: ExtractedCall, project: NormalizedProject) -> None:
        project.providers_detected.add("elevenlabs")
        project.tts_configs.append(
            TTSConfig(
                provider="elevenlabs",
                class_name=call.name,
                framework=Framework.GENERIC,
                streaming_mode="http",
                model=self.coercer.as_str(call.kwargs.get("model_id")),
                encoding=self.coercer.as_str(call.kwargs.get("output_format")),
                location=call.location,
                raw_kwargs=call.kwargs,
            )
        )

    def _extract_llm(
        self,
        call: ExtractedCall,
        lower: str,
        project: NormalizedProject,
    ) -> None:
        prov = "anthropic" if "messages.create" in lower else "openai"
        project.providers_detected.add(prov)
        project.llm_configs.append(
            LLMConfig(
                provider=prov,
                class_name=call.name,
                framework=Framework.GENERIC,
                model=self.coercer.as_str(call.kwargs.get("model")),
                stream=self.coercer.as_bool(call.kwargs.get("stream")),
                reasoning_effort=self.coercer.as_str(call.kwargs.get("reasoning_effort")),
                location=call.location,
                raw_kwargs=call.kwargs,
            )
        )
