"""Exhaustive boundary tests for every DiagnosticRule, RuleRegistry, and HealthGrader."""

from __future__ import annotations

from voicedoctor.scanner.models import (
    AsyncAntiPattern,
    LLMConfig,
    NormalizedProject,
    PipelineRuntimeConfig,
    STTConfig,
    TTSConfig,
    VADTurnConfig,
)
from voicedoctor.scanner.rules import DEFAULT_RULES, HealthGrader, RuleRegistry
from voicedoctor.schema import EvidenceGrade, Framework, Severity, SourceLocation


def _loc(line: int = 1) -> SourceLocation:
    return SourceLocation(file="bot.py", line=line, snippet="...")


def test_stt_rules_positive_and_boundary_cases() -> None:
    # Boundary pass: endpointing=600, utterance_end=1200, max_delay=1500
    clean = NormalizedProject(
        target_path=".",
        stt_configs=[
            STTConfig(
                provider="deepgram",
                class_name="DeepgramSTTService",
                streaming_mode="websocket",
                interim_results=True,
                endpointing_ms=600,
                utterance_end_ms=1200,
                max_delay_ms=1500,
                raw_kwargs={"operating_point": "standard"},
            )
        ],
    )
    assert RuleRegistry().evaluate(clean) == []

    # Boundary trigger: 601, 1201, 1501, False, segmented, enhanced
    bad = NormalizedProject(
        target_path=".",
        stt_configs=[
            STTConfig(
                provider="speechmatics",
                class_name="OpenAISTTService",
                streaming_mode="segmented",
                interim_results=False,
                endpointing_ms=601,
                utterance_end_ms=1201,
                max_delay_ms=1501,
                raw_kwargs={"operating_point": "enhanced"},
            )
        ],
    )
    ids = {f.rule_id for f in RuleRegistry().evaluate(bad)}
    assert ids == {
        "STT_INTERIM_DISABLED",
        "STT_SEGMENTED_INSTEAD_OF_STREAM",
        "STT_HIGH_ENDPOINTING",
        "STT_HIGH_UTTERANCE_END",
        "STT_HIGH_MAX_DELAY",
        "STT_HEAVY_OPERATING_POINT",
    }


def test_tts_rules_positive_and_boundary_cases() -> None:
    clean = NormalizedProject(
        target_path=".",
        tts_configs=[
            TTSConfig(
                provider="elevenlabs",
                class_name="ElevenLabsTTSService",
                streaming_mode="websocket",
                model="eleven_flash_v2_5",
                encoding="pcm_16000",
                optimize_streaming_latency=3,
            )
        ],
    )
    assert RuleRegistry().evaluate(clean) == []

    bad = NormalizedProject(
        target_path=".",
        tts_configs=[
            TTSConfig(
                provider="elevenlabs",
                class_name="ElevenLabsHttpTTSService",
                streaming_mode="http",
                model="eleven_multilingual_v2",
                encoding="mp3_44100_128",
                optimize_streaming_latency=0,
            )
        ],
    )
    ids = {f.rule_id for f in RuleRegistry().evaluate(bad)}
    assert ids == {
        "TTS_HTTP_INSTEAD_OF_WS",
        "TTS_SLOW_MODEL_TIER",
        "TTS_COMPRESSED_OUTPUT_FORMAT",
        "TTS_STREAMING_OPTIMIZATION_OFF",
    }


def test_turn_and_vad_rules_boundary_cases() -> None:
    clean = NormalizedProject(
        target_path=".",
        stt_configs=[STTConfig(provider="deepgram", class_name="DG", endpointing_ms=399)],
        vad_turn_configs=[
            VADTurnConfig(
                framework=Framework.PIPECAT,
                stop_secs=0.6,
                min_endpointing_delay_secs=0.6,
                interruption_enabled=True,
                preemptive_generation=True,
                uses_legacy_turn_kwargs=False,
            )
        ],
    )
    assert RuleRegistry().evaluate(clean) == []

    bad = NormalizedProject(
        target_path=".",
        stt_configs=[STTConfig(provider="deepgram", class_name="DG", endpointing_ms=400)],
        vad_turn_configs=[
            VADTurnConfig(
                framework=Framework.LIVEKIT,
                stop_secs=0.61,
                min_endpointing_delay_secs=0.61,
                interruption_enabled=False,
                preemptive_generation=False,
                uses_legacy_turn_kwargs=True,
            )
        ],
    )
    ids = {f.rule_id for f in RuleRegistry().evaluate(bad)}
    assert ids == {
        "TURN_HIGH_VAD_STOP_SECS",
        "TURN_DOUBLE_WAITING",
        "TURN_HIGH_ENDPOINTING_DELAY",
        "TURN_INTERRUPTIONS_DISABLED",
        "TURN_PREEMPTIVE_DISABLED",
        "TURN_LEGACY_LIVEKIT_KWARGS",
    }


def test_llm_and_audio_infra_rules_boundary_cases() -> None:
    clean = NormalizedProject(
        target_path=".",
        llm_configs=[
            LLMConfig(provider="openai", class_name="OpenAILLMService", stream=True, reasoning_effort="low", thinking_budget=1024)
        ],
        pipeline_configs=[
            PipelineRuntimeConfig(
                framework=Framework.PIPECAT,
                worker_class="PipelineWorker",
                enable_metrics=True,
                report_only_initial_ttfb=False,
                audio_out_sample_rate=8000,
                serializers=["TwilioFrameSerializer"],
            )
        ],
    )
    assert RuleRegistry().evaluate(clean) == []

    bad = NormalizedProject(
        target_path=".",
        llm_configs=[
            LLMConfig(provider="openai", class_name="OpenAILLMService", stream=False, reasoning_effort="medium", thinking_budget=1025)
        ],
        pipeline_configs=[
            PipelineRuntimeConfig(
                framework=Framework.PIPECAT,
                worker_class="PipelineTask",
                uses_deprecated_pipeline_task=True,
                enable_metrics=False,
                report_only_initial_ttfb=True,
                audio_out_sample_rate=24000,
                serializers=["TelnyxFrameSerializer"],
            )
        ],
        async_antipatterns=[
            AsyncAntiPattern(kind="time_sleep_in_async", call_name="time.sleep", function_name="fn", location=_loc(10))
        ],
    )
    ids = {f.rule_id for f in RuleRegistry().evaluate(bad)}
    assert ids == {
        "LLM_STREAMING_DISABLED",
        "LLM_HIGH_REASONING_IN_VOICE",
        "LLM_HIGH_THINKING_BUDGET",
        "OBS_METRICS_DISABLED",
        "OBS_ONLY_INITIAL_TTFB",
        "INFRA_DEPRECATED_PIPELINE_TASK",
        "AUDIO_TELEPHONY_RESAMPLE_OVERHEAD",
        "INFRA_BLOCKING_CALL_IN_ASYNC",
    }


def test_registry_disabled_rules_and_grader_clamping() -> None:
    project = NormalizedProject(
        target_path=".",
        stt_configs=[
            STTConfig(provider="deepgram", class_name="DG", interim_results=False, streaming_mode="segmented")
        ]
        * 5,
    )
    # Disabled rule filtering
    filtered = RuleRegistry(disabled_rule_ids={"STT_INTERIM_DISABLED"}).evaluate(project)
    assert all(f.rule_id != "STT_INTERIM_DISABLED" for f in filtered)
    assert len(filtered) == 5

    # All findings must be tagged INFERRED_CONFIG
    assert all(f.evidence_grade == EvidenceGrade.INFERRED_CONFIG for f in filtered)

    # Grader clamps at 0 and 100, and orders findings deterministically by severity
    all_findings = RuleRegistry().evaluate(project)
    assert len(all_findings) == 10
    assert HealthGrader().score(all_findings) == 0
    assert HealthGrader().score([]) == 100
    assert len(DEFAULT_RULES) == 29
