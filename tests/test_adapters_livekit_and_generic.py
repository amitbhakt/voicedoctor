"""Exhaustive tests for LiveKitAdapter and GenericSDKAdapter."""

from __future__ import annotations

from voicedoctor.scanner.adapters import GenericSDKAdapter, LiveKitAdapter
from voicedoctor.scanner.ast_utils import extract_calls, parse_python_file
from voicedoctor.scanner.models import NormalizedProject
from voicedoctor.schema import Framework


def test_livekit_modern_turn_handling_and_plugins() -> None:
    src = """
from livekit.agents import AgentSession, TurnHandlingOptions, inference
from livekit.plugins import cartesia, deepgram, openai

session = AgentSession(
    stt=deepgram.STT(model="nova-3", interim_results=True, endpointing_ms=300, sample_rate=16000),
    llm=openai.LLM(model="gpt-4o-mini"),
    tts=cartesia.TTS(model="sonic-2", encoding="pcm_s16le", sample_rate=16000),
    turn_handling=TurnHandlingOptions(
        turn_detection=inference.TurnDetector(),
        endpointing={"mode": "dynamic", "min_delay": 0.35, "max_delay": 2.5},
        interruption={"enabled": True, "mode": "adaptive"},
        preemptive_generation={"preemptive_tts": True},
    ),
)
"""
    parsed = parse_python_file("lk.py", src)
    assert parsed is not None
    adapter = LiveKitAdapter()
    assert adapter.matches(parsed)

    proj = NormalizedProject(target_path="lk.py")
    adapter.extract(parsed, extract_calls(parsed), proj)

    assert Framework.LIVEKIT in proj.frameworks_detected
    assert {"deepgram", "openai", "cartesia"}.issubset(proj.providers_detected)
    assert proj.stt_configs[0].interim_results is True
    assert proj.stt_configs[0].endpointing_ms == 300
    assert proj.tts_configs[0].encoding == "pcm_s16le"
    assert proj.llm_configs[0].model == "gpt-4o-mini"

    turn = proj.vad_turn_configs[0]
    assert turn.uses_legacy_turn_kwargs is False
    assert turn.endpointing_mode == "dynamic"
    assert turn.min_endpointing_delay_secs == 0.35
    assert turn.max_endpointing_delay_secs == 2.5
    assert turn.interruption_enabled is True
    assert turn.interruption_mode == "adaptive"
    assert turn.preemptive_generation is True
    assert turn.turn_detection_type == "inference.TurnDetector"


def test_livekit_inference_strings_and_legacy_kwargs() -> None:
    src = """
from livekit.agents import AgentSession

session = AgentSession(
    stt="deepgram/nova-3:en",
    llm="openai/gpt-4o-mini",
    tts="cartesia/sonic-2",
    min_endpointing_delay=0.85,
    max_endpointing_delay=4.0,
    allow_interruptions=False,
    preemptive_generation=False,
)
"""
    parsed = parse_python_file("lk_legacy.py", src)
    assert parsed is not None
    proj = NormalizedProject(target_path="lk_legacy.py")
    LiveKitAdapter().extract(parsed, extract_calls(parsed), proj)

    assert proj.stt_configs[0].model == "deepgram/nova-3:en"
    assert proj.tts_configs[0].model == "cartesia/sonic-2"
    assert proj.llm_configs[0].model == "openai/gpt-4o-mini"
    turn = proj.vad_turn_configs[0]
    assert turn.uses_legacy_turn_kwargs is True
    assert turn.min_endpointing_delay_secs == 0.85
    assert turn.interruption_enabled is False
    assert turn.preemptive_generation is False


def test_generic_adapter_direct_sdks_and_framework_deduplication() -> None:
    src = """
from deepgram import DeepgramClient, LiveOptions
from elevenlabs import ElevenLabs
from anthropic import Anthropic

DeepgramClient().listen.prerecorded.v("1").transcribe_url({}, LiveOptions(interim_results=False, endpointing=700))
el = ElevenLabs()
el.text_to_speech.convert(voice_id="v", model_id="eleven_multilingual_v2", output_format="mp3_44100_128")
el.text_to_speech.convert_as_stream(voice_id="v")
ant = Anthropic()
ant.messages.create(model="claude-sonnet", stream=False)
"""
    parsed = parse_python_file("custom.py", src)
    assert parsed is not None
    adapter = GenericSDKAdapter()
    assert adapter.matches(parsed)

    proj = NormalizedProject(target_path="custom.py")
    adapter.extract(parsed, extract_calls(parsed), proj)

    assert Framework.GENERIC in proj.frameworks_detected
    assert len(proj.stt_configs) == 2  # prerecorded call + LiveOptions
    assert any(s.streaming_mode == "http" for s in proj.stt_configs)
    assert any(s.interim_results is False for s in proj.stt_configs)
    # convert_as_stream skipped by http rule; convert captured as http
    assert len(proj.tts_configs) == 1
    assert proj.tts_configs[0].streaming_mode == "http"
    assert proj.llm_configs[0].provider == "anthropic"
    assert proj.llm_configs[0].stream is False
