"""Exhaustive tests for PipecatAdapter configuration extraction."""

from __future__ import annotations

from voicedoctor.scanner.adapters import PipecatAdapter
from voicedoctor.scanner.ast_utils import extract_calls, parse_python_file
from voicedoctor.scanner.models import NormalizedProject
from voicedoctor.schema import Framework


def _run_pipecat_extract(source: str) -> NormalizedProject:
    parsed = parse_python_file("bot.py", source)
    assert parsed is not None
    adapter = PipecatAdapter()
    assert adapter.matches(parsed)
    project = NormalizedProject(target_path="bot.py")
    adapter.extract(parsed, extract_calls(parsed), project)
    return project


def test_pipecat_does_not_match_unrelated_code() -> None:
    parsed = parse_python_file("other.py", "import os\nprint(os.getcwd())\n")
    assert parsed is not None
    assert not PipecatAdapter().matches(parsed)


def test_pipecat_stt_variants_and_nested_options() -> None:
    src = """
from pipecat.services.deepgram.stt import DeepgramSTTService, LiveOptions
from pipecat.services.speechmatics.stt import SpeechmaticsSTTService
from pipecat.services.elevenlabs.stt import ElevenLabsSTTService, ElevenLabsRealtimeSTTService

dg = DeepgramSTTService(
    api_key="x",
    live_options=LiveOptions(
        interim_results=False,
        endpointing=750,
        utterance_end_ms=1500,
        model="nova-3-general",
        language="en-US",
    ),
    base_url="https://api.eu.deepgram.com",
)
sm = SpeechmaticsSTTService(api_key="x", max_delay=2.0, operating_point="enhanced")
el_seg = ElevenLabsSTTService(api_key="x")
el_ws = ElevenLabsRealtimeSTTService(api_key="x")
"""
    proj = _run_pipecat_extract(src)
    assert Framework.PIPECAT in proj.frameworks_detected
    assert len(proj.stt_configs) == 4

    dg, sm, el_seg, el_ws = proj.stt_configs
    assert dg.provider == "deepgram"
    assert dg.streaming_mode == "websocket"
    assert dg.interim_results is False
    assert dg.endpointing_ms == 750
    assert dg.utterance_end_ms == 1500
    assert dg.base_url == "https://api.eu.deepgram.com"

    assert sm.provider == "speechmatics"
    assert sm.max_delay_ms == 2000
    assert sm.raw_kwargs["operating_point"] == "enhanced"

    assert el_seg.streaming_mode == "segmented"
    assert el_ws.streaming_mode == "websocket"


def test_pipecat_tts_http_vs_ws_and_bool_int_safety() -> None:
    src = """
from pipecat.services.elevenlabs.tts import ElevenLabsHttpTTSService, ElevenLabsTTSService
from pipecat.services.cartesia.tts import CartesiaHttpTTSService

http_el = ElevenLabsHttpTTSService(
    api_key="x",
    model="eleven_multilingual_v2",
    output_format="mp3_44100_128",
    optimize_streaming_latency=0,
    sample_rate=True,  # bool must NOT be coerced as int 1
)
ws_el = ElevenLabsTTSService(
    api_key="x",
    model="eleven_flash_v2_5",
    output_format="pcm_16000",
    optimize_streaming_latency=3,
    sample_rate=16000,
    base_url=get_dynamic_url(),
)
http_cart = CartesiaHttpTTSService(api_key="x")
"""
    proj = _run_pipecat_extract(src)
    assert len(proj.tts_configs) == 3
    http_el, ws_el, http_cart = proj.tts_configs

    assert http_el.streaming_mode == "http"
    assert http_el.model == "eleven_multilingual_v2"
    assert http_el.encoding == "mp3_44100_128"
    assert http_el.optimize_streaming_latency == 0
    assert http_el.sample_rate is None  # bool safely rejected

    assert ws_el.streaming_mode == "websocket"
    assert ws_el.sample_rate == 16000
    assert ws_el.base_url is None  # dynamic call safely ignored

    assert http_cart.streaming_mode == "http"


def test_pipecat_runtime_transports_serializers_and_vad() -> None:
    src = """
from pipecat.audio.vad.vad_analyzer import SileroVADAnalyzer, VADParams
from pipecat.pipeline.task import PipelineTask
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.transports.websocket.fastapi import FastAPIWebsocketTransport

transport = FastAPIWebsocketTransport(websocket=None, params=None)
serializer = TwilioFrameSerializer(stream_sid="sid")
vad = SileroVADAnalyzer(params=VADParams(stop_secs=0.7, start_secs=0.1, confidence=0.8, min_volume=0.5))
task = PipelineTask(None, params=PipelineParams(enable_metrics=False, report_only_initial_ttfb=True, audio_out_sample_rate=24000))
worker = PipelineWorker(None, params=PipelineParams(enable_metrics=True, enable_usage_metrics=True, audio_out_sample_rate=8000))
"""
    proj = _run_pipecat_extract(src)
    assert len(proj.vad_turn_configs) == 2  # VADParams + SileroVADAnalyzer
    assert proj.vad_turn_configs[0].stop_secs == 0.7

    # PipelineParams (x2), PipelineTask, PipelineWorker
    workers = {p.worker_class: p for p in proj.pipeline_configs}
    assert workers["PipelineTask"].uses_deprecated_pipeline_task is True
    assert workers["PipelineTask"].enable_metrics is False
    assert workers["PipelineTask"].report_only_initial_ttfb is True
    assert "FastAPIWebsocketTransport" in workers["PipelineTask"].transports
    assert "TwilioFrameSerializer" in workers["PipelineTask"].serializers

    assert workers["PipelineWorker"].uses_deprecated_pipeline_task is False
    assert workers["PipelineWorker"].enable_metrics is True
    assert workers["PipelineWorker"].audio_out_sample_rate == 8000
