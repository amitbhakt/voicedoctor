"""Exhaustive tests for cascading infra rules, pipeline linking, and YAML/JSON/TOML scanning."""

from __future__ import annotations

from pathlib import Path

from voicedoctor.scanner import ProjectScanner
from voicedoctor.scanner.rules import RuleRegistry


def test_pipecat_cascade_linking_isolates_separate_agents(tmp_path: Path) -> None:
    # Agent A has fast VAD (0.2s) and fast STT (250ms).
    # Agent B has slow STT (800ms) and NO VAD in its scope.
    # Scoped cascade linking must NOT trigger TURN_DOUBLE_WAITING across Agent A and Agent B.
    (tmp_path / "agents.py").write_text(
        """
from pipecat.audio.vad.vad_analyzer import SileroVADAnalyzer, VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService, LiveOptions
from pipecat.services.openai.llm import OpenAILLMService

def build_fast_agent():
    vad = SileroVADAnalyzer(params=VADParams(stop_secs=0.45))
    stt = DeepgramSTTService(api_key="x", live_options=LiveOptions(interim_results=True, endpointing=250))
    llm = OpenAILLMService(api_key="x", model="gpt-4o-mini")
    tts = CartesiaTTSService(api_key="x", voice_id="v", sample_rate=16000)
    pipe = Pipeline([stt, llm, tts])
    return PipelineWorker(pipe, params=PipelineParams(enable_metrics=True, audio_out_sample_rate=16000))

def build_slow_stt_only():
    stt_slow = DeepgramSTTService(api_key="x", live_options=LiveOptions(interim_results=True, endpointing=800))
    tts_slow = CartesiaTTSService(api_key="x", voice_id="v", sample_rate=16000)
    return Pipeline([stt_slow, tts_slow])
""",
        encoding="utf-8",
    )

    report = ProjectScanner().scan(tmp_path)
    ids = {f.rule_id for f in report.findings}
    assert "STT_HIGH_ENDPOINTING" in ids
    assert "TURN_DOUBLE_WAITING" not in ids
    assert "CASCADE_AUDIO_SAMPLE_RATE_MISMATCH" not in ids


def test_cascade_audio_sample_rate_and_turn_starvation_in_pipecat(tmp_path: Path) -> None:
    (tmp_path / "telephony_bot.py").write_text(
        """
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.services.deepgram.stt import DeepgramSTTService, LiveOptions
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.openai.llm import OpenAILLMService

def create_call():
    serializer = TwilioFrameSerializer(stream_sid="sid")
    turn = LocalSmartTurnAnalyzer()
    stt = DeepgramSTTService(api_key="x", sample_rate=16000, live_options=LiveOptions(interim_results=False))
    llm = OpenAILLMService(api_key="x", model="gpt-4o-mini", stream=False)
    tts = ElevenLabsTTSService(api_key="x", voice_id="v", output_format="pcm_24000")
    pipe = Pipeline([stt, llm, tts])
    return PipelineWorker(
        pipe,
        params=PipelineParams(
            enable_metrics=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=8000,
        ),
    )
""",
        encoding="utf-8",
    )

    report = ProjectScanner().scan(tmp_path)
    ids = {f.rule_id for f in report.findings}
    assert "CASCADE_AUDIO_SAMPLE_RATE_MISMATCH" in ids
    assert "CASCADE_TURN_STARVATION" in ids
    assert "CASCADE_STREAMING_ASYMMETRY" in ids


def test_livekit_cascade_turn_starvation_and_streaming_asymmetry(tmp_path: Path) -> None:
    (tmp_path / "lk_cascade.py").write_text(
        """
from livekit.agents import AgentSession, TurnHandlingOptions, inference
from livekit.plugins import cartesia, deepgram, openai

session = AgentSession(
    stt=deepgram.STT(model="nova-3", interim_results=False),
    llm=openai.LLM(model="o3-mini"),
    tts=cartesia.TTS(model="sonic-2"),
    turn_handling=TurnHandlingOptions(
        turn_detection=inference.TurnDetector(),
        preemptive_generation=True,
    ),
)
""",
        encoding="utf-8",
    )

    report = ProjectScanner().scan(tmp_path)
    ids = {f.rule_id for f in report.findings}
    assert "CASCADE_TURN_STARVATION" in ids


def test_cross_region_cascade_detection_across_env_docker_and_code(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "AWS_REGION=eu-central-1\nDEEPGRAM_BASE_URL=https://api.eu.deepgram.com\n",
        encoding="utf-8",
    )
    (tmp_path / "docker-compose.yaml").write_text(
        """
services:
  worker:
    image: voice-bot:latest
    environment:
      - ELEVENLABS_BASE_URL=https://api.us.elevenlabs.io
      - OPENAI_API_KEY=sk-test
""",
        encoding="utf-8",
    )

    report = ProjectScanner().scan(tmp_path)
    ids = {f.rule_id for f in report.findings}
    assert "CASCADE_CROSS_REGION_ENDPOINTS" in ids

    # Single-region EU project should NOT trigger cross-region warning
    eu_only = tmp_path / "eu_only"
    eu_only.mkdir()
    (eu_only / ".env").write_text(
        "AWS_REGION=eu-west-1\nDEEPGRAM_BASE_URL=https://api.eu.deepgram.com\n",
        encoding="utf-8",
    )
    eu_report = ProjectScanner().scan(eu_only)
    assert "CASCADE_CROSS_REGION_ENDPOINTS" not in {f.rule_id for f in eu_report.findings}


def test_yaml_json_toml_voice_config_cascade(tmp_path: Path) -> None:
    (tmp_path / "agent.yaml").write_text(
        """
stt:
  provider: deepgram
  model: nova-3
  interim_results: false
  endpointing_ms: 500
  sample_rate: 16000
llm:
  provider: openai
  model: gpt-4o-mini
  stream: false
tts:
  provider: elevenlabs
  model: eleven_multilingual_v2
  output_format: mp3_44100_128
  streaming: false
vad:
  stop_secs: 0.7
  turn_detection: smart_turn
audio:
  serializer: TwilioFrameSerializer
  audio_in_sample_rate: 16000
  audio_out_sample_rate: 8000
""",
        encoding="utf-8",
    )

    (tmp_path / "settings.json").write_text(
        '{"tts": {"provider": "cartesia", "sample_rate": 24000}}',
        encoding="utf-8",
    )

    (tmp_path / "voice.toml").write_text(
        '[llm]\nprovider = "openai"\nstream = false\n',
        encoding="utf-8",
    )

    report = ProjectScanner().scan(tmp_path)
    ids = {f.rule_id for f in report.findings}

    assert report.files_scanned == 3
    assert "STT_INTERIM_DISABLED" in ids
    assert "TTS_HTTP_INSTEAD_OF_WS" in ids
    assert "TTS_SLOW_MODEL_TIER" in ids
    assert "TTS_COMPRESSED_OUTPUT_FORMAT" in ids
    assert "TURN_DOUBLE_WAITING" in ids
    assert "LLM_STREAMING_DISABLED" in ids
    assert "CASCADE_TURN_STARVATION" in ids
    assert "CASCADE_AUDIO_SAMPLE_RATE_MISMATCH" in ids
    assert "CASCADE_STREAMING_ASYMMETRY" in ids
    assert len(RuleRegistry().rules) == 29


def test_cloudonix_and_asterisk_ari_telephony_cascades(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "CLOUDONIX_API_KEY=secret\nCLOUDONIX_REGION=India\nARI_URL=http://asterisk:8088\n"
        "DEEPGRAM_BASE_URL=https://api.eu.deepgram.com\n",
        encoding="utf-8",
    )
    (tmp_path / "cloudonix_bot.py").write_text(
        """
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.serializers.cloudonix import CloudonixFrameSerializer
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService

def run_cloudonix():
    serializer = CloudonixFrameSerializer(call_id="c1", stream_sid="s1", region="India")
    stt = DeepgramSTTService(api_key="x", sample_rate=16000)
    tts = ElevenLabsTTSService(api_key="x", voice_id="v", output_format="pcm_24000")
    return PipelineWorker(Pipeline([stt, tts]), params=PipelineParams(enable_metrics=True, audio_out_sample_rate=8000))
""",
        encoding="utf-8",
    )
    (tmp_path / "ari_bot.py").write_text(
        """
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.serializers.asterisk import AsteriskFrameSerializer
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.cartesia.tts import CartesiaTTSService

def run_ari():
    serializer = AsteriskFrameSerializer(connection_id="c1", channel_id="ch1")
    stt = DeepgramSTTService(api_key="x", sample_rate=16000)
    tts = CartesiaTTSService(api_key="x", voice_id="v", sample_rate=24000)
    return PipelineWorker(Pipeline([stt, tts]), params=PipelineParams(enable_metrics=True, audio_out_sample_rate=24000))
""",
        encoding="utf-8",
    )

    report = ProjectScanner().scan(tmp_path)
    ids = {f.rule_id for f in report.findings}
    assert {"cloudonix", "asterisk"}.issubset(set(report.providers_detected))
    assert "CASCADE_AUDIO_SAMPLE_RATE_MISMATCH" in ids
    assert "CASCADE_CROSS_REGION_ENDPOINTS" in ids
    assert "AUDIO_TELEPHONY_RESAMPLE_OVERHEAD" in ids


def test_skips_vendored_pipecat_submodule_at_repo_root(tmp_path: Path) -> None:
    sub_pipecat = tmp_path / "pipecat" / "src" / "pipecat"
    sub_pipecat.mkdir(parents=True)
    (sub_pipecat / "worker.py").write_text(
        "from pipecat.services.openai.tts import OpenAITTSService\nOpenAITTSService()\n",
        encoding="utf-8",
    )
    (tmp_path / "my_bot.py").write_text(
        "from pipecat.services.deepgram.stt import DeepgramSTTService\n"
        "DeepgramSTTService(api_key='x', interim_results=True)\n",
        encoding="utf-8",
    )

    report = ProjectScanner().scan(tmp_path)
    assert report.files_scanned == 1
    assert report.score == 100
    assert report.findings == []
