# voicedoctor

Framework-agnostic diagnostic CLI and HUD for Voice AI infrastructure (Pipecat, LiveKit Agents, and custom Voice AI stacks).

## Quick Start

```bash
# Quick platform shortcuts (check call traces or network RTT in one command)
uvx voicedoctor dograh
uvx voicedoctor livekit
uvx voicedoctor langfuse

# Scan any Voice AI repository for latency, streaming, audio, and cost-leaking settings bugs
uvx voicedoctor scan /path/to/your-voice-agent

# Measure real network RTT (DNS/TCP/TLS/WebSocket) from your host to STT, LLM, and TTS endpoints
uvx voicedoctor probe /path/to/your-voice-agent
# Or probe explicit endpoints directly:
uvx voicedoctor probe --stt wss://api.deepgram.com --llm https://api.openai.com --tts wss://api.cartesia.ai

# Output JSON for CI/scripts
uvx voicedoctor scan /path/to/your-voice-agent --format json

# Free LiveKit Agents live call diagnostics (zero LiveKit Cloud paid plan or lk CLI required)
uvx voicedoctor run my_livekit_agent.py console

# Or attach directly in 1 line inside your agent code:
#   from voicedoctor import LiveKitDoctor
#   LiveKitDoctor.attach(session)

# Analyze any saved call trace (.vdoc.json, Dograh, Langfuse, or OpenTelemetry JSON)
uvx voicedoctor analyze .voicedoctor/runs/livekit-*.vdoc.json
```

## License

Licensed under the [Apache License 2.0](LICENSE) — attribution in [NOTICE](NOTICE) required when redistributing.
