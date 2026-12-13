# voicedoctor

Framework-agnostic diagnostic CLI and HUD for Voice AI infrastructure (Pipecat, LiveKit Agents, and custom Voice AI stacks).

## Quick Start

```bash
# Scan any Voice AI repository for latency, streaming, audio, and cost-leaking settings bugs
uvx voicedoctor scan /path/to/your-voice-agent

# Output JSON for CI/scripts
uvx voicedoctor scan /path/to/your-voice-agent --format json
```
