# AGENTS.md — Instructions for AI Agents

## 1. What This Repository Is

`voicedoctor` is a **standalone, open-source, framework-agnostic diagnostic CLI and HUD** for Voice AI pipelines (supporting **Pipecat**, **LiveKit Agents**, and **custom Voice AI stacks**).

- **Independent project:** Zero dependency on Dograh or any hosted platform.
- **Zero-lock-in philosophy:** Built as a universal diagnostic core + thin framework adapters (`pipecat`, `livekit`, `generic`, and future `otel` / `blackbox`).
- **Distribution target:** Lightweight `uvx voicedoctor ...` CLI (`pyproject.toml` keeps runtime dependencies minimal).

---

## 2. How It Works (Architecture & Data Flow)

Currently implemented:
- **Phase 1 — Static Settings & Configuration Scanner (`voicedoctor scan`)**
- **Phase 2 — Live Network RTT & Handshake Prober (`voicedoctor probe`, stdlib asyncio DNS/TCP/TLS/WS)**
- **Phase 4 — Deterministic Post-Call Trace Analyzer (`voicedoctor analyze` & 1-command `voicedoctor cloud` + interactive welcome wizard, zero LLM usage)**
- **Phase 5 — Zero-Dependency LiveKit Agents Runtime Doctor (`LiveKitDoctor.attach(session)` & zero-code `voicedoctor run <script.py>`)**

```text
Target Python / .env files
  │
  ▼  1. Parse safely without executing user code
scanner/ast_utils.py + scanner/env_scanner.py
  │
  ▼  2. Extract via framework adapters
scanner/adapters/{pipecat.py, livekit.py, generic.py}
  │
  ▼  3. Normalize into framework-neutral IR
scanner/models.py  (NormalizedProject: STTConfig, TTSConfig, LLMConfig, VADTurnConfig, PipelineRuntimeConfig)
  │
  ▼  4. Evaluate deterministic rules & compute 0-100 score
scanner/rules/{stt,tts,turn_vad,llm,audio_infra}_rules.py  -->  scanner/rules/registry.py
  │
  ▼  5. Emit versioned report & render
schema.py (ScanReport, Finding)  -->  hud/terminal.py (Rich HUD / JSON / Markdown)
```

### Planned Subsequent Phases (Not Yet Implemented)
- **Phase 3 (`run` + Pipecat Observers):** Extend `voicedoctor/runtime/` with Pipecat frame observers measuring Turn 1 cold start vs. steady state, LLM-to-TTS sentence chunking tax, asyncio loop lag, and unplayed TTS / prompt-cache cost leaks.
- **Phase 5 (`dial`):** Black-box WebRTC/WebSocket/SIP test caller measuring external mouth-to-ear latency and barge-in reaction time.

---

## 3. Repository Structure

| Path | Purpose |
| :--- | :--- |
| `pyproject.toml` | Package config, dependencies (`pydantic`, `rich`, `typer`), CLI entrypoint `voicedoctor = "voicedoctor.cli:main"`. |
| `src/voicedoctor/cli.py` | Typer CLI commands (`voicedoctor`, `scan`, `probe`, `analyze`, `run`, `cloud`, `dograh`, `livekit`, `langfuse`, `logout`, `version`). |
| `src/voicedoctor/probe/*.py` | Phase 2 stdlib asyncio prober (`EndpointResolver`, `AsyncNetworkProber`, `ProbeRuleRegistry`, `NetworkProbeRunner`). |
| `src/voicedoctor/remote/base.py` | `BaseRemoteClient` ABC, `RemoteAgent`, `RemoteRunSummary`, `RemoteClientError`. |
| `src/voicedoctor/remote/dograh.py` | `DograhCloudClient` (stdlib `urllib.request`, supports `https://app.dograh.com` or self-hosted, uses `/workflow/fetch` + `/workflow/summary` fallback). |
| `src/voicedoctor/remote/livekit.py` | `LiveKitCloudClient` (auto-detects `lk` CLI or uses `beta-api.livekit.cloud` Bearer REST API). |
| `src/voicedoctor/remote/langfuse.py` | `LangfuseCloudClient` (stdlib `urllib.request`, Basic Auth for Pipecat/LiveKit/custom OTel traces). |
| `src/voicedoctor/remote/config_store.py` | `CredentialStore` saving multi-platform `~/.voicedoctor/config.json` with `0o600` permissions. |
| `src/voicedoctor/remote/session.py` | `InteractiveCloudSession` platform-neutral UX loop with visible key paste, zero-call recovery, and report export. |
| `src/voicedoctor/schema.py` | Public output schemas (`ScanReport`, `AnalyzeReport`, `TurnSummary`, `Finding`, `Severity`, `Category`, `EvidenceGrade`, `Framework`, `SourceLocation`). |
| `src/voicedoctor/hud/base.py` | Abstract `BaseReporter` contract and relative path formatting helper. |
| `src/voicedoctor/hud/terminal.py` | `TerminalHudReporter`, `MarkdownReporter`, and `JsonReporter` implementations for `ScanReport`. |
| `src/voicedoctor/hud/probe_hud.py` | `ProbeTerminalHudReporter` and `ProbeMarkdownReporter` for `ProbeReport`. |
| `src/voicedoctor/hud/trace_hud.py` | `TraceTerminalHudReporter` and `TraceMarkdownReporter` for `AnalyzeReport` call waterfalls. |
| `src/voicedoctor/trace/analyzer.py` | `TraceAnalyzer` orchestrating trace ingestion, deterministic rules, and grading (no LLM calls). |
| `src/voicedoctor/runtime/*.py` | `BaseRuntimeDoctor` ABC, zero-dependency `LiveKitDoctor`, and `RuntimePatcher` import hook / runner for `voicedoctor run`. |
| `src/voicedoctor/trace/ingestors/*.py` | `BaseTraceIngestor` ABC, `VoiceDoctorLiveIngestor`, `DograhRunIngestor`, `LangfuseIngestor`, and `OTLPIngestor`. |
| `src/voicedoctor/trace/rules/*.py` | `BaseTraceRule` ABC, `TraceRuleRegistry`, and deterministic `TRACE_RULES`. |
| `src/voicedoctor/scanner/runner.py` | `ProjectScanner` class (and `scan_path` facade) orchestrating files, env/config scanners, adapters, rules, and grading. |
| `src/voicedoctor/scanner/models.py` | Normalized intermediate representation (`NormalizedProject`, `PipelineCascade`, `STTConfig`, `TTSConfig`, `LLMConfig`, `VADTurnConfig`, `PipelineRuntimeConfig`, `AsyncAntiPattern`, `EnvConfig`). |
| `src/voicedoctor/scanner/ast_utils.py` | Safe AST parser, import resolver, scope/variable tracker, and async blocking-call detector. |
| `src/voicedoctor/scanner/env_scanner.py` | `EnvScanner` class (non-secret `.env*` scanner for provider presence, region hints, and endpoint URLs). |
| `src/voicedoctor/scanner/config_scanner.py` | `ConfigFileScanner` class extracting declarative settings and Docker env blocks from YAML, JSON, and TOML files. |
| `src/voicedoctor/scanner/adapters/base.py` | `BaseFrameworkAdapter` ABC, `ASTValueCoercer`, and `ProviderClassifier`. |
| `src/voicedoctor/scanner/adapters/pipecat.py` | `PipecatAdapter` extracting Pipecat configs and linking `Pipeline([...])` / function scopes into `PipelineCascade`s. |
| `src/voicedoctor/scanner/adapters/livekit.py` | `LiveKitAdapter` extracting LiveKit `AgentSession`, `TurnHandlingOptions` (v1.5+), legacy turn kwargs, plugins, and `PipelineCascade`s. |
| `src/voicedoctor/scanner/adapters/generic.py` | `GenericSDKAdapter` extracting direct Deepgram/ElevenLabs/OpenAI/Anthropic SDK usage in custom servers. |
| `src/voicedoctor/scanner/rules/base.py` | `DiagnosticRule` ABC with `build_finding()` factory method. |
| `src/voicedoctor/scanner/rules/*.py` | Single-responsibility `DiagnosticRule` subclasses per subsystem (`stt`, `tts`, `turn_vad`, `llm`, `audio_infra`, `cascade`). |
| `src/voicedoctor/scanner/rules/registry.py` | `RuleRegistry` (with rule filtering) and `HealthGrader`. |
| `tests/test_*.py` | Modular unit & CLI test suites (`test_ast_utils.py`, `test_env_scanner.py`, `test_adapters_pipecat.py`, `test_adapters_livekit_and_generic.py`, `test_rules_and_grader.py`, `test_cascades_and_config_scanner.py`, `test_probe.py`, `test_trace_analyzer.py`, `test_remote_and_cloud_cli.py`, `test_livekit_doctor_and_run.py`, `test_reporters_and_cli.py`). |

---

## 4. Development & Verification Commands

Run all commands from the repo root (`/Users/amit.bhakt/Documents/voicedoctor`):

```bash
# Run test suite
uv run --with pytest pytest -v

# Run CLI against a target directory or file
uv run voicedoctor scan /path/to/voice-agent

# Machine-readable JSON & strict CI mode (exits 1 on critical findings)
uv run voicedoctor scan /path/to/voice-agent --format json --strict

# Markdown report
uv run voicedoctor scan /path/to/voice-agent --format md
```

Always run `uv run --with pytest pytest -v` after any edit, and test `voicedoctor scan` against real-world multi-file Voice AI codebases when modifying extractors or AST logic.

---

## 5. DOs and DON'Ts for AI Agents

### DO
- **Keep everything vendor- and framework-agnostic at the core:** `schema.py`, `scanner/models.py`, `scanner/rules/`, and `hud/` must never import `pipecat`, `livekit`, or `dograh`.
- **Keep optional framework dependencies optional:** `voicedoctor` must run `scan` (and future `probe`/`analyze`) without requiring `pipecat-ai` or `livekit-agents` to be installed.
- **Normalize through `scanner/models.py`:** Adapters extract framework-specific syntax into `NormalizedProject`; rules evaluate `NormalizedProject` only.
- **Guard every extracted AST value strictly:** User code passes dynamic function calls (e.g., `base_url=get_url()`), which `eval_ast_value` turns into `{"__call__": ...}` dicts, or `UNKNOWN`. Always coerce via `self.coercer` (`ASTValueCoercer.as_str`, `as_int`, `as_bool`, `as_float`, `as_ms`), which also prevents Python's `isinstance(True, int) == True` pitfall.
- **Preserve strict `EvidenceGrade` honesty:** Static config rules must emit `EvidenceGrade.INFERRED_CONFIG`; future network probes emit `PROBED_NETWORK`; live runtime observers emit `MEASURED_LIVE`. Never present inferred estimates as measured telemetry.
- **Keep rules conservative and high-signal:** Only emit a finding when the misconfiguration is clear from extracted values or omitted unsafe defaults (e.g., `PipelineParams` omitting `enable_metrics` where Pipecat defaults to `False`). Avoid noisy false positives on dynamic variables (`UNKNOWN`).
- **Support multiple framework generations:** Pipecat apps use both `PipelineTask` (`0.0.x`–`1.2.x`) and `PipelineWorker` (`1.3+`); LiveKit apps use both legacy `AgentSession` kwargs and `TurnHandlingOptions` (`1.5+`). Keep adapters resilient to both.
- **Write tests for every new rule, adapter pattern, or edge case** in `tests/`.

### DON'T
- **NEVER execute target code** during `scan` (no `exec`, `eval`, or `importlib` on user files). AST-only analysis is a hard security and reliability boundary.
- **NEVER store, log, or print API keys or secret values** from `.env` files or source literals. `env_scanner.py` must only record key *names*, provider names, and non-secret endpoint URLs.
- **NEVER couple rules directly to raw AST nodes or one framework's class names** unless genuinely framework-specific (e.g., `PipelineParams` observability).
- **NEVER add heavy dependencies** (ML libraries, web frameworks, Playwright, etc.) to core `dependencies` in `pyproject.toml`. Keep `uvx voicedoctor` fast to install.
- **NEVER block the asyncio event loop** when implementing Phase 3 runtime observers (`on_push_frame` / event hooks must only record lightweight in-memory timestamps and offload I/O).
- **NEVER add Dograh-specific code, URLs, or branding** into this repository.

---

## 6. How to Extend This Repo Safely

### Adding a New Diagnostic Rule
1. Check if `scanner/models.py` already captures the required field; if not, add an optional field (`| None = None`) to the relevant config model.
2. Populate that field safely in the relevant adapter(s) (`pipecat.py`, `livekit.py`, `generic.py`) using `self.coercer`.
3. Create a new `DiagnosticRule` subclass in the matching `scanner/rules/*_rules.py` file setting `rule_id`, `category`, `default_severity`, and `evaluate(self, project)` using `self.build_finding(...)`.
4. Append an instance of your rule to the module's `*_RULES` tuple (and register it in `DEFAULT_RULES` inside `scanner/rules/registry.py` if adding a new module).
5. Add positive and negative boundary tests in `tests/test_rules_and_grader.py` and run `uv run --with pytest pytest -v`.

### Adding a New Framework Adapter (e.g., `vapi`, `retell`, `custom_ws`)
1. Add the enum value to `Framework` in `schema.py`.
2. Create `src/voicedoctor/scanner/adapters/<framework>.py` subclassing `BaseFrameworkAdapter` (`matches` + `extract`).
3. Register it in `scanner/adapters/__init__.py` and `ProjectScanner.__init__` in `scanner/runner.py`.
4. Add exhaustive fixture tests in `tests/test_adapters_<framework>.py`.
