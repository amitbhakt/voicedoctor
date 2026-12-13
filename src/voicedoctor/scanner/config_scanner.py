"""Declarative YAML, JSON, and TOML configuration scanner for Voice AI projects."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import yaml

from voicedoctor.scanner.adapters.base import ASTValueCoercer, ProviderClassifier
from voicedoctor.scanner.env_scanner import _PROVIDER_KEY_PREFIXES, _REGION_KEYS
from voicedoctor.scanner.models import (
    LLMConfig,
    NormalizedProject,
    PipelineCascade,
    PipelineRuntimeConfig,
    STTConfig,
    TTSConfig,
    VADTurnConfig,
)
from voicedoctor.schema import Framework, SourceLocation

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

_SKIP_DIRS = frozenset(
    {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__", "dist", "build"}
)
_IGNORED_FILENAMES = frozenset(
    {
        "package.json",
        "package-lock.json",
        "tsconfig.json",
        "pyproject.toml",
        "uv.lock",
        "pnpm-lock.yaml",
        "eslint.config.mjs",
    }
)


class ConfigFileScanner:
    """Extracts Voice AI settings and infra hints from YAML, JSON, and TOML files."""

    coercer = ASTValueCoercer()
    providers = ProviderClassifier()

    def scan(self, root: Path, project: NormalizedProject) -> None:
        if root.is_file():
            if root.suffix.lower() in (".yaml", ".yml", ".json", ".toml"):
                self._scan_file(root, project)
            return

        vendored_pipecat = root / "pipecat"
        skip_vendored_pipecat = (vendored_pipecat / "src" / "pipecat").is_dir()

        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if set(path.parts) & _SKIP_DIRS:
                continue
            if skip_vendored_pipecat and path.is_relative_to(vendored_pipecat):
                continue
            if path.name in _IGNORED_FILENAMES:
                continue
            if path.suffix.lower() in (".yaml", ".yml", ".json", ".toml"):
                self._scan_file(path, project)

    def _scan_file(self, path: Path, project: NormalizedProject) -> None:
        data = self._load_structured(path)
        if not isinstance(data, dict):
            return

        rel = str(path)
        loc = SourceLocation(file=rel, line=1, snippet=path.name)
        extracted_any = False

        # 1. Docker compose / K8s environment blocks
        if "services" in data and isinstance(data["services"], dict):
            for svc in data["services"].values():
                if isinstance(svc, dict) and "environment" in svc:
                    self._extract_env_block(svc["environment"], loc, project)
                    extracted_any = True

        # 2. Declarative agent config sections
        cascade = PipelineCascade(
            cascade_id=f"config:{path.name}",
            framework=Framework.GENERIC,
            scope_key=rel,
            location=loc,
        )

        if isinstance(data.get("stt"), dict):
            stt = self._parse_stt_dict(data["stt"], loc, rel)
            project.stt_configs.append(stt)
            project.providers_detected.add(stt.provider)
            cascade.stt_configs.append(stt)
            extracted_any = True

        if isinstance(data.get("tts"), dict):
            tts = self._parse_tts_dict(data["tts"], loc, rel)
            project.tts_configs.append(tts)
            project.providers_detected.add(tts.provider)
            cascade.tts_configs.append(tts)
            extracted_any = True

        if isinstance(data.get("llm"), dict):
            llm = self._parse_llm_dict(data["llm"], loc, rel)
            project.llm_configs.append(llm)
            project.providers_detected.add(llm.provider)
            cascade.llm_configs.append(llm)
            extracted_any = True

        vad_dict = data.get("vad") if isinstance(data.get("vad"), dict) else None
        turn_dict = data.get("turn_handling") if isinstance(data.get("turn_handling"), dict) else None
        if vad_dict or turn_dict:
            merged = {**(vad_dict or {}), **(turn_dict or {})}
            vad = VADTurnConfig(
                framework=Framework.GENERIC,
                vad_class="YAMLConfigVAD",
                stop_secs=self.coercer.as_float(merged.get("stop_secs")),
                min_endpointing_delay_secs=self.coercer.as_float(
                    merged.get("min_delay") or merged.get("min_endpointing_delay")
                ),
                interruption_enabled=self.coercer.as_bool(
                    merged.get("allow_interruptions")
                    if "allow_interruptions" in merged
                    else merged.get("interruption_enabled")
                ),
                preemptive_generation=self.coercer.as_bool(merged.get("preemptive_generation")),
                turn_detection_type=self.coercer.as_str(merged.get("turn_detection")),
                scope_key=rel,
                location=loc,
                raw_kwargs=merged,
            )
            project.vad_turn_configs.append(vad)
            cascade.vad_turn_configs.append(vad)
            extracted_any = True

        if isinstance(data.get("pipeline"), dict) or isinstance(data.get("audio"), dict):
            p_dict = {
                **(data.get("pipeline") if isinstance(data.get("pipeline"), dict) else {}),
                **(data.get("audio") if isinstance(data.get("audio"), dict) else {}),
            }
            runtime = PipelineRuntimeConfig(
                framework=Framework.GENERIC,
                worker_class="ConfigRuntime",
                enable_metrics=self.coercer.as_bool(p_dict.get("enable_metrics")),
                audio_in_sample_rate=self.coercer.as_int(p_dict.get("audio_in_sample_rate")),
                audio_out_sample_rate=self.coercer.as_int(p_dict.get("audio_out_sample_rate")),
                serializers=[
                    s for s in [self.coercer.as_str(p_dict.get("serializer"))] if s is not None
                ],
                scope_key=rel,
                location=loc,
            )
            project.pipeline_configs.append(runtime)
            cascade.pipeline_configs.append(runtime)
            extracted_any = True

        if any(
            [
                cascade.stt_configs,
                cascade.tts_configs,
                cascade.llm_configs,
                cascade.vad_turn_configs,
                cascade.pipeline_configs,
            ]
        ):
            project.cascades.append(cascade)

        if extracted_any:
            project.config_files.append(rel)

    @staticmethod
    def _load_structured(path: Path) -> Any:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
            suffix = path.suffix.lower()
            if suffix in (".yaml", ".yml"):
                return yaml.safe_load(text)
            if suffix == ".json":
                return json.loads(text)
            if suffix == ".toml" and tomllib is not None:
                return tomllib.loads(text)
        except Exception:
            return None
        return None

    def _extract_env_block(
        self,
        env_block: Any,
        loc: SourceLocation,
        project: NormalizedProject,
    ) -> None:
        pairs: list[tuple[str, str]] = []
        if isinstance(env_block, dict):
            for k, v in env_block.items():
                if v is not None:
                    pairs.append((str(k), str(v)))
        elif isinstance(env_block, list):
            for item in env_block:
                if isinstance(item, str) and "=" in item:
                    k, v = item.split("=", 1)
                    pairs.append((k.strip(), v.strip()))

        for key, val in pairs:
            if val.startswith(("http://", "https://", "ws://", "wss://")):
                project.env.endpoint_urls[key] = (val, loc)
            if key in _REGION_KEYS and not val.startswith("$"):
                project.env.regions[key] = (val, loc)
            for prefix, provider in _PROVIDER_KEY_PREFIXES.items():
                if key.startswith(prefix):
                    project.env.providers_detected.add(provider)
                    project.providers_detected.add(provider)
                    break

    def _parse_stt_dict(self, cfg: dict[str, Any], loc: SourceLocation, scope: str) -> STTConfig:
        prov = self.coercer.as_str(cfg.get("provider")) or self.providers.infer(
            str(cfg.get("model") or "")
        )
        mode = self.coercer.as_str(cfg.get("streaming_mode")) or (
            "websocket" if cfg.get("streaming", True) else "http"
        )
        return STTConfig(
            provider=prov,
            class_name=f"ConfigSTT({prov})",
            framework=Framework.GENERIC,
            streaming_mode=mode,
            interim_results=self.coercer.as_bool(cfg.get("interim_results")),
            endpointing_ms=self.coercer.as_ms(cfg.get("endpointing_ms") or cfg.get("endpointing")),
            model=self.coercer.as_str(cfg.get("model")),
            base_url=self.coercer.as_str(cfg.get("base_url") or cfg.get("url")),
            sample_rate=self.coercer.as_int(cfg.get("sample_rate")),
            encoding=self.coercer.as_str(cfg.get("encoding")),
            scope_key=scope,
            location=loc,
            raw_kwargs=cfg,
        )

    def _parse_tts_dict(self, cfg: dict[str, Any], loc: SourceLocation, scope: str) -> TTSConfig:
        prov = self.coercer.as_str(cfg.get("provider")) or self.providers.infer(
            str(cfg.get("model") or "")
        )
        mode = self.coercer.as_str(cfg.get("streaming_mode")) or (
            "websocket" if cfg.get("streaming", True) else "http"
        )
        return TTSConfig(
            provider=prov,
            class_name=f"ConfigTTS({prov})",
            framework=Framework.GENERIC,
            streaming_mode=mode,
            model=self.coercer.as_str(cfg.get("model")),
            encoding=self.coercer.as_str(cfg.get("output_format") or cfg.get("encoding")),
            sample_rate=self.coercer.as_int(cfg.get("sample_rate")),
            optimize_streaming_latency=self.coercer.as_int(cfg.get("optimize_streaming_latency")),
            base_url=self.coercer.as_str(cfg.get("base_url") or cfg.get("url")),
            scope_key=scope,
            location=loc,
            raw_kwargs=cfg,
        )

    def _parse_llm_dict(self, cfg: dict[str, Any], loc: SourceLocation, scope: str) -> LLMConfig:
        prov = self.coercer.as_str(cfg.get("provider")) or self.providers.infer(
            str(cfg.get("model") or "")
        )
        return LLMConfig(
            provider=prov,
            class_name=f"ConfigLLM({prov})",
            framework=Framework.GENERIC,
            model=self.coercer.as_str(cfg.get("model")),
            stream=self.coercer.as_bool(cfg.get("stream")),
            reasoning_effort=self.coercer.as_str(cfg.get("reasoning_effort")),
            thinking_budget=self.coercer.as_int(cfg.get("thinking_budget")),
            base_url=self.coercer.as_str(cfg.get("base_url")),
            scope_key=scope,
            location=loc,
            raw_kwargs=cfg,
        )
