"""Base OOP adapter, shared value coercer, and provider classifier."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from voicedoctor.scanner.ast_utils import ExtractedCall, ParsedFile
from voicedoctor.scanner.models import NormalizedProject

_KNOWN_PROVIDERS: tuple[str, ...] = (
    "deepgram",
    "elevenlabs",
    "cartesia",
    "speechmatics",
    "openai",
    "anthropic",
    "google",
    "gemini",
    "groq",
    "sarvam",
    "soniox",
    "gladia",
    "assemblyai",
    "azure",
    "rime",
    "lmnt",
    "minimax",
    "murf",
    "speechify",
    "silero",
    "livekit",
)


class ASTValueCoercer:
    """Strict, safe coercers for statically extracted AST values."""

    @staticmethod
    def as_str(value: Any) -> str | None:
        return value if isinstance(value, str) else None

    @staticmethod
    def as_int(value: Any) -> int | None:
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    @staticmethod
    def as_bool(value: Any) -> bool | None:
        return value if isinstance(value, bool) else None

    @staticmethod
    def as_float(value: Any) -> float | None:
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    @staticmethod
    def as_ms(value: Any) -> int | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
        return None


class ProviderClassifier:
    """Identifies Voice AI provider names from symbols or model strings."""

    @staticmethod
    def infer(symbol: str, extra: Any = None) -> str:
        text = f"{symbol} {extra or ''}".lower()
        for provider in _KNOWN_PROVIDERS:
            if provider in text:
                return provider
        return "unknown"


class BaseFrameworkAdapter(ABC):
    """Abstract base class for framework-specific configuration extractors."""

    coercer = ASTValueCoercer()
    providers = ProviderClassifier()

    @abstractmethod
    def matches(self, parsed: ParsedFile) -> bool:
        """Return True if this adapter applies to the parsed file."""

    @abstractmethod
    def extract(
        self,
        parsed: ParsedFile,
        calls: list[ExtractedCall],
        project: NormalizedProject,
    ) -> None:
        """Extract normalized configs from `calls` into `project`."""

    @staticmethod
    def merge_nested_kwargs(
        kwargs: dict[str, Any],
        keys: tuple[str, ...] = ("live_options", "params", "settings", "input_params"),
    ) -> dict[str, Any]:
        """Flatten nested options/params dicts without overwriting explicit top-level keys."""
        merged = dict(kwargs)
        for nested_key in keys:
            nested = kwargs.get(nested_key)
            if isinstance(nested, dict):
                for key, value in nested.items():
                    if key != "__call__" and key not in merged:
                        merged[key] = value
        return merged
