"""Resolves Voice AI endpoints from NormalizedProject, .env URLs, and CLI flags."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urlparse

from voicedoctor.scanner.models import NormalizedProject
from voicedoctor.trace.models import CallTrace

# Canonical endpoints per (role, provider) when a codebase relies on default URLs.
_DEFAULT_PROVIDER_ENDPOINTS: dict[tuple[str, str], str] = {
    # STT
    ("stt", "deepgram"): "wss://api.deepgram.com/v1/listen",
    ("stt", "assemblyai"): "wss://streaming.assemblyai.com/v2/ws",
    ("stt", "gladia"): "wss://api.gladia.io/v2/live",
    ("stt", "speechmatics"): "wss://eu2.rt.speechmatics.com/v2",
    ("stt", "soniox"): "wss://stt-rt.soniox.com/transcribe-websocket",
    ("stt", "sarvam"): "wss://api.sarvam.ai/speech-to-text-translate/ws",
    ("stt", "openai"): "https://api.openai.com/v1/audio/transcriptions",
    ("stt", "groq"): "https://api.groq.com/openai/v1/audio/transcriptions",
    ("stt", "google"): "https://speech.googleapis.com",
    ("stt", "cartesia"): "wss://api.cartesia.ai/stt/websocket",
    ("stt", "elevenlabs"): "wss://api.elevenlabs.io/v1/speech-to-text/realtime",
    # LLM
    ("llm", "openai"): "https://api.openai.com/v1/models",
    ("llm", "anthropic"): "https://api.anthropic.com/v1/messages",
    ("llm", "google"): "https://generativelanguage.googleapis.com/v1beta/models",
    ("llm", "gemini"): "https://generativelanguage.googleapis.com/v1beta/models",
    ("llm", "groq"): "https://api.groq.com/openai/v1/models",
    ("llm", "cerebras"): "https://api.cerebras.ai/v1/models",
    ("llm", "together"): "https://api.together.xyz/v1/models",
    ("llm", "fireworks"): "https://api.fireworks.ai/inference/v1/models",
    ("llm", "openrouter"): "https://openrouter.ai/api/v1/models",
    ("llm", "xai"): "https://api.x.ai/v1/models",
    # TTS
    ("tts", "cartesia"): "wss://api.cartesia.ai/tts/websocket",
    ("tts", "elevenlabs"): "wss://api.elevenlabs.io/v1/text-to-speech",
    ("tts", "deepgram"): "wss://api.deepgram.com/v1/speak",
    ("tts", "openai"): "https://api.openai.com/v1/audio/speech",
    ("tts", "rime"): "https://users.rime.ai/v1/rime-tts",
    ("tts", "lmnt"): "wss://api.lmnt.com/v1/ai/speech/stream",
    ("tts", "sarvam"): "wss://api.sarvam.ai/text-to-speech/ws",
    ("tts", "playht"): "https://api.play.ht/api/v2/tts/stream",
    ("tts", "google"): "https://texttospeech.googleapis.com",
    # Transport
    ("transport", "daily"): "https://api.daily.co/v1",
}

def provider_default_url(role: str, provider: str | None) -> str | None:
    """Return canonical public endpoint URL for a normalized (role, provider) pair."""
    if not provider:
        return None
    norm = provider.strip().lower().replace("_", "").replace("-", "")
    if norm in ("unknown", ""):
        return None
    direct = _DEFAULT_PROVIDER_ENDPOINTS.get((role, provider.strip().lower()))
    if direct:
        return direct
    for (r, known_prov), url in _DEFAULT_PROVIDER_ENDPOINTS.items():
        if r == role and (known_prov in norm or norm in known_prov):
            return url
    return None


_PROVIDER_ROLE_HINTS: dict[str, str] = {
    "deepgram": "stt",
    "assemblyai": "stt",
    "gladia": "stt",
    "speechmatics": "stt",
    "soniox": "stt",
    "openai": "llm",
    "anthropic": "llm",
    "gemini": "llm",
    "google": "llm",
    "groq": "llm",
    "cerebras": "llm",
    "together": "llm",
    "fireworks": "llm",
    "cartesia": "tts",
    "elevenlabs": "tts",
    "rime": "tts",
    "lmnt": "tts",
    "playht": "tts",
    "sarvam": "tts",
    "livekit": "transport",
    "daily": "transport",
}


@dataclass(frozen=True)
class EndpointTarget:
    """Normalized network target ready for async probing."""

    role: str
    provider: str
    url: str
    host: str
    port: int
    scheme: str
    path: str
    source: str  # cli | code | env | default


def parse_endpoint_url(
    raw_url: str,
    *,
    role: str = "custom",
    provider: str = "unknown",
    source: str = "cli",
) -> EndpointTarget | None:
    """Parse an http/https/ws/wss or bare host:port string into an EndpointTarget."""
    cleaned = raw_url.strip()
    if not cleaned:
        return None
    if "://" not in cleaned:
        cleaned = f"https://{cleaned}"

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "https").lower()
    host = parsed.hostname
    if not host or any(ch in host for ch in ("$", "{", "}", "<", ">", " ")) or host == "0.0.0.0":
        return None

    default_port = 443 if scheme in ("https", "wss") else 80
    port = parsed.port or default_port
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    inferred_provider = provider
    if inferred_provider == "unknown":
        lowered_host = host.lower()
        for known in _PROVIDER_ROLE_HINTS:
            if known in lowered_host:
                inferred_provider = known
                break

    return EndpointTarget(
        role=role,
        provider=inferred_provider,
        url=cleaned,
        host=host,
        port=port,
        scheme=scheme,
        path=path,
        source=source,
    )


class EndpointResolver:
    """Collects and deduplicates probe targets from CLI flags, AST configs, and .env files."""

    def resolve(
        self,
        *,
        project: NormalizedProject | None = None,
        stt_urls: Iterable[str] = (),
        llm_urls: Iterable[str] = (),
        tts_urls: Iterable[str] = (),
        custom_urls: Iterable[str] = (),
    ) -> list[EndpointTarget]:
        targets: list[EndpointTarget] = []
        seen: set[tuple[str, str, int, str]] = set()

        def _add(target: EndpointTarget | None) -> None:
            if target is None:
                return
            key = (target.role, target.host.lower(), target.port, target.scheme)
            if key in seen:
                return
            seen.add(key)
            targets.append(target)

        # 1. Explicit CLI URLs take highest priority
        for u in stt_urls:
            _add(parse_endpoint_url(u, role="stt", source="cli"))
        for u in llm_urls:
            _add(parse_endpoint_url(u, role="llm", source="cli"))
        for u in tts_urls:
            _add(parse_endpoint_url(u, role="tts", source="cli"))
        for u in custom_urls:
            _add(parse_endpoint_url(u, role="custom", source="cli"))

        if project is None:
            return targets

        # 2. Code-configured service base_urls or default provider URLs
        roles_covered_by_cli = {t.role for t in targets}

        for stt in project.stt_configs:
            raw = stt.base_url or _DEFAULT_PROVIDER_ENDPOINTS.get(("stt", stt.provider))
            if raw:
                src = "code" if stt.base_url else "default"
                _add(parse_endpoint_url(raw, role="stt", provider=stt.provider, source=src))

        for llm in project.llm_configs:
            raw = llm.base_url or _DEFAULT_PROVIDER_ENDPOINTS.get(("llm", llm.provider))
            if raw:
                src = "code" if llm.base_url else "default"
                _add(parse_endpoint_url(raw, role="llm", provider=llm.provider, source=src))

        for tts in project.tts_configs:
            raw = tts.base_url or _DEFAULT_PROVIDER_ENDPOINTS.get(("tts", tts.provider))
            if raw:
                src = "code" if tts.base_url else "default"
                _add(parse_endpoint_url(raw, role="tts", provider=tts.provider, source=src))

        # 3. Environment variable URLs (.env*, YAML/TOML/JSON extracted endpoints)
        for env_key, (url, _loc) in sorted(project.env.endpoint_urls.items()):
            role, prov = self._classify_env_key(env_key, url)
            if role in roles_covered_by_cli:
                continue
            _add(parse_endpoint_url(url, role=role, provider=prov, source="env"))

        # 4. Env-only detected providers when no code config existed for that provider
        covered_providers = {t.provider for t in targets if t.provider != "unknown"}
        for prov in sorted(project.env.providers_detected):
            if prov in covered_providers:
                continue
            role = _PROVIDER_ROLE_HINTS.get(prov)
            if role and role not in roles_covered_by_cli:
                default_url = _DEFAULT_PROVIDER_ENDPOINTS.get((role, prov))
                if default_url:
                    _add(parse_endpoint_url(default_url, role=role, provider=prov, source="default"))

        return targets

    def resolve_from_trace(
        self,
        trace: CallTrace,
        *,
        transport_url: str | None = None,
        transport_provider: str = "unknown",
    ) -> list[EndpointTarget]:
        """Resolve probe targets from services discovered inside a CallTrace."""
        targets: list[EndpointTarget] = []
        seen: set[tuple[str, str, int, str]] = set()

        def _add(target: EndpointTarget | None) -> None:
            if target is None:
                return
            key = (target.role, target.host.lower(), target.port, target.scheme)
            if key not in seen:
                seen.add(key)
                targets.append(target)

        if transport_url:
            _add(parse_endpoint_url(transport_url, role="transport", provider=transport_provider, source="platform"))

        for svc in trace.services.values():
            role = svc.role if svc.role in ("stt", "llm", "tts", "transport") else "custom"
            raw = svc.base_url or provider_default_url(role, svc.provider)
            if raw:
                src = "platform" if svc.base_url else "default"
                _add(parse_endpoint_url(raw, role=role, provider=svc.provider or "unknown", source=src))

        return targets

    @staticmethod
    def _classify_env_key(env_key: str, url: str) -> tuple[str, str]:
        upper = env_key.upper()
        lower_url = url.lower()

        provider = "unknown"
        for known in _PROVIDER_ROLE_HINTS:
            if known.upper() in upper or known in lower_url:
                provider = known
                break

        if "STT" in upper or "DEEPGRAM" in upper or "ASSEMBLYAI" in upper or "GLADIA" in upper:
            return "stt", provider
        if "TTS" in upper or "CARTESIA" in upper or "ELEVEN" in upper or "RIME" in upper or "LMNT" in upper:
            return "tts", provider
        if "LLM" in upper or "OPENAI" in upper or "ANTHROPIC" in upper or "GROQ" in upper or "GEMINI" in upper:
            return "llm", provider
        if "LIVEKIT" in upper or "DAILY" in upper or "CLOUDONIX" in upper or "ASTERISK" in upper:
            return "transport", provider
        return _PROVIDER_ROLE_HINTS.get(provider, "custom"), provider
