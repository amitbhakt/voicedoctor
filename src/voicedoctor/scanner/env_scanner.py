"""Non-secret environment and endpoint configuration scanner."""

from __future__ import annotations

import re
from pathlib import Path

from voicedoctor.scanner.fs_walk import DEFAULT_SKIP_DIRS, walk_pruned_files
from voicedoctor.scanner.models import EnvConfig
from voicedoctor.schema import SourceLocation

_PROVIDER_KEY_PREFIXES: dict[str, str] = {
    "DEEPGRAM_": "deepgram",
    "ELEVENLABS_": "elevenlabs",
    "ELEVEN_": "elevenlabs",
    "CARTESIA_": "cartesia",
    "SPEECHMATICS_": "speechmatics",
    "OPENAI_": "openai",
    "ANTHROPIC_": "anthropic",
    "GEMINI_": "google",
    "GOOGLE_": "google",
    "GROQ_": "groq",
    "SARVAM_": "sarvam",
    "ASSEMBLYAI_": "assemblyai",
    "GLADIA_": "gladia",
    "LIVEKIT_": "livekit",
    "DAILY_": "daily",
    "TWILIO_": "twilio",
    "CLOUDONIX_": "cloudonix",
    "ASTERISK_": "asterisk",
    "ARI_": "asterisk",
    "TELNYX_": "telnyx",
    "PLIVO_": "plivo",
    "VONAGE_": "vonage",
    "EXOTEL_": "exotel",
    "VOBIZ_": "vobiz",
}

_REGION_KEYS = frozenset(
    {
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "FLY_REGION",
        "CLOUD_REGION",
        "GCP_REGION",
        "GOOGLE_CLOUD_REGION",
        "AZURE_REGION",
        "LIVEKIT_REGION",
        "CLOUDONIX_REGION",
        "DEPLOYMENT_REGION",
        "REGION",
    }
)

_SKIP_ENV_DIRS = DEFAULT_SKIP_DIRS
_URL_LINE_RE = re.compile(r"""^([A-Z0-9_]+)\s*=\s*['"]?(https?://[^\s'"]+|wss?://[^\s'"]+)""")
_KEY_LINE_RE = re.compile(r"""^([A-Z0-9_]+)\s*=\s*(.+)$""")


class EnvScanner:
    """Scans .env* files for provider presence and endpoint URLs without storing secrets."""

    def scan(self, root: Path) -> EnvConfig:
        env_cfg = EnvConfig()
        candidates = [
            p
            for p in walk_pruned_files(root, skip_dirs=_SKIP_ENV_DIRS)
            if p.name.startswith(".env")
        ]

        for env_path in candidates:
            self._scan_single_file(env_path, env_cfg)

        return env_cfg

    def _scan_single_file(self, env_path: Path, env_cfg: EnvConfig) -> None:
        rel_path = str(env_path)
        env_cfg.env_files.append(rel_path)
        try:
            lines = env_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return

        for idx, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            url_match = _URL_LINE_RE.match(line)
            if url_match:
                key, url = url_match.group(1), url_match.group(2)
                env_cfg.endpoint_urls[key] = (
                    url,
                    SourceLocation(file=rel_path, line=idx, snippet=f"{key}={url}"),
                )

            key_match = _KEY_LINE_RE.match(line)
            if key_match:
                key, val = key_match.group(1), key_match.group(2).strip().strip("'\"")
                if not val or val in ("your-key-here",):
                    continue
                env_cfg.present_keys[key] = SourceLocation(file=rel_path, line=idx, snippet=key)
                if key in _REGION_KEYS:
                    env_cfg.regions[key] = (
                        val,
                        SourceLocation(file=rel_path, line=idx, snippet=f"{key}={val}"),
                    )
                for prefix, provider in _PROVIDER_KEY_PREFIXES.items():
                    if key.startswith(prefix):
                        env_cfg.providers_detected.add(provider)
                        break


def scan_env_files(root: Path) -> EnvConfig:
    """Convenience wrapper running EnvScanner().scan(root)."""
    return EnvScanner().scan(root)
