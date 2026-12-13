"""Exhaustive tests for non-secret EnvScanner."""

from __future__ import annotations

from pathlib import Path

from voicedoctor.scanner.env_scanner import EnvScanner


def test_env_scanner_detects_providers_and_urls_without_leaking_secrets(tmp_path: Path) -> None:
    secret_val = "sk_super_secret_token_12345"
    (tmp_path / ".env").write_text(
        f"""
# Commented line should be ignored
DEEPGRAM_API_KEY={secret_val}
DEEPGRAM_BASE_URL=https://api.eu.deepgram.com
CARTESIA_API_KEY="cart_secret_999"
SARVAM_API_KEY='sarvam_secret_abc'
EMPTY_KEY=
PLACEHOLDER_KEY=your-key-here
OPENAI_API_KEY=""
""",
        encoding="utf-8",
    )
    (tmp_path / ".env.production").write_text(
        "LIVEKIT_URL=wss://my-app.livekit.cloud\nELEVENLABS_API_KEY=el_secret\n",
        encoding="utf-8",
    )

    # Ignored directories
    venv_dir = tmp_path / ".venv"
    venv_dir.mkdir()
    (venv_dir / ".env").write_text("GROQ_API_KEY=should_be_ignored\n", encoding="utf-8")

    cfg = EnvScanner().scan(tmp_path)

    assert cfg.providers_detected == {"deepgram", "cartesia", "sarvam", "livekit", "elevenlabs"}
    assert "groq" not in cfg.providers_detected
    assert "EMPTY_KEY" not in cfg.present_keys
    assert "PLACEHOLDER_KEY" not in cfg.present_keys
    assert "OPENAI_API_KEY" not in cfg.present_keys
    assert cfg.endpoint_urls["DEEPGRAM_BASE_URL"][0] == "https://api.eu.deepgram.com"
    assert cfg.endpoint_urls["LIVEKIT_URL"][0] == "wss://my-app.livekit.cloud"

    # Security invariant: secret values must NEVER appear in serialized EnvConfig
    dumped = cfg.model_dump_json()
    assert secret_val not in dumped
    assert "cart_secret_999" not in dumped
    assert "sarvam_secret_abc" not in dumped
    assert "el_secret" not in dumped
