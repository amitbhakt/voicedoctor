"""Local multi-platform credential store for remote Voice AI trace connections."""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field

_DEFAULT_CONFIG_PATH = Path.home() / ".voicedoctor" / "config.json"


class SavedProfile(BaseModel):
    """Saved connection profile for a remote platform (Dograh, Langfuse, etc.)."""

    platform: str = "dograh"
    base_url: str
    api_key: str
    secondary_key: str | None = None

    @property
    def masked_key(self) -> str:
        key = self.api_key.strip()
        if len(key) <= 8:
            return "****"
        return f"{key[:4]}...{key[-4:]}"


class _StoreFile(BaseModel):
    profiles: dict[str, SavedProfile] = Field(default_factory=dict)


class CredentialStore:
    """Reads and writes per-platform credentials with user-only permissions."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or _DEFAULT_CONFIG_PATH

    @property
    def path(self) -> Path:
        return self._path

    def _read_store(self) -> _StoreFile:
        if not self._path.exists():
            return _StoreFile()
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return _StoreFile()

        if not isinstance(data, dict):
            return _StoreFile()

        # Backwards-compatible migration from legacy single-profile format
        if "profiles" not in data and data.get("api_key") and data.get("base_url"):
            return _StoreFile(
                profiles={
                    "dograh": SavedProfile(
                        platform="dograh",
                        base_url=str(data["base_url"]),
                        api_key=str(data["api_key"]),
                    )
                }
            )
        try:
            return _StoreFile.model_validate(data)
        except ValueError:
            return _StoreFile()

    def load(self, platform: str = "dograh") -> SavedProfile | None:
        return self._read_store().profiles.get(platform)

    def save(self, profile: SavedProfile) -> None:
        store = self._read_store()
        store.profiles[profile.platform] = profile
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(store.model_dump_json(indent=2), encoding="utf-8")
        try:
            os.chmod(self._path, 0o600)
        except OSError:
            pass

    def clear(self, platform: str | None = None) -> bool:
        if not self._path.exists():
            return False
        if platform is None:
            self._path.unlink()
            return True
        store = self._read_store()
        if platform not in store.profiles:
            return False
        del store.profiles[platform]
        if not store.profiles:
            self._path.unlink()
        else:
            self._path.write_text(store.model_dump_json(indent=2), encoding="utf-8")
        return True
