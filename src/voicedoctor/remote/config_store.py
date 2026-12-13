"""Local credential store for saving Dograh Cloud/self-hosted connection profiles."""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel

_DEFAULT_CONFIG_PATH = Path.home() / ".voicedoctor" / "config.json"


class SavedProfile(BaseModel):
    """Saved connection profile for a remote Voice AI platform."""

    base_url: str
    api_key: str

    @property
    def masked_key(self) -> str:
        key = self.api_key.strip()
        if len(key) <= 8:
            return "****"
        return f"{key[:4]}...{key[-4:]}"


class CredentialStore:
    """Reads and writes local connection credentials with user-only permissions."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or _DEFAULT_CONFIG_PATH

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> SavedProfile | None:
        if not self._path.exists():
            return None
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("api_key") and data.get("base_url"):
                return SavedProfile(
                    base_url=str(data["base_url"]),
                    api_key=str(data["api_key"]),
                )
        except (OSError, json.JSONDecodeError, ValueError):
            return None
        return None

    def save(self, profile: SavedProfile) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        try:
            os.chmod(self._path, 0o600)
        except OSError:
            pass

    def clear(self) -> bool:
        if self._path.exists():
            self._path.unlink()
            return True
        return False
