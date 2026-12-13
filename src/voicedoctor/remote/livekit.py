"""LiveKit Cloud client supporting `lk` CLI analytics and LiveKit Cloud REST API."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from voicedoctor.remote.base import (
    BaseRemoteClient,
    RemoteAgent,
    RemoteClientError,
    RemoteRunSummary,
)

DEFAULT_LIVEKIT_CLOUD_URL = "https://beta-api.livekit.cloud"


def _inspect_livekit_jwt(token: str) -> dict[str, Any] | None:
    """Decode JWT payload without signature verification to detect Room Join tokens early."""
    parts = token.strip().split(".")
    if len(parts) != 3:
        return None
    payload_b64 = parts[1]
    padding = "=" * (-len(payload_b64) % 4)
    try:
        raw = base64.urlsafe_b64decode(payload_b64 + padding).decode("utf-8")
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


class LiveKitCloudClient(BaseRemoteClient):
    """Fetches LiveKit Cloud agent sessions and traces via `lk` CLI or REST API."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        session_token: str | None = None,
        base_url: str = DEFAULT_LIVEKIT_CLOUD_URL,
        use_cli: bool = False,
        timeout_secs: float = 20.0,
        http_get: Callable[[str, dict[str, str], float], Any] | None = None,
        cli_runner: Callable[[list[str]], str] | None = None,
    ) -> None:
        self._use_cli = use_cli
        self._project_id = (project_id or "").strip()
        self._session_token = (session_token or "").strip()
        self._base_url = (base_url.strip() or DEFAULT_LIVEKIT_CLOUD_URL).rstrip("/")
        self._timeout = timeout_secs
        self._http_get = http_get or self._default_http_get
        self._cli_runner = cli_runner or self._default_cli_runner

        if self._use_cli:
            if not cli_runner and not self.is_lk_cli_available():
                raise RemoteClientError(
                    "LiveKit CLI (`lk`) was not found on PATH. Install it or use Session Token mode."
                )
        elif not self._session_token:
            raise RemoteClientError("LiveKit Cloud requires a Session Token (or `lk` CLI).")
        else:
            claims = _inspect_livekit_jwt(self._session_token)
            if claims and isinstance(claims.get("video"), dict) and claims["video"].get("roomJoin"):
                room = claims["video"].get("room") or "a room"
                raise RemoteClientError(
                    f"You pasted a LiveKit Room Join token (for '{room}'), which only allows "
                    "joining a room—LiveKit Cloud blocks it from reading call logs.\n"
                    "To connect LiveKit Cloud:\n"
                    "  • Recommended (works on all plans): run `brew install livekit-cli && lk cloud auth` "
                    "(then choose option 1 in voicedoctor — zero tokens needed)\n"
                    "  • Or if your LiveKit agent logs to Langfuse, choose Langfuse Cloud instead."
                )

    @staticmethod
    def find_lk_executable() -> str | None:
        found = shutil.which("lk")
        if found:
            return found
        for candidate in (Path("/opt/homebrew/bin/lk"), Path("/usr/local/bin/lk"), Path.home() / ".local/bin/lk"):
            if candidate.is_file():
                return str(candidate)
        return None

    @classmethod
    def is_lk_cli_available(cls) -> bool:
        return cls.find_lk_executable() is not None

    @staticmethod
    def detect_install_command() -> tuple[list[str] | None, str]:
        """Return (argv, display_command) for installing `lk` via official package channels."""
        if shutil.which("brew"):
            return ["brew", "install", "livekit-cli"], "brew install livekit-cli"
        if sys.platform.startswith("linux") and shutil.which("curl"):
            cmd = "curl -sSL https://get.livekit.io/cli | sh"
            return ["sh", "-c", cmd], cmd
        return None, "Install manually from https://docs.livekit.io/home/cli/cli-setup/"

    @classmethod
    def install_lk_cli(cls) -> bool:
        argv, _ = cls.detect_install_command()
        if argv is None:
            return False
        try:
            proc = subprocess.run(argv, check=False)
            return proc.returncode == 0
        except OSError:
            return False

    @classmethod
    def run_lk_cloud_auth(cls) -> bool:
        lk_bin = cls.find_lk_executable() or "lk"
        try:
            proc = subprocess.run([lk_bin, "cloud", "auth"], check=False)
            return proc.returncode == 0
        except OSError:
            return False

    @classmethod
    def _default_cli_runner(cls, args: list[str]) -> str:
        resolved_args = list(args)
        if resolved_args and resolved_args[0] == "lk":
            resolved_args[0] = cls.find_lk_executable() or "lk"
        try:
            proc = subprocess.run(
                resolved_args,
                capture_output=True,
                text=True,
                timeout=25,
                check=False,
            )
        except OSError as exc:
            raise RemoteClientError(f"Failed to execute `lk`: {exc}") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RemoteClientError(
                f"LiveKit CLI error: {err or 'Ensure you ran `lk cloud auth` first.'}"
            )
        return proc.stdout

    @staticmethod
    def _default_http_get(url: str, headers: dict[str, str], timeout: float) -> Any:
        req = Request(url, headers=headers, method="GET")
        try:
            with urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:300]
            if exc.code in (401, 403):
                raise RemoteClientError(
                    f"LiveKit Cloud auth failed ({exc.code}). Check your token or run `lk cloud auth`."
                ) from exc
            raise RemoteClientError(f"LiveKit Cloud API error {exc.code} at {url}: {detail}") from exc
        except URLError as exc:
            raise RemoteClientError(f"Could not connect to {url}: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise RemoteClientError(f"Invalid JSON response from {url}") from exc

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._session_token}",
            "Accept": "application/json",
            "User-Agent": "voicedoctor/0.1.0",
        }

    def list_agents(self) -> list[RemoteAgent]:
        if self._use_cli:
            # Verify `lk` works and is authenticated
            self._cli_runner(["lk", "analytics", "session", "list", "--limit", "1", "--json"])
            return [RemoteAgent(id="livekit-cli", name="LiveKit Cloud Sessions (via lk CLI)")]

        if self._project_id:
            self._http_get(
                f"{self._base_url}/v0/projects/{self._project_id}/sessions?page.pageSize=1",
                self._headers(),
                self._timeout,
            )
            return [RemoteAgent(id=self._project_id, name=f"LiveKit Project ({self._project_id})")]

        # Auto-discover projects using only the Session Token
        data = self._http_get(
            f"{self._base_url}/v0/projects",
            self._headers(),
            self._timeout,
        )
        items = data.get("items") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise RemoteClientError("Unexpected response from LiveKit /v0/projects.")
        return [
            RemoteAgent(
                id=str(p["id"]),
                name=str(p.get("name") or p["id"]),
            )
            for p in items
            if isinstance(p, dict) and p.get("id")
        ]

    def list_runs(self, agent_id: int | str = "livekit", limit: int = 10) -> list[RemoteRunSummary]:
        if self._use_cli:
            raw = self._cli_runner(
                ["lk", "analytics", "session", "list", "--limit", str(limit), "--json"]
            )
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise RemoteClientError("Invalid JSON output from `lk analytics session list`.") from exc
        else:
            pid = self._project_id or str(agent_id)
            data = self._http_get(
                f"{self._base_url}/v0/projects/{pid}/sessions?page.pageSize={limit}",
                self._headers(),
                self._timeout,
            )

        items = data.get("sessions") if isinstance(data, dict) else data
        if isinstance(data, dict) and items is None:
            items = data.get("items") or data.get("data")
        if not isinstance(items, list):
            raise RemoteClientError("Unexpected LiveKit sessions response format.")

        out: list[RemoteRunSummary] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            sid = item.get("sessionId") or item.get("session_id") or item.get("id")
            if not sid:
                continue
            room = item.get("roomName") or item.get("room_name") or sid
            dur = item.get("durationSeconds") or item.get("duration_seconds")
            status = str(item.get("status") or "").lower()
            out.append(
                RemoteRunSummary(
                    id=str(sid),
                    name=str(room),
                    agent_id=agent_id,
                    mode="livekit",
                    is_completed=(status not in ("active", "failed", "error")) if status else True,
                    duration_secs=float(dur) if isinstance(dur, (int, float)) else None,
                    created_at=str(item.get("startTime") or item.get("createdAt") or "") or None,
                )
            )
        return out

    def fetch_run(self, agent_id: int | str, run_id: int | str) -> dict[str, Any]:
        if self._use_cli:
            raw = self._cli_runner(["lk", "analytics", "session", "traces", str(run_id), "--json"])
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise RemoteClientError(
                    f"Invalid JSON output from `lk analytics session traces {run_id}`."
                ) from exc
            if isinstance(data, list):
                return {"sessionId": str(run_id), "framework": "livekit", "spans": data}
            if isinstance(data, dict):
                data.setdefault("sessionId", str(run_id))
                data.setdefault("framework", "livekit")
                return data
            raise RemoteClientError("Unexpected JSON format from `lk analytics session traces`.")

        pid = self._project_id or str(agent_id)
        data = self._http_get(
            f"{self._base_url}/v0/projects/{pid}/sessions/{run_id}",
            self._headers(),
            self._timeout,
        )
        if not isinstance(data, dict):
            raise RemoteClientError("Unexpected response from LiveKit session detail endpoint.")
        data.setdefault("sessionId", str(run_id))
        data.setdefault("framework", "livekit")
        return data
