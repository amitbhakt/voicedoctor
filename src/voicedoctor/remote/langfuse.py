"""Langfuse Cloud / self-hosted API client (for Pipecat, LiveKit, and custom OTel traces)."""

from __future__ import annotations

import base64
import json
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from voicedoctor.remote.base import (
    BaseRemoteClient,
    RemoteAgent,
    RemoteClientError,
    RemoteRunSummary,
)

DEFAULT_LANGFUSE_URL = "https://cloud.langfuse.com"


class LangfuseCloudClient(BaseRemoteClient):
    """Fetches voice call traces from Langfuse Cloud or self-hosted Langfuse."""

    def __init__(
        self,
        public_key: str,
        secret_key: str,
        base_url: str = DEFAULT_LANGFUSE_URL,
        *,
        timeout_secs: float = 20.0,
        http_get: Callable[[str, dict[str, str], float], Any] | None = None,
    ) -> None:
        if not public_key.strip() or not secret_key.strip():
            raise RemoteClientError("Both Langfuse public key and secret key are required.")
        self._public_key = public_key.strip()
        self._secret_key = secret_key.strip()
        self._base_url = (base_url.strip() or DEFAULT_LANGFUSE_URL).rstrip("/")
        self._timeout = timeout_secs
        self._http_get = http_get or self._default_http_get

    def _headers(self) -> dict[str, str]:
        token = base64.b64encode(f"{self._public_key}:{self._secret_key}".encode()).decode()
        return {
            "Authorization": f"Basic {token}",
            "Accept": "application/json",
            "User-Agent": "voicedoctor/1.0.1",
        }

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
                    f"Langfuse auth failed ({exc.code}). Check your public & secret keys."
                ) from exc
            raise RemoteClientError(f"Langfuse API error {exc.code} at {url}: {detail}") from exc
        except URLError as exc:
            raise RemoteClientError(f"Could not connect to {url}: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise RemoteClientError(f"Invalid JSON response from {url}") from exc

    def _get_json(self, path: str) -> Any:
        return self._http_get(f"{self._base_url}{path}", self._headers(), self._timeout)

    def list_agents(self) -> list[RemoteAgent]:
        # Validate auth by checking recent traces; present Langfuse project as a single trace source.
        self._get_json("/api/public/traces?limit=1")
        return [RemoteAgent(id="langfuse", name="Langfuse Project Traces")]

    def list_runs(self, agent_id: int | str = "langfuse", limit: int = 10) -> list[RemoteRunSummary]:
        data = self._get_json(f"/api/public/traces?limit={limit}")
        items = data.get("data") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise RemoteClientError("Unexpected response from Langfuse /api/public/traces.")

        out: list[RemoteRunSummary] = []
        for item in items:
            if not isinstance(item, dict) or "id" not in item:
                continue
            lat = item.get("latency")
            out.append(
                RemoteRunSummary(
                    id=str(item["id"]),
                    name=str(item.get("name") or item["id"])[:42],
                    agent_id=agent_id,
                    mode="langfuse",
                    is_completed=True,
                    duration_secs=float(lat) if isinstance(lat, (int, float)) else None,
                    created_at=str(item.get("timestamp") or "") or None,
                )
            )
        return out

    def fetch_run(self, agent_id: int | str, run_id: int | str) -> dict[str, Any]:
        data = self._get_json(f"/api/public/traces/{run_id}")
        if not isinstance(data, dict):
            raise RemoteClientError("Unexpected response from Langfuse /api/public/traces/{id}.")
        if "observations" not in data or not isinstance(data["observations"], list):
            obs = self._get_json(f"/api/public/observations?traceId={run_id}&limit=100")
            if isinstance(obs, dict) and isinstance(obs.get("data"), list):
                data["observations"] = obs["data"]
        return data
