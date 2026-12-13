"""Dograh Cloud / self-hosted API client using Python stdlib HTTP."""

from __future__ import annotations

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

DEFAULT_DOGRAH_URL = "https://app.dograh.com"


def normalize_dograh_api_base(url: str) -> str:
    """Normalize `https://app.dograh.com` or `https://app.dograh.com/api/v1` -> `.../api/v1`."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        cleaned = DEFAULT_DOGRAH_URL
    if cleaned.endswith("/api/v1"):
        return cleaned
    return f"{cleaned}/api/v1"


class DograhCloudClient(BaseRemoteClient):
    """Fetches workflows and call runs from Dograh Cloud or self-hosted Dograh API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_DOGRAH_URL,
        *,
        timeout_secs: float = 20.0,
        http_get: Callable[[str, dict[str, str], float], Any] | None = None,
    ) -> None:
        if not api_key.strip():
            raise RemoteClientError("Dograh API key cannot be empty.")
        self._api_key = api_key.strip()
        self._api_base = normalize_dograh_api_base(base_url)
        self._timeout = timeout_secs
        self._http_get = http_get or self._default_http_get

    def _headers(self) -> dict[str, str]:
        return {
            "X-API-Key": self._api_key,
            "Accept": "application/json",
            "User-Agent": "voicedoctor/0.1.0",
        }

    @staticmethod
    def _default_http_get(url: str, headers: dict[str, str], timeout: float) -> Any:
        req = Request(url, headers=headers, method="GET")
        try:
            with urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:300]
            if exc.code in (401, 403):
                raise RemoteClientError(
                    f"Authentication failed ({exc.code}). Check your Dograh API key."
                ) from exc
            raise RemoteClientError(f"Dograh API error {exc.code} at {url}: {detail}") from exc
        except URLError as exc:
            raise RemoteClientError(f"Could not connect to {url}: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise RemoteClientError(f"Invalid JSON response from {url}") from exc

    def _get_json(self, path: str) -> Any:
        return self._http_get(f"{self._api_base}{path}", self._headers(), self._timeout)

    def list_agents(self) -> list[RemoteAgent]:
        try:
            data = self._get_json("/workflow/fetch")
        except RemoteClientError as exc:
            # Older servers may only expose /workflow/summary without run counts.
            if "404" in str(exc) or "405" in str(exc):
                data = self._get_json("/workflow/summary")
            else:
                raise

        if not isinstance(data, list):
            raise RemoteClientError("Unexpected response from Dograh workflows endpoint.")

        agents = [
            RemoteAgent(
                id=item["id"],
                name=str(item.get("name") or f"Workflow {item['id']}"),
                total_runs=int(item["total_runs"])
                if isinstance(item.get("total_runs"), int)
                else None,
            )
            for item in data
            if isinstance(item, dict) and "id" in item
        ]
        # Put workflows that actually have recorded calls first so users don't hit 0-call drafts.
        agents.sort(key=lambda a: (0 if (a.total_runs or 0) > 0 else 1, -(a.total_runs or 0)))
        return agents

    def list_runs(self, agent_id: int | str, limit: int = 10) -> list[RemoteRunSummary]:
        data = self._get_json(f"/workflow/{agent_id}/runs?limit={limit}&sort_order=desc")
        runs = data.get("runs") if isinstance(data, dict) else data
        if not isinstance(runs, list):
            raise RemoteClientError("Unexpected response from /workflow/{id}/runs.")

        out: list[RemoteRunSummary] = []
        for item in runs:
            if not isinstance(item, dict) or "id" not in item:
                continue
            usage = item.get("usage_info") if isinstance(item.get("usage_info"), dict) else {}
            dur = usage.get("call_duration_seconds")
            out.append(
                RemoteRunSummary(
                    id=item["id"],
                    name=str(item.get("name") or f"Run {item['id']}"),
                    agent_id=agent_id,
                    mode=item.get("mode"),
                    is_completed=bool(item.get("is_completed", False)),
                    duration_secs=float(dur) if isinstance(dur, (int, float)) else None,
                    created_at=str(item["created_at"]) if item.get("created_at") else None,
                )
            )
        return out

    def fetch_run(self, agent_id: int | str, run_id: int | str) -> dict[str, Any]:
        data = self._get_json(f"/workflow/{agent_id}/runs/{run_id}")
        if not isinstance(data, dict):
            raise RemoteClientError("Unexpected response from /workflow/{id}/runs/{run_id}.")
        return data
