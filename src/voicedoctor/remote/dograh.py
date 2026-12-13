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
            "User-Agent": "voicedoctor/1.0.1",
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

    def get_server_probe_info(self) -> tuple[str, bool]:
        """Return (real_backend_url, is_managed_saas) via /api/v1/health."""
        fallback_root = self._api_base[:-7] if self._api_base.endswith("/api/v1") else self._api_base
        default_managed = "app.dograh.com" in fallback_root or "api.dograh.com" in fallback_root
        try:
            health = self._get_json("/health")
        except RemoteClientError:
            return fallback_root, default_managed

        if not isinstance(health, dict):
            return fallback_root, default_managed
        backend = health.get("backend_api_endpoint") or health.get("tunnel_url") or fallback_root
        mode = str(health.get("deployment_mode") or "").lower()
        is_managed = (mode == "saas") if mode else default_managed
        return str(backend).strip().rstrip("/"), is_managed

    def get_probe_service_specs(
        self,
        agents: list[RemoteAgent] | None = None,
        *,
        max_workflows: int = 5,
    ) -> list[tuple[str, str, str | None]]:
        """Inspect user config + active workflows to discover (role, provider, base_url) tuples."""
        specs: list[tuple[str, str, str | None]] = []
        seen: set[tuple[str, str, str | None]] = set()

        def _collect_from_model_cfg(cfg: Any) -> None:
            if not isinstance(cfg, dict):
                return
            services_dict = cfg.get("services") if isinstance(cfg.get("services"), dict) else cfg
            if not isinstance(services_dict, dict):
                return
            for role in ("stt", "llm", "tts"):
                svc = services_dict.get(role)
                if not isinstance(svc, dict):
                    continue
                prov = svc.get("provider")
                if not isinstance(prov, str) or not prov.strip():
                    continue
                conn = svc.get("connection_settings") if isinstance(svc.get("connection_settings"), dict) else {}
                base_url = conn.get("base_url") or svc.get("base_url") or svc.get("endpoint")
                url_str = str(base_url).strip() if isinstance(base_url, str) and base_url.strip() else None
                item = (role, prov.strip().lower(), url_str)
                if item not in seen:
                    seen.add(item)
                    specs.append(item)

        # 1. Global user/organization model configuration
        try:
            user_cfg = self._get_json("/user/configurations/user")
            _collect_from_model_cfg(user_cfg)
        except RemoteClientError:
            pass

        # 2. Active workflow overrides (top workflows sorted by call count)
        workflow_list = agents or []
        for agent in workflow_list[:max_workflows]:
            try:
                wf = self._get_json(f"/workflow/fetch/{agent.id}")
            except RemoteClientError:
                continue
            if not isinstance(wf, dict):
                continue
            wf_cfg = wf.get("workflow_configurations")
            if isinstance(wf_cfg, dict):
                _collect_from_model_cfg(wf_cfg.get("model_configuration_override"))

        return specs
