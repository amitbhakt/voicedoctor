"""Abstract base client and models for remote Voice AI platform trace fetching."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class RemoteClientError(RuntimeError):
    """Raised when fetching agents or call traces from a remote API fails."""


class RemoteAgent(BaseModel):
    """Summary of an agent/workflow on a remote Voice AI platform."""

    id: int | str
    name: str
    total_runs: int | None = None


class RemoteRunSummary(BaseModel):
    """Summary of a single call run on a remote Voice AI platform."""

    id: int | str
    name: str
    agent_id: int | str
    mode: str | None = None
    is_completed: bool = False
    duration_secs: float | None = None
    created_at: str | None = None


class BaseRemoteClient(ABC):
    """Abstract contract for fetching agents and call runs from a managed cloud."""

    @abstractmethod
    def list_agents(self) -> list[RemoteAgent]:
        """Return available agents/workflows."""

    @abstractmethod
    def list_runs(self, agent_id: int | str, limit: int = 10) -> list[RemoteRunSummary]:
        """Return recent call runs for an agent."""

    @abstractmethod
    def fetch_run(self, agent_id: int | str, run_id: int | str) -> dict[str, Any]:
        """Fetch full JSON payload for a single call run."""
