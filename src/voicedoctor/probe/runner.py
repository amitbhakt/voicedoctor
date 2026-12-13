"""NetworkProbeRunner orchestrating endpoint resolution, probing, rules, and grading."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Iterable

from voicedoctor import __version__
from voicedoctor.probe.endpoints import EndpointResolver, EndpointTarget
from voicedoctor.probe.geo import GeoResolver
from voicedoctor.probe.prober import AsyncNetworkProber, BaseEndpointProber
from voicedoctor.probe.rules import ProbeRuleRegistry
from voicedoctor.scanner.rules.registry import HealthGrader
from voicedoctor.scanner.runner import ProjectScanner
from voicedoctor.schema import EndpointProbeResult, ProbeReport, Severity


class NetworkProbeRunner:
    """Runs Phase 2 live DNS/TCP/TLS/WS probes against a project's Voice AI stack."""

    def __init__(
        self,
        *,
        scanner: ProjectScanner | None = None,
        resolver: EndpointResolver | None = None,
        prober: BaseEndpointProber | None = None,
        registry: ProbeRuleRegistry | None = None,
        grader: HealthGrader | None = None,
        geo_resolver: GeoResolver | None = None,
    ) -> None:
        self._scanner = scanner or ProjectScanner()
        self._resolver = resolver or EndpointResolver()
        self._prober = prober or AsyncNetworkProber()
        self._registry = registry or ProbeRuleRegistry()
        self._grader = grader or HealthGrader()
        self._geo_resolver = geo_resolver or GeoResolver()

    def resolve_targets(
        self,
        target_path: str | Path | None = None,
        *,
        stt_urls: Iterable[str] = (),
        llm_urls: Iterable[str] = (),
        tts_urls: Iterable[str] = (),
        custom_urls: Iterable[str] = (),
    ) -> tuple[str | None, list[EndpointTarget]]:
        project = None
        resolved_path: str | None = None
        if target_path is not None:
            project = self._scanner.extract_project(target_path)
            resolved_path = project.target_path
        targets = self._resolver.resolve(
            project=project,
            stt_urls=stt_urls,
            llm_urls=llm_urls,
            tts_urls=tts_urls,
            custom_urls=custom_urls,
        )
        return resolved_path, targets

    def probe_targets_sync(
        self,
        targets: list[EndpointTarget],
        *,
        target_path: str | None = None,
        samples: int = 5,
        timeout_secs: float = 5.0,
        topology_mode: str = "worker",
    ) -> ProbeReport:
        """Probe already-resolved targets synchronously and return a ProbeReport."""
        results = asyncio.run(
            self._prober.probe_all(targets, samples=samples, timeout_secs=timeout_secs)
        )
        return self.build_report(
            results=results,
            target_path=target_path,
            samples=samples,
            topology_mode=topology_mode,
        )

    async def probe(
        self,
        target_path: str | Path | None = None,
        *,
        stt_urls: Iterable[str] = (),
        llm_urls: Iterable[str] = (),
        tts_urls: Iterable[str] = (),
        custom_urls: Iterable[str] = (),
        samples: int = 5,
        timeout_secs: float = 5.0,
    ) -> ProbeReport:
        resolved_path, targets = self.resolve_targets(
            target_path,
            stt_urls=stt_urls,
            llm_urls=llm_urls,
            tts_urls=tts_urls,
            custom_urls=custom_urls,
        )
        results = await self._prober.probe_all(
            targets,
            samples=samples,
            timeout_secs=timeout_secs,
        )
        return self.build_report(
            results=results,
            target_path=resolved_path,
            samples=samples,
        )

    def probe_sync(
        self,
        target_path: str | Path | None = None,
        *,
        stt_urls: Iterable[str] = (),
        llm_urls: Iterable[str] = (),
        tts_urls: Iterable[str] = (),
        custom_urls: Iterable[str] = (),
        samples: int = 5,
        timeout_secs: float = 5.0,
    ) -> ProbeReport:
        return asyncio.run(
            self.probe(
                target_path,
                stt_urls=stt_urls,
                llm_urls=llm_urls,
                tts_urls=tts_urls,
                custom_urls=custom_urls,
                samples=samples,
                timeout_secs=timeout_secs,
            )
        )

    def build_report(
        self,
        *,
        results: list[EndpointProbeResult],
        target_path: str | None,
        samples: int,
        topology_mode: str = "worker",
    ) -> ProbeReport:
        origin, annotated = self._geo_resolver.annotate(results)
        findings = self._registry.evaluate(annotated, origin=origin, topology_mode=topology_mode)
        score = self._grader.score(findings)
        cascade_warm, cascade_cold = (
            (None, None) if topology_mode == "managed_cloud" else self._cascade_totals(annotated)
        )
        server_ep = next((e for e in annotated if e.role == "transport" and e.reachable), None)
        server_loc = (
            (server_ep.region_label if server_ep else None)
            if topology_mode == "managed_cloud"
            else (origin.label if origin else None)
        )
        server_cont = (
            (server_ep.continent_code if server_ep else None)
            if topology_mode == "managed_cloud"
            else (origin.continent_code if origin else None)
        )

        summary_counts = {
            Severity.CRITICAL.value: sum(1 for f in findings if f.severity == Severity.CRITICAL),
            Severity.WARNING.value: sum(1 for f in findings if f.severity == Severity.WARNING),
            Severity.INFO.value: sum(1 for f in findings if f.severity == Severity.INFO),
        }
        return ProbeReport(
            tool_version=__version__,
            target_path=target_path,
            topology_mode=topology_mode,
            server_location=server_loc,
            server_continent_code=server_cont,
            origin_label=origin.label if origin else None,
            origin_country_code=origin.country_code if origin else None,
            origin_continent_code=origin.continent_code if origin else None,
            samples_per_endpoint=samples,
            cascade_warm_rtt_ms=cascade_warm,
            cascade_cold_setup_ms=cascade_cold,
            endpoints=annotated,
            score=score,
            findings=findings,
            summary_counts=summary_counts,
        )

    @staticmethod
    def _cascade_totals(results: list[EndpointProbeResult]) -> tuple[float | None, float | None]:
        best_warm: dict[str, float] = {}
        best_cold: dict[str, float] = {}
        for ep in results:
            if not ep.reachable or ep.role not in ("stt", "llm", "tts"):
                continue
            if ep.warm_p50_ms is not None:
                prev = best_warm.get(ep.role)
                if prev is None or ep.warm_p50_ms < prev:
                    best_warm[ep.role] = ep.warm_p50_ms
            if ep.cold_total_ms is not None:
                prev_c = best_cold.get(ep.role)
                if prev_c is None or ep.cold_total_ms < prev_c:
                    best_cold[ep.role] = ep.cold_total_ms

        warm_total = round(sum(best_warm.values()), 2) if best_warm else None
        cold_total = round(sum(best_cold.values()), 2) if best_cold else None
        return warm_total, cold_total
