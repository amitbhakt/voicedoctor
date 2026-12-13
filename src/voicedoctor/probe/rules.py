"""Deterministic Phase 2 rules evaluated over probed endpoint metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Sequence

from voicedoctor.probe.geo import GeoLocation
from voicedoctor.schema import (
    Category,
    EndpointProbeResult,
    EvidenceGrade,
    Finding,
    Severity,
    SourceLocation,
)

_ROLE_CATEGORY: dict[str, Category] = {
    "stt": Category.STT,
    "llm": Category.LLM,
    "tts": Category.TTS,
    "transport": Category.INFRA,
    "custom": Category.INFRA,
}


class BaseProbeRule(ABC):
    """Abstract contract for a single deterministic network probe rule."""

    rule_id: str
    default_severity: Severity

    @abstractmethod
    def evaluate(self, endpoints: list[EndpointProbeResult]) -> list[Finding]:
        """Evaluate probed endpoints and emit Findings with PROBED_NETWORK grade."""

    @staticmethod
    def build_finding(
        *,
        rule_id: str,
        title: str,
        severity: Severity,
        ep: EndpointProbeResult,
        impact: str,
        fix: str,
        estimated_latency_ms: str | None = None,
    ) -> Finding:
        return Finding(
            rule_id=rule_id,
            title=title,
            severity=severity,
            category=_ROLE_CATEGORY.get(ep.role, Category.INFRA),
            evidence_grade=EvidenceGrade.PROBED_NETWORK,
            location=SourceLocation(file=f"{ep.role}:{ep.host}:{ep.port}"),
            impact=impact,
            fix=fix,
            estimated_latency_ms=estimated_latency_ms,
            metadata={"provider": ep.provider, "url": ep.url, "role": ep.role},
        )


class UnreachableEndpointRule(BaseProbeRule):
    rule_id = "PROBE_ENDPOINT_UNREACHABLE"
    default_severity = Severity.CRITICAL

    def evaluate(self, endpoints: list[EndpointProbeResult]) -> list[Finding]:
        findings: list[Finding] = []
        for ep in endpoints:
            if ep.reachable:
                continue
            findings.append(
                self.build_finding(
                    rule_id=self.rule_id,
                    title=f"{ep.role.upper()} endpoint unreachable ({ep.host}:{ep.port})",
                    severity=Severity.CRITICAL,
                    ep=ep,
                    impact=f"This machine could not complete a network handshake to {ep.url}: {ep.error or 'timeout'}.",
                    fix=(
                        "Verify DNS resolution, firewall/egress rules, VPN/VPC routing, and custom base_url spelling "
                        "from the exact host running your voice worker."
                    ),
                )
            )
        return findings


class HighTcpRttRule(BaseProbeRule):
    rule_id = "PROBE_HIGH_TCP_RTT"
    default_severity = Severity.WARNING

    def evaluate(self, endpoints: list[EndpointProbeResult]) -> list[Finding]:
        findings: list[Finding] = []
        for ep in endpoints:
            if not ep.reachable or ep.warm_p50_ms is None:
                continue
            if ep.warm_p50_ms >= 220.0:
                sev = Severity.CRITICAL
            elif ep.warm_p50_ms >= 120.0:
                sev = Severity.WARNING
            else:
                continue
            findings.append(
                self.build_finding(
                    rule_id=self.rule_id,
                    title=f"High network RTT to {ep.role.upper()} ({ep.provider}: {ep.warm_p50_ms:.0f} ms p50)",
                    severity=sev,
                    ep=ep,
                    impact=(
                        f"Every network round-trip from this host to {ep.host} takes {ep.warm_p50_ms:.0f} ms "
                        f"(p95 {ep.warm_p95_ms or ep.warm_p50_ms:.0f} ms) before model inference starts."
                    ),
                    fix=(
                        "Move your voice worker into the closest cloud region (e.g., us-east / eu-west / ap-south) or "
                        "switch to a regional STT/LLM/TTS endpoint."
                    ),
                    estimated_latency_ms=f"+{ep.warm_p50_ms:.0f} ms per RTT",
                )
            )
        return findings


class ColdReconnectPenaltyRule(BaseProbeRule):
    rule_id = "PROBE_COLD_RECONNECT_PENALTY"
    default_severity = Severity.WARNING

    def evaluate(self, endpoints: list[EndpointProbeResult]) -> list[Finding]:
        findings: list[Finding] = []
        for ep in endpoints:
            if not ep.reachable or ep.reconnect_tax_ms is None or ep.cold_total_ms is None:
                continue
            if ep.cold_total_ms >= 350.0 and ep.reconnect_tax_ms >= 250.0:
                sev = Severity.CRITICAL if ep.cold_total_ms >= 700.0 else Severity.WARNING
                findings.append(
                    self.build_finding(
                        rule_id=self.rule_id,
                        title=(
                            f"Heavy cold handshake cost to {ep.role.upper()} "
                            f"({ep.host}: {ep.cold_total_ms:.0f} ms cold vs {ep.warm_p50_ms or 0:.0f} ms warm)"
                        ),
                        severity=sev,
                        ep=ep,
                        impact=(
                            f"DNS ({ep.dns_ms or 0:.0f} ms) + TCP ({ep.tcp_ms or 0:.0f} ms) + TLS ({ep.tls_ms or 0:.0f} ms) "
                            f"+ Upgrade ({ep.handshake_ms or 0:.0f} ms) adds +{ep.reconnect_tax_ms:.0f} ms on every fresh connection."
                        ),
                        fix=(
                            "Keep persistent HTTP keep-alive / WebSocket connections open across turns and warm up "
                            "clients at call/room join instead of reconnecting per turn."
                        ),
                        estimated_latency_ms=f"+{ep.reconnect_tax_ms:.0f} ms on cold connect",
                    )
                )
        return findings


class HighNetworkJitterRule(BaseProbeRule):
    rule_id = "PROBE_HIGH_NETWORK_JITTER"
    default_severity = Severity.WARNING

    def evaluate(self, endpoints: list[EndpointProbeResult]) -> list[Finding]:
        findings: list[Finding] = []
        for ep in endpoints:
            if not ep.reachable or ep.jitter_ms is None or len(ep.warm_rtts_ms) < 2:
                continue
            if ep.jitter_ms >= 50.0:
                findings.append(
                    self.build_finding(
                        rule_id=self.rule_id,
                        title=f"Unstable network jitter to {ep.role.upper()} ({ep.host}: {ep.jitter_ms:.0f} ms spread)",
                        severity=Severity.WARNING,
                        ep=ep,
                        impact=(
                            f"Warm p95 ({ep.warm_p95_ms or 0:.0f} ms) spikes {ep.jitter_ms:.0f} ms above median "
                            f"({ep.warm_p50_ms or 0:.0f} ms), causing choppy audio chunks and unpredictable TTFB."
                        ),
                        fix="Prefer wired cloud datacenter egress (avoid shared NAT/tunnel bottlenecks) and pin worker region.",
                        estimated_latency_ms=f"+{ep.jitter_ms:.0f} ms tail variance",
                    )
                )
        return findings


class TlsProxyOverheadRule(BaseProbeRule):
    rule_id = "PROBE_TLS_PROXY_OVERHEAD"
    default_severity = Severity.INFO

    def evaluate(self, endpoints: list[EndpointProbeResult]) -> list[Finding]:
        findings: list[Finding] = []
        for ep in endpoints:
            if not ep.reachable or ep.tcp_ms is None or ep.tcp_ms < 5.0:
                continue
            tls_plus_hs = (ep.tls_ms or 0.0) + (ep.handshake_ms or 0.0)
            if tls_plus_hs >= 180.0 and tls_plus_hs > 3.5 * ep.tcp_ms:
                findings.append(
                    self.build_finding(
                        rule_id=self.rule_id,
                        title=f"Slow TLS/HTTP handshake vs TCP RTT to {ep.host} ({tls_plus_hs:.0f} ms vs {ep.tcp_ms:.0f} ms TCP)",
                        severity=Severity.INFO,
                        ep=ep,
                        impact=(
                            "Edge/origin TLS + protocol upgrade takes more than 3.5x the underlying TCP RTT, "
                            "indicating proxy/origin hop latency behind the edge."
                        ),
                        fix="Ensure WebSocket/LLM sessions stay warm so TLS + HTTP/WS upgrade runs only once at call start.",
                    )
                )
        return findings


class CascadeNetworkBudgetRule(BaseProbeRule):
    rule_id = "PROBE_CASCADE_NETWORK_BUDGET"
    default_severity = Severity.WARNING

    def evaluate(self, endpoints: list[EndpointProbeResult]) -> list[Finding]:
        best_by_role: dict[str, EndpointProbeResult] = {}
        for ep in endpoints:
            if not ep.reachable or ep.role not in ("stt", "llm", "tts") or ep.warm_p50_ms is None:
                continue
            prev = best_by_role.get(ep.role)
            if prev is None or (ep.warm_p50_ms < (prev.warm_p50_ms or 1e9)):
                best_by_role[ep.role] = ep

        if len(best_by_role) < 2:
            return []

        total_warm = sum(ep.warm_p50_ms or 0.0 for ep in best_by_role.values())
        if total_warm < 180.0:
            return []

        sev = Severity.CRITICAL if total_warm >= 350.0 else Severity.WARNING
        breakdown = " + ".join(
            f"{role.upper()}({ep.warm_p50_ms:.0f}ms)"
            for role, ep in best_by_role.items()
        )
        worst = max(best_by_role.values(), key=lambda e: e.warm_p50_ms or 0.0)
        return [
            Finding(
                rule_id=self.rule_id,
                title=f"Cross-region cascade transit budget is {total_warm:.0f} ms per turn",
                severity=sev,
                category=Category.INFRA,
                evidence_grade=EvidenceGrade.PROBED_NETWORK,
                location=SourceLocation(file=f"cascade:{worst.host}"),
                impact=(
                    f"Pure network RTT across your voice cascade ({breakdown}) consumes {total_warm:.0f} ms "
                    "every turn before any STT/LLM/TTS model inference runs."
                ),
                fix=(
                    f"Co-locate the worker closer to your slowest hop ({worst.role.upper()} -> {worst.host} at "
                    f"{worst.warm_p50_ms or 0:.0f} ms RTT) or switch to same-region provider POPs."
                ),
                estimated_latency_ms=f"{total_warm:.0f} ms wire transit/turn",
            )
        ]


class CrossContinentHopRule(BaseProbeRule):
    rule_id = "PROBE_CROSS_REGION_HOP"
    default_severity = Severity.WARNING

    def evaluate(
        self,
        endpoints: list[EndpointProbeResult],
        origin: GeoLocation | None = None,
        *,
        topology_mode: str = "worker",
    ) -> list[Finding]:
        findings: list[Finding] = []
        if topology_mode == "managed_cloud":
            # Leg 1: Caller -> Managed Cloud server (measured directly from this host)
            server_ep = next((e for e in endpoints if e.role == "transport" and e.reachable), None)
            if (
                origin is not None
                and origin.continent_code
                and server_ep is not None
                and server_ep.continent_code
                and server_ep.warm_p50_ms is not None
                and server_ep.continent_code != origin.continent_code
                and server_ep.warm_p50_ms >= 80.0
            ):
                srv_loc = server_ep.region_label or server_ep.country_code or server_ep.host
                findings.append(
                    self.build_finding(
                        rule_id=self.rule_id,
                        title=(
                            f"Callers in {origin.label} are far from {server_ep.provider} server "
                            f"({srv_loc}: {server_ep.warm_p50_ms:.0f} ms)"
                        ),
                        severity=Severity.WARNING,
                        ep=server_ep,
                        impact=(
                            f"Your local/caller leg in {origin.label} connects across continents to "
                            f"{server_ep.provider}'s server in {srv_loc} (+{server_ep.warm_p50_ms:.0f} ms RTT)."
                        ),
                        fix=(
                            f"Expect ~{server_ep.warm_p50_ms:.0f} ms transport RTT for callers in {origin.label} "
                            "(callers in US/same region won't see this delay). For regional callers, pick a closer worker region."
                        ),
                        estimated_latency_ms=f"+{server_ep.warm_p50_ms:.0f} ms caller <-> server",
                    )
                )

            # Leg 2: Server region vs fixed-origin STT/LLM/TTS providers (ignoring local laptop CDN edge headers)
            if server_ep is not None and server_ep.continent_code:
                srv_loc = server_ep.region_label or server_ep.country_code or server_ep.host
                for ep in endpoints:
                    if not ep.reachable or ep.role not in ("stt", "llm", "tts"):
                        continue
                    if ep.cloud_provider and "Edge" in ep.cloud_provider:
                        continue
                    if ep.continent_code and ep.continent_code != server_ep.continent_code:
                        ep_loc = ep.region_label or ep.country_code or ep.host
                        findings.append(
                            self.build_finding(
                                rule_id=self.rule_id,
                                title=(
                                    f"Server ({srv_loc}) & {ep.provider} ({ep_loc}) are on different continents"
                                ),
                                severity=Severity.WARNING,
                                ep=ep,
                                impact=(
                                    f"{server_ep.provider}'s server runs in {srv_loc} while {ep.provider} "
                                    f"resolves in {ep_loc}, risking cross-ocean hops on every turn."
                                ),
                                fix=f"Co-locate your {ep.role.upper()} endpoint in {srv_loc}.",
                            )
                        )
            return findings

        if origin is None or not origin.continent_code:
            return []
        for ep in endpoints:
            if not ep.reachable or not ep.continent_code or ep.warm_p50_ms is None:
                continue
            if ep.continent_code != origin.continent_code and ep.warm_p50_ms >= 80.0:
                sev = Severity.CRITICAL if ep.warm_p50_ms >= 200.0 else Severity.WARNING
                ep_loc = ep.region_label or ep.country_code or ep.host
                findings.append(
                    self.build_finding(
                        rule_id=self.rule_id,
                        title=(
                            f"Cross-continent hop to {ep.provider} ({ep.role.upper()}): "
                            f"{origin.label} -> {ep_loc} ({ep.warm_p50_ms:.0f} ms)"
                        ),
                        severity=sev,
                        ep=ep,
                        impact=(
                            f"Your voice worker is in {origin.label}, while {ep.provider} ({ep.host}) "
                            f"answers in {ep_loc}. That distance adds ~{ep.warm_p50_ms:.0f} ms per network trip."
                        ),
                        fix=(
                            f"Deploy your voice worker in the same cloud region as {ep.provider} ({ep_loc}), "
                            f"or switch to a provider endpoint in {origin.label}."
                        ),
                        estimated_latency_ms=f"+{ep.warm_p50_ms:.0f} ms cross-continent hop",
                    )
                )
        return findings


PROBE_RULES: tuple[BaseProbeRule, ...] = (
    UnreachableEndpointRule(),
    HighTcpRttRule(),
    CrossContinentHopRule(),
    ColdReconnectPenaltyRule(),
    HighNetworkJitterRule(),
    TlsProxyOverheadRule(),
    CascadeNetworkBudgetRule(),
)


class ProbeRuleRegistry:
    """Evaluates ordered deterministic probe rules."""

    def __init__(
        self,
        rules: Sequence[BaseProbeRule] = PROBE_RULES,
        disabled_rule_ids: Iterable[str] = (),
    ) -> None:
        self._rules = tuple(rules)
        self._disabled = frozenset(disabled_rule_ids)

    def evaluate(
        self,
        endpoints: list[EndpointProbeResult],
        *,
        origin: GeoLocation | None = None,
        topology_mode: str = "worker",
    ) -> list[Finding]:
        # In managed_cloud mode, only Caller -> Managed Server RTT is measured from this host;
        # skip low-level keep-alive/jitter noise on managed SaaS gateways unless it fails or crosses continents.
        if topology_mode == "managed_cloud":
            findings: list[Finding] = []
            for rule in self._rules:
                if rule.rule_id in self._disabled:
                    continue
                if isinstance(rule, CrossContinentHopRule):
                    findings.extend(rule.evaluate(endpoints, origin=origin, topology_mode="managed_cloud"))
                elif isinstance(rule, UnreachableEndpointRule):
                    findings.extend(rule.evaluate(endpoints))
            rank = {Severity.CRITICAL: 0, Severity.WARNING: 1, Severity.INFO: 2}
            findings.sort(key=lambda f: (rank[f.severity], f.rule_id))
            return findings

        findings = []
        for rule in self._rules:
            if rule.rule_id in self._disabled:
                continue
            if isinstance(rule, CrossContinentHopRule):
                findings.extend(rule.evaluate(endpoints, origin=origin, topology_mode=topology_mode))
            else:
                findings.extend(rule.evaluate(endpoints))
        rank = {Severity.CRITICAL: 0, Severity.WARNING: 1, Severity.INFO: 2}
        findings.sort(key=lambda f: (rank[f.severity], f.rule_id))
        return findings
