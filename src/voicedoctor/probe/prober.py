"""Async stdlib DNS, TCP, TLS, and HTTP/WebSocket handshake prober."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import os
import re
import socket
import ssl
import time
from abc import ABC, abstractmethod
from typing import Iterable

from voicedoctor.probe.endpoints import EndpointTarget
from voicedoctor.schema import EndpointProbeResult

_STATUS_RE = re.compile(rb"^HTTP/\d\.\d\s+(\d{3})")
_EDGE_HEADER_NAMES = (
    "cf-ray",
    "fly-region",
    "x-amz-cf-pop",
    "x-region",
    "x-served-by",
    "x-vercel-id",
    "server",
)


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def _extract_edge_hint(raw_headers: bytes) -> tuple[int | None, str | None]:
    lines = raw_headers.decode("latin-1", errors="ignore").split("\r\n")
    status_code: int | None = None
    if lines:
        m = _STATUS_RE.match(lines[0].encode("latin-1", errors="ignore"))
        if m:
            status_code = int(m.group(1))

    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()

    hints: list[str] = []
    for key in _EDGE_HEADER_NAMES:
        val = headers.get(key)
        if not val:
            continue
        if key == "cf-ray" and "-" in val:
            hints.append(f"cf:{val.split('-')[-1]}")
        elif key == "server" and hints:
            # Skip generic Server header if we already captured a specific POP/region header
            continue
        else:
            hints.append(f"{key}={val[:24]}")
        if len(hints) >= 2:
            break

    return status_code, (", ".join(hints) if hints else None)


class BaseEndpointProber(ABC):
    """Abstract contract for probing resolved endpoints."""

    @abstractmethod
    async def probe_all(
        self,
        targets: Iterable[EndpointTarget],
        *,
        samples: int = 5,
        timeout_secs: float = 5.0,
    ) -> list[EndpointProbeResult]:
        """Measure cold handshake and warm RTT metrics for all targets."""


class AsyncNetworkProber(BaseEndpointProber):
    """Stdlib asyncio prober measuring DNS, TCP, TLS, and HTTP/WS Upgrade handshakes."""

    def __init__(self, max_concurrency: int = 8) -> None:
        self._max_concurrency = max(1, max_concurrency)

    async def probe_all(
        self,
        targets: Iterable[EndpointTarget],
        *,
        samples: int = 5,
        timeout_secs: float = 5.0,
    ) -> list[EndpointProbeResult]:
        target_list = list(targets)
        if not target_list:
            return []
        sem = asyncio.Semaphore(self._max_concurrency)

        async def _run_one(target: EndpointTarget) -> EndpointProbeResult:
            async with sem:
                return await self.probe_one(
                    target,
                    samples=max(1, samples),
                    timeout_secs=timeout_secs,
                )

        return list(await asyncio.gather(*(_run_one(t) for t in target_list)))

    async def probe_one(
        self,
        target: EndpointTarget,
        *,
        samples: int = 5,
        timeout_secs: float = 5.0,
    ) -> EndpointProbeResult:
        loop = asyncio.get_running_loop()

        # 1. DNS resolution
        try:
            t_dns_start = time.perf_counter()
            addrinfos = await asyncio.wait_for(
                loop.getaddrinfo(
                    target.host,
                    target.port,
                    type=socket.SOCK_STREAM,
                    proto=socket.IPPROTO_TCP,
                ),
                timeout=timeout_secs,
            )
            dns_ms = 0.0 if _is_ip_literal(target.host) else round((time.perf_counter() - t_dns_start) * 1000.0, 2)
        except Exception as exc:
            return self._failed(target, f"DNS resolution failed: {exc}")

        if not addrinfos:
            return self._failed(target, "DNS returned no addresses.")

        # Prefer IPv4 first when both IPv4 & IPv6 exist to avoid slow IPv6 blackholes
        addrinfos = sorted(addrinfos, key=lambda info: 0 if info[0] == socket.AF_INET else 1)

        # 2. Cold TCP + optional TLS + HTTP/WebSocket handshake (trying candidate IPs)
        chosen_info = addrinfos[0]
        resolved_ip = str(chosen_info[4][0])
        tcp_ms: float | None = None
        tls_ms: float | None = None
        handshake_ms: float | None = None
        status_code: int | None = None
        edge_hint: str | None = None
        last_error: str | None = None

        for info in addrinfos[:4]:
            family, socktype, proto, _, sockaddr = info
            resolved_ip = str(sockaddr[0])
            sock: socket.socket | None = None
            writer: asyncio.StreamWriter | None = None
            try:
                sock = socket.socket(family, socktype, proto)
                sock.setblocking(False)
                t_tcp_start = time.perf_counter()
                await asyncio.wait_for(loop.sock_connect(sock, sockaddr), timeout=timeout_secs)
                tcp_ms = round((time.perf_counter() - t_tcp_start) * 1000.0, 2)

                use_tls = target.scheme in ("https", "wss")
                if use_tls:
                    ssl_ctx = ssl.create_default_context()
                    t_tls_start = time.perf_counter()
                    reader, writer = await asyncio.wait_for(
                        asyncio.open_connection(
                            sock=sock,
                            ssl=ssl_ctx,
                            server_hostname=target.host,
                        ),
                        timeout=timeout_secs,
                    )
                    sock = None  # Owned by StreamWriter now
                    tls_ms = round((time.perf_counter() - t_tls_start) * 1000.0, 2)
                else:
                    reader, writer = await asyncio.open_connection(sock=sock)
                    sock = None
                    tls_ms = 0.0

                req_bytes = self._build_handshake_request(target)
                t_hs_start = time.perf_counter()
                writer.write(req_bytes)
                await asyncio.wait_for(writer.drain(), timeout=timeout_secs)
                raw_resp = await asyncio.wait_for(
                    self._read_headers(reader),
                    timeout=timeout_secs,
                )
                handshake_ms = round((time.perf_counter() - t_hs_start) * 1000.0, 2)
                if raw_resp:
                    status_code, edge_hint = _extract_edge_hint(raw_resp)

                chosen_info = info
                last_error = None
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            finally:
                if writer is not None:
                    try:
                        writer.close()
                        await asyncio.wait_for(writer.wait_closed(), timeout=0.5)
                    except Exception:
                        pass
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass

        if last_error is not None or tcp_ms is None:
            return EndpointProbeResult(
                role=target.role,
                provider=target.provider,
                url=target.url,
                host=target.host,
                port=target.port,
                scheme=target.scheme,
                source=target.source,
                resolved_ip=resolved_ip,
                dns_ms=dns_ms,
                reachable=False,
                error=last_error or "Connection failed",
            )

        cold_total_ms = round(dns_ms + tcp_ms + (tls_ms or 0.0) + (handshake_ms or 0.0), 2)

        # 3. Warm steady-state 1-RTT TCP samples against the working resolved address
        warm_rtts: list[float] = []
        family, socktype, proto, _, sockaddr = chosen_info
        for _ in range(samples):
            w_sock: socket.socket | None = None
            try:
                w_sock = socket.socket(family, socktype, proto)
                w_sock.setblocking(False)
                t0 = time.perf_counter()
                await asyncio.wait_for(loop.sock_connect(w_sock, sockaddr), timeout=timeout_secs)
                warm_rtts.append(round((time.perf_counter() - t0) * 1000.0, 2))
            except Exception:
                continue
            finally:
                if w_sock is not None:
                    try:
                        w_sock.close()
                    except Exception:
                        pass

        if not warm_rtts:
            warm_rtts = [tcp_ms]

        warm_p50 = round(_percentile(warm_rtts, 50.0), 2)
        warm_p95 = round(_percentile(warm_rtts, 95.0), 2)
        jitter = round(max(0.0, warm_p95 - warm_p50), 2)
        reconnect_tax = round(max(0.0, cold_total_ms - warm_p50), 2)

        return EndpointProbeResult(
            role=target.role,
            provider=target.provider,
            url=target.url,
            host=target.host,
            port=target.port,
            scheme=target.scheme,
            source=target.source,
            resolved_ip=resolved_ip,
            dns_ms=dns_ms,
            tcp_ms=tcp_ms,
            tls_ms=tls_ms,
            handshake_ms=handshake_ms,
            cold_total_ms=cold_total_ms,
            warm_rtts_ms=warm_rtts,
            warm_p50_ms=warm_p50,
            warm_p95_ms=warm_p95,
            jitter_ms=jitter,
            reconnect_tax_ms=reconnect_tax,
            edge_hint=edge_hint,
            status_code=status_code,
            reachable=True,
        )

    @staticmethod
    def _build_handshake_request(target: EndpointTarget) -> bytes:
        host_header = target.host if target.port in (80, 443) else f"{target.host}:{target.port}"
        if target.scheme in ("ws", "wss"):
            ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
            return (
                f"GET {target.path} HTTP/1.1\r\n"
                f"Host: {host_header}\r\n"
                f"Upgrade: websocket\r\n"
                f"Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                f"Sec-WebSocket-Version: 13\r\n"
                f"User-Agent: voicedoctor-probe/0.1.0\r\n\r\n"
            ).encode("ascii")
        return (
            f"HEAD {target.path} HTTP/1.1\r\n"
            f"Host: {host_header}\r\n"
            f"Connection: close\r\n"
            f"User-Agent: voicedoctor-probe/0.1.0\r\n\r\n"
        ).encode("ascii")

    @staticmethod
    async def _read_headers(reader: asyncio.StreamReader) -> bytes:
        try:
            return await reader.readuntil(b"\r\n\r\n")
        except asyncio.IncompleteReadError as exc:
            return exc.partial
        except asyncio.LimitOverrunError:
            return await reader.read(4096)

    @staticmethod
    def _failed(target: EndpointTarget, error: str) -> EndpointProbeResult:
        return EndpointProbeResult(
            role=target.role,
            provider=target.provider,
            url=target.url,
            host=target.host,
            port=target.port,
            scheme=target.scheme,
            source=target.source,
            reachable=False,
            error=error,
        )
