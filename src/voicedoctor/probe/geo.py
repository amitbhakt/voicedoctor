"""Lightweight zero-dependency IP, cloud region, and CDN POP geo-mapper."""

from __future__ import annotations

import ipaddress
import json
import re
from dataclasses import dataclass
from typing import Any, Callable
from urllib.request import Request, urlopen

from voicedoctor.schema import EndpointProbeResult

# Airport/POP 3-letter codes used by Cloudflare (cf-ray), AWS CloudFront (x-amz-cf-pop), & Fly.io
_POP_LOCATIONS: dict[str, tuple[str, str, str]] = {
    "DEL": ("Delhi, India", "IN", "AS"),
    "BOM": ("Mumbai, India", "IN", "AS"),
    "BLR": ("Bengaluru, India", "IN", "AS"),
    "MAA": ("Chennai, India", "IN", "AS"),
    "HYD": ("Hyderabad, India", "IN", "AS"),
    "CCU": ("Kolkata, India", "IN", "AS"),
    "AMD": ("Ahmedabad, India", "IN", "AS"),
    "SIN": ("Singapore", "SG", "AS"),
    "NRT": ("Tokyo, Japan", "JP", "AS"),
    "HND": ("Tokyo, Japan", "JP", "AS"),
    "ICN": ("Seoul, South Korea", "KR", "AS"),
    "HKG": ("Hong Kong", "HK", "AS"),
    "DXB": ("Dubai, UAE", "AE", "AS"),
    "BAH": ("Bahrain", "BH", "AS"),
    "LHR": ("London, UK", "GB", "EU"),
    "FRA": ("Frankfurt, Germany", "DE", "EU"),
    "AMS": ("Amsterdam, Netherlands", "NL", "EU"),
    "CDG": ("Paris, France", "FR", "EU"),
    "DUB": ("Dublin, Ireland", "IE", "EU"),
    "MAD": ("Madrid, Spain", "ES", "EU"),
    "ZRH": ("Zurich, Switzerland", "CH", "EU"),
    "ARN": ("Stockholm, Sweden", "SE", "EU"),
    "IAD": ("Ashburn (US-East), USA", "US", "NA"),
    "EWR": ("Newark (US-East), USA", "US", "NA"),
    "JFK": ("New York, USA", "US", "NA"),
    "ATL": ("Atlanta, USA", "US", "NA"),
    "ORD": ("Chicago, USA", "US", "NA"),
    "DFW": ("Dallas, USA", "US", "NA"),
    "MIA": ("Miami, USA", "US", "NA"),
    "SJC": ("San Jose (US-West), USA", "US", "NA"),
    "SFO": ("San Francisco, USA", "US", "NA"),
    "LAX": ("Los Angeles, USA", "US", "NA"),
    "SEA": ("Seattle, USA", "US", "NA"),
    "YYZ": ("Toronto, Canada", "CA", "NA"),
    "GRU": ("Sao Paulo, Brazil", "BR", "SA"),
    "SYD": ("Sydney, Australia", "AU", "OC"),
    "MEL": ("Melbourne, Australia", "AU", "OC"),
}

_ASN_CLOUD_HINTS: tuple[tuple[str, str], ...] = (
    ("amazon", "AWS"),
    ("aws", "AWS"),
    ("google", "GCP"),
    ("microsoft", "Azure"),
    ("azure", "Azure"),
    ("cloudflare", "Cloudflare"),
    ("fastly", "Fastly"),
    ("digitalocean", "DigitalOcean"),
    ("oracle", "Oracle Cloud"),
    ("hetzner", "Hetzner"),
    ("linode", "Akamai/Linode"),
    ("akamai", "Akamai"),
    ("vultr", "Vultr"),
    ("fly.io", "Fly.io"),
)

_POP_CODE_RE = re.compile(r"\b([A-Z]{3})(?:\d|$|-| )")


@dataclass(frozen=True)
class GeoLocation:
    """Resolved location/region info for the caller host or a probed endpoint."""

    label: str
    country_code: str | None = None
    continent_code: str | None = None
    cloud_provider: str | None = None
    source: str = "inferred"  # edge_pop | ip_geo | host_hint | local


def _normalize_cloud_provider(text: str | None) -> str | None:
    if not text:
        return None
    low = text.lower()
    for needle, label in _ASN_CLOUD_HINTS:
        if needle in low:
            return label
    return None


def _is_local_ip(ip_str: str | None) -> bool:
    if not ip_str:
        return False
    try:
        addr = ipaddress.ip_address(ip_str)
        return addr.is_loopback or addr.is_private or addr.is_link_local
    except ValueError:
        return False


def infer_edge_pop_location(edge_hint: str | None, host: str) -> GeoLocation | None:
    """Resolve CDN/edge header codes or hostname region hints offline."""
    if edge_hint:
        # Examples: "cf:DEL", "x-amz-cf-pop=DEL51-P2", "fly-region=iad"
        upper = edge_hint.upper()
        for part in re.split(r"[:=,\s]+", upper):
            code = part[:3]
            if len(code) == 3 and code in _POP_LOCATIONS:
                place, cc, cont = _POP_LOCATIONS[code]
                cloud = "Cloudflare Edge" if "CF:" in upper else ("AWS Edge" if "AMZ" in upper else ("Fly.io" if "FLY" in upper else None))
                label = f"{place} ({cloud})" if cloud else place
                return GeoLocation(
                    label=label,
                    country_code=cc,
                    continent_code=cont,
                    cloud_provider=cloud,
                    source="edge_pop",
                )

    low_host = host.lower()
    if any(tag in low_host for tag in ("eu2.", ".eu.", "eu-central", "eu-west")):
        return GeoLocation(label="Europe", continent_code="EU", source="host_hint")
    if any(tag in low_host for tag in ("ap-south", ".in.")):
        return GeoLocation(label="India / South Asia", country_code="IN", continent_code="AS", source="host_hint")
    if any(tag in low_host for tag in ("us-east", "us-west")):
        return GeoLocation(label="United States", country_code="US", continent_code="NA", source="host_hint")
    return None


class GeoResolver:
    """Resolves caller origin and endpoint IP regions using stdlib HTTP with strict timeout."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        timeout_secs: float = 1.5,
        fetcher: Callable[[str, bytes | None, float], Any] | None = None,
    ) -> None:
        self._enabled = enabled
        self._timeout = timeout_secs
        self._fetcher = fetcher or self._default_fetch
        self._origin_cache: GeoLocation | None = None
        self._ip_cache: dict[str, GeoLocation] = {}

    @staticmethod
    def _default_fetch(url: str, body: bytes | None, timeout: float) -> Any:
        headers = {"Accept": "application/json", "User-Agent": "voicedoctor/0.1.0"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = Request(url, data=body, headers=headers, method="POST" if body is not None else "GET")
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def lookup_origin(self) -> GeoLocation | None:
        if not self._enabled:
            return None
        if self._origin_cache is not None:
            return self._origin_cache
        try:
            data = self._fetcher(
                "http://ip-api.com/json/?fields=status,country,countryCode,continentCode,regionName,city,isp,org",
                None,
                self._timeout,
            )
            if isinstance(data, dict) and data.get("status") == "success":
                loc = self._parse_ip_api_row(data, source="ip_geo")
                self._origin_cache = loc
                return loc
        except Exception:
            pass
        return None

    def lookup_ips_batch(self, ips: list[str]) -> dict[str, GeoLocation]:
        if not self._enabled or not ips:
            return {}
        missing = [ip for ip in ips if ip not in self._ip_cache and not _is_local_ip(ip)]
        if missing:
            payload = json.dumps(
                [
                    {
                        "query": ip,
                        "fields": "query,status,country,countryCode,continentCode,regionName,city,isp,org",
                    }
                    for ip in missing[:50]
                ]
            ).encode("utf-8")
            try:
                rows = self._fetcher("http://ip-api.com/batch", payload, self._timeout)
                if isinstance(rows, list):
                    for row in rows:
                        if isinstance(row, dict) and row.get("status") == "success" and row.get("query"):
                            self._ip_cache[str(row["query"])] = self._parse_ip_api_row(row, source="ip_geo")
            except Exception:
                pass
        return {ip: self._ip_cache[ip] for ip in ips if ip in self._ip_cache}

    def annotate(
        self,
        endpoints: list[EndpointProbeResult],
    ) -> tuple[GeoLocation | None, list[EndpointProbeResult]]:
        """Attach origin & per-endpoint region/cloud labels in-place."""
        origin = self.lookup_origin()

        ips_needing_lookup: list[str] = []
        edge_matches: dict[int, GeoLocation] = {}
        for idx, ep in enumerate(endpoints):
            if _is_local_ip(ep.resolved_ip) or ep.host in ("localhost", "127.0.0.1", "::1"):
                ep.region_label = "This machine (Local)"
                ep.cloud_provider = "Local"
                if origin:
                    ep.country_code = origin.country_code
                    ep.continent_code = origin.continent_code
                continue

            edge_geo = infer_edge_pop_location(ep.edge_hint, ep.host)
            if edge_geo is not None:
                edge_matches[idx] = edge_geo
                ep.region_label = edge_geo.label
                ep.country_code = edge_geo.country_code
                ep.continent_code = edge_geo.continent_code
                ep.cloud_provider = edge_geo.cloud_provider

            if idx not in edge_matches and ep.resolved_ip and ep.reachable:
                ips_needing_lookup.append(ep.resolved_ip)

        ip_geos = self.lookup_ips_batch(ips_needing_lookup)
        for idx, ep in enumerate(endpoints):
            if idx in edge_matches or ep.region_label:
                continue
            if ep.resolved_ip and ep.resolved_ip in ip_geos:
                geo = ip_geos[ep.resolved_ip]
                ep.region_label = geo.label
                ep.country_code = geo.country_code
                ep.continent_code = geo.continent_code
                ep.cloud_provider = geo.cloud_provider

        return origin, endpoints

    @staticmethod
    def _parse_ip_api_row(row: dict[str, Any], *, source: str) -> GeoLocation:
        city = str(row.get("city") or "").strip()
        country = str(row.get("country") or "").strip()
        cc = str(row.get("countryCode") or "").strip() or None
        cont = str(row.get("continentCode") or "").strip() or None
        cloud = _normalize_cloud_provider(f"{row.get('isp', '')} {row.get('org', '')}")

        parts = [p for p in (city, country) if p]
        base_place = ", ".join(parts) if parts else (country or "Cloud")
        label = f"{base_place} ({cloud})" if cloud else base_place
        return GeoLocation(
            label=label,
            country_code=cc,
            continent_code=cont,
            cloud_provider=cloud,
            source=source,
        )
