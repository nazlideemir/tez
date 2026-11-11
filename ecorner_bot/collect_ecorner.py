#!/usr/bin/env python3
"""Stanford eCorner metadata and permitted-transcript collector.

The collector is intentionally conservative:

* it reads and enforces robots.txt, including ``*`` and ``$`` patterns;
* it never offers an ``ignore robots`` switch;
* it observes the published crawl delay;
* it stores downloaded transcript files outside the public CSV outputs;
* it marks redistribution as disallowed unless an item-specific licence is
  verified separately.

This is a research helper, not a legal determination.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup


BASE_URL = "https://stvp.stanford.edu"
TERMS_URL = "https://www.stanford.edu/terms"
DEFAULT_OUTPUT = Path("ecorner_output")
ALLOWED_HOST_SUFFIX = ".stanford.edu"

SOURCE_REGISTRY_FIELDS = [
    "record_type",
    "source_id",
    "source_platform",
    "source_title",
    "source_url",
    "transcript_url",
    "publication_date",
    "access_date",
    "speaker_name",
    "speaker_role",
    "founder_id",
    "company_name",
    "company_id",
    "sector",
    "company_stage",
    "source_type",
    "language",
    "transcript_available",
    "transcript_method",
    "speaker_attributed",
    "founder_verified",
    "license_type",
    "license_url",
    "redistribution_allowed",
    "citation_text",
    "verification_status",
    "verified_by",
    "verification_date",
    "verification_notes",
]

CATALOG_FIELDS = [
    "source_id",
    "source_title",
    "source_url",
    "publication_date",
    "accessed_at",
    "source_type",
    "series",
    "season",
    "episode",
    "duration",
    "topics",
    "summary",
    "speaker_name",
    "speaker_role",
    "company_name",
    "founder_candidate",
    "transcript_url",
    "transcript_robots_allowed",
    "transcript_fetch_status",
    "transcript_local_path",
    "transcript_sha256",
    "license_status",
    "redistribution_allowed",
    "review_notes",
]


def clean_text(value: str | None) -> str:
    return " ".join((value or "").split())


def stable_id(prefix: str, value: str, length: int = 10) -> str:
    digest = hashlib.sha256(value.strip().casefold().encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:length].upper()}"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def local_date() -> str:
    return datetime.now().astimezone().date().isoformat()


@dataclass(frozen=True)
class RobotsRule:
    allow: bool
    pattern: str

    @property
    def specificity(self) -> int:
        return len(self.pattern.replace("*", "").rstrip("$"))

    def matches(self, path_and_query: str) -> bool:
        pattern = self.pattern
        if not pattern:
            return False
        end_anchored = pattern.endswith("$")
        if end_anchored:
            pattern = pattern[:-1]
        expression = re.escape(pattern).replace(r"\*", ".*")
        expression = "^" + expression + ("$" if end_anchored else "")
        return re.search(expression, path_and_query) is not None


@dataclass
class RobotsPolicy:
    origin: str
    robots_url: str
    fetched_url: str = ""
    status_code: int | None = None
    rules: list[RobotsRule] = field(default_factory=list)
    crawl_delay: float = 0.0
    sha256: str = ""
    available: bool = False
    error: str = ""

    def can_fetch(self, url: str) -> bool:
        if not self.available:
            return False
        parsed = urlsplit(url)
        path_and_query = parsed.path or "/"
        if parsed.query:
            path_and_query += "?" + parsed.query
        matches = [rule for rule in self.rules if rule.matches(path_and_query)]
        if not matches:
            return True
        longest = max(rule.specificity for rule in matches)
        tied = [rule for rule in matches if rule.specificity == longest]
        return any(rule.allow for rule in tied)


def parse_robots(text: str, user_agent: str, origin: str, robots_url: str) -> RobotsPolicy:
    """Parse the subset of RFC 9309 needed by this collector.

    Python's urllib.robotparser does not reliably honour wildcard rules such
    as ``/*/printable/print``. eCorner uses exactly that rule, so it is parsed
    here explicitly.
    """

    groups: list[tuple[list[str], list[tuple[str, str]]]] = []
    agents: list[str] = []
    directives: list[tuple[str, str]] = []

    def finish_group() -> None:
        nonlocal agents, directives
        if agents:
            groups.append((agents, directives))
        agents = []
        directives = []

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().casefold()
        value = value.strip()
        if key == "user-agent":
            if directives:
                finish_group()
            agents.append(value.casefold())
        elif agents and key in {"allow", "disallow", "crawl-delay"}:
            directives.append((key, value))
    finish_group()

    ua = user_agent.casefold()
    specific = [
        group
        for group in groups
        if any(agent != "*" and ua.startswith(agent) for agent in group[0])
    ]
    applicable = specific or [group for group in groups if "*" in group[0]]

    rules: list[RobotsRule] = []
    delays: list[float] = []
    for _, items in applicable:
        for key, value in items:
            if key == "crawl-delay":
                try:
                    delays.append(float(value))
                except ValueError:
                    continue
            elif key == "allow" and value:
                rules.append(RobotsRule(True, value))
            elif key == "disallow" and value:
                rules.append(RobotsRule(False, value))

    return RobotsPolicy(
        origin=origin,
        robots_url=robots_url,
        rules=rules,
        crawl_delay=max(delays, default=0.0),
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        available=True,
    )


@dataclass
class FetchResult:
    requested_url: str
    final_url: str = ""
    status: str = ""
    status_code: int | None = None
    content_type: str = ""
    content: bytes = b""
    error: str = ""


class PoliteStanfordClient:
    def __init__(self, contact: str, requested_delay: float = 30.0, timeout: int = 30):
        self.product = "ThesisResearchBot"
        self.user_agent = f"{self.product}/1.0 (non-commercial academic research; {contact})"
        self.requested_delay = requested_delay
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml,application/pdf,text/plain;q=0.9,*/*;q=0.5",
            }
        )
        self.policies: dict[str, RobotsPolicy] = {}
        self.last_request_at: dict[str, float] = {}
        self.request_count = 0

    @staticmethod
    def _origin(url: str) -> str:
        parsed = urlsplit(url)
        return f"{parsed.scheme}://{parsed.netloc}"

    @staticmethod
    def _validate_host(url: str) -> None:
        host = (urlsplit(url).hostname or "").casefold()
        if host != "stanford.edu" and not host.endswith(ALLOWED_HOST_SUFFIX):
            raise ValueError(f"Stanford dışındaki alan adına istek engellendi: {host}")

    def policy_for(self, url: str) -> RobotsPolicy:
        self._validate_host(url)
        origin = self._origin(url)
        if origin in self.policies:
            return self.policies[origin]

        robots_url = origin + "/robots.txt"
        policy = RobotsPolicy(origin=origin, robots_url=robots_url)
        try:
            response = self.session.get(robots_url, timeout=self.timeout, allow_redirects=True)
            self.request_count += 1
            self.last_request_at[origin] = time.monotonic()
            policy.fetched_url = response.url
            policy.status_code = response.status_code
            if response.status_code == 200:
                parsed = parse_robots(response.text, self.product, origin, robots_url)
                parsed.fetched_url = response.url
                parsed.status_code = response.status_code
                policy = parsed
            else:
                policy.error = (
                    f"robots.txt HTTP {response.status_code}; güvenli varsayım olarak otomatik erişim kapatıldı"
                )
        except requests.RequestException as exc:
            policy.error = f"robots.txt okunamadı: {exc}"
        self.policies[origin] = policy
        return policy

    def can_fetch(self, url: str) -> tuple[bool, RobotsPolicy]:
        policy = self.policy_for(url)
        return policy.can_fetch(url), policy

    def _wait(self, origin: str, policy: RobotsPolicy) -> None:
        delay = max(self.requested_delay, policy.crawl_delay)
        last = self.last_request_at.get(origin)
        if last is None or delay <= 0:
            return
        remaining = delay - (time.monotonic() - last)
        if remaining > 0:
            print(f"  Siteyi yormamak için {remaining:.1f} saniye bekleniyor...", flush=True)
            time.sleep(remaining)

    def get(self, url: str, max_redirects: int = 5) -> FetchResult:
        requested = url
        current = url
        for _ in range(max_redirects + 1):
            try:
                self._validate_host(current)
            except ValueError as exc:
                return FetchResult(requested_url=requested, final_url=current, status="blocked_host", error=str(exc))

            allowed, policy = self.can_fetch(current)
            if not allowed:
                return FetchResult(
                    requested_url=requested,
                    final_url=current,
                    status="blocked_by_robots",
                    error=policy.error or f"robots.txt bu yolu otomatik erişime kapatıyor: {current}",
                )

            origin = self._origin(current)
            self._wait(origin, policy)
            try:
                response = self.session.get(current, timeout=self.timeout, allow_redirects=False)
                self.request_count += 1
                self.last_request_at[origin] = time.monotonic()
            except requests.RequestException as exc:
                return FetchResult(
                    requested_url=requested,
                    final_url=current,
                    status="request_error",
                    error=str(exc),
                )

            if response.is_redirect or response.is_permanent_redirect:
                location = response.headers.get("Location")
                if not location:
                    return FetchResult(
                        requested_url=requested,
                        final_url=current,
                        status="redirect_without_location",
                        status_code=response.status_code,
                    )
                current = urljoin(current, location)
                continue

            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().casefold()
            return FetchResult(
                requested_url=requested,
                final_url=response.url,
                status="ok" if response.ok else "http_error",
                status_code=response.status_code,
                content_type=content_type,
                content=response.content,
                error="" if response.ok else f"HTTP {response.status_code}",
            )

        return FetchResult(
            requested_url=requested,
            final_url=current,
            status="too_many_redirects",
            error=f"{max_redirects} yönlendirme sınırı aşıldı",
        )


@dataclass
class Episode:
    source_id: str
    source_title: str
    source_url: str
    publication_date: str
    accessed_at: str
    source_type: str
    series: str
    season: str
    episode: str
    duration: str
    topics: str
    summary: str
    speaker_name: str
    speaker_role: str
    company_name: str
    founder_candidate: str
    transcript_url: str
    transcript_robots_allowed: str = ""
    transcript_fetch_status: str = "not_checked"
    transcript_local_path: str = ""
    transcript_sha256: str = ""
    license_status: str = (
        "Stanford general terms: personal non-commercial download; item-specific licence not verified"
    )
    redistribution_allowed: str = "No"
    review_notes: str = "Verify founder identity and item-specific licence before corpus inclusion."


def child_value(node: BeautifulSoup | object, selector: str) -> str:
    element = node.select_one(selector) if hasattr(node, "select_one") else None
    return clean_text(element.get_text(" ", strip=True)) if element else ""


def infer_media_type(soup: BeautifulSoup, title: str) -> str:
    embed = soup.select_one(".node-stanford-media-su-media-audio-video iframe[src]")
    src = (embed.get("src", "") if embed else "").casefold()
    if any(token in src for token in ("art19.com", "soundcloud.com", "spotify.com", "podcast")):
        return "Podcast"
    if any(token in src for token in ("youtube.com", "youtu.be", "vimeo.com", "kaltura")):
        return "Video"
    if "entire talk" in title.casefold():
        return "Video"
    return "Audio/Visual"


def parse_people(soup: BeautifulSoup) -> tuple[str, str, str, str]:
    people: list[tuple[str, str]] = []
    for item in soup.select(".media-content.related-person li"):
        anchor = item.find("a")
        name = clean_text(anchor.get_text(" ", strip=True) if anchor else "")
        whole = clean_text(item.get_text(" ", strip=True))
        role = whole[len(name) :].lstrip(" ,") if name and whole.startswith(name) else whole
        if name:
            people.append((name, role))

    names = "; ".join(name for name, _ in people)
    roles = "; ".join(role for _, role in people)
    founder_roles = [(name, role) for name, role in people if re.search(r"\b(co-?founder|founder)\b", role, re.I)]
    founder_candidate = "Yes" if founder_roles else "No"

    company = ""
    if founder_roles:
        role = founder_roles[0][1]
        parts = [part.strip() for part in role.split(",") if part.strip()]
        if len(parts) >= 2:
            company = parts[-1]
    return names, roles, company, founder_candidate


def parse_episode(html: bytes | str, source_url: str) -> Episode:
    soup = BeautifulSoup(html, "html.parser")
    title = child_value(soup, "h1")
    if not title:
        raise ValueError(f"Sayfa başlığı bulunamadı: {source_url}")

    date_node = soup.select_one(".su-media-date time[datetime]")
    publication_date = (date_node.get("datetime", "")[:10] if date_node else "")
    summary = child_value(soup, ".su-media-dek")
    duration_node = soup.select_one(".su-media-duration")
    duration = ""
    if duration_node:
        values = [clean_text(node.get_text(" ", strip=True)) for node in duration_node.find_all("div", recursive=False)]
        duration = values[-1] if values else clean_text(duration_node.get_text(" ", strip=True)).replace("Duration", "").strip()

    series_node = soup.select_one(".su-media-series")
    series = ""
    if series_node:
        values = [clean_text(node.get_text(" ", strip=True)) for node in series_node.find_all("div", recursive=False)]
        series = values[-1] if values else clean_text(series_node.get_text(" ", strip=True)).replace("Part of Series", "").strip()

    transcript_link = None
    for anchor in soup.find_all("a", href=True):
        if "transcript" in clean_text(anchor.get_text(" ", strip=True)).casefold():
            transcript_link = anchor
            break
    transcript_url = urljoin(source_url, transcript_link["href"]) if transcript_link else ""

    names, roles, company, founder_candidate = parse_people(soup)
    topics = child_value(soup, ".su-media-types")
    return Episode(
        source_id=stable_id("STAN", source_url),
        source_title=title,
        source_url=source_url,
        publication_date=publication_date,
        accessed_at=utc_now_iso(),
        source_type=infer_media_type(soup, title),
        series=series,
        season=child_value(soup, ".su-media-season"),
        episode=child_value(soup, ".su-media-episode"),
        duration=duration,
        topics=topics,
        summary=summary,
        speaker_name=names,
        speaker_role=roles,
        company_name=company,
        founder_candidate=founder_candidate,
        transcript_url=transcript_url,
    )


def sitemap_urls(xml_content: bytes) -> list[str]:
    root = ET.fromstring(xml_content)
    locations: list[str] = []
    for element in root.iter():
        if element.tag.endswith("loc") and element.text:
            locations.append(element.text.strip())
    return locations


def discover_episode_urls(
    client: PoliteStanfordClient,
    sitemap_pages: int,
    contains: list[str],
) -> list[str]:
    discovered: list[str] = []
    terms = [term.casefold() for term in contains if term.strip()]
    for page in range(1, sitemap_pages + 1):
        url = f"{BASE_URL}/sitemap.xml?page={page}"
        print(f"Sitemap okunuyor: {url}", flush=True)
        result = client.get(url)
        if result.status != "ok":
            print(f"  Sitemap atlandı: {result.status} {result.error}", file=sys.stderr)
            continue
        for candidate in sitemap_urls(result.content):
            parsed = urlsplit(candidate)
            if parsed.netloc != "stvp.stanford.edu" or not parsed.path.startswith("/av/"):
                continue
            haystack = parsed.path.casefold()
            if terms and not any(term in haystack for term in terms):
                continue
            if candidate not in discovered:
                discovered.append(candidate)
    return discovered


def is_episode_url(url: str) -> bool:
    parsed = urlsplit(url)
    return (
        parsed.scheme == "https"
        and parsed.netloc == "stvp.stanford.edu"
        and parsed.path.startswith("/av/")
    )


def extract_transcript_text(content: bytes, content_type: str) -> str:
    if content_type == "application/pdf":
        try:
            from io import BytesIO

            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF metni için 'pip install pypdf' çalıştırın") from exc
        reader = PdfReader(BytesIO(content))
        return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()

    soup = BeautifulSoup(content, "html.parser")
    container = soup.select_one("main, article, .node--stanford-media") or soup.body or soup
    for tag in container.select("script, style, nav, footer, form"):
        tag.decompose()
    lines = [clean_text(line) for line in container.get_text("\n").splitlines()]
    return "\n".join(line for line in lines if line)


def process_transcript(
    client: PoliteStanfordClient,
    episode: Episode,
    output_dir: Path,
    download_allowed: bool,
) -> None:
    if not episode.transcript_url:
        episode.transcript_robots_allowed = "Not applicable"
        episode.transcript_fetch_status = "no_transcript_link"
        return

    allowed, policy = client.can_fetch(episode.transcript_url)
    episode.transcript_robots_allowed = "Yes" if allowed else "No"
    if not allowed:
        episode.transcript_fetch_status = "blocked_by_robots"
        episode.review_notes = (
            "Official transcript link exists, but robots.txt blocks automated retrieval. "
            "Open it manually or request permission; do not bypass the rule."
        )
        if policy.error:
            episode.review_notes += " " + policy.error
        return
    if not download_allowed:
        episode.transcript_fetch_status = "allowed_but_not_requested"
        return

    result = client.get(episode.transcript_url)
    if result.status != "ok":
        episode.transcript_fetch_status = result.status
        episode.review_notes = result.error
        return

    private_dir = output_dir / "private_raw_transcripts"
    private_dir.mkdir(parents=True, exist_ok=True)
    extension = ".pdf" if result.content_type == "application/pdf" else ".html"
    raw_path = private_dir / f"{episode.source_id}{extension}"
    raw_path.write_bytes(result.content)
    text = extract_transcript_text(result.content, result.content_type)
    text_path = private_dir / f"{episode.source_id}.txt"
    text_path.write_text(text, encoding="utf-8")
    episode.transcript_local_path = str(text_path.resolve())
    episode.transcript_sha256 = hashlib.sha256(result.content).hexdigest()
    episode.transcript_fetch_status = "downloaded_private"


def episode_to_registry(episode: Episode) -> dict[str, str]:
    founder_name = ""
    founder_role = ""
    if episode.founder_candidate == "Yes":
        pairs = list(zip(episode.speaker_name.split("; "), episode.speaker_role.split("; ")))
        for name, role in pairs:
            if re.search(r"\b(co-?founder|founder)\b", role, re.I):
                founder_name, founder_role = name, role
                break
    speaker_name = founder_name or episode.speaker_name
    speaker_role = founder_role or episode.speaker_role
    founder_id = stable_id("F", founder_name) if founder_name else ""
    company_id = stable_id("C", episode.company_name) if episode.company_name else ""
    citation = f"Stanford eCorner. ({episode.publication_date[:4] or 'n.d.'}). {episode.source_title}. {episode.source_url}"
    return {
        "record_type": "COLLECTED_METADATA",
        "source_id": episode.source_id,
        "source_platform": "Stanford eCorner",
        "source_title": episode.source_title,
        "source_url": episode.source_url,
        "transcript_url": episode.transcript_url,
        "publication_date": episode.publication_date,
        "access_date": episode.accessed_at[:10],
        "speaker_name": speaker_name,
        "speaker_role": speaker_role,
        "founder_id": founder_id,
        "company_name": episode.company_name,
        "company_id": company_id,
        "sector": episode.topics,
        "company_stage": "",
        "source_type": episode.source_type,
        "language": "English",
        "transcript_available": "Yes" if episode.transcript_url else "No",
        "transcript_method": "Official Stanford transcript link" if episode.transcript_url else "",
        "speaker_attributed": "Yes" if episode.speaker_name else "No",
        "founder_verified": episode.founder_candidate,
        "license_type": episode.license_status,
        "license_url": TERMS_URL,
        "redistribution_allowed": episode.redistribution_allowed,
        "citation_text": citation,
        "verification_status": "Needs human review",
        "verified_by": "",
        "verification_date": "",
        "verification_notes": (
            f"Transcript status: {episode.transcript_fetch_status}. {episode.review_notes}"
        ),
    }


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stanford eCorner metadata ve izin verilen transkriptleri etik biçimde toplar."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--url",
        action="append",
        help="Toplanacak eCorner /av/ sayfası. Birden fazla kez verilebilir.",
    )
    source.add_argument(
        "--discover",
        action="store_true",
        help="Stanford sitemap üzerinden /av/ kayıtlarını keşfet.",
    )
    parser.add_argument(
        "--contains",
        action="append",
        default=[],
        help="Keşifte URL içinde aranacak ifade (ör. founder, innovation). Birden fazla değer OR olarak çalışır.",
    )
    parser.add_argument("--sitemap-pages", type=int, default=1, help="Okunacak sitemap sayfası sayısı (varsayılan: 1).")
    parser.add_argument("--max-items", type=int, default=3, help="En fazla işlenecek bölüm sayısı (varsayılan: 3).")
    parser.add_argument(
        "--founders-only",
        action="store_true",
        help="Sayfada Founder/Co-founder rolü görülmeyen kayıtları çıktıya alma.",
    )
    parser.add_argument(
        "--download-allowed-transcripts",
        action="store_true",
        help="Yalnızca robots.txt izin veriyorsa transkripti özel klasöre indir.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Çıktı klasörü.")
    parser.add_argument(
        "--contact",
        default="thesis-research (set --contact to your university email)",
        help="Bot User-Agent bilgisinde görünecek iletişim bilgisi.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=30.0,
        help="İstekler arası asgari saniye. robots.txt daha yüksekse o değer uygulanır.",
    )
    args = parser.parse_args(argv)
    if args.max_items < 1:
        parser.error("--max-items en az 1 olmalı")
    if args.sitemap_pages < 1:
        parser.error("--sitemap-pages en az 1 olmalı")
    if args.delay < 0:
        parser.error("--delay negatif olamaz")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    client = PoliteStanfordClient(contact=args.contact, requested_delay=args.delay)

    if args.discover:
        urls = discover_episode_urls(client, args.sitemap_pages, args.contains)
    else:
        supplied = list(dict.fromkeys(args.url or []))
        urls = [url for url in supplied if is_episode_url(url)]
        invalid = [url for url in supplied if not is_episode_url(url)]
        for url in invalid:
            print(
                f"Geçersiz bağlantı atlandı; yalnızca https://stvp.stanford.edu/av/... kabul edilir: {url}",
                file=sys.stderr,
            )

    urls = urls[: args.max_items]
    if not urls:
        print("İşlenecek uygun /av/ bağlantısı bulunamadı.", file=sys.stderr)
        return 2

    episodes: list[Episode] = []
    failures: list[dict[str, str]] = []
    for index, url in enumerate(urls, start=1):
        print(f"[{index}/{len(urls)}] Metadata: {url}", flush=True)
        result = client.get(url)
        if result.status != "ok":
            failures.append({"url": url, "status": result.status, "error": result.error})
            print(f"  Atlandı: {result.status} {result.error}", file=sys.stderr)
            continue
        try:
            episode = parse_episode(result.content, result.final_url or url)
        except Exception as exc:  # page changes should be logged, not hide other rows
            failures.append({"url": url, "status": "parse_error", "error": str(exc)})
            print(f"  Ayrıştırma hatası: {exc}", file=sys.stderr)
            continue
        process_transcript(client, episode, output_dir, args.download_allowed_transcripts)
        if args.founders_only and episode.founder_candidate != "Yes":
            print("  Kurucu rolü doğrulanmadığı için çıktıdan çıkarıldı.")
            continue
        episodes.append(episode)

    write_csv(output_dir / "ecorner_catalog.csv", CATALOG_FIELDS, (asdict(item) for item in episodes))
    write_csv(
        output_dir / "source_registry_append.csv",
        SOURCE_REGISTRY_FIELDS,
        (episode_to_registry(item) for item in episodes),
    )

    report = {
        "run_at": utc_now_iso(),
        "settings": {
            "discover": args.discover,
            "contains": args.contains,
            "sitemap_pages": args.sitemap_pages,
            "max_items": args.max_items,
            "founders_only": args.founders_only,
            "download_allowed_transcripts": args.download_allowed_transcripts,
            "requested_delay": args.delay,
        },
        "request_count": client.request_count,
        "processed_count": len(episodes),
        "failures": failures,
        "robots": {
            origin: {
                "robots_url": policy.robots_url,
                "fetched_url": policy.fetched_url,
                "status_code": policy.status_code,
                "available": policy.available,
                "crawl_delay": policy.crawl_delay,
                "sha256": policy.sha256,
                "error": policy.error,
            }
            for origin, policy in client.policies.items()
        },
        "important": (
            "CSV outputs contain metadata only. Do not publish private_raw_transcripts unless an applicable "
            "licence or written permission explicitly allows redistribution."
        ),
    }
    (output_dir / "run_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nTamamlandı: {len(episodes)} kayıt")
    print(f"Katalog: {output_dir / 'ecorner_catalog.csv'}")
    print(f"Kaynak kayıt eki: {output_dir / 'source_registry_append.csv'}")
    print(f"Çalışma raporu: {output_dir / 'run_report.json'}")
    blocked = sum(item.transcript_fetch_status == "blocked_by_robots" for item in episodes)
    if blocked:
        print(f"Not: {blocked} transkript bağlantısı robots.txt nedeniyle otomatik indirilmedi.")
    return 0 if episodes else 1


if __name__ == "__main__":
    raise SystemExit(main())
