"""RSS/Atom headline fetcher for the News Agent.

Deliberately stdlib-only (urllib + xml.etree) — we only need <title> strings,
so a feed-parsing dependency would be an unnecessary supply-chain add to the
pinned requirements set.

Failure isolation: a dead/misbehaving feed logs a WARNING and is skipped; the
scan continues with whatever succeeded. All feeds failing returns [], which
NewsAgent already treats as "skip this cycle".
"""

from __future__ import annotations

import urllib.request
import xml.etree.ElementTree as ET
from typing import Callable

from loguru import logger

_USER_AGENT = "Lumen/1.0 (+https://github.com/wajdan121/lumen)"
_MAX_FEED_BYTES = 2 * 1024 * 1024  # 2 MB read cap per feed


def parse_feed_titles(xml_text: str) -> list[str]:
    """Extract item/entry titles from RSS 2.0 or Atom XML.

    Namespace-agnostic (matches on local tag names) and picks only titles
    that are children of <item>/<entry>, so channel/feed titles are skipped.
    Malformed XML returns [] (logged), never raises.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.warning(f"Feed XML parse failed: {exc}")
        return []

    titles: list[str] = []
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag not in ("item", "entry"):
            continue
        for child in el:
            ctag = child.tag.rsplit("}", 1)[-1]
            if ctag == "title":
                text = (child.text or "").strip()
                if text:
                    titles.append(text)
                break
    return titles


def fetch_feed(url: str, timeout: int = 10) -> str:
    """Fetch a feed URL and return its body as text (2 MB cap)."""
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(_MAX_FEED_BYTES)
    return raw.decode("utf-8", errors="replace")


def create_rss_fetcher(
    feed_urls: list[str],
    timeout: int = 10,
    max_headlines: int = 30,
) -> Callable[[], list[str]]:
    """Build a NewsAgent-compatible fetcher over the given feed URLs.

    Returns a zero-arg callable producing a de-duplicated (order-preserving,
    case-insensitive), truncated list of headline strings.
    """
    urls = [u.strip() for u in feed_urls if u and u.strip()]

    def _fetch() -> list[str]:
        headlines: list[str] = []
        seen: set[str] = set()
        for url in urls:
            try:
                titles = parse_feed_titles(fetch_feed(url, timeout=timeout))
            except Exception as exc:  # noqa: BLE001 — a dead feed must not kill the scan
                logger.warning(
                    f"News feed failed ({url}): {exc} — continuing with remaining feeds"
                )
                continue
            for title in titles:
                key = title.lower()
                if key not in seen:
                    seen.add(key)
                    headlines.append(title)
        if not headlines:
            logger.debug("RSS fetcher returned no headlines this cycle")
        return headlines[:max_headlines]

    return _fetch
