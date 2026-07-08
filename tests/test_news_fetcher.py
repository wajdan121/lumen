"""Tests for the RSS/Atom news fetcher — all offline (canned XML, stubs)."""

import pytest

import services.news_fetcher as nf
from services.news_fetcher import create_rss_fetcher, parse_feed_titles

RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Example Crypto News</title>
    <item><title>Bitcoin breaks 70k</title><link>http://x/1</link></item>
    <item><title>ETF inflows surge</title><link>http://x/2</link></item>
    <item><title></title></item>
  </channel>
</rss>"""

ATOM_XML = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Example Atom Feed</title>
  <entry><title>Exchange hack reported</title><id>1</id></entry>
  <entry><title>Regulator approves listing</title><id>2</id></entry>
</feed>"""


# ── parse_feed_titles ─────────────────────────────────────────────────────

def test_parse_rss_titles_skips_channel_title_and_empties():
    titles = parse_feed_titles(RSS_XML)
    assert titles == ["Bitcoin breaks 70k", "ETF inflows surge"]
    assert "Example Crypto News" not in titles


def test_parse_atom_titles_namespace_agnostic():
    titles = parse_feed_titles(ATOM_XML)
    assert titles == ["Exchange hack reported", "Regulator approves listing"]


def test_parse_malformed_xml_returns_empty_never_raises():
    assert parse_feed_titles("this is <not> xml <<<") == []
    assert parse_feed_titles("") == []


# ── create_rss_fetcher ────────────────────────────────────────────────────

def test_fetcher_aggregates_and_dedupes(monkeypatch):
    feeds = {"http://a": RSS_XML, "http://b": ATOM_XML}
    monkeypatch.setattr(nf, "fetch_feed", lambda url, timeout=10: feeds[url])

    fetch = create_rss_fetcher(["http://a", "http://b"])
    headlines = fetch()
    assert headlines == [
        "Bitcoin breaks 70k", "ETF inflows surge",
        "Exchange hack reported", "Regulator approves listing",
    ]


def test_fetcher_dedupes_case_insensitively(monkeypatch):
    dup_rss = RSS_XML.replace("ETF inflows surge", "BITCOIN BREAKS 70K")
    monkeypatch.setattr(nf, "fetch_feed", lambda url, timeout=10: dup_rss)
    fetch = create_rss_fetcher(["http://a"])
    assert fetch() == ["Bitcoin breaks 70k"]


def test_one_dead_feed_does_not_kill_scan(monkeypatch):
    def _fetch_feed(url, timeout=10):
        if url == "http://dead":
            raise OSError("connection refused")
        return RSS_XML

    monkeypatch.setattr(nf, "fetch_feed", _fetch_feed)
    fetch = create_rss_fetcher(["http://dead", "http://alive"])
    assert fetch() == ["Bitcoin breaks 70k", "ETF inflows surge"]


def test_all_feeds_dead_returns_empty(monkeypatch):
    def _boom(url, timeout=10):
        raise OSError("down")

    monkeypatch.setattr(nf, "fetch_feed", _boom)
    fetch = create_rss_fetcher(["http://a", "http://b"])
    assert fetch() == []           # NewsAgent treats [] as skip-cycle


def test_truncation_to_max_headlines(monkeypatch):
    items = "".join(f"<item><title>headline {i}</title></item>" for i in range(50))
    big = f'<?xml version="1.0"?><rss><channel>{items}</channel></rss>'
    monkeypatch.setattr(nf, "fetch_feed", lambda url, timeout=10: big)
    fetch = create_rss_fetcher(["http://a"], max_headlines=30)
    assert len(fetch()) == 30


# ── Config parsing of NEWS_RSS_FEEDS ──────────────────────────────────────

def test_config_rss_feeds_default_and_empty(monkeypatch):
    from config import Config

    monkeypatch.delenv("NEWS_RSS_FEEDS", raising=False)
    assert len(Config().news_rss_feeds) == 2        # CoinDesk + CoinTelegraph

    monkeypatch.setenv("NEWS_RSS_FEEDS", "")
    assert Config().news_rss_feeds == []            # explicit empty → fallback

    monkeypatch.setenv("NEWS_RSS_FEEDS", " http://a , ,http://b ")
    assert Config().news_rss_feeds == ["http://a", "http://b"]


def test_config_fetch_timeout_validated(monkeypatch):
    from config import Config

    monkeypatch.setenv("NEWS_FETCH_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValueError):
        Config()
