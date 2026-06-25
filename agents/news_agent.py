"""News agent — scans headlines, analyses via LLM, emits structured signals.

This module runs as a background thread (or standalone process) that:
  1. Fetches news from configurable sources (RSS feeds, APIs).
  2. Deduplicates headlines using a TTL-based set.
  3. Sends batches to the LLM provider for analysis.
  4. Parses and validates structured output.
  5. Applies weak-signal suppression and cooldowns.
  6. Optionally triggers the news trade pipeline.

Design decisions:
  - The agent does NOT import from main.py or the technical bot.
  - It communicates only through PlatformState and the trade pipeline.
  - The LLM provider is injected, not hardcoded.
"""

from __future__ import annotations

import hashlib
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Optional

from loguru import logger
from pydantic import ValidationError

from agents.prompts import NEWS_ANALYSIS_SYSTEM, build_news_prompt
from core.state import AgentStatus, PlatformState
from models.signals import Direction, NewsSignal
from providers.base import LLMProvider, LLMProviderError


class HeadlineDeduplicator:
    """Simple TTL-based headline deduplication."""

    def __init__(self, ttl_seconds: int = 3600) -> None:
        self._seen: dict[str, float] = {}
        self._ttl = ttl_seconds
        self._lock = threading.Lock()

    def is_duplicate(self, headline: str) -> bool:
        key = hashlib.md5(headline.lower().strip().encode()).hexdigest()
        now = time.time()
        with self._lock:
            # Purge expired
            expired = [k for k, t in self._seen.items() if now - t > self._ttl]
            for k in expired:
                del self._seen[k]

            if key in self._seen:
                return True
            self._seen[key] = now
            return False

    def clear(self) -> None:
        with self._lock:
            self._seen.clear()


class AssetCooldown:
    """Per-asset cooldown tracker to prevent rapid-fire trades."""

    def __init__(self, cooldown_seconds: int = 900) -> None:
        self._last_signal: dict[str, float] = {}
        self._cooldown = cooldown_seconds
        self._lock = threading.Lock()

    def is_on_cooldown(self, asset: str) -> bool:
        now = time.time()
        with self._lock:
            last = self._last_signal.get(asset, 0)
            return (now - last) < self._cooldown

    def record_signal(self, asset: str) -> None:
        with self._lock:
            self._last_signal[asset] = time.time()


class NarrativeDeduplicator:
    """Suppress duplicate narratives (same reason text within a window)."""

    def __init__(self, ttl_seconds: int = 7200) -> None:
        self._seen: dict[str, float] = {}
        self._ttl = ttl_seconds
        self._lock = threading.Lock()

    def is_duplicate_narrative(self, reason: str, asset: str) -> bool:
        # Normalise
        key = hashlib.md5(f"{asset}:{reason.lower().strip()}"
                          .encode()).hexdigest()
        now = time.time()
        with self._lock:
            expired = [k for k, t in self._seen.items() if now - t > self._ttl]
            for k in expired:
                del self._seen[k]

            if key in self._seen:
                return True
            self._seen[key] = now
            return False


# ── Default news source: simulated fetch ──────────────────────────────

def _default_news_fetcher() -> list[str]:
    """Placeholder news fetcher.

    Replace this with actual RSS/API integration.
    Returns a list of headline strings.

    TODO: Integrate with real news sources:
      - CryptoPanic API (https://cryptopanic.com/api/)
      - CoinDesk RSS
      - Reuters financial RSS
      - NewsAPI (https://newsapi.org/)
    """
    logger.debug("Using placeholder news fetcher — no real headlines available")
    return []


# ── Main agent class ──────────────────────────────────────────────────

class NewsAgent:
    """Autonomous news analysis agent.

    Args:
        llm_provider: Any LLMProvider implementation.
        config: Platform config object (needs news_* fields).
        news_fetcher: Callable that returns a list of headline strings.
        on_signal: Optional callback invoked with each valid NewsSignal.
    """

    def __init__(
        self,
        llm_provider: LLMProvider,
        config,
        news_fetcher: Optional[Callable[[], list[str]]] = None,
        on_signal: Optional[Callable[[NewsSignal], None]] = None,
    ) -> None:
        self._llm = llm_provider
        self._cfg = config
        self._fetch_news = news_fetcher or _default_news_fetcher
        self._on_signal = on_signal
        self._state = PlatformState()

        # Safety mechanisms
        self._dedup = HeadlineDeduplicator(ttl_seconds=3600)
        self._cooldown = AssetCooldown(
            cooldown_seconds=getattr(config, "news_asset_cooldown_seconds", 900)
        )
        self._narrative_dedup = NarrativeDeduplicator(ttl_seconds=7200)

        # Thread management
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._min_confidence = getattr(config, "news_min_confidence", 0.65)
        self._scan_interval = getattr(config, "news_scan_interval_seconds", 300)

        logger.info(
            f"NewsAgent initialised (provider={llm_provider.provider_name()}, "
            f"model={llm_provider.model_name()}, "
            f"interval={self._scan_interval}s, "
            f"min_conf={self._min_confidence})"
        )

    # ── Public control API ───────────────────────────────────────────

    def start(self) -> None:
        """Start the agent in a background thread."""
        if self._thread and self._thread.is_alive():
            logger.warning("NewsAgent is already running")
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="news-agent", daemon=True
        )
        self._thread.start()
        self._state.news_agent_status = AgentStatus.RUNNING
        self._state.add_log("INFO", "news_agent", "News agent started")
        logger.info("NewsAgent started")

    def stop(self) -> None:
        """Stop the agent gracefully."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=10)
        self._state.news_agent_status = AgentStatus.STOPPED
        self._state.add_log("INFO", "news_agent", "News agent stopped")
        logger.info("NewsAgent stopped")

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def scan_once(self) -> Optional[NewsSignal]:
        """Run a single scan cycle (used for manual triggers and testing)."""
        return self._scan_cycle()

    # ── Internal loop ────────────────────────────────────────────────

    def _run_loop(self) -> None:
        """Main loop — runs until stop event is set."""
        logger.info(f"NewsAgent loop started (interval={self._scan_interval}s)")

        while not self._stop_event.is_set():
            try:
                self._scan_cycle()
            except Exception as exc:
                logger.error(f"NewsAgent scan error: {exc}", exc_info=True)
                self._state.add_log(
                    "ERROR", "news_agent", f"Scan error: {exc}"
                )
                self._state.news_agent_status = AgentStatus.ERROR

            # Sleep in 1-second increments for responsive shutdown
            for _ in range(self._scan_interval):
                if self._stop_event.is_set():
                    return
                time.sleep(1)

    def _scan_cycle(self) -> Optional[NewsSignal]:
        """Execute one full scan → analyse → signal cycle."""
        self._state.add_log("DEBUG", "news_agent", "Starting scan cycle")

        # 1. Fetch headlines
        raw_headlines = self._fetch_news()
        if not raw_headlines:
            logger.debug("No headlines fetched — skipping cycle")
            return None

        # 2. Deduplicate
        fresh_headlines = [
            h for h in raw_headlines if not self._dedup.is_duplicate(h)
        ]
        if not fresh_headlines:
            logger.debug("All headlines are duplicates — skipping cycle")
            return None

        logger.info(
            f"NewsAgent: {len(fresh_headlines)} fresh headlines "
            f"(from {len(raw_headlines)} total)"
        )

        # 3. Send to LLM
        try:
            signal = self._analyse_headlines(fresh_headlines)
        except LLMProviderError as exc:
            logger.warning(f"LLM analysis failed: {exc}")
            self._state.add_log(
                "WARNING", "news_agent", f"LLM analysis failed: {exc}"
            )
            return None

        if signal is None:
            return None

        # 4. Apply safety filters
        if not self._passes_safety_checks(signal):
            return None

        # 5. Record and dispatch
        self._state.add_news_signal(signal)
        self._state.add_log(
            "INFO",
            "news_agent",
            f"Signal: {signal.direction.value} {signal.asset} "
            f"(conf={signal.confidence:.2f}): {signal.reason}",
        )
        self._cooldown.record_signal(signal.asset)
        self._narrative_dedup.is_duplicate_narrative(signal.reason, signal.asset)

        logger.info(
            f"NewsAgent signal: {signal.direction.value} {signal.asset} "
            f"conf={signal.confidence:.2f} — {signal.reason}"
        )

        if self._on_signal:
            try:
                self._on_signal(signal)
            except Exception as exc:
                logger.error(f"Signal callback error: {exc}", exc_info=True)

        return signal

    def _analyse_headlines(self, headlines: list[str]) -> Optional[NewsSignal]:
        """Send headlines to LLM and parse the structured response."""
        current_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        user_prompt = build_news_prompt(headlines, current_time)

        raw = self._llm.complete(
            system_prompt=NEWS_ANALYSIS_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=512,
            temperature=0.2,
            response_format="json_object",
        )

        # Parse into Pydantic model
        try:
            raw["headlines"] = headlines
            signal = NewsSignal(**raw)
        except (ValidationError, TypeError) as exc:
            logger.warning(f"Failed to parse LLM response into NewsSignal: {exc}")
            self._state.add_log(
                "WARNING", "news_agent",
                f"Invalid LLM response: {exc}",
            )
            return None

        # HOLD signals are not actionable
        if signal.direction == Direction.HOLD:
            logger.debug("LLM returned HOLD — no opportunity")
            return None

        return signal

    def _passes_safety_checks(self, signal: NewsSignal) -> bool:
        """Run deterministic safety checks on the signal."""

        # 1. Minimum confidence
        if signal.confidence < self._min_confidence:
            logger.info(
                f"Signal suppressed: confidence {signal.confidence:.2f} "
                f"< threshold {self._min_confidence}"
            )
            self._state.add_log(
                "INFO", "news_agent",
                f"Weak signal suppressed ({signal.confidence:.2f} < "
                f"{self._min_confidence})",
            )
            return False

        # 2. Asset cooldown
        if self._cooldown.is_on_cooldown(signal.asset):
            logger.info(f"Signal suppressed: {signal.asset} is on cooldown")
            self._state.add_log(
                "INFO", "news_agent",
                f"Asset cooldown: {signal.asset}",
            )
            return False

        # 3. Duplicate narrative
        if self._narrative_dedup.is_duplicate_narrative(signal.reason, signal.asset):
            logger.info(f"Signal suppressed: duplicate narrative for {signal.asset}")
            self._state.add_log(
                "INFO", "news_agent",
                f"Duplicate narrative suppressed: {signal.asset}",
            )
            return False

        return True
