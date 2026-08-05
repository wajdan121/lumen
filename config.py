"""Central configuration loader.

Reads all settings from environment variables (loaded from .env).
Validates at construction time so bad config fails loudly at startup,
not mid-trade.

Secrets (api_key, secret, dashscope_api_key, news_llm_api_key) are never
printed or logged.
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

VALID_MODES = {"dry-run", "paper", "testnet"}
VALID_TIMEFRAMES = {"1m", "5m", "15m", "1h", "4h", "1d"}


@dataclass
class Config:
    # ── Exchange (Testnet only) ───────────────────────────────────────────
    api_key: str = field(default_factory=lambda: os.getenv("BINANCE_TESTNET_API_KEY", ""))
    secret: str = field(default_factory=lambda: os.getenv("BINANCE_TESTNET_SECRET", ""))

    # ── Trading ───────────────────────────────────────────────────────────
    trading_mode: str = field(default_factory=lambda: os.getenv("TRADING_MODE", "dry-run"))
    symbol: str = field(default_factory=lambda: os.getenv("SYMBOL", "BTC/USDT"))
    timeframe: str = field(default_factory=lambda: os.getenv("TIMEFRAME", "1h"))

    # ── Technical Bot ─────────────────────────────────────────────────────
    tech_bot_enabled: bool = field(
        default_factory=lambda: os.getenv("TECH_BOT_ENABLED", "true").lower() == "true"
    )

    # ── LLM (technical bot — DashScope/Qwen) ──────────────────────────────
    dashscope_api_key: str = field(
        default_factory=lambda: os.getenv("DASHSCOPE_API_KEY", "")
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "qwen-max")
    )

    # ── News Agent LLM (any OpenAI-compatible provider) ───────────────────
    news_agent_enabled: bool = field(
        default_factory=lambda: os.getenv("NEWS_AGENT_ENABLED", "true").lower() == "true"
    )
    news_llm_api_key: str = field(default_factory=lambda: os.getenv("NEWS_LLM_API_KEY", ""))
    news_llm_base_url: str = field(
        default_factory=lambda: os.getenv("NEWS_LLM_BASE_URL", "https://api.openai.com/v1")
    )
    news_llm_model: str = field(default_factory=lambda: os.getenv("NEWS_LLM_MODEL", "gpt-4o-mini"))
    news_llm_timeout: int = field(
        default_factory=lambda: int(os.getenv("NEWS_LLM_TIMEOUT", "60"))
    )
    news_llm_web_search: bool = field(
        default_factory=lambda: os.getenv("NEWS_LLM_WEB_SEARCH", "false").lower() == "true"
    )

    # ── Telegram ──────────────────────────────────────────────────────────
    telegram_bot_token: str = field(default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", ""))
    telegram_chat_id: str = field(default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", ""))

    # ── News Agent ────────────────────────────────────────────────────────
    news_scan_interval_seconds: int = field(default_factory=lambda: int(os.getenv("NEWS_SCAN_INTERVAL_SECONDS", "300")))
    news_min_confidence: float = field(default_factory=lambda: float(os.getenv("NEWS_MIN_CONFIDENCE", "0.65")))
    news_require_manual_confirmation: bool = field(
        default_factory=lambda: os.getenv("NEWS_REQUIRE_MANUAL_CONFIRMATION", "true").lower() == "true"
    )
    news_asset_cooldown_seconds: int = field(default_factory=lambda: int(os.getenv("NEWS_ASSET_COOLDOWN_SECONDS", "900")))
    news_max_trades_per_day: int = field(default_factory=lambda: int(os.getenv("NEWS_MAX_TRADES_PER_DAY", "5")))
    # RSS headline sources (comma-separated URLs). Explicit empty value
    # (NEWS_RSS_FEEDS=) disables RSS and falls back to the placeholder fetcher.
    news_rss_feeds: list = field(
        default_factory=lambda: [
            u.strip()
            for u in os.getenv(
                "NEWS_RSS_FEEDS",
                "https://www.coindesk.com/arc/outboundfeeds/rss/,"
                "https://cointelegraph.com/rss",
            ).split(",")
            if u.strip()
        ]
    )
    news_fetch_timeout_seconds: int = field(
        default_factory=lambda: int(os.getenv("NEWS_FETCH_TIMEOUT_SECONDS", "10"))
    )

    # ── UI ────────────────────────────────────────────────────────────────
    ui_host: str = field(default_factory=lambda: os.getenv("UI_HOST", "127.0.0.1"))
    ui_port: int = field(default_factory=lambda: int(os.getenv("UI_PORT", "8000")))

    # ── Portfolio (ledger / starting balance) ─────────────────────────────
    start_usdt: float = field(
        default_factory=lambda: float(os.getenv("START_USDT", "1000.0"))
    )
    start_btc: float = field(
        default_factory=lambda: float(os.getenv("START_BTC", "0.0"))
    )
    portfolio_state_file: str = field(
        default_factory=lambda: os.getenv("PORTFOLIO_STATE_FILE", "records/portfolio.json")
    )
    reconcile_every_n_ticks: int = field(
        default_factory=lambda: int(os.getenv("RECONCILE_EVERY_N_TICKS", "10"))
    )

    # ── Risk ──────────────────────────────────────────────────────────────
    risk_pct: float = field(
        default_factory=lambda: float(os.getenv("RISK_PCT", "0.02"))
    )
    max_daily_loss_pct: float = field(
        default_factory=lambda: float(os.getenv("MAX_DAILY_LOSS_PCT", "0.05"))
    )
    max_positions: int = field(
        default_factory=lambda: int(os.getenv("MAX_POSITIONS", "1"))
    )
    # Deterministic position exits (checked before the LLM each tick; 0 disables)
    stop_loss_pct: float = field(
        default_factory=lambda: float(os.getenv("STOP_LOSS_PCT", "0.05"))
    )
    take_profit_pct: float = field(
        default_factory=lambda: float(os.getenv("TAKE_PROFIT_PCT", "0.10"))
    )

    # ── Indicators (fixed — not tuned per-run) ────────────────────────────
    rsi_period: int = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    ema_fast: int = 9
    ema_slow: int = 21

    # ── Filter tuning (shadow-mode knobs) ──────────────────────────────────
    macd_buffer: float = 0.0
    ema_buffer_pct: float = 0.0
    ignore_trend_on_oversold: bool = False

    # ── Loop ──────────────────────────────────────────────────────────────
    loop_interval_seconds: int = field(
        default_factory=lambda: int(os.getenv("LOOP_INTERVAL_SECONDS", "3600"))
    )
    candle_limit: int = 100

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if self.trading_mode not in VALID_MODES:
            raise ValueError(
                f"TRADING_MODE must be one of {VALID_MODES}, got: {self.trading_mode!r}"
            )
        if self.timeframe not in VALID_TIMEFRAMES:
            raise ValueError(
                f"TIMEFRAME must be one of {VALID_TIMEFRAMES}, got: {self.timeframe!r}"
            )
        # Credential requirements by mode (deliberate policy):
        #   dry-run : NO credentials required at all. Uses public testnet candles
        #             and never places orders; the LLM call is skipped when no
        #             DASHSCOPE_API_KEY is set (defaults to HOLD). A fresh clone
        #             with an empty .env can run `main.py --once` end to end.
        #   paper   : DASHSCOPE_API_KEY required (the LLM signal is the strategy
        #             being validated). Binance keys NOT required — paper uses
        #             public candles/ticker and simulates fills locally.
        #   testnet : DASHSCOPE_API_KEY required AND Binance keys required, since
        #             it fetches the private balance and places real testnet orders.
        if self.trading_mode == "testnet" and not (self.api_key and self.secret):
            raise ValueError(
                "BINANCE_TESTNET_API_KEY and BINANCE_TESTNET_SECRET are required "
                "for testnet mode. Use TRADING_MODE=dry-run to run without any "
                "credentials."
            )
        if (
            self.tech_bot_enabled
            and self.trading_mode in {"paper", "testnet"}
            and not self.dashscope_api_key
        ):
            raise ValueError(
                f"DASHSCOPE_API_KEY is required for the technical bot in "
                f"{self.trading_mode!r} mode. Set it in .env, switch to "
                f"TRADING_MODE=dry-run to run without credentials, or set "
                f"TECH_BOT_ENABLED=false to run news-only."
            )
        if not (0 < self.risk_pct <= 0.10):
            raise ValueError(
                f"RISK_PCT must be between 0 and 0.10, got: {self.risk_pct}"
            )
        if self.start_usdt < 0:
            raise ValueError(f"START_USDT must be >= 0, got: {self.start_usdt}")
        if self.start_btc < 0:
            raise ValueError(f"START_BTC must be >= 0, got: {self.start_btc}")
        if self.reconcile_every_n_ticks < 1:
            raise ValueError(
                f"RECONCILE_EVERY_N_TICKS must be >= 1, got: {self.reconcile_every_n_ticks}"
            )
        if not (0 <= self.stop_loss_pct < 1):
            raise ValueError(
                f"STOP_LOSS_PCT must be in [0, 1) (0 disables), got: {self.stop_loss_pct}"
            )
        if self.take_profit_pct < 0:
            raise ValueError(
                f"TAKE_PROFIT_PCT must be >= 0 (0 disables), got: {self.take_profit_pct}"
            )
        if self.news_fetch_timeout_seconds < 1:
            raise ValueError(
                f"NEWS_FETCH_TIMEOUT_SECONDS must be >= 1, got: {self.news_fetch_timeout_seconds}"
            )
        # Hard safety: refuse anything that looks like a mainnet key
        if "mainnet" in (self.api_key + self.secret).lower():
            raise ValueError(
                "Possible mainnet key detected. This bot only supports Binance Testnet."
            )

    def __repr__(self) -> str:
        """Never expose secrets in repr."""
        return (
            f"Config(mode={self.trading_mode!r}, symbol={self.symbol!r}, "
            f"timeframe={self.timeframe!r}, risk_pct={self.risk_pct}, "
            f"tech_bot_enabled={self.tech_bot_enabled}, "
            f"news_agent_enabled={self.news_agent_enabled}, "
            f"news_llm_base_url={self.news_llm_base_url!r}, "
            f"news_llm_model={self.news_llm_model!r}, "
            f"start_usdt={self.start_usdt}, start_btc={self.start_btc}, "
            f"portfolio_state_file={self.portfolio_state_file!r}, "
            f"reconcile_every_n_ticks={self.reconcile_every_n_ticks}, "
            f"api_key=<masked>, secret=<masked>, "
            f"dashscope_api_key=<masked>, news_llm_api_key=<masked>)"
        )


def load_config() -> Config:
    """Load and validate configuration from environment."""
    return Config()
