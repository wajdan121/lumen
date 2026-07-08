"""Lumen — multi-agent platform entry point.

Starts the technical bot thread, news agent, and web UI dashboard.
"""

import threading
import time
from pathlib import Path

import uvicorn
from loguru import logger

from config import load_config
from core.bootstrap import build_portfolio, reconcile_with_exchange
from core.portfolio import NegativeBalanceError, PortfolioReconciliationError
from core.state import AgentStatus, PlatformState
from models.signals import Direction, TradeRecord, TradeStatus, TradingSignal
from data.fetcher import BinanceDataFetcher
from execution.trader import OrderExecutor
from providers.openai_compatible import OpenAICompatibleProvider
from risk.manager import RiskManager
from services.telegram_service import NullTelegramService, TelegramService
from services.trade_pipeline import NewsTradePipeline
from agents.news_agent import NewsAgent
from ui.app import app, set_news_agent, set_trade_pipeline


def _halt_trading(state, telegram, msg: str) -> None:
    """Pause trading and alert loudly — never silently continue on an
    untrusted ledger (halt-and-alert policy)."""
    logger.error(msg)
    state.trading_enabled = False
    state.technical_bot_status = AgentStatus.ERROR
    state.add_log("ERROR", "tech_bot", msg)
    if telegram:
        try:
            telegram.send_message(f"🛑 {msg}")
        except Exception as tg_exc:
            logger.error(f"Telegram alert failed: {tg_exc}")


def _run_technical_bot(config, fetcher, executor, risk, portfolio, telegram) -> None:
    """Run the real technical trading loop in a daemon thread."""
    from strategy.llm_signal import LLMSignalGenerator
    from strategy.rule_filter import RuleFilter
    from strategy.technical_runner import run_once

    state = PlatformState()

    if not config.tech_bot_enabled:
        logger.info("Technical bot disabled (TECH_BOT_ENABLED=false)")
        state.technical_bot_status = AgentStatus.STOPPED
        return

    if not config.dashscope_api_key:
        msg = "DASHSCOPE_API_KEY is not set — technical bot will not run"
        logger.warning(msg)
        state.technical_bot_status = AgentStatus.ERROR
        state.add_log("ERROR", "tech_bot", msg)
        return

    try:
        llm = LLMSignalGenerator(config)
        rule_filter = RuleFilter(config)
    except Exception as exc:
        msg = f"Technical bot setup failed: {exc}"
        logger.error(msg)
        state.technical_bot_status = AgentStatus.ERROR
        state.add_log("ERROR", "tech_bot", msg)
        return

    # Startup reconcile (testnet only) — refuse to trade on a ledger that
    # doesn't mirror the real account. The UI stays up so the operator can see
    # the error; the thread exits and trading stays paused.
    if config.trading_mode == "testnet":
        try:
            df0 = fetcher.fetch_ohlcv(config.symbol, config.timeframe, limit=1)
            reconcile_with_exchange(portfolio, fetcher, config, float(df0.iloc[-1]["close"]))
        except PortfolioReconciliationError as exc:
            _halt_trading(
                state, telegram,
                f"Startup reconciliation failed — trading disabled: {exc}. "
                f"Set START_USDT/START_BTC to your actual testnet balance, "
                f"or delete the state file to re-seed.",
            )
            return
        except Exception as exc:
            logger.warning(f"Startup reconcile fetch failed (continuing): {exc}")

    def _on_decision(decision: dict) -> None:
        """Feed each tick's decision to the dashboard (PlatformState)."""
        state.add_signal(TradingSignal(
            signal=Direction(decision["side"]),
            confidence=float(decision.get("llm_confidence") or 0.0),
            reasoning=str(decision.get("llm_reasoning") or ""),
            source="technical_bot",
        ))
        if decision.get("order_id"):
            state.add_trade(TradeRecord(
                id=str(decision["order_id"]),
                source="technical_bot",
                symbol=config.symbol,
                direction=Direction(decision["side"]),
                quantity=float(decision.get("quantity") or 0.0),
                price=float(decision.get("price") or 0.0),
                confidence=float(decision.get("llm_confidence") or 0.0),
                reasoning=str(decision.get("llm_reasoning") or ""),
                status=TradeStatus.EXECUTED,
                order_id=str(decision["order_id"]),
                mode=config.trading_mode,
            ))
        snap = portfolio.snapshot(decision["price"])
        state.set_portfolio_snapshot({
            "available": True,
            "usdt": float(snap["usdt"]),
            "btc": float(snap["btc"]),
            "equity": float(snap["equity"]),
            "daily_pnl_pct": portfolio.daily_pnl_pct(decision["price"]),
        })

    state.technical_bot_status = AgentStatus.RUNNING
    state.add_log("INFO", "tech_bot", "Technical bot started")
    logger.info("Technical bot loop started.")

    tick = 0
    while True:
        try:
            if not state.trading_enabled:
                time.sleep(60)
                continue

            run_once(config, fetcher, llm, rule_filter, risk, executor,
                     portfolio=portfolio, on_decision=_on_decision)
            tick += 1
            if (
                config.trading_mode == "testnet"
                and tick % config.reconcile_every_n_ticks == 0
            ):
                df_r = fetcher.fetch_ohlcv(config.symbol, config.timeframe, limit=1)
                reconcile_with_exchange(
                    portfolio, fetcher, config, float(df_r.iloc[-1]["close"])
                )

        except (NegativeBalanceError, PortfolioReconciliationError) as exc:
            # Ledger-integrity failure — pause-and-alert; keep the thread alive
            # so the UI stays informative. The loop idles on trading_enabled.
            _halt_trading(state, telegram, f"LEDGER INTEGRITY FAILURE — trading paused: {exc}")

        except Exception as exc:
            logger.error(f"Technical bot tick error: {exc}", exc_info=True)
            state.technical_bot_status = AgentStatus.ERROR
            state.add_log("ERROR", "tech_bot", f"Tick error: {exc}")
            time.sleep(10)
            if state.trading_enabled:
                state.technical_bot_status = AgentStatus.RUNNING

        # Interruptible sleep — wakes every second to check trading_enabled
        logger.info(f"Tech bot sleeping {config.loop_interval_seconds}s…")
        for _ in range(config.loop_interval_seconds):
            time.sleep(1)
            if not state.trading_enabled:
                break


def main() -> None:
    Path("records").mkdir(exist_ok=True)

    config = load_config()
    logger.info(config)

    fetcher = BinanceDataFetcher(config.api_key, config.secret)

    # Ledger — ONE portfolio shared by both agents via the executor; the single
    # source of truth for cash + position in platform mode (same as main.py).
    portfolio = build_portfolio(config)
    executor = OrderExecutor(config, fetcher, portfolio=portfolio)
    risk = RiskManager(config)

    # 1. Telegram
    if config.telegram_bot_token and config.telegram_chat_id:
        telegram = TelegramService(config)
    else:
        telegram = NullTelegramService()

    # 2. News trade pipeline
    pipeline = NewsTradePipeline(
        config=config,
        executor=executor,
        risk_manager=risk,
        telegram_service=telegram,
        portfolio=portfolio,
    )

    if isinstance(telegram, TelegramService):
        telegram._on_confirm = pipeline.confirm_trade
        telegram._on_reject = pipeline.reject_trade
        telegram.start()

    # 3. News Agent LLM provider
    provider = None
    provider_init_error: str = ""

    if not config.news_agent_enabled:
        provider_init_error = "NEWS_AGENT_ENABLED=false — set it to true in .env to enable"
        logger.info("News Agent disabled via NEWS_AGENT_ENABLED=false")
    elif not config.news_llm_api_key:
        provider_init_error = (
            "NEWS_LLM_API_KEY is not set in .env — "
            "add your API key to enable the News Agent"
        )
        logger.warning(provider_init_error)
    else:
        try:
            provider = OpenAICompatibleProvider(
                api_key=config.news_llm_api_key,
                base_url=config.news_llm_base_url,
                model=config.news_llm_model,
                timeout=config.news_llm_timeout,
            )
        except Exception as exc:
            provider_init_error = f"News Agent LLM provider failed to initialise: {exc}"
            logger.error(provider_init_error)

    # 4. News Agent — with a real RSS fetcher when feeds are configured.
    # NEWS_RSS_FEEDS= (explicit empty) falls back to the placeholder fetcher.
    if provider:
        news_fetcher = None
        if config.news_rss_feeds:
            from services.news_fetcher import create_rss_fetcher

            news_fetcher = create_rss_fetcher(
                config.news_rss_feeds,
                timeout=config.news_fetch_timeout_seconds,
            )
            logger.info(
                f"News fetcher: RSS ({len(config.news_rss_feeds)} feeds)"
            )
        else:
            logger.warning(
                "NEWS_RSS_FEEDS is empty — News Agent will use the placeholder "
                "fetcher (no headlines)"
            )
        news_agent = NewsAgent(
            llm_provider=provider,
            config=config,
            news_fetcher=news_fetcher,
            on_signal=pipeline.process_signal,
        )
        logger.info("NewsAgent configured — click 'Start News Agent' in the UI to activate it")
    else:
        news_agent = None
        logger.warning(
            f"NewsAgent NOT configured ({provider_init_error}). "
            "'Start News Agent', 'Stop News Agent', and 'Manual Scan' buttons will be disabled."
        )

    # 5. Register with UI
    set_news_agent(news_agent, unavailable_reason=provider_init_error)
    set_trade_pipeline(pipeline)

    # 6. Technical bot thread
    tech_bot_thread = threading.Thread(
        target=_run_technical_bot,
        args=(config, fetcher, executor, risk, portfolio, telegram),
        daemon=True,
        name="tech-bot",
    )
    tech_bot_thread.start()

    # 7. UI — blocks until shutdown
    logger.info(f"Starting UI on http://{config.ui_host}:{config.ui_port}")
    uvicorn.run(app, host=config.ui_host, port=config.ui_port, log_level="info")


if __name__ == "__main__":
    main()
