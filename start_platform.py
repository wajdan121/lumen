"""Lumen — multi-agent platform entry point.

Starts the technical bot thread, news agent, and web UI dashboard.
"""

import threading
import time
from pathlib import Path

import uvicorn
from loguru import logger

from config import load_config
from core.state import AgentStatus, PlatformState
from data.fetcher import BinanceDataFetcher
from execution.trader import OrderExecutor
from providers.openai_compatible import OpenAICompatibleProvider
from risk.manager import RiskManager
from services.telegram_service import NullTelegramService, TelegramService
from services.trade_pipeline import NewsTradePipeline
from agents.news_agent import NewsAgent
from ui.app import app, set_news_agent, set_trade_pipeline


def _run_technical_bot(config, fetcher, executor, risk) -> None:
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

    state.technical_bot_status = AgentStatus.RUNNING
    state.add_log("INFO", "tech_bot", "Technical bot started")
    logger.info("Technical bot loop started.")

    while True:
        try:
            if not state.trading_enabled:
                time.sleep(60)
                continue

            run_once(config, fetcher, llm, rule_filter, risk, executor)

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
    executor = OrderExecutor(config, fetcher)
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

    # 4. News Agent
    if provider:
        news_agent = NewsAgent(
            llm_provider=provider,
            config=config,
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
        args=(config, fetcher, executor, risk),
        daemon=True,
        name="tech-bot",
    )
    tech_bot_thread.start()

    # 7. UI — blocks until shutdown
    logger.info(f"Starting UI on http://{config.ui_host}:{config.ui_port}")
    uvicorn.run(app, host=config.ui_host, port=config.ui_port, log_level="info")


if __name__ == "__main__":
    main()
