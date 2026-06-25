"""Telegram notification and trade confirmation service.

Features:
  - Send notifications (text messages)
  - Send trade confirmation requests with inline buttons
  - Handle callback results (confirm/reject)
  - Fully optional — the platform works without Telegram

Requires:
  - TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in config/.env
  - python-telegram-bot library (async-based)

Threading model:
  The Telegram bot runs its own asyncio event loop in a background thread.
  All public methods are thread-safe and can be called from any thread.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Callable, Optional

from loguru import logger

try:
    from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup, Update
    from telegram.ext import (
        Application,
        CallbackQueryHandler,
        CommandHandler,
        ContextTypes,
    )

    _TELEGRAM_AVAILABLE = True
except ImportError:
    _TELEGRAM_AVAILABLE = False
    logger.debug("python-telegram-bot not installed — Telegram service disabled")

from core.state import PlatformState
from models.signals import TradeRecord


class TelegramService:
    """Telegram bot for notifications and trade confirmations.

    Args:
        config: Platform Config object — reads telegram_bot_token and telegram_chat_id.
        on_confirm: Callback invoked when a trade is confirmed.
        on_reject: Callback invoked when a trade is rejected.
    """

    def __init__(
        self,
        config,
        on_confirm: Optional[Callable[[str], None]] = None,
        on_reject: Optional[Callable[[str], None]] = None,
    ) -> None:
        if not _TELEGRAM_AVAILABLE:
            raise ImportError(
                "python-telegram-bot is required for Telegram integration. "
                "Install with: pip install python-telegram-bot"
            )

        bot_token = getattr(config, "telegram_bot_token", "") or ""
        chat_id = getattr(config, "telegram_chat_id", "") or ""

        if not bot_token:
            raise ValueError(
                "TELEGRAM_BOT_TOKEN is missing from config/.env — "
                "set it before creating TelegramService"
            )
        if not chat_id:
            raise ValueError(
                "TELEGRAM_CHAT_ID is missing from config/.env — "
                "set it before creating TelegramService"
            )

        self._token = bot_token
        self._chat_id = chat_id
        self._on_confirm = on_confirm
        self._on_reject = on_reject
        self._state = PlatformState()

        self._app: Optional[Application] = None
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ready = threading.Event()

        logger.info(f"TelegramService initialised (chat_id={chat_id})")

    # ── Lifecycle ────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the Telegram bot in a background thread."""
        if self._thread and self._thread.is_alive():
            logger.warning("TelegramService already running")
            return

        self._thread = threading.Thread(
            target=self._run_bot, name="telegram-bot", daemon=True
        )
        self._thread.start()
        # Wait for the bot to initialise (up to 10s)
        self._ready.wait(timeout=10)
        logger.info("TelegramService started")

    def stop(self) -> None:
        """Stop the Telegram bot."""
        if self._loop and self._app:
            asyncio.run_coroutine_threadsafe(
                self._app.stop(), self._loop
            )
        logger.info("TelegramService stopped")

    def _run_bot(self) -> None:
        """Run the Telegram bot's async event loop."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        self._app = (
            Application.builder()
            .token(self._token)
            .build()
        )

        # Register handlers
        self._app.add_handler(CommandHandler("status", self._cmd_status))
        self._app.add_handler(CallbackQueryHandler(self._handle_callback))

        self._ready.set()

        try:
            self._loop.run_until_complete(self._app.run_polling(drop_pending_updates=True))
        except Exception as exc:
            logger.error(f"Telegram bot error: {exc}")
        finally:
            self._loop.close()

    # ── Public API (thread-safe) ─────────────────────────────────────

    async def send_notification(self, text: str) -> None:
        """Send a plain text message directly via Bot API (awaitable, no running bot required).

        Suitable for one-off sends and testing:
            asyncio.run(svc.send_notification("Hello"))
        """
        async with Bot(token=self._token) as bot:
            try:
                await bot.send_message(
                    chat_id=self._chat_id,
                    text=text,
                    parse_mode="HTML",
                )
            except Exception as exc:
                logger.error(f"Telegram send_notification failed: {exc}")
                raise

    def send_message(self, text: str) -> None:
        """Send a plain text message to the configured chat (requires bot started via start())."""
        if not self._loop or not self._app:
            logger.warning("Telegram bot not running — message not sent")
            return

        async def _send():
            try:
                await self._app.bot.send_message(
                    chat_id=self._chat_id,
                    text=text,
                    parse_mode="HTML",
                )
            except Exception as exc:
                logger.error(f"Telegram send failed: {exc}")

        asyncio.run_coroutine_threadsafe(_send(), self._loop)

    def send_trade_notification(self, trade: TradeRecord) -> None:
        """Send a formatted trade execution notification."""
        emoji = "🟢" if trade.direction.value == "BUY" else "🔴"
        text = (
            f"{emoji} <b>Trade Executed</b>\n\n"
            f"<b>Asset:</b> {trade.symbol}\n"
            f"<b>Direction:</b> {trade.direction.value}\n"
            f"<b>Confidence:</b> {trade.confidence:.1%}\n"
            f"<b>Mode:</b> {trade.mode}\n"
            f"<b>Order ID:</b> <code>{trade.order_id}</code>\n"
            f"<b>Reason:</b> {trade.reasoning}\n"
            f"<b>Source:</b> {trade.source}"
        )
        self.send_message(text)

    def send_trade_confirmation(self, trade: TradeRecord) -> None:
        """Send a trade confirmation request with inline buttons."""
        if not self._loop or not self._app:
            logger.warning("Telegram bot not running — confirmation not sent")
            return

        emoji = "🟡"
        text = (
            f"{emoji} <b>Trade Confirmation Required</b>\n\n"
            f"<b>Asset:</b> {trade.symbol}\n"
            f"<b>Direction:</b> {trade.direction.value}\n"
            f"<b>Confidence:</b> {trade.confidence:.1%}\n"
            f"<b>Reason:</b> {trade.reasoning}\n"
            f"<b>Source:</b> {trade.source}\n\n"
            f"<i>Approve or reject this trade:</i>"
        )

        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        "✅ Confirm Trade",
                        callback_data=json.dumps(
                            {"action": "confirm", "trade_id": trade.id}
                        ),
                    ),
                    InlineKeyboardButton(
                        "❌ Reject Trade",
                        callback_data=json.dumps(
                            {"action": "reject", "trade_id": trade.id}
                        ),
                    ),
                ]
            ]
        )

        async def _send():
            try:
                msg = await self._app.bot.send_message(
                    chat_id=self._chat_id,
                    text=text,
                    parse_mode="HTML",
                    reply_markup=keyboard,
                )
                # Store the message ID for later updates
                pc = self._state.get_pending_confirmations().get(trade.id)
                if pc:
                    pc.telegram_message_id = msg.message_id
            except Exception as exc:
                logger.error(f"Telegram confirmation send failed: {exc}")

        asyncio.run_coroutine_threadsafe(_send(), self._loop)

    # ── Handlers ─────────────────────────────────────────────────────

    async def _cmd_status(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle /status command."""
        summary = self._state.get_dashboard_summary()
        text = (
            "📊 <b>Platform Status</b>\n\n"
            f"<b>Technical Bot:</b> {summary['technical_bot_status']}\n"
            f"<b>News Agent:</b> {summary['news_agent_status']}\n"
            f"<b>Trading:</b> {'✅ Enabled' if summary['trading_enabled'] else '⛔ Paused'}\n"
            f"<b>Trades Today:</b> {summary['trades_today']}\n"
            f"<b>Pending:</b> {summary['pending_confirmations']}\n"
            f"<b>Signals:</b> {summary['recent_signals_count']}\n"
            f"<b>Blocked:</b> {summary['blocked_trades_count']}"
        )
        await update.message.reply_text(text, parse_mode="HTML")

    async def _handle_callback(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle inline button callbacks for trade confirmation."""
        query = update.callback_query
        await query.answer()

        try:
            data = json.loads(query.data)
            action = data.get("action")
            trade_id = data.get("trade_id")
        except (json.JSONDecodeError, AttributeError):
            await query.edit_message_text("⚠️ Invalid callback data")
            return

        if action == "confirm" and self._on_confirm:
            self._on_confirm(trade_id)
            await query.edit_message_text(
                f"✅ Trade <code>{trade_id}</code> <b>CONFIRMED</b>",
                parse_mode="HTML",
            )
            self._state.add_log(
                "INFO", "telegram",
                f"Trade confirmed via Telegram: {trade_id}",
            )

        elif action == "reject" and self._on_reject:
            self._on_reject(trade_id)
            await query.edit_message_text(
                f"❌ Trade <code>{trade_id}</code> <b>REJECTED</b>",
                parse_mode="HTML",
            )
            self._state.add_log(
                "INFO", "telegram",
                f"Trade rejected via Telegram: {trade_id}",
            )

        else:
            await query.edit_message_text("⚠️ Unknown action or handler not configured")


class NullTelegramService:
    """No-op Telegram service for when Telegram is disabled."""

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    async def send_notification(self, text: str) -> None:
        logger.debug(f"[Telegram disabled] Would send: {text[:100]}")

    def send_message(self, text: str) -> None:
        logger.debug(f"[Telegram disabled] Would send: {text[:100]}")

    def send_trade_notification(self, trade: TradeRecord) -> None:
        logger.debug(f"[Telegram disabled] Would notify: {trade.id}")

    def send_trade_confirmation(self, trade: TradeRecord) -> None:
        logger.debug(f"[Telegram disabled] Would request confirmation: {trade.id}")
