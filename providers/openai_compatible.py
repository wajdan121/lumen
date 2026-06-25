"""Generic OpenAI-compatible LLM provider.

Works with any API that speaks the OpenAI chat-completions protocol:

  Provider          BASE_URL
  ────────────────  ───────────────────────────────────
  OpenAI            https://api.openai.com/v1
  xAI Grok          https://api.x.ai/v1
  Mistral           https://api.mistral.ai/v1
  Together AI       https://api.together.xyz/v1
  Ollama (local)    http://localhost:11434/v1
  LM Studio         http://localhost:1234/v1

Configure via environment variables — see .env.example for the full list.
"""

from __future__ import annotations

import time
from typing import Any, Optional
from urllib.parse import urlparse

import openai
from loguru import logger

from providers.base import LLMProvider, LLMProviderError, extract_json

_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 2.0


class OpenAICompatibleProvider(LLMProvider):
    """LLM provider for any OpenAI-compatible chat-completions endpoint."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: int = 60,
    ) -> None:
        if not api_key:
            raise LLMProviderError(
                "NEWS_LLM_API_KEY is required — set it in .env"
            )
        if not base_url:
            raise LLMProviderError(
                "NEWS_LLM_BASE_URL is required — e.g. https://api.openai.com/v1"
            )
        if not model:
            raise LLMProviderError(
                "NEWS_LLM_MODEL is required — e.g. gpt-4o-mini"
            )

        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=float(timeout),
        )
        self._model = model
        self._base_url = base_url

        # Log base_url but never the key
        parsed = urlparse(base_url)
        self._display_name = f"{parsed.netloc or base_url}/{model}"
        logger.info(
            f"OpenAICompatibleProvider ready "
            f"(endpoint={parsed.netloc or base_url}, model={model})"
        )

    def provider_name(self) -> str:
        return f"OpenAI-compatible ({self._display_name})"

    def model_name(self) -> str:
        return self._model

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        response_format: Optional[str] = None,
    ) -> dict[str, Any]:
        last_exc: Optional[Exception] = None

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                kwargs: dict[str, Any] = {
                    "model": self._model,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if response_format == "json_object":
                    kwargs["response_format"] = {"type": "json_object"}

                response = self._client.chat.completions.create(**kwargs)
                raw_text = (response.choices[0].message.content or "").strip()

                if not raw_text:
                    raise LLMProviderError("Empty response from LLM API")

                result = extract_json(raw_text)
                logger.debug(
                    f"LLM response (attempt {attempt}): {str(result)[:200]}"
                )
                return result

            except (openai.RateLimitError, openai.APIConnectionError) as exc:
                last_exc = exc
                wait = _RETRY_BASE_DELAY * attempt
                logger.warning(
                    f"LLM API transient error (attempt {attempt}/{_MAX_RETRIES}): "
                    f"{exc}. Retrying in {wait:.0f}s…"
                )
                time.sleep(wait)

            except openai.APIError as exc:
                logger.error(f"LLM API error (non-retryable): {exc}")
                raise LLMProviderError(f"LLM API error: {exc}") from exc

            except LLMProviderError:
                raise

            except Exception as exc:
                logger.error(f"Unexpected error calling LLM: {exc}")
                raise LLMProviderError(f"Unexpected error: {exc}") from exc

        raise LLMProviderError(
            f"LLM API failed after {_MAX_RETRIES} attempts: {last_exc}"
        )

    def health_check(self) -> bool:
        try:
            self.complete(
                system_prompt='Respond with {"ok": true}',
                user_prompt="health check",
                max_tokens=32,
                response_format="json_object",
            )
            return True
        except Exception:
            return False
