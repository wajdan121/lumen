"""Abstract LLM provider interface.

All LLM providers must implement this base class so agents can swap
models without changing their own code.  The interface enforces:
  1. Structured JSON output (parsed into dicts, not raw text).
  2. Retry and error handling owned by the provider.
  3. Token/cost tracking surface.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Optional

from loguru import logger


class LLMProvider(ABC):
    """Base class for all LLM providers."""

    @abstractmethod
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        response_format: Optional[str] = None,
    ) -> dict[str, Any]:
        """Send a chat completion request and return parsed JSON.

        Args:
            system_prompt: System-level instruction.
            user_prompt: User-level content (the actual query).
            max_tokens: Maximum tokens in the response.
            temperature: Sampling temperature.
            response_format: Optional hint for the provider (e.g. "json_object").

        Returns:
            Parsed JSON dict from the model's response.

        Raises:
            LLMProviderError: On any unrecoverable failure.
        """

    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable name for logging."""

    @abstractmethod
    def model_name(self) -> str:
        """Currently configured model identifier."""

    def health_check(self) -> bool:
        """Return True if the provider is reachable. Override for real checks."""
        return True


class LLMProviderError(Exception):
    """Raised when an LLM provider encounters an unrecoverable error."""


def extract_json(raw: str) -> dict[str, Any]:
    """Extract the first JSON object from a potentially-noisy LLM response.

    Handles common issues:
      - Markdown fences (```json ... ```)
      - Leading/trailing text around the JSON
      - Nested braces (greedy match)
    """
    # Strip markdown code fences
    cleaned = re.sub(r"```(?:json)?\s*", "", raw)
    cleaned = re.sub(r"```\s*$", "", cleaned)

    # Find the first { ... } block (greedy)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise LLMProviderError(f"No JSON object found in LLM response: {raw[:200]!r}")

    try:
        return json.loads(match.group())
    except json.JSONDecodeError as exc:
        raise LLMProviderError(
            f"Invalid JSON in LLM response: {exc}. Raw: {raw[:200]!r}"
        ) from exc
