"""Anthropic and Groq clients over plain HTTPS (httpx). No vendor SDKs, no hard-coded keys.

API keys come from settings (environment variables / secrets files) and are only ever sent in request
headers; they are never logged and never included in error messages.
"""

import logging
import time

import httpx

from app.core.exceptions import LLMError, LLMUnavailableError
from app.llm.base import ChatMessage

logger = logging.getLogger(__name__)
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class _HttpClient:
    provider = "base"

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float,
        default_max_tokens: int,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._key, self.model, self._timeout, self._default_max = api_key, model, timeout, default_max_tokens
        self._transport = transport

    def _post(self, url: str, headers: dict, body: dict) -> dict:
        last: Exception | None = None
        for attempt in range(2):  # one retry for transient failures
            try:
                with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                    response = client.post(url, headers=headers, json=body)
            except httpx.TimeoutException as exc:
                last = LLMUnavailableError(f"The {self.provider} AI service timed out.")
                logger.warning("%s timeout (attempt %d)", self.provider, attempt + 1)
                if attempt == 0:
                    time.sleep(0.5)
                    continue
                raise last from exc
            except httpx.HTTPError as exc:
                raise LLMUnavailableError(f"Could not reach the {self.provider} AI service.") from exc
            if response.status_code in (500, 502, 503, 529) and attempt == 0:
                time.sleep(0.5)
                continue
            return self._handle(response)
        raise last or LLMUnavailableError("The AI service is unavailable.")  # pragma: no cover

    def _handle(self, response: httpx.Response) -> dict:
        if response.is_success:
            try:
                return response.json()
            except ValueError as exc:
                raise LLMError(f"The {self.provider} AI service returned an unreadable response.") from exc
        code = response.status_code
        logger.warning("%s returned HTTP %d", self.provider, code)
        if code in (401, 403):
            raise LLMError(f"The {self.provider} API key was rejected. Check the key configured on the server.")
        if code == 429:
            raise LLMUnavailableError(f"The {self.provider} AI service is rate-limiting requests. Try again shortly.")
        if code == 400:
            raise LLMError(f"The {self.provider} AI service rejected the request (bad model name or request size?).")
        raise LLMUnavailableError(f"The {self.provider} AI service had a problem (HTTP {code}).")


class AnthropicClient(_HttpClient):
    provider = "anthropic"

    def complete(
        self, system: str, messages: list[ChatMessage], *, max_tokens: int | None = None, temperature: float = 0.0
    ) -> str:
        data = self._post(
            ANTHROPIC_URL,
            {"x-api-key": self._key, "anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json"},
            {
                "model": self.model,
                "max_tokens": max_tokens or self._default_max,
                "temperature": temperature,
                "system": system,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
            },
        )
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()
        if not text:
            raise LLMError("The Anthropic AI service returned an empty answer.")
        return text


class GroqClient(_HttpClient):
    provider = "groq"

    def complete(
        self, system: str, messages: list[ChatMessage], *, max_tokens: int | None = None, temperature: float = 0.0
    ) -> str:
        data = self._post(
            GROQ_URL,
            {"Authorization": f"Bearer {self._key}", "content-type": "application/json"},
            {
                "model": self.model,
                "max_tokens": max_tokens or self._default_max,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system},
                    *({"role": m.role, "content": m.content} for m in messages),
                ],
            },
        )
        try:
            text = (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("The Groq AI service returned an unexpected response.") from exc
        if not text:
            raise LLMError("The Groq AI service returned an empty answer.")
        return text
