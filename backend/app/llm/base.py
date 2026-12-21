"""Provider-neutral LLM interface."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "user" | "assistant"
    content: str


class LLMClient(Protocol):
    provider: str
    model: str

    def complete(
        self, system: str, messages: list[ChatMessage], *, max_tokens: int | None = None, temperature: float = 0.0
    ) -> str:
        """Return the assistant's reply text. Raises LLMError / LLMUnavailableError."""
        ...
