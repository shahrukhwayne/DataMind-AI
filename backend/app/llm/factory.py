from app.config import Settings
from app.llm.base import LLMClient
from app.llm.http_clients import AnthropicClient, GroqClient


def build_llm(settings: Settings, transport=None) -> LLMClient | None:
    """Pick the provider. ``auto`` prefers Anthropic when both keys exist. ``None`` => basic (non-AI) mode."""
    provider = settings.llm_provider.lower()
    anthropic_key = settings.anthropic_api_key.get_secret_value()
    groq_key = settings.groq_api_key.get_secret_value()
    args = {
        "timeout": settings.llm_timeout_seconds,
        "default_max_tokens": settings.llm_max_tokens,
        "transport": transport,
    }
    if provider in ("anthropic", "auto") and anthropic_key:
        return AnthropicClient(anthropic_key, settings.anthropic_model, **args)
    if provider in ("groq", "auto") and groq_key:
        return GroqClient(groq_key, settings.groq_model, **args)
    return None
