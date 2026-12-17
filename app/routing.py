"""LiteLLM routing helpers.

Every provider in the app is reached through LiteLLM, including the local
ones: LM Studio is driven through LiteLLM's ``openai`` provider and Ollama
through its ``ollama`` provider. LiteLLM needs the provider prefix in the model
string, and an unknown prefix fails only when the request is made - which is
too late.

:func:`resolve_provider` asks LiteLLM which provider a model string routes to,
so the UI can show it and flag an unusable model before a query is sent.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Route:
    """Where a model string will actually be sent."""

    ok: bool
    provider: str = ""
    model: str = ""
    api_base: str = ""
    error: str = ""


def resolve_provider(model: str, api_base: str = "") -> Route:
    """Resolve the LiteLLM provider for a model string.

    Returns a route with ``ok=False`` and an explanation when LiteLLM cannot
    make sense of the model string.
    """
    if not model or not model.strip():
        return Route(ok=False, error="No model selected")
    try:
        from litellm import get_llm_provider

        resolved_model, provider, resolved_base, _ = get_llm_provider(model=model)
    except Exception as exc:  # noqa: BLE001 - LiteLLM raises several types
        return Route(ok=False, error=str(exc).split(".")[0].strip())

    return Route(
        ok=True,
        provider=provider,
        model=resolved_model,
        api_base=resolved_base or api_base,
    )


def provider_label(provider: str) -> str:
    """A friendly name for a LiteLLM provider id."""
    return {
        "openai": "OpenAI-compatible",
        "ollama": "Ollama",
        "groq": "Groq",
        "nvidia_nim": "NVIDIA NIM",
        "anthropic": "Anthropic",
        "together_ai": "Together AI",
        "custom": "Custom",
    }.get(provider, provider.replace("_", " ").title())
