"""Provider-agnostic access to the chat model and the embedding model."""

import re
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_ollama import OllamaEmbeddings

from .config import settings

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def get_chat_model(temperature: float = 0.2, json_mode: bool = False, model_name: str | None = None) -> BaseChatModel:
    """Return the configured chat model. json_mode forces the model to emit a single JSON object.

    model_name overrides the configured model of the same provider (used to pick a stronger evaluation judge).
    """
    provider = settings.llm_provider.lower()
    if provider == "groq":
        if not settings.groq_api_key:
            raise RuntimeError("LLM_PROVIDER=groq but GROQ_API_KEY is empty")
        from langchain_groq import ChatGroq

        kwargs = {"model_kwargs": {"response_format": {"type": "json_object"}}} if json_mode else {}
        return ChatGroq(
            model=model_name or settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=temperature,
            max_tokens=1024,
            **kwargs,
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        # reasoning=False turns off the "thinking" phase of reasoning models such as qwen3
        return ChatOllama(
            model=model_name or settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=temperature,
            reasoning=False,
            num_ctx=settings.ollama_num_ctx,
            num_predict=1024,  # small models in JSON mode can otherwise ramble until the context is full
            **({"format": "json"} if json_mode else {}),
        )
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")


def model_label() -> str:
    if settings.llm_provider.lower() == "groq":
        return f"groq/{settings.groq_model}"
    return f"ollama/{settings.ollama_model}"


@lru_cache
def get_embeddings() -> Embeddings:
    return OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_base_url)


def clean(text: str) -> str:
    """Remove any leftover <think> blocks and surrounding whitespace."""
    return _THINK_RE.sub("", text).strip()
