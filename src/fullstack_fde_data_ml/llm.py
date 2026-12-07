"""Chat model factory driven by :mod:`fullstack_fde_data_ml.config`."""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from fullstack_fde_data_ml.config import Settings, get_settings


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Return the configured chat model (default ``openai:gpt-6-luna``)."""
    s = settings or get_settings()
    return init_chat_model(
        s.llm_model,
        temperature=s.llm_temperature,
        timeout=s.llm_timeout,
        max_retries=s.llm_max_retries,
    )
