"""Project settings, loaded from environment variables and the repo-root ``.env``."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
DATA_DIR = PROJECT_ROOT / "data"
RFQ_DIR = DATA_DIR / "rfqs"

# doctr (fast_base + crnn_vgg16_bn) or tesseract (Unstructured, always ocr_only)
OcrEngine = Literal["doctr", "tesseract"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore"
    )

    # --- API keys ---
    openai_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    hf_token: SecretStr | None = None

    # --- LLM ---
    # "<provider>:<model>" string understood by langchain's init_chat_model
    llm_model: str = "openai:gpt-6-luna"
    # gpt-6-luna only accepts the default temperature (1); other values return HTTP 400
    llm_temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    llm_timeout: float = 120.0
    llm_max_retries: int = 2

    # --- RFQ pipeline ---
    # Images: true = run OCR, false = stub output
    rfq_use_ocr: bool = False
    rfq_ocr_engine: OcrEngine = "doctr"
    # Full path to tesseract.exe, only needed when it is not on PATH
    tesseract_cmd: str | None = None


@lru_cache
def get_settings() -> Settings:
    # Also export .env to os.environ so libraries that read it directly
    # (LangSmith tracing, provider SDKs) see the same values.
    load_dotenv(ENV_FILE)
    return Settings()
