
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


# Find the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Find and load the .env file.
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)


class Settings(BaseSettings):

    # OpenAI configuration
    OPENAI_API_KEY: str

    OPENAI_CHAT_MODEL: str = "gpt-4o-mini"

    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    # RAG configuration
    CHUNK_SIZE: int = 1000

    CHUNK_OVERLAP: int = 200

    TOP_K: int = 5

    SIMILARITY_THRESHOLD: float = 0.30

    # Document upload configuration
    MAX_UPLOAD_SIZE_MB: int = 20

    # API authentication
    DOCUMENT_API_KEY: str

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore"
    )


# Create a shared settings instance.
settings = Settings()
