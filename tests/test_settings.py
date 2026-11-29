
from backend.app.config.settings import settings


def test_chat_model():
    assert settings.OPENAI_CHAT_MODEL == "gpt-4o-mini"


def test_embedding_model():
    assert settings.OPENAI_EMBEDDING_MODEL == "text-embedding-3-small"


def test_chunk_configuration():
    assert settings.CHUNK_SIZE == 1000
    assert settings.CHUNK_OVERLAP == 200


def test_retrieval_configuration():
    assert settings.TOP_K == 5


def test_upload_limit():
    assert settings.MAX_UPLOAD_SIZE_MB == 20
