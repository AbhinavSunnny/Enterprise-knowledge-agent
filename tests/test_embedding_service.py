
from unittest.mock import MagicMock, patch

import pytest

from backend.app.services.embedding_service import EmbeddingService


@pytest.fixture
def embedding_service():
    with patch(
        "backend.app.services.embedding_service.OpenAI"
    ):
        return EmbeddingService()


def test_generate_embeddings(embedding_service):

    fake_response = MagicMock()

    fake_response.data = [
        MagicMock(index=0, embedding=[0.1, 0.2, 0.3]),
        MagicMock(index=1, embedding=[0.4, 0.5, 0.6]),
    ]

    embedding_service.client.embeddings.create.return_value = (
        fake_response
    )

    result = embedding_service.generate_embeddings(
        ["First document", "Second document"]
    )

    assert len(result) == 2
    assert result[0] == [0.1, 0.2, 0.3]
    assert result[1] == [0.4, 0.5, 0.6]


def test_empty_input(embedding_service):

    result = embedding_service.generate_embeddings([])

    assert result == []


def test_invalid_input_type(embedding_service):

    with pytest.raises(TypeError):
        embedding_service.generate_embeddings("not a list")


def test_empty_text_validation(embedding_service):

    with pytest.raises(ValueError):
        embedding_service.generate_embeddings(["Valid text", ""])


def test_generate_query_embedding(embedding_service):

    fake_response = MagicMock()

    fake_response.data = [
        MagicMock(index=0, embedding=[0.1, 0.2, 0.3])
    ]

    embedding_service.client.embeddings.create.return_value = (
        fake_response
    )

    result = embedding_service.generate_query_embedding(
        "How many annual leave days are available?"
    )

    assert result == [0.1, 0.2, 0.3]


def test_empty_query(embedding_service):

    with pytest.raises(ValueError):
        embedding_service.generate_query_embedding(" ")
