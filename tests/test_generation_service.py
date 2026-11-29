
import pytest

from unittest.mock import Mock

from backend.app.generation.generation_service import GenerationService


@pytest.fixture
def mock_openai_client():
    return Mock()


@pytest.fixture
def generation_service(mock_openai_client):
    return GenerationService(client=mock_openai_client)


@pytest.fixture
def retrieved_chunks():
    return [
        {
            "chunk_id": "chunk-1",
            "document_id": "doc-1",
            "filename": "employee_handbook.pdf",
            "page_number": 2,
            "text": "Employees are entitled to 20 days of annual leave.",
            "similarity_score": 0.92,
        }
    ]


def configure_mock_response(client, answer):
    client.chat.completions.create.return_value.choices = [
        Mock(message=Mock(content=answer))
    ]


def test_successful_answer_generation(
    generation_service,
    mock_openai_client,
    retrieved_chunks,
):
    answer = (
        "Employees are entitled to 20 days of annual leave. "
        "[Source 1]"
    )

    configure_mock_response(mock_openai_client, answer)

    result = generation_service.generate_answer(
        question="How many annual leave days?",
        retrieved_chunks=retrieved_chunks,
    )

    assert result["answer"] == answer
    assert result["status"] == "completed"
    assert len(result["sources"]) == 1
    assert result["sources"][0]["filename"] == "employee_handbook.pdf"

    mock_openai_client.chat.completions.create.assert_called_once()


def test_empty_question_rejected(generation_service, retrieved_chunks):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        generation_service.generate_answer(
            question="   ",
            retrieved_chunks=retrieved_chunks,
        )


def test_invalid_question_type_rejected(
    generation_service,
    retrieved_chunks,
):
    with pytest.raises(TypeError, match="Question must be a string"):
        generation_service.generate_answer(
            question=None,
            retrieved_chunks=retrieved_chunks,
        )


def test_no_context_returns_abstention(
    generation_service,
    mock_openai_client,
):
    result = generation_service.generate_answer(
        question="What is the company's office address?",
        retrieved_chunks=[],
    )

    assert result["answer"] == GenerationService.ABSTENTION_MESSAGE
    assert result["sources"] == []
    assert result["status"] == "insufficient_context"

    mock_openai_client.chat.completions.create.assert_not_called()


def test_empty_model_response_rejected(
    generation_service,
    mock_openai_client,
    retrieved_chunks,
):
    configure_mock_response(mock_openai_client, "   ")

    with pytest.raises(ValueError, match="answer is empty"):
        generation_service.generate_answer(
            question="How many annual leave days?",
            retrieved_chunks=retrieved_chunks,
        )


def test_invalid_source_citation_rejected(
    generation_service,
    mock_openai_client,
    retrieved_chunks,
):
    configure_mock_response(
        mock_openai_client,
        "Employees receive 20 days of leave. [Source 5]",
    )

    with pytest.raises(ValueError, match="invalid source citation"):
        generation_service.generate_answer(
            question="How many annual leave days?",
            retrieved_chunks=retrieved_chunks,
        )


def test_missing_source_citation_rejected(
    generation_service,
    mock_openai_client,
    retrieved_chunks,
):
    configure_mock_response(
        mock_openai_client,
        "Employees receive 20 days of annual leave.",
    )

    with pytest.raises(ValueError, match="source citations"):
        generation_service.generate_answer(
            question="How many annual leave days?",
            retrieved_chunks=retrieved_chunks,
        )


def test_exact_abstention_response_accepted(
    generation_service,
    mock_openai_client,
    retrieved_chunks,
):
    configure_mock_response(
        mock_openai_client,
        GenerationService.ABSTENTION_MESSAGE,
    )

    result = generation_service.generate_answer(
        question="What is the company's office address?",
        retrieved_chunks=retrieved_chunks,
    )

    assert result["status"] == "insufficient_context"
    assert result["answer"] == GenerationService.ABSTENTION_MESSAGE


def test_openai_failure_is_wrapped(
    generation_service,
    mock_openai_client,
    retrieved_chunks,
):
    mock_openai_client.chat.completions.create.side_effect = (
        Exception("Simulated API failure")
    )

    with pytest.raises(RuntimeError, match="Answer generation failed"):
        generation_service.generate_answer(
            question="How many annual leave days?",
            retrieved_chunks=retrieved_chunks,
        )


def test_empty_chunk_text_rejected(generation_service):
    invalid_chunks = [
        {
            "filename": "empty.txt",
            "text": "   ",
        }
    ]

    with pytest.raises(ValueError, match="non-empty text"):
        generation_service.generate_answer(
            question="What is in this document?",
            retrieved_chunks=invalid_chunks,
        )
