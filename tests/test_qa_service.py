
import pytest

from unittest.mock import Mock

from backend.app.services.qa_service import (
    QuestionAnsweringService,
)


@pytest.fixture
def mock_retriever():
    retriever = Mock()

    retriever.retrieve.return_value = [
        {
            "chunk_id": "chunk-1",
            "document_id": "doc-1",
            "filename": "employee_handbook.pdf",
            "page_number": 2,
            "text": "Employees receive 20 days of annual leave.",
            "similarity_score": 0.92,
        }
    ]

    return retriever


@pytest.fixture
def mock_generation_service():
    service = Mock()

    service.generate_answer.return_value = {
        "answer": (
            "Employees receive 20 days of annual leave. "
            "[Source 1]"
        ),
        "sources": [
            {
                "filename": "employee_handbook.pdf",
                "page_number": 2,
            }
        ],
        "status": "completed",
    }

    return service


@pytest.fixture
def qa_service(mock_retriever, mock_generation_service):
    return QuestionAnsweringService(
        retriever=mock_retriever,
        generation_service=mock_generation_service,
    )


def test_successful_question_answering(
    qa_service,
    mock_retriever,
    mock_generation_service,
):
    result = qa_service.answer_question(
        "How many annual leave days do employees receive?"
    )

    assert result["status"] == "completed"
    assert "20 days" in result["answer"]
    assert result["question"] == (
        "How many annual leave days do employees receive?"
    )

    mock_retriever.retrieve.assert_called_once()

    mock_generation_service.generate_answer.assert_called_once()


def test_question_is_passed_to_retriever(
    qa_service,
    mock_retriever,
):
    question = "What is the annual leave policy?"

    qa_service.answer_question(question)

    mock_retriever.retrieve.assert_called_once_with(question)


def test_retrieved_chunks_are_passed_to_generation(
    qa_service,
    mock_retriever,
    mock_generation_service,
):
    qa_service.answer_question("Annual leave policy")

    retrieved_chunks = mock_retriever.retrieve.return_value

    mock_generation_service.generate_answer.assert_called_once_with(
        question="Annual leave policy",
        retrieved_chunks=retrieved_chunks,
    )


def test_empty_question_rejected(qa_service):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        qa_service.answer_question("   ")


def test_invalid_question_type_rejected(qa_service):
    with pytest.raises(TypeError, match="Question must be a string"):
        qa_service.answer_question(None)


def test_no_retrieved_chunks_returns_abstention(
    qa_service,
    mock_retriever,
    mock_generation_service,
):
    mock_retriever.retrieve.return_value = []

    mock_generation_service.generate_answer.return_value = {
        "answer": (
            "I could not find sufficient information in the "
            "available documents to answer this question."
        ),
        "sources": [],
        "status": "insufficient_context",
    }

    result = qa_service.answer_question(
        "What is the office address?"
    )

    assert result["status"] == "insufficient_context"
    assert result["sources"] == []


def test_invalid_retriever_response_rejected(
    qa_service,
    mock_retriever,
):
    mock_retriever.retrieve.return_value = None

    with pytest.raises(ValueError, match="must return a list"):
        qa_service.answer_question("Annual leave policy")


def test_invalid_generation_response_rejected(
    qa_service,
    mock_generation_service,
):
    mock_generation_service.generate_answer.return_value = {
        "answer": "",
        "sources": [],
        "status": "completed",
    }

    with pytest.raises(ValueError, match="non-empty string"):
        qa_service.answer_question("Annual leave policy")


def test_invalid_generation_status_rejected(
    qa_service,
    mock_generation_service,
):
    mock_generation_service.generate_answer.return_value = {
        "answer": "Some answer.",
        "sources": [],
        "status": "unknown",
    }

    with pytest.raises(ValueError, match="invalid status"):
        qa_service.answer_question("Annual leave policy")
