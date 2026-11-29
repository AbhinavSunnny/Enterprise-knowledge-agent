
import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.api.auth import require_api_key
from backend.app.api.qa import get_qa_service, router
from backend.app.config.settings import settings


class FakeQAService:
    """Mock QA service for API testing."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.received_question = None

    def answer_question(self, question):
        self.received_question = question

        if self.error:
            raise self.error

        return self.result


def create_test_client(monkeypatch, fake_service):
    monkeypatch.setattr(
        settings,
        "DOCUMENT_API_KEY",
        "test-secret-key",
    )

    app = FastAPI()
    app.include_router(router)

    app.dependency_overrides[get_qa_service] = lambda: fake_service

    return TestClient(app)


def test_successful_question_answering(monkeypatch):
    fake_service = FakeQAService(
        result={
            "question": "How many annual leave days are employees entitled to?",
            "answer": "Employees receive 20 days of annual leave. [Source 1]",
            "sources": [
                {
                    "filename": "sample.txt",
                    "page_number": None,
                    "chunk_id": "chunk-123",
                    "similarity_score": 0.85,
                }
            ],
            "status": "completed",
        }
    )

    client = create_test_client(monkeypatch, fake_service)

    response = client.post(
        "/qa/ask",
        headers={"X-API-Key": "test-secret-key"},
        json={
            "question": "How many annual leave days are employees entitled to?"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == (
        "Employees receive 20 days of annual leave. [Source 1]"
    )
    assert data["status"] == "completed"
    assert len(data["sources"]) == 1
    assert data["sources"][0]["filename"] == "sample.txt"
    assert data["sources"][0]["chunk_id"] == "chunk-123"
    assert data["sources"][0]["similarity_score"] == 0.85

    assert fake_service.received_question == (
        "How many annual leave days are employees entitled to?"
    )

    client.close()


def test_question_without_api_key(monkeypatch):
    fake_service = FakeQAService(result={})

    client = create_test_client(monkeypatch, fake_service)

    response = client.post(
        "/qa/ask",
        json={"question": "What is the leave policy?"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Missing API key."

    client.close()


def test_question_with_invalid_api_key(monkeypatch):
    fake_service = FakeQAService(result={})

    client = create_test_client(monkeypatch, fake_service)

    response = client.post(
        "/qa/ask",
        headers={"X-API-Key": "wrong-key"},
        json={"question": "What is the leave policy?"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid API key."

    client.close()


@pytest.mark.parametrize(
    "question",
    [
        "",
        "   ",
    ],
)
def test_empty_question_rejected(monkeypatch, question):
    fake_service = FakeQAService(result={})

    client = create_test_client(monkeypatch, fake_service)

    response = client.post(
        "/qa/ask",
        headers={"X-API-Key": "test-secret-key"},
        json={"question": question},
    )

    assert response.status_code == 422

    client.close()


def test_question_exceeding_maximum_length(monkeypatch):
    fake_service = FakeQAService(result={})

    client = create_test_client(monkeypatch, fake_service)

    response = client.post(
        "/qa/ask",
        headers={"X-API-Key": "test-secret-key"},
        json={"question": "A" * 2001},
    )

    assert response.status_code == 422

    client.close()


def test_question_without_relevant_context(monkeypatch):
    fake_service = FakeQAService(
        result={
            "question": "What is the company office address?",
            "answer": (
                "I could not find sufficient information "
                "in the uploaded documents to answer this question."
            ),
            "sources": [],
            "status": "insufficient_context",
        }
    )

    client = create_test_client(monkeypatch, fake_service)

    response = client.post(
        "/qa/ask",
        headers={"X-API-Key": "test-secret-key"},
        json={"question": "What is the company office address?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "insufficient_context"
    assert data["sources"] == []
    assert "could not find sufficient information" in data["answer"]

    client.close()


def test_qa_service_validation_error_returns_400(monkeypatch):
    fake_service = FakeQAService(
        error=ValueError("Invalid question.")
    )

    client = create_test_client(monkeypatch, fake_service)

    response = client.post(
        "/qa/ask",
        headers={"X-API-Key": "test-secret-key"},
        json={"question": "What is the leave policy?"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid question."

    client.close()


def test_qa_service_unexpected_error_returns_500(monkeypatch):
    fake_service = FakeQAService(
        error=RuntimeError("Internal service failure.")
    )

    client = create_test_client(monkeypatch, fake_service)

    response = client.post(
        "/qa/ask",
        headers={"X-API-Key": "test-secret-key"},
        json={"question": "What is the leave policy?"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to process the question. Please try again."
    )

    client.close()
