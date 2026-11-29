
from fastapi import FastAPI
from fastapi.testclient import TestClient

import backend.app.api.documents as documents_api

from backend.app.config.settings import settings


# ============================================================
# 1. FAKE INGESTION SERVICE
# ============================================================

class FakeIngestionService:
    """Mock service that avoids real OpenAI and FAISS operations."""

    def __init__(self):
        self.received_file_path = None

        self.documents = [
            {
                "document_id": "test-document-123",
                "filename": "employee_handbook.txt",
                "document_hash": "test-hash",
                "chunks_count": 2,
            }
        ]

    def ingest_document(self, file_path):
        self.received_file_path = file_path

        return {
            "document_id": "test-document-123",
            "filename": file_path.name,
            "chunks_created": 2,
            "vectors_stored": 2,
            "status": "completed",
            "duplicate": False,
        }

    def list_documents(self):
        return {
            "total_documents": len(self.documents),
            "documents": self.documents,
        }

    def get_document(self, document_id):
        for document in self.documents:
            if document["document_id"] == document_id:
                return {
                    **document,
                    "chunks": [
                        {
                            "chunk_id": "chunk-1",
                            "page_number": None,
                            "chunk_index": 0,
                            "start_index": 0,
                        },
                        {
                            "chunk_id": "chunk-2",
                            "page_number": None,
                            "chunk_index": 1,
                            "start_index": 100,
                        },
                    ],
                }

        return None

    def delete_document(self, document_id):
        for document in self.documents:
            if document["document_id"] == document_id:

                self.documents.remove(document)

                return {
                    "document_id": document_id,
                    "filename": document["filename"],
                    "deleted_chunks": document["chunks_count"],
                    "status": "deleted",
                }

        return None


# ============================================================
# 2. TEST CLIENT HELPERS
# ============================================================

def create_test_client():
    app = FastAPI()
    app.include_router(documents_api.router)

    return TestClient(app)


def create_management_client(fake_service, monkeypatch):

    monkeypatch.setattr(
        settings,
        "DOCUMENT_API_KEY",
        "test-secret-key",
    )

    app = FastAPI()
    app.include_router(documents_api.router)

    app.dependency_overrides[
        documents_api.get_ingestion_service
    ] = lambda: fake_service

    return TestClient(app)


# ============================================================
# 3. ORIGINAL DOCUMENT UPLOAD TESTS
# ============================================================

def test_successful_text_upload(monkeypatch, tmp_path):

    monkeypatch.setattr(
        settings,
        "DOCUMENT_API_KEY",
        "test-secret-key",
    )

    monkeypatch.setattr(
        documents_api,
        "UPLOAD_DIRECTORY",
        tmp_path,
    )

    fake_service = FakeIngestionService()

    app = FastAPI()
    app.include_router(documents_api.router)

    app.dependency_overrides[
        documents_api.get_ingestion_service
    ] = lambda: fake_service

    client = TestClient(app)

    response = client.post(
        "/documents/upload",
        headers={"X-API-Key": "test-secret-key"},
        files={
            "file": (
                "employee_handbook.txt",
                b"Employees receive 20 days of annual leave.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["document_id"] == "test-document-123"
    assert data["filename"] == "employee_handbook.txt"
    assert data["chunks_created"] == 2
    assert data["vectors_stored"] == 2
    assert data["status"] == "completed"
    assert data["file_size_bytes"] > 0

    assert fake_service.received_file_path is not None
    assert fake_service.received_file_path.exists()

    app.dependency_overrides.clear()
    client.close()


def test_upload_without_api_key(monkeypatch):

    monkeypatch.setattr(
        settings,
        "DOCUMENT_API_KEY",
        "test-secret-key",
    )

    client = create_test_client()

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "handbook.txt",
                b"Sample document",
                "text/plain",
            )
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Missing API key."

    client.close()


def test_upload_with_invalid_api_key(monkeypatch):

    monkeypatch.setattr(
        settings,
        "DOCUMENT_API_KEY",
        "test-secret-key",
    )

    client = create_test_client()

    response = client.post(
        "/documents/upload",
        headers={"X-API-Key": "wrong-key"},
        files={
            "file": (
                "handbook.txt",
                b"Sample document",
                "text/plain",
            )
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid API key."

    client.close()


def test_upload_unsupported_file_format(monkeypatch, tmp_path):

    monkeypatch.setattr(
        settings,
        "DOCUMENT_API_KEY",
        "test-secret-key",
    )

    monkeypatch.setattr(
        documents_api,
        "UPLOAD_DIRECTORY",
        tmp_path,
    )

    client = create_test_client()

    response = client.post(
        "/documents/upload",
        headers={"X-API-Key": "test-secret-key"},
        files={
            "file": (
                "malware.exe",
                b"Sample content",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400
    assert "Unsupported file format" in response.json()["detail"]

    client.close()


def test_upload_empty_file(monkeypatch, tmp_path):

    monkeypatch.setattr(
        settings,
        "DOCUMENT_API_KEY",
        "test-secret-key",
    )

    monkeypatch.setattr(
        documents_api,
        "UPLOAD_DIRECTORY",
        tmp_path,
    )

    client = create_test_client()

    response = client.post(
        "/documents/upload",
        headers={"X-API-Key": "test-secret-key"},
        files={
            "file": (
                "empty.txt",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty."

    client.close()


def test_upload_exceeding_size_limit(monkeypatch, tmp_path):

    monkeypatch.setattr(
        settings,
        "DOCUMENT_API_KEY",
        "test-secret-key",
    )

    monkeypatch.setattr(
        settings,
        "MAX_UPLOAD_SIZE_MB",
        1,
    )

    monkeypatch.setattr(
        documents_api,
        "UPLOAD_DIRECTORY",
        tmp_path,
    )

    client = create_test_client()

    large_content = b"A" * (1024 * 1024 + 1)

    response = client.post(
        "/documents/upload",
        headers={"X-API-Key": "test-secret-key"},
        files={
            "file": (
                "large_document.txt",
                large_content,
                "text/plain",
            )
        },
    )

    assert response.status_code == 413
    assert "maximum upload size" in response.json()["detail"]

    client.close()


def test_invalid_pdf_content(monkeypatch, tmp_path):

    monkeypatch.setattr(
        settings,
        "DOCUMENT_API_KEY",
        "test-secret-key",
    )

    monkeypatch.setattr(
        documents_api,
        "UPLOAD_DIRECTORY",
        tmp_path,
    )

    client = create_test_client()

    response = client.post(
        "/documents/upload",
        headers={"X-API-Key": "test-secret-key"},
        files={
            "file": (
                "invalid.pdf",
                b"This is not a PDF file.",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert "not a valid PDF" in response.json()["detail"]

    client.close()


# ============================================================
# 4. DOCUMENT LISTING API TESTS
# ============================================================

def test_list_documents_successfully(monkeypatch):

    fake_service = FakeIngestionService()

    client = create_management_client(
        fake_service,
        monkeypatch,
    )

    response = client.get(
        "/documents/",
        headers={"X-API-Key": "test-secret-key"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_documents"] == 1
    assert len(data["documents"]) == 1

    assert (
        data["documents"][0]["document_id"]
        == "test-document-123"
    )

    assert (
        data["documents"][0]["filename"]
        == "employee_handbook.txt"
    )

    client.close()


def test_list_documents_without_api_key(monkeypatch):

    fake_service = FakeIngestionService()

    client = create_management_client(
        fake_service,
        monkeypatch,
    )

    response = client.get("/documents/")

    assert response.status_code == 401
    assert response.json()["detail"] == "Missing API key."

    client.close()


# ============================================================
# 5. DOCUMENT DETAILS API TESTS
# ============================================================

def test_get_document_successfully(monkeypatch):

    fake_service = FakeIngestionService()

    client = create_management_client(
        fake_service,
        monkeypatch,
    )

    response = client.get(
        "/documents/test-document-123",
        headers={"X-API-Key": "test-secret-key"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["document_id"] == "test-document-123"
    assert data["filename"] == "employee_handbook.txt"
    assert data["chunks_count"] == 2
    assert len(data["chunks"]) == 2

    client.close()


def test_get_nonexistent_document_returns_404(monkeypatch):

    fake_service = FakeIngestionService()

    client = create_management_client(
        fake_service,
        monkeypatch,
    )

    response = client.get(
        "/documents/unknown-document",
        headers={"X-API-Key": "test-secret-key"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."

    client.close()


# ============================================================
# 6. DOCUMENT DELETION API TESTS
# ============================================================

def test_delete_document_successfully(monkeypatch):

    fake_service = FakeIngestionService()

    client = create_management_client(
        fake_service,
        monkeypatch,
    )

    response = client.delete(
        "/documents/test-document-123",
        headers={"X-API-Key": "test-secret-key"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["document_id"] == "test-document-123"
    assert data["filename"] == "employee_handbook.txt"
    assert data["deleted_chunks"] == 2
    assert data["status"] == "deleted"

    # Confirm the document is no longer listed.
    list_response = client.get(
        "/documents/",
        headers={"X-API-Key": "test-secret-key"},
    )

    assert list_response.json()["total_documents"] == 0

    client.close()


def test_delete_nonexistent_document_returns_404(monkeypatch):

    fake_service = FakeIngestionService()

    client = create_management_client(
        fake_service,
        monkeypatch,
    )

    response = client.delete(
        "/documents/unknown-document",
        headers={"X-API-Key": "test-secret-key"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."

    client.close()


def test_delete_document_without_api_key(monkeypatch):

    fake_service = FakeIngestionService()

    client = create_management_client(
        fake_service,
        monkeypatch,
    )

    response = client.delete(
        "/documents/test-document-123"
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Missing API key."

    client.close()
