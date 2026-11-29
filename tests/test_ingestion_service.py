
import pytest

from unittest.mock import Mock, patch

from backend.app.services.document_service import (
    DocumentIngestionService,
)


@pytest.fixture
def mock_embedding_service():
    service = Mock()
    service.generate_embeddings.return_value = [
        [0.1, 0.2, 0.3]
    ]
    return service


@pytest.fixture
def mock_vector_store():
    store = Mock()
    store.add_chunks.return_value = 1
    store.find_document_by_hash.return_value = None

    # Simulate FAISS document metadata.
    store.metadata = {}

    return store


@pytest.fixture
def ingestion_service(
    mock_embedding_service,
    mock_vector_store,
):
    return DocumentIngestionService(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
    )


def test_successful_document_ingestion(
    ingestion_service,
    mock_embedding_service,
    mock_vector_store,
    tmp_path,
):
    document = tmp_path / "employee_handbook.txt"
    document.write_text(
        "Employees receive 20 days of annual leave.",
        encoding="utf-8",
    )

    with patch(
        "backend.app.services.document_service.extract_document"
    ) as mock_extract:

        mock_extract.return_value = [
            {
                "page_number": None,
                "text": "Employees receive 20 days of annual leave.",
            }
        ]

        with patch(
            "backend.app.services.document_service.chunk_documents"
        ) as mock_chunk:

            mock_chunk.return_value = [
                {
                    "chunk_id": "chunk-1",
                    "document_id": "test-doc",
                    "filename": "employee_handbook.txt",
                    "page_number": None,
                    "chunk_index": 0,
                    "start_index": 0,
                    "text": "Employees receive 20 days of annual leave.",
                }
            ]

            result = ingestion_service.ingest_document(document)

    assert result["filename"] == "employee_handbook.txt"
    assert result["chunks_created"] == 1
    assert result["vectors_stored"] == 1
    assert result["status"] == "completed"
    assert result["document_id"]

    mock_embedding_service.generate_embeddings.assert_called_once()
    mock_vector_store.add_chunks.assert_called_once()
    mock_vector_store.save.assert_called_once()


def test_missing_document_rejected(ingestion_service, tmp_path):
    missing_document = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        ingestion_service.ingest_document(missing_document)


def test_directory_rejected(ingestion_service, tmp_path):
    with pytest.raises(ValueError, match="not a file"):
        ingestion_service.ingest_document(tmp_path)


def test_empty_chunks_rejected(
    ingestion_service,
    tmp_path,
):
    document = tmp_path / "empty.txt"
    document.write_text("Some text", encoding="utf-8")

    with patch(
        "backend.app.services.document_service.extract_document",
        return_value=[{"page_number": None, "text": "Some text"}],
    ), patch(
        "backend.app.services.document_service.chunk_documents",
        return_value=[],
    ):

        with pytest.raises(ValueError, match="No text chunks"):
            ingestion_service.ingest_document(document)


def test_embedding_count_mismatch(
    ingestion_service,
    mock_embedding_service,
    mock_vector_store,
    tmp_path,
):
    document = tmp_path / "sample.txt"
    document.write_text("Sample document", encoding="utf-8")

    mock_embedding_service.generate_embeddings.return_value = []

    with patch(
        "backend.app.services.document_service.extract_document",
        return_value=[{"page_number": None, "text": "Sample document"}],
    ), patch(
        "backend.app.services.document_service.chunk_documents",
        return_value=[
            {
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
                "filename": "sample.txt",
                "text": "Sample document",
            }
        ],
    ):

        with pytest.raises(ValueError, match="Embedding count"):
            ingestion_service.ingest_document(document)

    mock_vector_store.add_chunks.assert_not_called()
    mock_vector_store.save.assert_not_called()


def test_vector_store_is_saved(
    ingestion_service,
    mock_vector_store,
    tmp_path,
):
    document = tmp_path / "sample.txt"
    document.write_text("Sample document", encoding="utf-8")

    with patch(
        "backend.app.services.document_service.extract_document",
        return_value=[{"page_number": None, "text": "Sample document"}],
    ), patch(
        "backend.app.services.document_service.chunk_documents",
        return_value=[
            {
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
                "filename": "sample.txt",
                "text": "Sample document",
            }
        ],
    ):

        ingestion_service.ingest_document(document)

    mock_vector_store.save.assert_called_once()


def test_duplicate_document_skips_ingestion(
    ingestion_service,
    mock_embedding_service,
    mock_vector_store,
    tmp_path,
):
    document = tmp_path / "employee_handbook.txt"
    document.write_text(
        "Employees receive 20 days of annual leave.",
        encoding="utf-8",
    )

    mock_vector_store.find_document_by_hash.return_value = {
        "document_id": "existing-doc-123",
        "filename": "employee_handbook.txt",
        "document_hash": "existing-hash",
    }

    result = ingestion_service.ingest_document(document)

    assert result["status"] == "already_exists"
    assert result["document_id"] == "existing-doc-123"
    assert result["duplicate"] is True

    mock_embedding_service.generate_embeddings.assert_not_called()
    mock_vector_store.add_chunks.assert_not_called()
    mock_vector_store.save.assert_not_called()


def test_new_document_hash_is_stored_in_chunks(
    ingestion_service,
    mock_vector_store,
    tmp_path,
):
    document = tmp_path / "employee_handbook.txt"
    document.write_text(
        "Employees receive 20 days of annual leave.",
        encoding="utf-8",
    )

    with patch(
        "backend.app.services.document_service.extract_document",
        return_value=[
            {
                "page_number": None,
                "text": "Employees receive 20 days of annual leave.",
            }
        ],
    ), patch(
        "backend.app.services.document_service.chunk_documents",
        return_value=[
            {
                "chunk_id": "chunk-1",
                "document_id": "test-doc",
                "filename": "employee_handbook.txt",
                "text": "Employees receive 20 days of annual leave.",
            }
        ],
    ):

        ingestion_service.ingest_document(document)

    stored_chunks = mock_vector_store.add_chunks.call_args.kwargs["chunks"]

    assert len(stored_chunks) == 1
    assert len(stored_chunks[0]["document_hash"]) == 64


def test_same_filename_with_different_content_is_not_duplicate(
    ingestion_service,
    mock_vector_store,
    tmp_path,
):
    document = tmp_path / "employee_handbook.txt"
    document.write_text(
        "Employees receive 25 days of annual leave.",
        encoding="utf-8",
    )

    mock_vector_store.find_document_by_hash.return_value = None

    with patch(
        "backend.app.services.document_service.extract_document",
        return_value=[
            {
                "page_number": None,
                "text": "Employees receive 25 days of annual leave.",
            }
        ],
    ), patch(
        "backend.app.services.document_service.chunk_documents",
        return_value=[
            {
                "chunk_id": "chunk-new",
                "document_id": "test-doc",
                "filename": "employee_handbook.txt",
                "text": "Employees receive 25 days of annual leave.",
            }
        ],
    ):

        result = ingestion_service.ingest_document(document)

    assert result["status"] == "completed"
    mock_vector_store.add_chunks.assert_called_once()


def test_list_documents_groups_chunks(
    ingestion_service,
    mock_vector_store,
):
    mock_vector_store.metadata = {
        "0": {
            "document_id": "doc-1",
            "filename": "employee_handbook.pdf",
            "document_hash": "hash-1",
        },
        "1": {
            "document_id": "doc-1",
            "filename": "employee_handbook.pdf",
            "document_hash": "hash-1",
        },
        "2": {
            "document_id": "doc-2",
            "filename": "company_policy.txt",
            "document_hash": "hash-2",
        },
    }

    result = ingestion_service.list_documents()

    assert result["total_documents"] == 2

    documents = {
        document["document_id"]: document
        for document in result["documents"]
    }

    assert documents["doc-1"]["chunks_count"] == 2
    assert documents["doc-2"]["chunks_count"] == 1


def test_list_documents_empty(
    ingestion_service,
    mock_vector_store,
):
    mock_vector_store.metadata = {}

    result = ingestion_service.list_documents()

    assert result["total_documents"] == 0
    assert result["documents"] == []


def test_get_document_details(
    ingestion_service,
    mock_vector_store,
):
    mock_vector_store.metadata = {
        "0": {
            "document_id": "doc-1",
            "filename": "employee_handbook.pdf",
            "document_hash": "hash-1",
            "chunk_id": "chunk-1",
            "page_number": 1,
            "chunk_index": 0,
            "start_index": 0,
            "text": "First chunk",
        },
        "1": {
            "document_id": "doc-1",
            "filename": "employee_handbook.pdf",
            "document_hash": "hash-1",
            "chunk_id": "chunk-2",
            "page_number": 2,
            "chunk_index": 1,
            "start_index": 100,
            "text": "Second chunk",
        },
    }

    result = ingestion_service.get_document("doc-1")

    assert result is not None
    assert result["document_id"] == "doc-1"
    assert result["filename"] == "employee_handbook.pdf"
    assert result["chunks_count"] == 2

    assert result["chunks"][0]["chunk_id"] == "chunk-1"
    assert result["chunks"][1]["chunk_id"] == "chunk-2"


def test_get_nonexistent_document(
    ingestion_service,
    mock_vector_store,
):
    mock_vector_store.metadata = {}

    result = ingestion_service.get_document("unknown-doc")

    assert result is None


def test_get_document_rejects_empty_id(
    ingestion_service,
):
    import pytest

    with pytest.raises(ValueError, match="non-empty"):
        ingestion_service.get_document("")


def test_delete_document_successfully(
    ingestion_service,
    mock_vector_store,
):
    mock_vector_store.metadata = {
        "0": {
            "document_id": "doc-1",
            "filename": "employee_handbook.pdf",
            "document_hash": "hash-1",
            "chunk_id": "chunk-1",
            "page_number": 1,
            "chunk_index": 0,
            "start_index": 0,
            "text": "First chunk",
        },
        "1": {
            "document_id": "doc-1",
            "filename": "employee_handbook.pdf",
            "document_hash": "hash-1",
            "chunk_id": "chunk-2",
            "page_number": 2,
            "chunk_index": 1,
            "start_index": 100,
            "text": "Second chunk",
        },
    }

    mock_vector_store.delete_document.return_value = 2

    result = ingestion_service.delete_document("doc-1")

    assert result["document_id"] == "doc-1"
    assert result["filename"] == "employee_handbook.pdf"
    assert result["deleted_chunks"] == 2
    assert result["status"] == "deleted"

    mock_vector_store.delete_document.assert_called_once_with("doc-1")
    mock_vector_store.save.assert_called_once()


def test_delete_nonexistent_document(
    ingestion_service,
    mock_vector_store,
):
    mock_vector_store.metadata = {}

    result = ingestion_service.delete_document("unknown-doc")

    assert result is None

    mock_vector_store.delete_document.assert_not_called()
    mock_vector_store.save.assert_not_called()


def test_delete_document_rejects_empty_id(
    ingestion_service,
):
    import pytest

    with pytest.raises(ValueError, match="non-empty"):
        ingestion_service.delete_document("")


def test_delete_document_detects_count_mismatch(
    ingestion_service,
    mock_vector_store,
):
    mock_vector_store.metadata = {
        "0": {
            "document_id": "doc-1",
            "filename": "employee_handbook.pdf",
            "document_hash": "hash-1",
            "chunk_id": "chunk-1",
            "page_number": None,
            "chunk_index": 0,
            "start_index": 0,
            "text": "First chunk",
        },
        "1": {
            "document_id": "doc-1",
            "filename": "employee_handbook.pdf",
            "document_hash": "hash-1",
            "chunk_id": "chunk-2",
            "page_number": None,
            "chunk_index": 1,
            "start_index": 100,
            "text": "Second chunk",
        },
    }

    mock_vector_store.delete_document.return_value = 1

    import pytest

    with pytest.raises(RuntimeError, match="count does not match"):
        ingestion_service.delete_document("doc-1")

    mock_vector_store.save.assert_not_called()
