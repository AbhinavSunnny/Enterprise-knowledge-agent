
from unittest.mock import Mock

from backend.app.retrieval.vector_store import FAISSVectorStore
from backend.app.services.document_service import DocumentIngestionService


def test_complete_document_management_lifecycle(tmp_path):
    """
    Verify the complete document lifecycle using a real FAISS index.

    Workflow:
    1. Create a temporary FAISS vector store.
    2. Add document chunks and embeddings.
    3. Persist the vector store.
    4. List documents.
    5. Retrieve document details.
    6. Verify vector search.
    7. Delete the document.
    8. Reload FAISS from disk.
    9. Verify deletion persisted.
    """

    # --------------------------------------------------
    # STEP 1: Create a temporary FAISS vector store
    # --------------------------------------------------

    storage_path = tmp_path / "vector_store"

    vector_store = FAISSVectorStore(
        storage_path=storage_path,
        dimension=3,
    )

    embedding_service = Mock()

    service = DocumentIngestionService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    assert vector_store.total_vectors == 0

    # --------------------------------------------------
    # STEP 2: Prepare document chunks
    # --------------------------------------------------

    document_id = "integration-test-document-001"
    document_hash = "test-sha256-hash"

    chunks = [
        {
            "chunk_id": "chunk-001",
            "document_id": document_id,
            "filename": "employee_handbook.txt",
            "text": "Employees receive 20 days of annual leave.",
            "page_number": None,
            "chunk_index": 0,
            "start_index": 0,
            "document_hash": document_hash,
        },
        {
            "chunk_id": "chunk-002",
            "document_id": document_id,
            "filename": "employee_handbook.txt",
            "text": "Leave requests require manager approval.",
            "page_number": None,
            "chunk_index": 1,
            "start_index": 100,
            "document_hash": document_hash,
        },
    ]

    # Synthetic embeddings with three dimensions.
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    # --------------------------------------------------
    # STEP 3: Add chunks to the real FAISS index
    # --------------------------------------------------

    vectors_added = vector_store.add_chunks(
        chunks=chunks,
        embeddings=embeddings,
    )

    assert vectors_added == 2
    assert vector_store.total_vectors == 2
    assert len(vector_store.metadata) == 2

    # Persist the index and metadata.
    vector_store.save()

    assert (storage_path / "index.faiss").exists()
    assert (storage_path / "metadata.json").exists()

    # --------------------------------------------------
    # STEP 4: Verify document listing
    # --------------------------------------------------

    listing = service.list_documents()

    assert listing["total_documents"] == 1
    assert len(listing["documents"]) == 1

    document_summary = listing["documents"][0]

    assert document_summary["document_id"] == document_id
    assert document_summary["filename"] == "employee_handbook.txt"
    assert document_summary["document_hash"] == document_hash
    assert document_summary["chunks_count"] == 2

    # --------------------------------------------------
    # STEP 5: Verify document details
    # --------------------------------------------------

    document_details = service.get_document(document_id)

    assert document_details is not None
    assert document_details["document_id"] == document_id
    assert document_details["filename"] == "employee_handbook.txt"
    assert document_details["chunks_count"] == 2

    assert len(document_details["chunks"]) == 2

    assert document_details["chunks"][0]["chunk_id"] == "chunk-001"
    assert document_details["chunks"][1]["chunk_id"] == "chunk-002"

    # --------------------------------------------------
    # STEP 6: Verify document content is searchable
    # --------------------------------------------------

    search_results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=5,
    )

    assert len(search_results) == 2
    assert search_results[0]["chunk_id"] == "chunk-001"
    assert search_results[0]["similarity_score"] > 0.99

    # --------------------------------------------------
    # STEP 7: Verify document hash lookup
    # --------------------------------------------------

    existing_document = vector_store.find_document_by_hash(
        document_hash
    )

    assert existing_document is not None
    assert existing_document["document_id"] == document_id

    # --------------------------------------------------
    # STEP 8: Delete the document
    # --------------------------------------------------

    deletion_result = service.delete_document(document_id)

    assert deletion_result is not None
    assert deletion_result["document_id"] == document_id
    assert deletion_result["filename"] == "employee_handbook.txt"
    assert deletion_result["deleted_chunks"] == 2
    assert deletion_result["status"] == "deleted"

    assert vector_store.total_vectors == 0
    assert vector_store.metadata == {}

    # Verify the document is no longer listed.
    listing_after_delete = service.list_documents()

    assert listing_after_delete["total_documents"] == 0
    assert listing_after_delete["documents"] == []

    # Verify document details no longer exist.
    assert service.get_document(document_id) is None

    # Verify hash lookup no longer finds the document.
    assert vector_store.find_document_by_hash(document_hash) is None

    # Verify search no longer returns the deleted document.
    assert vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=5,
    ) == []

    # --------------------------------------------------
    # STEP 9: Reload FAISS from persistent storage
    # --------------------------------------------------

    reloaded_vector_store = FAISSVectorStore(
        storage_path=storage_path,
        dimension=3,
    )

    reloaded_service = DocumentIngestionService(
        embedding_service=Mock(),
        vector_store=reloaded_vector_store,
    )

    # The deletion must survive a restart/reload.
    assert reloaded_vector_store.total_vectors == 0
    assert reloaded_vector_store.metadata == {}

    assert reloaded_vector_store.next_vector_id == 2

    reloaded_listing = reloaded_service.list_documents()

    assert reloaded_listing["total_documents"] == 0
    assert reloaded_listing["documents"] == []

    assert reloaded_vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=5,
    ) == []
