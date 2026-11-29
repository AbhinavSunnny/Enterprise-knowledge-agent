
import pytest

from unittest.mock import Mock

from backend.app.retrieval.retriever import Retriever


@pytest.fixture
def mock_embedding_service():
    service = Mock()
    service.generate_query_embedding.return_value = [0.1, 0.2, 0.3]
    return service


@pytest.fixture
def mock_vector_store():
    store = Mock()
    store.search.return_value = [
        {
            "chunk_id": "chunk-1",
            "document_id": "doc-1",
            "filename": "employee_handbook.txt",
            "page_number": None,
            "text": "Employees receive 20 days of annual leave.",
            "similarity_score": 0.92,
            "vector_id": 0,
        },
        {
            "chunk_id": "chunk-2",
            "document_id": "doc-1",
            "filename": "employee_handbook.txt",
            "page_number": None,
            "text": "Leave requests require manager approval.",
            "similarity_score": 0.25,
            "vector_id": 1,
        },
    ]
    return store


@pytest.fixture
def retriever(mock_embedding_service, mock_vector_store):
    return Retriever(
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
        top_k=5,
        similarity_threshold=0.30,
    )


def test_retrieve_relevant_chunks(retriever):
    results = retriever.retrieve(
        "How many days of annual leave do employees receive?"
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk-1"
    assert results[0]["similarity_score"] == 0.92


def test_query_embedding_is_generated(
    retriever,
    mock_embedding_service,
):
    query = "How many annual leave days?"

    retriever.retrieve(query)

    mock_embedding_service.generate_query_embedding.assert_called_once_with(
        query
    )


def test_faiss_search_is_called(
    retriever,
    mock_vector_store,
):
    query_embedding = [0.1, 0.2, 0.3]

    retriever.retrieve("Annual leave policy")

    mock_vector_store.search.assert_called_once_with(
        query_embedding=query_embedding,
        top_k=5,
    )


def test_empty_query_rejected(retriever):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        retriever.retrieve("   ")


def test_invalid_query_type_rejected(retriever):
    with pytest.raises(TypeError, match="Query must be a string"):
        retriever.retrieve(None)


def test_no_results_returned_when_below_threshold(
    retriever,
    mock_vector_store,
):
    mock_vector_store.search.return_value = [
        {
            "chunk_id": "chunk-3",
            "similarity_score": 0.20,
            "text": "Unrelated information.",
        }
    ]

    results = retriever.retrieve("Annual leave policy")

    assert results == []


def test_empty_vector_database(retriever, mock_vector_store):
    mock_vector_store.search.return_value = []

    results = retriever.retrieve("Annual leave policy")

    assert results == []


def test_invalid_top_k_rejected(
    mock_embedding_service,
    mock_vector_store,
):
    with pytest.raises(ValueError, match="top_k"):
        Retriever(
            embedding_service=mock_embedding_service,
            vector_store=mock_vector_store,
            top_k=0,
        )


def test_invalid_similarity_threshold_rejected(
    mock_embedding_service,
    mock_vector_store,
):
    with pytest.raises(ValueError, match="similarity_threshold"):
        Retriever(
            embedding_service=mock_embedding_service,
            vector_store=mock_vector_store,
            similarity_threshold=1.5,
        )
