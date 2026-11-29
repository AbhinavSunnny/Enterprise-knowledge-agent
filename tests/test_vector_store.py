
import pytest

from backend.app.retrieval.vector_store import FAISSVectorStore


@pytest.fixture
def vector_store(tmp_path):
    return FAISSVectorStore(
        storage_path=tmp_path,
        dimension=3
    )


@pytest.fixture
def sample_chunks():
    return [
        {
            "chunk_id": "chunk-001",
            "document_id": "doc-001",
            "filename": "employee_handbook.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "start_index": 0,
            "text": "Employees receive annual leave."
        },
        {
            "chunk_id": "chunk-002",
            "document_id": "doc-001",
            "filename": "employee_handbook.pdf",
            "page_number": 2,
            "chunk_index": 0,
            "start_index": 0,
            "text": "Leave requests require manager approval."
        },
    ]


def test_initialization(vector_store):
    assert vector_store.dimension == 3
    assert vector_store.total_vectors == 0


def test_add_chunks(vector_store, sample_chunks):
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    added = vector_store.add_chunks(
        sample_chunks,
        embeddings
    )

    assert added == 2
    assert vector_store.total_vectors == 2


def test_search_similarity_ranking(vector_store, sample_chunks):
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    vector_store.add_chunks(sample_chunks, embeddings)

    results = vector_store.search(
        query_embedding=[0.9, 0.1, 0.0],
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "chunk-001"
    assert results[0]["similarity_score"] > results[1]["similarity_score"]


def test_metadata_retrieval(vector_store, sample_chunks):
    vector_store.add_chunks(
        sample_chunks,
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )

    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=1
    )

    result = results[0]

    assert result["filename"] == "employee_handbook.pdf"
    assert result["page_number"] == 1
    assert result["text"] == "Employees receive annual leave."
    assert result["document_id"] == "doc-001"


def test_empty_search(vector_store):
    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0]
    )

    assert results == []


def test_mismatched_chunk_and_embedding_count(
    vector_store,
    sample_chunks
):
    with pytest.raises(ValueError, match="must match"):
        vector_store.add_chunks(
            sample_chunks,
            [[1.0, 0.0, 0.0]]
        )


def test_invalid_embedding_dimension(
    vector_store,
    sample_chunks
):
    with pytest.raises(ValueError, match="dimensions"):
        vector_store.add_chunks(
            sample_chunks[:1],
            [[1.0, 0.0]]
        )


def test_zero_embedding_rejected(
    vector_store,
    sample_chunks
):
    with pytest.raises(ValueError, match="zero vectors"):
        vector_store.add_chunks(
            sample_chunks[:1],
            [[0.0, 0.0, 0.0]]
        )


def test_invalid_top_k(vector_store):
    with pytest.raises(ValueError, match="greater than zero"):
        vector_store.search(
            query_embedding=[1.0, 0.0, 0.0],
            top_k=0
        )


def test_save_and_reload(vector_store, sample_chunks):
    vector_store.add_chunks(
        sample_chunks,
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )

    vector_store.save()

    reloaded_store = FAISSVectorStore(
        storage_path=vector_store.storage_path,
        dimension=3
    )

    assert reloaded_store.total_vectors == 2

    results = reloaded_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=1
    )

    assert results[0]["chunk_id"] == "chunk-001"


def test_empty_batch(vector_store):
    added = vector_store.add_chunks([], [])

    assert added == 0
    assert vector_store.total_vectors == 0


def test_invalid_query_dimension(vector_store):
    with pytest.raises(ValueError, match="dimensions"):
        vector_store.search(
            query_embedding=[1.0, 0.0],
            top_k=1
        )


def test_find_document_by_hash(vector_store, sample_chunks):
    chunks = [
        {
            **chunk,
            "document_hash": "abc123",
        }
        for chunk in sample_chunks
    ]

    vector_store.add_chunks(
        chunks,
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
    )

    result = vector_store.find_document_by_hash("abc123")

    assert result is not None
    assert result["document_id"] == "doc-001"
    assert result["document_hash"] == "abc123"


def test_find_document_by_hash_not_found(vector_store):
    result = vector_store.find_document_by_hash("unknown")

    assert result is None


def test_delete_document(vector_store, sample_chunks):
    vector_store.add_chunks(
        sample_chunks,
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
    )

    deleted = vector_store.delete_document("doc-001")

    assert deleted == 2
    assert vector_store.total_vectors == 0


def test_delete_document_preserves_other_documents(
    vector_store,
    sample_chunks,
):
    chunks = [
        *sample_chunks,
        {
            "chunk_id": "chunk-003",
            "document_id": "doc-002",
            "filename": "company_policy.txt",
            "page_number": None,
            "chunk_index": 0,
            "start_index": 0,
            "text": "Company policy information.",
        },
    ]

    vector_store.add_chunks(
        chunks,
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
    )

    deleted = vector_store.delete_document("doc-001")

    assert deleted == 2
    assert vector_store.total_vectors == 1

    results = vector_store.search(
        query_embedding=[0.0, 0.0, 1.0],
        top_k=5,
    )

    assert len(results) == 1
    assert results[0]["document_id"] == "doc-002"


def test_delete_nonexistent_document(vector_store):
    deleted = vector_store.delete_document("unknown")

    assert deleted == 0
    assert vector_store.total_vectors == 0
