
import pytest

from backend.app.ingestion.chunker import chunk_documents


def test_chunk_document():
    text = "A" * 2500

    pages = [{
        "page_number": 1,
        "text": text
    }]

    chunks = chunk_documents(
        extracted_pages=pages,
        document_id="doc-001",
        filename="sample.pdf",
        chunk_size=1000,
        chunk_overlap=200,
    )

    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= 1000 for chunk in chunks)


def test_chunk_metadata():
    pages = [{
        "page_number": 3,
        "text": "Employees are entitled to annual leave."
    }]

    chunks = chunk_documents(
        pages,
        document_id="doc-002",
        filename="handbook.pdf",
    )

    assert chunks[0]["document_id"] == "doc-002"
    assert chunks[0]["filename"] == "handbook.pdf"
    assert chunks[0]["page_number"] == 3
    assert chunks[0]["chunk_index"] == 0


def test_multiple_pages_keep_page_numbers():
    pages = [
        {
            "page_number": 1,
            "text": "Information from page one."
        },
        {
            "page_number": 2,
            "text": "Information from page two."
        }
    ]

    chunks = chunk_documents(
        pages,
        document_id="doc-003",
        filename="report.pdf",
    )

    page_numbers = {
        chunk["page_number"]
        for chunk in chunks
    }

    assert page_numbers == {1, 2}


def test_empty_page_is_skipped():
    pages = [{
        "page_number": 1,
        "text": "   "
    }]

    chunks = chunk_documents(
        pages,
        document_id="doc-004",
        filename="empty.pdf",
    )

    assert chunks == []


def test_chunk_overlap_validation():
    pages = [{
        "page_number": 1,
        "text": "Some document text."
    }]

    with pytest.raises(ValueError, match="smaller"):
        chunk_documents(
            pages,
            document_id="doc-005",
            filename="sample.pdf",
            chunk_size=100,
            chunk_overlap=100,
        )


def test_invalid_chunk_size():
    with pytest.raises(ValueError, match="greater than zero"):
        chunk_documents(
            [],
            document_id="doc-006",
            filename="sample.pdf",
            chunk_size=0,
            chunk_overlap=0,
        )


def test_missing_document_id():
    with pytest.raises(ValueError, match="document_id"):
        chunk_documents(
            [],
            document_id="",
            filename="sample.pdf",
        )


def test_deterministic_chunk_ids():
    pages = [{
        "page_number": 1,
        "text": "Employees are entitled to 20 days of annual leave."
    }]

    first_result = chunk_documents(
        pages,
        document_id="doc-007",
        filename="handbook.pdf",
    )

    second_result = chunk_documents(
        pages,
        document_id="doc-007",
        filename="handbook.pdf",
    )

    assert first_result[0]["chunk_id"] == second_result[0]["chunk_id"]


def test_overlap_preserves_boundary_context():
    text = "A" * 100 + "B" * 100 + "C" * 100

    chunks = chunk_documents(
        [{
            "page_number": 1,
            "text": text
        }],
        document_id="doc-008",
        filename="sample.txt",
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(chunks) > 1

    # Verify that consecutive chunks share some text.
    for previous, current in zip(chunks, chunks[1:]):
        assert (
            previous["text"][-20:]
            == current["text"][:20]
        )
