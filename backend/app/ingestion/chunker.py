
from uuid import uuid5, NAMESPACE_URL

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.app.config.settings import settings
from backend.app.ingestion.text_cleaner import clean_text


def chunk_documents(
    extracted_pages: list[dict],
    document_id: str,
    filename: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict]:
    """
    Split extracted document content into overlapping chunks.

    Each chunk retains its document and page metadata.

    Args:
        extracted_pages: Output from extract_document().
        document_id: Unique identifier for the source document.
        filename: Original document filename.
        chunk_size: Maximum target chunk length in characters.
        chunk_overlap: Number of overlapping characters.

    Returns:
        A list of chunks with text and source metadata.
    """

    # Use application settings when values are not provided.
    chunk_size = (
        settings.CHUNK_SIZE
        if chunk_size is None
        else chunk_size
    )

    chunk_overlap = (
        settings.CHUNK_OVERLAP
        if chunk_overlap is None
        else chunk_overlap
    )

    # Validate required metadata.
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string.")

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("filename must be a non-empty string.")

    # Validate chunk configuration.
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise ValueError("chunk_size must be an integer.")

    if not isinstance(chunk_overlap, int) or isinstance(chunk_overlap, bool):
        raise ValueError("chunk_overlap must be an integer.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    if not isinstance(extracted_pages, list):
        raise TypeError("extracted_pages must be a list.")

    # Configure the recursive text splitter.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True,
    )

    all_chunks = []

    # Process each extracted page independently.
    for page in extracted_pages:

        if not isinstance(page, dict):
            raise ValueError("Each extracted page must be a dictionary.")

        if "text" not in page:
            raise ValueError("Each extracted page must contain text.")

        page_text = page["text"]

        if not isinstance(page_text, str):
            raise ValueError("Page text must be a string.")

        cleaned_text = clean_text(page_text)

        if not cleaned_text:
            continue

        page_number = page.get("page_number")

        # Split the current page and preserve its metadata.
        split_documents = splitter.create_documents(
            texts=[cleaned_text],
            metadatas=[{
                "document_id": document_id,
                "filename": filename,
                "page_number": page_number,
            }]
        )

        # Assign an index within this source page.
        for chunk_index, split_document in enumerate(split_documents):

            chunk_text = split_document.page_content

            start_index = split_document.metadata.get("start_index")

            # Create a deterministic ID for this chunk.
            chunk_identity = (
                f"{document_id}:"
                f"{page_number}:"
                f"{chunk_index}:"
                f"{chunk_text}"
            )

            chunk_id = str(
                uuid5(NAMESPACE_URL, chunk_identity)
            )

            all_chunks.append({
                "chunk_id": chunk_id,
                "document_id": document_id,
                "filename": filename,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "start_index": start_index,
                "text": chunk_text,
            })

    return all_chunks
