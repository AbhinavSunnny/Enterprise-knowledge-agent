
import hashlib
from pathlib import Path
from uuid import uuid4

from backend.app.ingestion.document_loader import extract_document
from backend.app.ingestion.chunker import chunk_documents
from backend.app.services.embedding_service import EmbeddingService
from backend.app.retrieval.vector_store import FAISSVectorStore


class DocumentIngestionService:
    """
    Coordinates document ingestion and document management.

    Ingestion workflow:
    1. Validate the document.
    2. Calculate its SHA-256 content hash.
    3. Check whether the document already exists.
    4. Extract document text.
    5. Split extracted text into chunks.
    6. Generate embeddings.
    7. Store embeddings and metadata in FAISS.
    8. Persist the vector database.

    Management operations:
    - List indexed documents.
    - Retrieve document details.
    - Delete indexed documents.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: FAISSVectorStore | None = None,
    ):
        self.embedding_service = (
            embedding_service
            if embedding_service is not None
            else EmbeddingService()
        )

        self.vector_store = (
            vector_store
            if vector_store is not None
            else FAISSVectorStore(
                storage_path="data/vector_store",
                dimension=1536,
            )
        )

    @staticmethod
    def calculate_file_hash(file_path: Path) -> str:
        """
        Calculate the SHA-256 hash of a file.

        Reads the file in blocks to avoid loading large
        documents entirely into memory.
        """

        sha256 = hashlib.sha256()

        with file_path.open("rb") as document_file:

            for block in iter(
                lambda: document_file.read(1024 * 1024),
                b"",
            ):
                sha256.update(block)

        return sha256.hexdigest()

    def ingest_document(self, file_path: str | Path) -> dict:
        """
        Process a document and store its chunks in FAISS.

        Duplicate documents are detected using SHA-256.
        Existing documents are returned without generating
        embeddings again.
        """

        # Step 1: Validate the input path.
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Document not found: {file_path}"
            )

        if not file_path.is_file():
            raise ValueError(
                "The supplied path is not a file."
            )

        filename = file_path.name

        # Step 2: Calculate the content hash.
        document_hash = self.calculate_file_hash(file_path)

        # Step 3: Check whether the document already exists.
        existing_document = self.vector_store.find_document_by_hash(
            document_hash
        )

        if existing_document is not None:

            return {
                "document_id": existing_document["document_id"],
                "filename": existing_document["filename"],
                "document_hash": document_hash,
                "chunks_created": 0,
                "vectors_stored": 0,
                "status": "already_exists",
                "duplicate": True,
            }

        # Assign a unique ID to a new document.
        document_id = str(uuid4())

        # Step 4: Extract document content.
        extracted_pages = extract_document(file_path)

        # Step 5: Split extracted content into chunks.
        chunks = chunk_documents(
            extracted_pages=extracted_pages,
            document_id=document_id,
            filename=filename,
        )

        if not chunks:
            raise ValueError(
                "No text chunks could be generated from the document."
            )

        # Attach the content hash to every chunk.
        for chunk in chunks:
            chunk["document_hash"] = document_hash

        # Step 6: Extract chunk text for embedding generation.
        chunk_texts = [
            chunk["text"]
            for chunk in chunks
        ]

        # Step 7: Generate embeddings.
        embeddings = self.embedding_service.generate_embeddings(
            chunk_texts
        )

        if len(embeddings) != len(chunks):
            raise ValueError(
                "Embedding count does not match the number of chunks."
            )

        # Step 8: Store chunks and embeddings in FAISS.
        vectors_stored = self.vector_store.add_chunks(
            chunks=chunks,
            embeddings=embeddings,
        )

        # Step 9: Persist the vector database.
        self.vector_store.save()

        # Step 10: Return the ingestion summary.
        return {
            "document_id": document_id,
            "filename": filename,
            "document_hash": document_hash,
            "chunks_created": len(chunks),
            "vectors_stored": vectors_stored,
            "status": "completed",
            "duplicate": False,
        }

    # ========================================================
    # DOCUMENT MANAGEMENT
    # ========================================================

    def list_documents(self) -> dict:
        """
        Return all indexed documents.

        FAISS metadata is stored per chunk. This method groups
        the metadata by document_id so each document appears once.
        """

        documents = {}

        for metadata in self.vector_store.metadata.values():

            document_id = metadata["document_id"]

            if document_id not in documents:

                documents[document_id] = {
                    "document_id": document_id,
                    "filename": metadata["filename"],
                    "document_hash": metadata.get("document_hash"),
                    "chunks_count": 0,
                }

            documents[document_id]["chunks_count"] += 1

        document_list = sorted(
            documents.values(),
            key=lambda document: (
                document["filename"].lower(),
                document["document_id"],
            ),
        )

        return {
            "total_documents": len(document_list),
            "documents": document_list,
        }

    def get_document(self, document_id: str) -> dict | None:
        """
        Retrieve metadata for a specific indexed document.

        Returns None if the document does not exist.
        """

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(
                "Document ID must be a non-empty string."
            )

        document_chunks = [
            metadata
            for metadata in self.vector_store.metadata.values()
            if metadata.get("document_id") == document_id
        ]

        if not document_chunks:
            return None

        first_chunk = document_chunks[0]

        chunks = [
            {
                "chunk_id": chunk["chunk_id"],
                "page_number": chunk.get("page_number"),
                "chunk_index": chunk.get("chunk_index"),
                "start_index": chunk.get("start_index"),
            }
            for chunk in document_chunks
        ]

        chunks.sort(
            key=lambda chunk: (
                chunk["chunk_index"]
                if chunk["chunk_index"] is not None
                else -1
            )
        )

        return {
            "document_id": document_id,
            "filename": first_chunk["filename"],
            "document_hash": first_chunk.get("document_hash"),
            "chunks_count": len(document_chunks),
            "chunks": chunks,
        }

    def delete_document(self, document_id: str) -> dict | None:
        """
        Delete a document and all its associated FAISS vectors.

        Returns None if the document does not exist.
        Physical uploaded files are not deleted by this operation.
        """

        # Validate and retrieve the document first.
        document = self.get_document(document_id)

        if document is None:
            return None

        # Remove all associated vectors and metadata.
        deleted_vectors = self.vector_store.delete_document(
            document_id
        )

        if deleted_vectors != document["chunks_count"]:
            raise RuntimeError(
                "Deleted vector count does not match "
                "the document's chunk count."
            )

        # Persist the updated vector store.
        self.vector_store.save()

        return {
            "document_id": document_id,
            "filename": document["filename"],
            "deleted_chunks": deleted_vectors,
            "status": "deleted",
        }
