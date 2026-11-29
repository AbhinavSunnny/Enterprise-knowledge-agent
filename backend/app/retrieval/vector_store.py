
import json
import os
from pathlib import Path

import faiss
import numpy as np


class FAISSVectorStore:
    """
    Persistent FAISS vector database.

    Stores:
    - Embedding vectors in a FAISS index.
    - Original chunk text and metadata in JSON.

    Uses normalized vectors and inner product
    to perform cosine similarity search.
    """

    def __init__(
        self,
        storage_path: str | Path,
        dimension: int = 1536,
    ):
        self.storage_path = Path(storage_path)
        self.dimension = dimension

        if not isinstance(dimension, int) or isinstance(dimension, bool):
            raise ValueError("Dimension must be an integer.")

        if dimension <= 0:
            raise ValueError("Dimension must be greater than zero.")

        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.index_path = self.storage_path / "index.faiss"
        self.metadata_path = self.storage_path / "metadata.json"

        # Inner product on normalized vectors equals cosine similarity.
        base_index = faiss.IndexFlatIP(self.dimension)
        self.index = faiss.IndexIDMap2(base_index)

        # Maps FAISS integer IDs to original chunk information.
        self.metadata = {}
        self.next_vector_id = 0

        self.load()

    def add_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
    ) -> int:
        """
        Add document chunks and their embeddings to FAISS.

        Returns:
            Number of vectors added.
        """

        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list.")

        if not isinstance(embeddings, list):
            raise TypeError("embeddings must be a list.")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks must match number of embeddings."
            )

        if not chunks:
            return 0

        for chunk in chunks:
            if not isinstance(chunk, dict):
                raise ValueError("Every chunk must be a dictionary.")

            required_fields = [
                "chunk_id",
                "document_id",
                "filename",
                "text",
            ]

            for field in required_fields:
                if field not in chunk:
                    raise ValueError(
                        f"Chunk is missing required field: {field}"
                    )

            if not isinstance(chunk["text"], str) or not chunk["text"].strip():
                raise ValueError("Chunk text must be non-empty.")

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError(
                "Embeddings must be a two-dimensional array."
            )

        if vectors.shape[0] != len(chunks):
            raise ValueError(
                "Number of chunks must match number of embeddings."
            )

        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} dimensions, "
                f"received {vectors.shape[1]}."
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Embeddings contain invalid numerical values."
            )

        vectors = vectors.copy()

        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Embeddings cannot contain zero vectors.")

        # Normalize vectors for cosine similarity.
        faiss.normalize_L2(vectors)

        vector_ids = np.arange(
            self.next_vector_id,
            self.next_vector_id + len(chunks),
            dtype=np.int64,
        )

        self.index.add_with_ids(vectors, vector_ids)

        for vector_id, chunk in zip(vector_ids, chunks):
            metadata = {
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "filename": chunk["filename"],
                "page_number": chunk.get("page_number"),
                "chunk_index": chunk.get("chunk_index"),
                "start_index": chunk.get("start_index"),
                "text": chunk["text"],
            }

            # Store the SHA-256 hash when supplied.
            if "document_hash" in chunk:
                metadata["document_hash"] = chunk["document_hash"]

            self.metadata[str(int(vector_id))] = metadata

        self.next_vector_id += len(chunks)

        return len(chunks)

    def find_document_by_hash(
        self,
        document_hash: str,
    ) -> dict | None:
        """
        Find an existing document using its content hash.

        Returns:
            Document information if found, otherwise None.
        """

        if not isinstance(document_hash, str) or not document_hash.strip():
            raise ValueError("Document hash must be a non-empty string.")

        for metadata in self.metadata.values():

            if metadata.get("document_hash") == document_hash:

                return {
                    "document_id": metadata["document_id"],
                    "filename": metadata["filename"],
                    "document_hash": document_hash,
                }

        return None

    def delete_document(self, document_id: str) -> int:
        """
        Delete every vector belonging to a document.

        Returns:
            Number of vectors deleted.
        """

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Document ID must be a non-empty string.")

        vector_ids = [
            int(vector_id)
            for vector_id, metadata in self.metadata.items()
            if metadata.get("document_id") == document_id
        ]

        if not vector_ids:
            return 0

        ids_to_remove = np.asarray(vector_ids, dtype=np.int64)

        # Remove vectors from FAISS.
        removed_count = self.index.remove_ids(ids_to_remove)

        if removed_count != len(vector_ids):
            raise RuntimeError(
                "FAISS vector deletion count does not match metadata."
            )

        # Remove corresponding metadata.
        for vector_id in vector_ids:
            del self.metadata[str(vector_id)]

        return int(removed_count)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict]:
        """
        Retrieve the most similar chunks for a query embedding.
        """

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not isinstance(query_embedding, (list, tuple, np.ndarray)):
            raise ValueError("Query embedding must be a list or array.")

        query_vector = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if query_vector.ndim != 1:
            raise ValueError("Query embedding must be one-dimensional.")

        if query_vector.shape[0] != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} dimensions, "
                f"received {query_vector.shape[0]}."
            )

        if not np.isfinite(query_vector).all():
            raise ValueError(
                "Query embedding contains invalid numerical values."
            )

        if np.linalg.norm(query_vector) == 0:
            raise ValueError("Query embedding cannot be a zero vector.")

        if self.index.ntotal == 0:
            return []

        query_vector = query_vector.reshape(1, -1)

        faiss.normalize_L2(query_vector)

        actual_top_k = min(top_k, self.index.ntotal)

        scores, vector_ids = self.index.search(
            query_vector,
            actual_top_k,
        )

        results = []

        for score, vector_id in zip(scores[0], vector_ids[0]):

            if vector_id == -1:
                continue

            metadata = self.metadata.get(str(int(vector_id)))

            if metadata is None:
                continue

            results.append({
                **metadata,
                "similarity_score": float(score),
                "vector_id": int(vector_id),
            })

        return results

    def save(self) -> None:
        """
        Persist the FAISS index and metadata to disk.

        Writes temporary files first, then replaces the
        previous files to reduce the chance of partial writes.
        """

        temporary_index_path = (
            self.storage_path / "index.faiss.tmp"
        )

        temporary_metadata_path = (
            self.storage_path / "metadata.json.tmp"
        )

        try:
            faiss.write_index(
                self.index,
                str(temporary_index_path),
            )

            metadata_content = {
                "dimension": self.dimension,
                "next_vector_id": self.next_vector_id,
                "metadata": self.metadata,
            }

            with temporary_metadata_path.open(
                "w",
                encoding="utf-8",
            ) as metadata_file:

                json.dump(
                    metadata_content,
                    metadata_file,
                    ensure_ascii=False,
                    indent=2,
                )

                metadata_file.flush()
                os.fsync(metadata_file.fileno())

            os.replace(
                temporary_index_path,
                self.index_path,
            )

            os.replace(
                temporary_metadata_path,
                self.metadata_path,
            )

        finally:
            temporary_index_path.unlink(missing_ok=True)
            temporary_metadata_path.unlink(missing_ok=True)

    def load(self) -> None:
        """
        Load the previously saved FAISS index and metadata.
        """

        index_exists = self.index_path.exists()
        metadata_exists = self.metadata_path.exists()

        if not index_exists and not metadata_exists:
            return

        if index_exists != metadata_exists:
            raise ValueError(
                "FAISS index and metadata files are inconsistent."
            )

        loaded_index = faiss.read_index(str(self.index_path))

        if not isinstance(loaded_index, faiss.IndexIDMap2):
            raise ValueError("Unexpected FAISS index type.")

        if loaded_index.d != self.dimension:
            raise ValueError(
                "Stored FAISS index dimension does not match configuration."
            )

        with self.metadata_path.open(
            "r",
            encoding="utf-8",
        ) as metadata_file:
            metadata_content = json.load(metadata_file)

        if metadata_content.get("dimension") != self.dimension:
            raise ValueError(
                "Stored metadata dimension does not match configuration."
            )

        loaded_metadata = metadata_content.get("metadata")

        if not isinstance(loaded_metadata, dict):
            raise ValueError("Invalid vector metadata format.")

        if loaded_index.ntotal != len(loaded_metadata):
            raise ValueError(
                "FAISS vector count does not match metadata count."
            )

        loaded_ids = {
            int(vector_id)
            for vector_id in loaded_metadata
        }

        index_ids = {
            int(vector_id)
            for vector_id in faiss.vector_to_array(
                loaded_index.id_map
            )
        }

        if loaded_ids != index_ids:
            raise ValueError(
                "FAISS vector IDs do not match metadata IDs."
            )

        next_vector_id = metadata_content.get("next_vector_id")

        if (
            not isinstance(next_vector_id, int)
            or isinstance(next_vector_id, bool)
            or next_vector_id < 0
            or (loaded_ids and next_vector_id <= max(loaded_ids))
        ):
            raise ValueError("Invalid next vector ID in metadata.")

        self.index = loaded_index
        self.metadata = loaded_metadata
        self.next_vector_id = next_vector_id

    @property
    def total_vectors(self) -> int:
        """Return the total number of stored vectors."""

        return self.index.ntotal
