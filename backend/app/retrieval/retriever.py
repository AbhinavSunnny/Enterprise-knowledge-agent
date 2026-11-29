
from backend.app.config.settings import settings
from backend.app.services.embedding_service import EmbeddingService
from backend.app.retrieval.vector_store import FAISSVectorStore


class Retriever:
    """
    Handles semantic search over the FAISS vector database.

    Responsibilities:
    1. Accept a user question.
    2. Generate its embedding.
    3. Search the FAISS vector database.
    4. Filter results using a similarity threshold.
    5. Return relevant chunks with source metadata.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: FAISSVectorStore | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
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

        self.top_k = settings.TOP_K if top_k is None else top_k

        self.similarity_threshold = (
            settings.SIMILARITY_THRESHOLD
            if similarity_threshold is None
            else similarity_threshold
        )

        if (
            not isinstance(self.top_k, int)
            or isinstance(self.top_k, bool)
            or self.top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        if (
            not isinstance(self.similarity_threshold, (int, float))
            or isinstance(self.similarity_threshold, bool)
            or not 0 <= self.similarity_threshold <= 1
        ):
            raise ValueError(
                "similarity_threshold must be between 0 and 1."
            )

    def retrieve(self, query: str) -> list[dict]:
        """
        Retrieve relevant document chunks for a user question.

        Args:
            query: The user's natural-language question.

        Returns:
            A ranked list of relevant chunks containing
            their text, source metadata and similarity scores.
        """

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        # Step 1: Convert the question into an embedding.
        query_embedding = (
            self.embedding_service.generate_query_embedding(query)
        )

        # Step 2: Search FAISS for the closest document chunks.
        search_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=self.top_k,
        )

        # Step 3: Keep only results that meet the similarity threshold.
        relevant_results = [
            result
            for result in search_results
            if result["similarity_score"] >= self.similarity_threshold
        ]

        # Step 4: Return ranked results with their original source metadata.
        return relevant_results
