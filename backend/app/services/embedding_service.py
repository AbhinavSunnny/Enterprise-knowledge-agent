
from openai import OpenAI

from backend.app.config.settings import settings


class EmbeddingService:
    """
    Generates embeddings for document chunks and user queries
    using the OpenAI embedding API.
    """

    def __init__(self):

        if not settings.OPENAI_API_KEY:
            raise ValueError("OpenAI API key is missing.")

        self.client = OpenAI(
            api_key=settings.OPENAI_API_KEY
        )

        self.model = settings.OPENAI_EMBEDDING_MODEL

    def generate_embeddings(
        self,
        texts: list[str]
    ) -> list[list[float]]:
        """
        Generate embeddings for multiple text inputs.

        Returns:
            A list of numerical vectors.
        """

        if not isinstance(texts, list):
            raise TypeError("texts must be a list.")

        if not texts:
            return []

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError(
                "Every input text must be a non-empty string."
            )

        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=texts
            )

            # Preserve the original input order.
            ordered_embeddings = sorted(
                response.data,
                key=lambda item: item.index
            )

            return [
                item.embedding
                for item in ordered_embeddings
            ]

        except Exception as error:
            raise RuntimeError(
                f"Embedding generation failed: {error}"
            ) from error

    def generate_query_embedding(
        self,
        query: str
    ) -> list[float]:
        """
        Generate an embedding for a single user query.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Query must be a non-empty string."
            )

        embeddings = self.generate_embeddings([query])

        return embeddings[0]
