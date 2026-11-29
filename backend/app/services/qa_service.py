
from backend.app.retrieval.retriever import Retriever
from backend.app.generation.generation_service import GenerationService


class QuestionAnsweringService:
    """
    Coordinates the complete Retrieval-Augmented Generation workflow.

    Workflow:
    1. Receive a user question.
    2. Retrieve relevant document chunks.
    3. Generate an answer using the retrieved context.
    4. Validate the generated response structure.
    5. Return the answer and source information.
    """

    def __init__(
        self,
        retriever: Retriever | None = None,
        generation_service: GenerationService | None = None,
    ):
        self.retriever = (
            retriever
            if retriever is not None
            else Retriever()
        )

        self.generation_service = (
            generation_service
            if generation_service is not None
            else GenerationService()
        )

    @staticmethod
    def _validate_result(result: dict) -> dict:
        """
        Validate the structure returned by GenerationService.
        """

        if not isinstance(result, dict):
            raise ValueError(
                "Generation service must return a dictionary."
            )

        required_fields = ["answer", "sources", "status"]

        for field in required_fields:
            if field not in result:
                raise ValueError(
                    f"Generation response is missing field: {field}"
                )

        if (
            not isinstance(result["answer"], str)
            or not result["answer"].strip()
        ):
            raise ValueError(
                "Generated answer must be a non-empty string."
            )

        if not isinstance(result["sources"], list):
            raise ValueError(
                "Generated sources must be a list."
            )

        allowed_statuses = {
            "completed",
            "insufficient_context",
        }

        if result["status"] not in allowed_statuses:
            raise ValueError(
                "Generation response contains an invalid status."
            )

        return result

    def answer_question(self, question: str) -> dict:
        """
        Execute the complete RAG question-answering workflow.

        Args:
            question: Natural-language question from the user.

        Returns:
            A dictionary containing the answer, sources and status.
        """

        if not isinstance(question, str):
            raise TypeError("Question must be a string.")

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        # Step 1: Retrieve relevant document chunks.
        retrieved_chunks = self.retriever.retrieve(question)

        # Step 2: Validate the retrieval output.
        if not isinstance(retrieved_chunks, list):
            raise ValueError(
                "Retriever must return a list of document chunks."
            )

        # Step 3: Generate an answer using retrieved context.
        generation_result = self.generation_service.generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )

        # Step 4: Validate the generated response.
        validated_result = self._validate_result(
            generation_result
        )

        # Step 5: Return the final response.
        return {
            "question": question,
            "answer": validated_result["answer"],
            "sources": validated_result["sources"],
            "status": validated_result["status"],
        }
