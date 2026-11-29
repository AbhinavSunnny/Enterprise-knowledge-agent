
import re

from openai import OpenAI

from backend.app.config.settings import settings


class GenerationService:
    """
    Generates answers using retrieved document context.

    Responsibilities:
    1. Construct a grounded-generation prompt.
    2. Send the question and context to the LLM.
    3. Validate the generated response.
    4. Return the answer with its source metadata.
    """

    ABSTENTION_MESSAGE = (
        "I could not find sufficient information in the "
        "available documents to answer this question."
    )

    def __init__(self, client: OpenAI | None = None):
        self.client = (
            client
            if client is not None
            else OpenAI(api_key=settings.OPENAI_API_KEY)
        )

        self.model = settings.OPENAI_CHAT_MODEL

    def _build_context(self, retrieved_chunks: list[dict]) -> str:
        """
        Format retrieved chunks and assign source labels.
        """

        context_parts = []

        for index, chunk in enumerate(retrieved_chunks, start=1):
            filename = chunk.get("filename", "Unknown document")
            page_number = chunk.get("page_number")

            source_details = f"Filename: {filename}"

            if page_number is not None:
                source_details += f", Page: {page_number}"

            context_parts.append(
                f"[Source {index}]\n"
                f"{source_details}\n"
                f"Content: {chunk['text']}"
            )

        return "\n\n".join(context_parts)

    def _build_prompt(
        self,
        question: str,
        context: str,
    ) -> str:
        """
        Build instructions that restrict the LLM to supplied context.
        """

        return f"""
You are an enterprise knowledge assistant.

Your task is to answer the user's question using ONLY
the information provided in the document context.

STRICT RULES:

1. Do not use outside knowledge.
2. Do not invent facts or missing information.
3. If the context does not contain enough information,
   respond exactly with:
   "{self.ABSTENTION_MESSAGE}"
4. Cite factual claims using the source labels provided,
   such as [Source 1] or [Source 2].
5. Only use source labels that actually exist in the context.
6. Do not create fake filenames, page numbers or citations.
7. If multiple sources support the answer, cite all relevant sources.
8. Keep the answer clear, direct and professional.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
""".strip()

    def _validate_response(
        self,
        answer: str,
        source_count: int,
    ) -> str:
        """
        Validate that the answer is non-empty and does not
        contain references to nonexistent sources.
        """

        if not isinstance(answer, str):
            raise ValueError("The generated answer must be a string.")

        answer = answer.strip()

        if not answer:
            raise ValueError("The generated answer is empty.")

        if answer == self.ABSTENTION_MESSAGE:
            return answer

        source_references = re.findall(
            r"\[Source\s+(\d+)\]",
            answer,
        )

        if not source_references:
            raise ValueError(
                "The generated answer does not contain source citations."
            )

        for reference in source_references:
            source_number = int(reference)

            if source_number < 1 or source_number > source_count:
                raise ValueError(
                    f"The answer contains an invalid source citation: "
                    f"[Source {source_number}]"
                )

        return answer

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict],
    ) -> dict:
        """
        Generate a grounded answer from retrieved document chunks.

        Returns:
            A dictionary containing the answer and source metadata.
        """

        if not isinstance(question, str):
            raise TypeError("Question must be a string.")

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        if not isinstance(retrieved_chunks, list):
            raise TypeError("Retrieved chunks must be a list.")

        if not retrieved_chunks:
            return {
                "answer": self.ABSTENTION_MESSAGE,
                "sources": [],
                "status": "insufficient_context",
            }

        for chunk in retrieved_chunks:
            if not isinstance(chunk, dict):
                raise ValueError(
                    "Every retrieved chunk must be a dictionary."
                )

            if (
                not isinstance(chunk.get("text"), str)
                or not chunk["text"].strip()
            ):
                raise ValueError(
                    "Every retrieved chunk must contain non-empty text."
                )

        # Step 1: Format the retrieved document context.
        context = self._build_context(retrieved_chunks)

        # Step 2: Build the grounded-generation prompt.
        prompt = self._build_prompt(
            question=question,
            context=context,
        )

        try:
            # Step 3: Ask the configured OpenAI chat model.
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a careful enterprise knowledge "
                            "assistant. Follow the supplied instructions."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0,
            )

            answer = response.choices[0].message.content

            # Step 4: Validate the generated answer.
            validated_answer = self._validate_response(
                answer=answer,
                source_count=len(retrieved_chunks),
            )

        except ValueError:
            raise

        except Exception as error:
            raise RuntimeError(
                f"Answer generation failed: {error}"
            ) from error

        # Step 5: Return the answer and original source metadata.
        return {
            "answer": validated_answer,
            "sources": retrieved_chunks,
            "status": (
                "insufficient_context"
                if validated_answer == self.ABSTENTION_MESSAGE
                else "completed"
            ),
        }
