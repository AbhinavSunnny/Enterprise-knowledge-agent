
from pydantic import BaseModel, Field, field_validator


class QuestionRequest(BaseModel):
    """
    Request schema for submitting a question.
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question about the uploaded enterprise documents.",
        examples=[
            "How many annual leave days are employees entitled to?"
        ],
    )

    @field_validator("question", mode="before")
    @classmethod
    def normalize_question(cls, value):
        """
        Remove leading and trailing whitespace before validation.
        """

        if isinstance(value, str):
            return value.strip()

        return value


class SourceResponse(BaseModel):
    """
    Source information returned with an answer.
    """

    filename: str
    page_number: int | None = None
    chunk_id: str
    similarity_score: float


class QuestionResponse(BaseModel):
    """
    Response schema containing the generated answer and sources.
    """

    question: str
    answer: str
    sources: list[SourceResponse]
    status: str
