
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.auth import require_api_key
from backend.app.schemas.qa_schema import (
    QuestionRequest,
    QuestionResponse,
    SourceResponse,
)
from backend.app.services.qa_service import QuestionAnsweringService


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/qa",
    tags=["Question Answering"],
)


def get_qa_service() -> QuestionAnsweringService:
    """
    Create the question-answering service.

    The service coordinates retrieval and grounded generation.
    Tests can override this dependency.
    """
    return QuestionAnsweringService()


@router.post(
    "/ask",
    response_model=QuestionResponse,
    status_code=status.HTTP_200_OK,
)
def ask_question(
    request: QuestionRequest,
    qa_service: QuestionAnsweringService = Depends(get_qa_service),
    api_key: None = Depends(require_api_key),
):
    """
    Answer a question using uploaded enterprise documents.

    The workflow:
    1. Validate the question.
    2. Retrieve relevant document chunks.
    3. Generate a grounded answer.
    4. Return the answer with source information.
    """

    try:
        result = qa_service.answer_question(request.question)

        source_responses = [
            SourceResponse(
                filename=source["filename"],
                page_number=source.get("page_number"),
                chunk_id=source["chunk_id"],
                similarity_score=source["similarity_score"],
            )
            for source in result["sources"]
        ]

        return QuestionResponse(
            question=result["question"],
            answer=result["answer"],
            sources=source_responses,
            status=result["status"],
        )

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Question answering failed.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to process the question. Please try again.",
        ) from error
