
from fastapi import APIRouter


router = APIRouter(
    prefix="/health",
    tags=["Health"],
)


@router.get("/")
def health_check():
    """
    Check whether the API application is running.
    """

    return {
        "status": "healthy",
        "message": "Enterprise Knowledge Agent API is running.",
    }
