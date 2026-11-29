
import secrets

from fastapi import Header, HTTPException, status

from backend.app.config.settings import settings


def require_api_key(
    x_api_key: str | None = Header(
        default=None,
        alias="X-API-Key"
    )
) -> None:
    """
    Validate the API key supplied in the X-API-Key header.

    Raises:
        HTTPException: If the API key is missing or invalid.
    """

    expected_api_key = settings.DOCUMENT_API_KEY

    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key.",
        )

    if not secrets.compare_digest(
        x_api_key,
        expected_api_key
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )
