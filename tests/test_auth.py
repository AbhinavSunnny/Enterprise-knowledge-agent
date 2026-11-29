
import pytest

from fastapi import HTTPException
from unittest.mock import patch

from backend.app.api.auth import require_api_key


def test_valid_api_key():
    with patch(
        "backend.app.api.auth.settings.DOCUMENT_API_KEY",
        "test-secret-key"
    ):
        result = require_api_key("test-secret-key")

    assert result is None


def test_invalid_api_key():
    with patch(
        "backend.app.api.auth.settings.DOCUMENT_API_KEY",
        "test-secret-key"
    ):
        with pytest.raises(HTTPException) as error:
            require_api_key("wrong-secret-key")

    assert error.value.status_code == 401
    assert error.value.detail == "Invalid API key."


def test_missing_api_key():
    with patch(
        "backend.app.api.auth.settings.DOCUMENT_API_KEY",
        "test-secret-key"
    ):
        with pytest.raises(HTTPException) as error:
            require_api_key(None)

    assert error.value.status_code == 401
    assert error.value.detail == "Missing API key."
