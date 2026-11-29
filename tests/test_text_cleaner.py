
import pytest

from backend.app.ingestion.text_cleaner import clean_text


def test_remove_extra_spaces():
    result = clean_text("Hello    World")
    assert result == "Hello World"


def test_normalize_line_endings():
    result = clean_text("Hello\r\nWorld")
    assert result == "Hello\nWorld"


def test_remove_null_characters():
    result = clean_text("Hello\x00World")
    assert result == "HelloWorld"


def test_preserve_paragraphs():
    result = clean_text("First paragraph.\n\nSecond paragraph.")
    assert result == "First paragraph.\n\nSecond paragraph."


def test_remove_excessive_blank_lines():
    result = clean_text("First paragraph.\n\n\n\nSecond paragraph.")
    assert result == "First paragraph.\n\nSecond paragraph."


def test_empty_string():
    assert clean_text("") == ""


def test_invalid_input():
    with pytest.raises(TypeError):
        clean_text(123)
