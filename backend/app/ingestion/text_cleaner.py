
import re


def clean_text(text: str) -> str:
    """
    Clean extracted document text.

    Operations:
    1. Normalize line endings.
    2. Remove null characters.
    3. Remove unnecessary spaces.
    4. Normalize excessive blank lines.
    5. Remove leading and trailing whitespace.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Normalize Windows and old Mac line endings.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove null characters.
    text = text.replace("\x00", "")

    # Replace tabs with spaces.
    text = text.replace("\t", " ")

    # Remove unnecessary spaces at line endings.
    lines = [
        line.strip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)

    # Collapse repeated spaces.
    text = re.sub(r" {2,}", " ", text)

    # Allow at most one blank line between paragraphs.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
