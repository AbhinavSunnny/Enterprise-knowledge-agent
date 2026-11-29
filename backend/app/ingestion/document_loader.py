
from pathlib import Path

import pymupdf
from docx import Document


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def extract_pdf(file_path: Path) -> list[dict]:
    """
    Extract text from a PDF document page by page.

    Returns:
        A list containing page numbers and extracted text.
    """

    extracted_pages = []

    try:
        with pymupdf.open(file_path) as pdf_document:

            for page_number, page in enumerate(pdf_document, start=1):

                page_text = page.get_text("text")

                if page_text.strip():
                    extracted_pages.append({
                        "page_number": page_number,
                        "text": page_text
                    })

    except Exception as error:
        raise ValueError(
            f"Unable to read PDF document: {error}"
        ) from error

    return extracted_pages


def extract_docx(file_path: Path) -> list[dict]:
    """
    Extract paragraphs and tables from a DOCX document.

    DOCX does not provide reliable page numbers through
    python-docx, so page_number is None.
    """

    try:
        document = Document(file_path)

        extracted_parts = []

        # Extract paragraphs.
        for paragraph in document.paragraphs:

            paragraph_text = paragraph.text.strip()

            if paragraph_text:
                extracted_parts.append(paragraph_text)

        # Extract table contents.
        for table in document.tables:

            for row in table.rows:

                cell_values = [
                    cell.text.strip()
                    for cell in row.cells
                    if cell.text.strip()
                ]

                if cell_values:
                    extracted_parts.append(
                        " | ".join(cell_values)
                    )

        full_text = "\n".join(extracted_parts)

        if not full_text.strip():
            return []

        return [{
            "page_number": None,
            "text": full_text
        }]

    except Exception as error:
        raise ValueError(
            f"Unable to read DOCX document: {error}"
        ) from error


def extract_text_file(file_path: Path) -> list[dict]:
    """
    Extract text from TXT and Markdown files.
    """

    try:
        text = file_path.read_text(encoding="utf-8-sig")

    except UnicodeDecodeError as error:
        raise ValueError(
            "The document must use UTF-8 text encoding."
        ) from error

    except OSError as error:
        raise ValueError(
            f"Unable to read text document: {error}"
        ) from error

    if not text.strip():
        return []

    return [{
        "page_number": None,
        "text": text
    }]


def extract_document(file_path: str | Path) -> list[dict]:
    """
    Main document loader.

    Detects the file extension and selects the
    appropriate extraction function.

    Returns:
        [
            {
                "page_number": 1,
                "text": "Extracted document text..."
            }
        ]
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Document not found: {file_path}"
        )

    if not file_path.is_file():
        raise ValueError(
            "The supplied path is not a file."
        )

    extension = file_path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    if extension == ".pdf":
        extracted_content = extract_pdf(file_path)

    elif extension == ".docx":
        extracted_content = extract_docx(file_path)

    else:
        extracted_content = extract_text_file(file_path)

    if not extracted_content:
        raise ValueError(
            "The document contains no extractable text."
        )

    return extracted_content
