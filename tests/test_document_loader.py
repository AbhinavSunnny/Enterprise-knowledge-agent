
from pathlib import Path

import pymupdf
import pytest
from docx import Document

from backend.app.ingestion.document_loader import extract_document


@pytest.fixture
def sample_txt(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text(
        "Enterprise Knowledge Agent\nEmployees need manager approval.",
        encoding="utf-8"
    )
    return file_path


@pytest.fixture
def sample_md(tmp_path):
    file_path = tmp_path / "sample.md"
    file_path.write_text(
        "# Employee Handbook\n\nAnnual leave requires approval.",
        encoding="utf-8"
    )
    return file_path


@pytest.fixture
def sample_pdf(tmp_path):
    file_path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text(
            (72, 72),
            "Enterprise Knowledge Agent PDF test."
        )

        second_page = pdf.new_page()
        second_page.insert_text(
            (72, 72),
            "Annual leave requires manager approval."
        )

        pdf.save(file_path)

    return file_path


@pytest.fixture
def sample_docx(tmp_path):
    file_path = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("Enterprise Knowledge Agent DOCX test.")
    document.add_paragraph("Employees need manager approval.")

    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Annual Leave"
    table.rows[0].cells[1].text = "20 days"

    document.save(file_path)

    return file_path


def test_extract_txt(sample_txt):
    result = extract_document(sample_txt)

    assert len(result) == 1
    assert result[0]["page_number"] is None
    assert "Enterprise Knowledge Agent" in result[0]["text"]


def test_extract_markdown(sample_md):
    result = extract_document(sample_md)

    assert len(result) == 1
    assert "# Employee Handbook" in result[0]["text"]


def test_extract_pdf(sample_pdf):
    result = extract_document(sample_pdf)

    assert len(result) == 2
    assert result[0]["page_number"] == 1
    assert result[1]["page_number"] == 2
    assert "PDF test" in result[0]["text"]


def test_extract_docx(sample_docx):
    result = extract_document(sample_docx)

    assert len(result) == 1
    assert result[0]["page_number"] is None
    assert "DOCX test" in result[0]["text"]
    assert "Annual Leave" in result[0]["text"]
    assert "20 days" in result[0]["text"]


def test_unsupported_file_format(tmp_path):
    file_path = tmp_path / "sample.csv"
    file_path.write_text("name,value", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_document(file_path)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        extract_document("missing_document.pdf")


def test_empty_text_file(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="no extractable text"):
        extract_document(file_path)


def test_invalid_utf8_file(tmp_path):
    file_path = tmp_path / "invalid.txt"
    file_path.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(ValueError, match="UTF-8"):
        extract_document(file_path)


def test_directory_is_not_a_document(tmp_path):
    directory = tmp_path / "documents"
    directory.mkdir()

    with pytest.raises(ValueError, match="not a file"):
        extract_document(directory)
