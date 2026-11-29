
import logging
import uuid
import zipfile

from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from starlette.concurrency import run_in_threadpool

from backend.app.api.auth import require_api_key
from backend.app.config.settings import PROJECT_ROOT, settings
from backend.app.services.document_service import DocumentIngestionService


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

UPLOAD_DIRECTORY = PROJECT_ROOT / "data" / "uploads"

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".md",
}

UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB


def get_ingestion_service() -> DocumentIngestionService:
    """
    Provide a document ingestion and management service.

    Tests can override this dependency.
    """
    return DocumentIngestionService()


def validate_filename(filename: str | None) -> str:
    """
    Validate and sanitize the uploaded filename.
    """

    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    if "\x00" in filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename.",
        )

    # Handle both Unix and Windows path separators.
    safe_filename = filename.replace("\\", "/").split("/")[-1]

    if not safe_filename or safe_filename in {".", ".."}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename.",
        )

    extension = Path(safe_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Unsupported file format. "
                "Allowed formats: PDF, DOCX, TXT and MD."
            ),
        )

    return safe_filename


def validate_file_content(file_path: Path, extension: str) -> None:
    """
    Perform basic content validation after the file is saved.
    """

    if extension == ".pdf":

        with file_path.open("rb") as uploaded_file:
            signature = uploaded_file.read(5)

        if signature != b"%PDF-":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The uploaded file is not a valid PDF.",
            )

    elif extension == ".docx":

        try:
            with zipfile.ZipFile(file_path) as document:
                document_files = set(document.namelist())

                if (
                    "[Content_Types].xml" not in document_files
                    or "word/document.xml" not in document_files
                ):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            "The uploaded file is not a valid DOCX document."
                        ),
                    )

        except zipfile.BadZipFile as error:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The uploaded file is not a valid DOCX document.",
            ) from error

    elif extension in {".txt", ".md"}:

        try:
            file_path.read_text(encoding="utf-8-sig")

        except UnicodeDecodeError as error:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The document must use UTF-8 text encoding.",
            ) from error


# ============================================================
# 1. UPLOAD DOCUMENT
# ============================================================

@router.post(
    "/upload",
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    response: Response,
    file: UploadFile = File(...),
    ingestion_service: DocumentIngestionService = Depends(
        get_ingestion_service
    ),
    api_key: None = Depends(require_api_key),
):
    """
    Upload an enterprise document and ingest it into the RAG system.

    Supported formats:
    PDF, DOCX, TXT and Markdown.

    Maximum size:
    Configured through MAX_UPLOAD_SIZE_MB.
    """

    safe_filename = validate_filename(file.filename)
    extension = Path(safe_filename).suffix.lower()

    maximum_size = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    upload_id = str(uuid.uuid4())

    destination_directory = UPLOAD_DIRECTORY / upload_id
    destination_directory.mkdir(parents=True, exist_ok=True)

    destination_path = destination_directory / safe_filename

    total_size = 0

    try:

        with destination_path.open("wb") as destination_file:

            while True:

                content = await file.read(UPLOAD_CHUNK_SIZE)

                if not content:
                    break

                total_size += len(content)

                if total_size > maximum_size:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"File exceeds the maximum upload size "
                            f"of {settings.MAX_UPLOAD_SIZE_MB} MB."
                        ),
                    )

                destination_file.write(content)

        if total_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        validate_file_content(destination_path, extension)

        result = await run_in_threadpool(
            ingestion_service.ingest_document,
            destination_path,
        )

        is_duplicate = (
            result.get("duplicate", False)
            or result.get("status") == "already_exists"
        )

        if is_duplicate:
            response.status_code = status.HTTP_200_OK
            message = "Document already exists. Duplicate ingestion skipped."
        else:
            message = "Document uploaded and ingested successfully."

        return {
            "message": message,
            "file_size_bytes": total_size,
            **result,
        }

    except HTTPException:
        destination_path.unlink(missing_ok=True)
        raise

    except ValueError as error:
        destination_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error

    except Exception as error:
        destination_path.unlink(missing_ok=True)

        logger.exception(
            "Document ingestion failed for uploaded file: %s",
            safe_filename,
        )

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Document ingestion failed. Please try again.",
        ) from error

    finally:
        await file.close()


# ============================================================
# 2. LIST DOCUMENTS
# ============================================================

@router.get(
    "/",
    status_code=status.HTTP_200_OK,
)
async def list_documents(
    ingestion_service: DocumentIngestionService = Depends(
        get_ingestion_service
    ),
    api_key: None = Depends(require_api_key),
):
    """
    Return all unique documents indexed in the knowledge base.
    """

    try:

        result = await run_in_threadpool(
            ingestion_service.list_documents
        )

        return result

    except Exception as error:

        logger.exception("Failed to retrieve indexed documents.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve documents.",
        ) from error


# ============================================================
# 3. GET DOCUMENT DETAILS
# ============================================================

@router.get(
    "/{document_id}",
    status_code=status.HTTP_200_OK,
)
async def get_document(
    document_id: str,
    ingestion_service: DocumentIngestionService = Depends(
        get_ingestion_service
    ),
    api_key: None = Depends(require_api_key),
):
    """
    Retrieve metadata and chunk information for one document.
    """

    try:

        document = await run_in_threadpool(
            ingestion_service.get_document,
            document_id,
        )

        if document is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found.",
            )

        return document

    except ValueError as error:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    except HTTPException:
        raise

    except Exception as error:

        logger.exception(
            "Failed to retrieve document: %s",
            document_id,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve document details.",
        ) from error


# ============================================================
# 4. DELETE DOCUMENT
# ============================================================

@router.delete(
    "/{document_id}",
    status_code=status.HTTP_200_OK,
)
async def delete_document(
    document_id: str,
    ingestion_service: DocumentIngestionService = Depends(
        get_ingestion_service
    ),
    api_key: None = Depends(require_api_key),
):
    """
    Delete a document and all its associated FAISS vectors.

    The original uploaded file is retained.
    """

    try:

        result = await run_in_threadpool(
            ingestion_service.delete_document,
            document_id,
        )

        if result is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found.",
            )

        return {
            "message": "Document deleted successfully.",
            **result,
        }

    except ValueError as error:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    except HTTPException:
        raise

    except Exception as error:

        logger.exception(
            "Failed to delete document: %s",
            document_id,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to delete document.",
        ) from error
