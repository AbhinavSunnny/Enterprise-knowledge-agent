
import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
)

DOCUMENT_API_KEY = os.getenv("DOCUMENT_API_KEY")


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Enterprise Knowledge Agent",
    page_icon="📚",
    layout="wide"
)


# ============================================================
# 3. SESSION STATE
# ============================================================

if "uploaded_documents" not in st.session_state:
    st.session_state.uploaded_documents = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ============================================================
# 4. API HEADERS
# ============================================================

def get_api_headers():

    if not DOCUMENT_API_KEY:
        raise ValueError(
            "DOCUMENT_API_KEY is missing from the project .env file."
        )

    return {
        "X-API-Key": DOCUMENT_API_KEY
    }


# ============================================================
# 5. DOCUMENT UPLOAD FUNCTION
# ============================================================

def upload_document(uploaded_file):

    url = f"{API_BASE_URL}/documents/upload"

    headers = get_api_headers()

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream"
        )
    }

    response = requests.post(
        url,
        headers=headers,
        files=files,
        timeout=180
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# 6. QUESTION ANSWERING FUNCTION
# ============================================================

def ask_question(question):

    url = f"{API_BASE_URL}/qa/ask"

    headers = get_api_headers()

    payload = {
        "question": question
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# 7. APPLICATION HEADER
# ============================================================

st.title("📚 Enterprise Knowledge Agent")

st.write(
    "Upload enterprise documents and ask questions. "
    "The AI assistant will retrieve relevant information "
    "and generate answers grounded in your documents."
)

st.divider()


# ============================================================
# 8. SIDEBAR - DOCUMENT UPLOAD
# ============================================================

with st.sidebar:

    st.header("📄 Document Management")

    st.write(
        "Upload your company documents to the knowledge base."
    )

    uploaded_files = st.file_uploader(
        "Choose documents",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True
    )

    if st.button(
        "Upload Documents",
        use_container_width=True,
        disabled=not uploaded_files
    ):

        for uploaded_file in uploaded_files:

            try:

                with st.spinner(
                    f"Processing {uploaded_file.name}..."
                ):

                    result = upload_document(uploaded_file)

                # Determine whether this document was already indexed.
                is_duplicate = (
                    result.get("duplicate", False)
                    or result.get("status") == "already_exists"
                )

                # Store the document information in session state.
                document_record = {
                    "filename": result["filename"],
                    "document_id": result["document_id"],
                    "status": result["status"],
                    "chunks_created": result["chunks_created"],
                    "duplicate": is_duplicate
                }

                st.session_state.uploaded_documents.append(
                    document_record
                )

                # Display the appropriate message.
                if is_duplicate:

                    st.info(
                        f"'{uploaded_file.name}' already exists "
                        "in the knowledge base. "
                        "Duplicate ingestion was skipped."
                    )

                else:

                    st.success(
                        f"'{uploaded_file.name}' uploaded "
                        "and processed successfully."
                    )

            except requests.exceptions.ConnectionError:

                st.error(
                    "Cannot connect to the FastAPI backend. "
                    "Make sure the backend server is running."
                )

                break

            except requests.exceptions.HTTPError as error:

                detail = (
                    error.response.text
                    if error.response
                    else str(error)
                )

                st.error(
                    f"Upload failed for {uploaded_file.name}: {detail}"
                )

            except Exception as error:

                st.error(
                    f"Unexpected error: {str(error)}"
                )

    st.divider()

    st.subheader("Uploaded Documents")

    if st.session_state.uploaded_documents:

        for document in st.session_state.uploaded_documents:

            st.write(f"📄 **{document['filename']}**")

            st.caption(
                f"Status: {document['status']} | "
                f"Chunks: {document['chunks_created']}"
            )

            if document["duplicate"]:

                st.caption(
                    "Existing document — duplicate upload skipped."
                )

    else:

        st.info("No documents uploaded in this session.")


# ============================================================
# 9. MAIN AREA - QUESTION ANSWERING
# ============================================================

st.header("💬 Ask Your Documents")

st.write(
    "Enter a question related to the documents you have uploaded."
)

question = st.text_area(
    "Your question",
    placeholder=(
        "Example: How many annual leave days "
        "are employees entitled to?"
    ),
    height=100,
    max_chars=2000
)

ask_button = st.button(
    "Get Answer",
    type="primary",
    use_container_width=True
)


# ============================================================
# 10. PROCESS QUESTION
# ============================================================

if ask_button:

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner(
                "Searching documents and generating an answer..."
            ):

                result = ask_question(question.strip())

            st.session_state.chat_history.append(result)

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to the FastAPI backend. "
                "Please check whether the server is running."
            )

        except requests.exceptions.HTTPError as error:

            detail = (
                error.response.text
                if error.response
                else str(error)
            )

            st.error(f"Question processing failed: {detail}")

        except Exception as error:

            st.error(f"Unexpected error: {str(error)}")


# ============================================================
# 11. DISPLAY ANSWERS AND SOURCES
# ============================================================

if st.session_state.chat_history:

    st.divider()

    st.subheader("Answer History")

    for index, item in enumerate(
        reversed(st.session_state.chat_history),
        start=1
    ):

        with st.container(border=True):

            st.markdown(
                f"**Question:** {item['question']}"
            )

            st.markdown("**Answer:**")

            st.write(item["answer"])

            if item["status"] == "completed":

                st.success("Answer generated successfully.")

            elif item["status"] == "insufficient_context":

                st.warning(
                    "The available documents do not contain "
                    "sufficient information to answer this question."
                )

            if item["sources"]:

                with st.expander("View Sources"):

                    for source_number, source in enumerate(
                        item["sources"],
                        start=1
                    ):

                        st.markdown(
                            f"**Source {source_number}: "
                            f"{source['filename']}**"
                        )

                        if source.get("page_number") is not None:

                            st.caption(
                                f"Page: {source['page_number']}"
                            )

                        st.caption(
                            f"Similarity score: "
                            f"{source['similarity_score']:.4f}"
                        )

                        st.caption(
                            f"Chunk ID: {source['chunk_id']}"
                        )

            else:

                st.caption("No supporting sources were retrieved.")
