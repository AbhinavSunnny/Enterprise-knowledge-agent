# Enterprise Knowledge Agent

An AI-powered Enterprise Knowledge Agent that enables employees to search internal documents and receive context-aware, grounded answers using Retrieval-Augmented Generation (RAG).

The application supports document ingestion, text extraction, chunking, embedding generation, semantic retrieval, and LLM-based answer generation with source references.

## Key Features

- Upload and process PDF, DOCX, TXT, and Markdown documents.
- Extract and clean document text.
- Split documents into manageable text chunks.
- Generate embeddings using OpenAI.
- Store and retrieve embeddings using FAISS.
- Perform similarity-based document retrieval.
- Generate context-grounded answers using an OpenAI language model.
- Display source information and similarity scores.
- Reject questions when sufficient supporting context is unavailable.
- Detect duplicate documents using SHA-256 content hashing.
- List, retrieve, and delete indexed documents.
- Secure API endpoints using API-key authentication.
- Interactive Streamlit frontend.
- Automated backend testing using Pytest.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Backend Framework | FastAPI |
| Frontend | Streamlit |
| API Server | Uvicorn |
| LLM Integration | OpenAI API |
| Chat Model | gpt-4o-mini |
| Embedding Model | text-embedding-3-small |
| Vector Database | FAISS |
| Text Chunking | LangChain Text Splitters |
| PDF Processing | PyMuPDF |
| DOCX Processing | python-docx |
| Configuration | python-dotenv, pydantic-settings |
| Testing | Pytest, HTTPX |
| Numerical Processing | NumPy |
| Version Control | Git and GitHub |

## Application Screenshots

### 1. Streamlit Application — Document Question Answering

The Streamlit interface allows users to upload enterprise documents, ask natural-language questions, and view AI-generated answers with source references.

![Enterprise Knowledge Agent - Streamlit Question Answering](docs/screenshots/qa-demo.png)

### 2. FastAPI — Interactive API Documentation

The FastAPI Swagger interface provides interactive documentation for document management, health checks, and question-answering endpoints.

![Enterprise Knowledge Agent - FastAPI Swagger UI](docs/screenshots/api-documentation.png)

## System Architecture

The application follows a modular architecture that separates frontend interaction, API handling, document ingestion, retrieval, generation, and persistent storage.

### High-Level Architecture

```mermaid
flowchart TB
    USER[User]
    UI[Streamlit Frontend]

    subgraph API["FastAPI Backend"]
        AUTH[API Key Authentication]
        DOCAPI[Document Management API]
        QAAPI[Question Answering API]
        HEALTH[Health API]
    end

    subgraph INGEST["Document Ingestion"]
        DOCSERVICE[Document Service]
        LOADER[Document Loader]
        CLEANER[Text Cleaner]
        CHUNKER[Text Chunker]
    end

    subgraph RAG["Retrieval and Generation"]
        EMBED[OpenAI Embedding Service]
        RETRIEVER[Retriever]
        VECTOR[FAISS Vector Store]
        QASERVICE[QA Service]
        GENERATION[Generation Service]
        LLM[OpenAI Chat Model]
    end

    subgraph STORAGE["Persistent Storage"]
        FILES[Uploaded Documents]
        INDEX[(FAISS Index)]
        META[(JSON Metadata)]
    end

    USER --> UI
    UI --> API
    API --> AUTH
    AUTH --> DOCAPI
    AUTH --> QAAPI
    API --> HEALTH

    DOCAPI --> FILES
    DOCAPI --> DOCSERVICE
    DOCSERVICE --> LOADER
    LOADER --> CLEANER
    CLEANER --> CHUNKER
    CHUNKER --> EMBED
    EMBED --> VECTOR
    VECTOR --> INDEX
    VECTOR --> META

    QAAPI --> QASERVICE
    QASERVICE --> RETRIEVER
    RETRIEVER --> EMBED
    RETRIEVER --> VECTOR
    RETRIEVER --> GENERATION
    GENERATION --> LLM
    LLM --> GENERATION
    GENERATION --> QASERVICE
    QASERVICE --> QAAPI
    QAAPI --> UI
    UI --> USER
```

### Document Ingestion Pipeline

1. The user uploads a document through the Streamlit interface.
2. FastAPI receives and validates the uploaded file.
3. The uploaded file is saved and its SHA-256 hash is calculated.
4. Duplicate detection checks whether the document already exists.
5. The document loader extracts its text.
6. The text cleaner normalizes the extracted content.
7. The chunker divides the content into smaller text segments.
8. The embedding service generates vector embeddings using OpenAI.
9. FAISS stores the embeddings along with document metadata.
10. The vector database is persisted locally.

### Question Answering Pipeline

1. The user submits a natural-language question.
2. FastAPI validates the request and authentication.
3. The embedding