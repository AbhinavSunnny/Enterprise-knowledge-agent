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
3. The embedding service converts the question into a vector.
4. The retriever searches FAISS for relevant document chunks.
5. Similarity scores are evaluated against the configured threshold.
6. Relevant chunks are selected and passed to the generation service.
7. The OpenAI language model generates an answer using the retrieved context.
8. The application validates source references and returns the answer with source information.

If sufficient supporting context is unavailable, the application returns an insufficient-context response instead of generating an unsupported answer.

For the detailed architecture, ingestion workflow, question-answering workflow, and document-management workflow, see [System Architecture Documentation](docs/architecture/architecture.md).

## Project Structure

```text
enterprise-knowledge-agent/
│
├── backend/
│   ├── __init__.py
│   └── app/
│       ├── api/
│       │   ├── auth.py
│       │   ├── documents.py
│       │   ├── health.py
│       │   └── qa.py
│       │
│       ├── config/
│       │   └── settings.py
│       │
│       ├── generation/
│       │   └── generation_service.py
│       │
│       ├── ingestion/
│       │   ├── document_loader.py
│       │   ├── chunker.py
│       │   └── text_cleaner.py
│       │
│       ├── models/
│       │
│       ├── retrieval/
│       │   ├── retriever.py
│       │   └── vector_store.py
│       │
│       ├── schemas/
│       │   └── qa_schema.py
│       │
│       ├── services/
│       │   ├── document_service.py
│       │   ├── embedding_service.py
│       │   └── qa_service.py
│       │
│       ├── utils/
│       │
│       └── main.py
│
├── frontend/
│   └── app.py
│
├── tests/
│   ├── sample_documents/
│   │   ├── sample.md
│   │   └── sample.txt
│   ├── test_auth.py
│   ├── test_chunker.py
│   ├── test_document_loader.py
│   ├── test_document_management_integration.py
│   ├── test_documents_api.py
│   ├── test_embedding_service.py
│   ├── test_generation_service.py
│   ├── test_health_api.py
│   ├── test_ingestion_service.py
│   ├── test_qa_api.py
│   ├── test_qa_service.py
│   ├── test_retriever.py
│   ├── test_settings.py
│   ├── test_text_cleaner.py
│   └── test_vector_store.py
│
├── docs/
│   ├── architecture/
│   │   └── architecture.md
│   ├── API_DOCUMENTATION.md
│   └── TESTING.md
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

Runtime directories such as `data/uploads/` and `data/vector_store/` are created locally and excluded from Git.

## Installation and Setup

### Prerequisites

- Python 3.11
- pip
- Git
- OpenAI API key

### Step 1: Clone the repository

```bash
git clone https://github.com/AbhinavSunnny/Enterprise-knowledge-agent.git

cd Enterprise-knowledge-agent
```

### Step 2: Create a virtual environment

```bash
python3.11 -m venv venv
```

Activate it on macOS or Linux:

```bash
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

### Step 4: Configure environment variables

Create your local environment file:

```bash
cp .env.example .env
```

Update `.env` with your actual OpenAI API key and a private document API key.

Required configuration:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

CHUNK_SIZE=1000
CHUNK_OVERLAP=200

TOP_K=5
SIMILARITY_THRESHOLD=0.30

MAX_UPLOAD_SIZE_MB=20

DOCUMENT_API_KEY=your_secure_api_key

API_BASE_URL=http://127.0.0.1:8000