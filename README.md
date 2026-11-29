# Enterprise Knowledge Agent

An AI-powered Enterprise Knowledge Agent that enables employees to search internal documents and receive context-aware, grounded answers using Retrieval-Augmented Generation (RAG).

The application supports document ingestion, text extraction, chunking, embedding generation, semantic retrieval, and LLM-based answer generation with source references.

## 1. Project Overview

Enterprise Knowledge Agent is a document question-answering application designed to help users retrieve information from organizational documents.

Users can upload documents, ask natural-language questions, and receive answers generated using relevant document content.

The application uses a RAG architecture to improve answer relevance and reduce unsupported responses.

### Key Features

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

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Backend Framework | FastAPI |
| Frontend | Streamlit |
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

## 3. System Architecture

The application follows a modular architecture.

### Document Ingestion Pipeline

1. The user uploads a document through the Streamlit interface.
2. FastAPI receives and validates the uploaded file.
3. The document loader extracts its text.
4. The text cleaner normalizes the extracted content.
5. The chunker divides the content into smaller text segments.
6. The embedding service generates vector embeddings using OpenAI.
7. FAISS stores the embeddings along with document metadata.
8. The vector database is persisted locally.

### Question Answering Pipeline

1. The user submits a natural-language question.
2. FastAPI validates the request and authentication.
3. The embedding service converts the question into a vector.
4. The retriever searches FAISS for relevant document chunks.
5. Similarity scores are evaluated against the configured threshold.
6. Relevant chunks are passed to the generation service.
7. The OpenAI language model generates an answer using the retrieved context.
8. The application validates source references and returns the answer with source information.

If sufficient supporting context is unavailable, the application returns an insufficient-context response instead of generating an unsupported answer.

## 4. Project Structure

```text
enterprise-knowledge-agent/
│
├── backend/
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
│       └── main.py
│
├── frontend/
│   └── app.py
│
├── tests/
│   ├── sample_documents/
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
├── data/
│   ├── uploads/
│   └── vector_store/
│
├── docs/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 5. Installation and Setup

### Prerequisites

- Python 3.11
- pip
- Git
- OpenAI API key

### Step 1: Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd enterprise-knowledge-agent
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
```

Never commit your actual `.env` file or API credentials.

## 6. Running the Application

### Start the FastAPI backend

From the project root:

```bash
python -m uvicorn backend.app.main:app --reload
```

Backend URL:

http://127.0.0.1:8000

Swagger API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health/

### Start the Streamlit frontend

Open another terminal, activate the virtual environment, and run:

```bash
python -m streamlit run frontend/app.py
```

The Streamlit application will be available at the local URL displayed in your terminal, normally:

http://localhost:8501

## 7. API Endpoints

The application exposes the following main endpoints.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Root endpoint |
| GET | `/health/` | Health check |
| POST | `/documents/upload` | Upload and ingest a document |
| GET | `/documents/` | List indexed documents |
| GET | `/documents/{document_id}` | Retrieve document details |
| DELETE | `/documents/{document_id}` | Delete an indexed document |
| POST | `/qa/ask` | Ask a question using RAG |

Protected endpoints require the `X-API-Key` request header.

### Example: Ask a Question

Request:

```http
POST /qa/ask
X-API-Key: your_document_api_key
Content-Type: application/json
```

Request body:

```json
{
  "question": "How many annual leave days are employees entitled to?"
}
```

The response includes the generated answer, source information, similarity scores, and processing status.

## 8. Document Management

The application supports document lifecycle management.

- Duplicate detection using SHA-256 hashes.
- Document listing with chunk counts.
- Retrieval of document metadata.
- Deletion of document vectors and metadata.
- Persistent FAISS storage.

Deleting an indexed document removes its vectors and metadata from the vector database. The original uploaded file is not automatically deleted.

## 9. Testing

The project includes unit tests, API tests, service tests, and a real FAISS integration test.

Run the complete test suite:

```bash
python -m pytest -q
```

Run tests with detailed output:

```bash
python -m pytest -v
```

Run the FAISS document-management integration test:

```bash
python -m pytest tests/test_document_management_integration.py -v
```

### Validation Scenarios

- Successful document ingestion.
- Unsupported and invalid document handling.
- Duplicate document detection.
- Document listing and retrieval.
- Document deletion.
- Successful question answering.
- Questions with insufficient document context.
- Similarity-based retrieval.
- Irrelevant question handling.
- API authentication.
- Vector database persistence and reload.

### Test Results

The backend test suite has successfully completed with:

**130 tests passed.**

## 10. Security and Configuration

- API credentials are loaded through environment variables.
- `.env` is excluded from Git.
- `.env.example` provides a safe configuration template.
- API endpoints use API-key authentication.
- Uploaded documents and local vector database files are excluded from Git.
- Document upload size is configurable.

## 11. Future Enhancements

Potential future improvements include:

- Support for additional document formats.
- Advanced hybrid retrieval using keyword and semantic search.
- Reranking for improved retrieval relevance