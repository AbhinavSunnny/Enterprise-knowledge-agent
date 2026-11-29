# Enterprise Knowledge Agent — System Architecture

## 1. High-Level Architecture

The Enterprise Knowledge Agent follows a modular architecture that separates frontend interaction, API handling, document ingestion, retrieval, generation, and persistent storage.

```mermaid
flowchart TB

    USER[User]

    subgraph FRONTEND["Frontend Layer"]
        UI[Streamlit Application]
    end

    subgraph API["Backend API Layer"]
        FASTAPI[FastAPI Application]
        AUTH[API Key Authentication]
        DOCAPI[Document Management API]
        QAAPI[Question Answering API]
        HEALTH[Health API]
    end

    subgraph INGESTION["Document Ingestion Layer"]
        DOCSERVICE[Document Service]
        LOADER[Document Loader]
        CLEANER[Text Cleaner]
        CHUNKER[Text Chunker]
    end

    subgraph AI["AI and Retrieval Layer"]
        EMBEDDING[OpenAI Embedding Service]
        RETRIEVER[Retriever]
        VECTOR[FAISS Vector Store]
        QASERVICE[Question Answering Service]
        GENERATION[Generation Service]
        LLM[OpenAI Chat Model]
    end

    subgraph STORAGE["Storage Layer"]
        UPLOADS[Uploaded Documents]
        FAISS[(FAISS Index)]
        METADATA[(JSON Metadata)]
    end

    USER --> UI
    UI --> FASTAPI

    FASTAPI --> AUTH
    AUTH --> DOCAPI
    AUTH --> QAAPI
    FASTAPI --> HEALTH

    DOCAPI --> UPLOADS
    DOCAPI --> DOCSERVICE

    DOCSERVICE --> LOADER
    LOADER --> CLEANER
    CLEANER --> CHUNKER
    CHUNKER --> EMBEDDING

    EMBEDDING --> VECTOR
    VECTOR --> FAISS
    VECTOR --> METADATA

    QAAPI --> QASERVICE
    QASERVICE --> RETRIEVER
    RETRIEVER --> EMBEDDING
    RETRIEVER --> VECTOR
    RETRIEVER --> GENERATION

    GENERATION --> LLM
    LLM --> GENERATION
    GENERATION --> QASERVICE

    QASERVICE --> QAAPI
    QAAPI --> UI
    UI --> USER
```

## 2. Document Ingestion Workflow

The ingestion workflow processes uploaded documents and converts their content into searchable vector representations.

Supported formats:
- PDF
- DOCX
- TXT
- Markdown

```mermaid
flowchart TD

    A[User Uploads Document]
    B[FastAPI Upload Endpoint]
    C[Validate File]
    D[Save Uploaded File]
    E[Calculate SHA-256 Hash]
    F{Duplicate Document?}

    G[Return Duplicate Response]
    H[Document Loader]
    I[Extract Document Text]
    J[Clean Extracted Text]
    K[Split Text into Chunks]
    L[Generate OpenAI Embeddings]
    M[Store Vectors in FAISS]
    N[Store Chunk Metadata]
    O[Persist Vector Database]
    P[Return Ingestion Summary]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F

    F -->|Yes| G
    F -->|No| H

    H --> I
    I --> J
    J --> K
    K --> L
    L --> M
    M --> N
    N --> O
    O --> P
```

### Ingestion responsibilities

| Component | Responsibility |
|---|---|
| FastAPI Upload Endpoint | Receives and validates uploaded files |
| Document Loader | Extracts content from supported formats |
| Text Cleaner | Normalizes and cleans extracted text |
| Text Chunker | Splits documents into manageable text chunks |
| Embedding Service | Converts chunks into numerical vectors |
| FAISS Vector Store | Stores searchable vector representations |
| Document Service | Coordinates ingestion, duplicate detection, and document management |

## 3. Question Answering Workflow

The question-answering workflow uses Retrieval-Augmented Generation (RAG) to generate responses grounded in uploaded company documents.

```mermaid
flowchart TD

    A[User Submits Question]
    B[FastAPI QA Endpoint]
    C[Validate API Key and Request]
    D[Question Answering Service]
    E[Retriever]
    F[Generate Question Embedding]
    G[Semantic Search in FAISS]
    H[Apply Similarity Threshold]
    I{Relevant Context Found?}

    J[Return Insufficient Context]
    K[Select Relevant Document Chunks]
    L[Build Grounded Prompt]
    M[OpenAI Chat Model]
    N[Validate Source References]
    O[Return Answer and Sources]
    P[Display Answer in Streamlit]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I

    I -->|No| J
    I -->|Yes| K

    K --> L
    L --> M
    M --> N
    N --> O

    J --> O
    O --> P
```

### Question-answering responsibilities

| Component | Responsibility |
|---|---|
| QA API | Accepts user questions |
| QA Service | Coordinates retrieval and generation |
| Embedding Service | Converts questions into vectors |
| Retriever | Searches for relevant document chunks |
| FAISS Vector Store | Performs similarity search |
| Generation Service | Builds grounded prompts and generates answers |
| OpenAI Chat Model | Produces natural-language responses |
| Source Validation | Checks generated source references against available context |

If relevant context is unavailable, the application returns an insufficient-context response instead of generating an unsupported answer.

## 4. Document Management Workflow

The application provides document management operations through the FastAPI backend.

```mermaid
flowchart TD

    A[User Requests Document Operation]
    B[FastAPI Document API]
    C[API Key Authentication]
    D{Requested Operation?}

    E[List Documents]
    F[Get Document Details]
    G[Delete Document]

    H[Document Service]
    I[FAISS Vector Store]
    J[JSON Metadata]
    K[Return Operation Result]

    A --> B
    B --> C
    C --> D

    D -->|List| E
    D -->|Details| F
    D -->|Delete| G

    E --> H
    F --> H
    G --> H

    H --> I
    H --> J

    I --> K
    J --> K
```

### Supported document operations

| Operation | Endpoint | Description |
|---|---|---|
| Upload | POST `/documents/upload` | Upload and ingest a document |
| List | GET `/documents/` | Retrieve indexed documents |
| Details | GET `/documents/{document_id}` | Retrieve document metadata and chunk details |
| Delete | DELETE `/documents/{document_id}` | Remove document vectors and metadata from the knowledge base |

**Deletion behavior:** Document deletion removes the associated vectors and metadata from the persistent vector store. It does not automatically remove the physical uploaded file from the uploads directory.

## 5. Architecture Components

| Layer | Components | Responsibility |
|---|---|---|
| Frontend | Streamlit | Document uploads and question interface |
| API | FastAPI | REST API endpoints |
| Authentication | API Key | Protects document and QA endpoints |
| Ingestion | Loader, Cleaner, Chunker | Document extraction and processing |
| Embedding | OpenAI Embeddings | Convert text into vector representations |
| Retrieval | Retriever | Find relevant document chunks |
| Vector Storage | FAISS | Store and search embeddings |
| Generation | OpenAI Chat Model | Generate grounded answers |
| Services | Document Service, QA Service | Coordinate application workflows |
| Persistence | FAISS Index and JSON Metadata | Maintain vectors and document information |

## 6. Design Principles

- Modular Python architecture.
- Separation of API, business logic, and data processing.
- Reusable document ingestion and retrieval services.
- Semantic search using vector embeddings.
- Grounded generation using retrieved context.
- Source references for answer traceability.
- Duplicate document detection using SHA-256 hashing.
- Persistent vector storage.
- API-key-based authentication.
- Input validation and error handling.
- Automated unit, API, and integration testing.

## 7. Technology Summary

| Category | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Backend Framework | FastAPI |
| Frontend Framework | Streamlit |
| API Server | Uvicorn |
| Embedding Model | text-embedding-3-small |
| Chat Model | gpt-4o-mini |
| Vector Database | FAISS |
| Text Splitting | LangChain Text Splitters |
| PDF Processing