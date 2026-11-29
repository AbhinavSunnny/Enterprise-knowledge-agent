
# Enterprise Knowledge Agent — System Architecture

## 1. High-Level Architecture

```mermaid
flowchart TB

    USER[User]

    subgraph FRONTEND["Frontend Layer"]
        UI[Streamlit Application]
    end

    subgraph API["Backend API Layer"]
        FASTAPI[FastAPI Application]
        AUTH[API Key Authentication]
        DOCAPI[Document API]
        QAAPI[Question Answering API]
        HEALTH[Health API]
    end

    subgraph INGESTION["Document Ingestion Layer"]
        LOADER[Document Loader]
        CLEANER[Text Cleaner]
        CHUNKER[Text Chunker]
        DOCSERVICE[Document Service]
    end

    subgraph AI["AI and Retrieval Layer"]
        EMBEDDING[OpenAI Embedding Service]
        RETRIEVER[Retriever]
        VECTOR[FAISS Vector Store]
        GENERATION[Generation Service]
        QASERVICE[Question Answering Service]
    end

    subgraph STORAGE["Storage Layer"]
        UPLOADS[Uploaded Documents]
        FAISS[(FAISS Index)]
        METADATA[(Document Metadata)]
    end

    LLM[OpenAI Chat Model]

    USER --> UI
    UI --> FASTAPI

    FASTAPI --> AUTH
    AUTH --> DOCAPI
    AUTH --> QAAPI
    FASTAPI --> HEALTH

    DOCAPI --> DOCSERVICE
    DOCSERVICE --> UPLOADS
    DOCSERVICE --> LOADER
    LOADER --> CLEANER
    CLEANER --> CHUNKER
    CHUNKER --> EMBEDDING
    EMBEDDING --> VECTOR
    VECTOR --> FAISS
    VECTOR --> METADATA

    QAAPI --> QASERVICE
    QASERVICE --> EMBEDDING
    EMBEDDING --> RETRIEVER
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

```mermaid
flowchart TD

    A[User Uploads Document]
    B[FastAPI Upload Endpoint]
    C[Validate File]
    D[Calculate SHA-256 Hash]
    E{Duplicate Document?}

    F[Return Duplicate Response]
    G[Extract Document Text]
    H[Clean Extracted Text]
    I[Split Text into Chunks]
    J[Generate OpenAI Embeddings]
    K[Store Vectors in FAISS]
    L[Store Chunk Metadata]
    M[Persist Vector Database]
    N[Return Ingestion Summary]

    A --> B
    B --> C
    C --> D
    D --> E
    E -->|Yes| F
    E -->|No| G
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L
    L --> M
    M --> N
```

## 3. Question Answering Workflow

```mermaid
flowchart TD

    A[User Submits Question]
    B[FastAPI QA Endpoint]
    C[Validate API Key and Request]
    D[Question Answering Service]
    E[Generate Question Embedding]
    F[Semantic Search in FAISS]
    G[Apply Similarity Threshold]
    H{Relevant Context Found?}

    I[Return Insufficient Context]
    J[Select Relevant Document Chunks]
    K[Build Grounded Prompt]
    L[OpenAI Chat Model]
    M[Validate Source References]
    N[Return Answer and Sources]
    O[Display Answer in Streamlit]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H -->|No| I
    H -->|Yes| J
    J --> K
    K --> L
    L --> M
    M --> N
    I --> N
    N --> O
```

## 4. Architecture Components

| Layer | Components | Responsibility |
|---|---|---|
| Frontend | Streamlit | Document uploads and question interface |
| API | FastAPI | REST API endpoints |
| Authentication | API Key | Protects API endpoints |
| Ingestion | Loader, Cleaner, Chunker | Document processing |
| Embedding | OpenAI Embeddings | Convert text into vectors |
| Retrieval | Retriever | Find relevant document chunks |
| Vector Storage | FAISS | Store and search embeddings |
| Generation | OpenAI Chat Model | Generate grounded answers |
| Services | Document and QA Services | Coordinate application workflows |
| Persistence | FAISS and JSON Metadata | Maintain indexed documents |

## 5. Design Principles

- Modular Python architecture.
- Separation of API, business logic, and data processing.
- Reusable document ingestion and retrieval services.
- Semantic search using vector embeddings.
- Grounded generation using retrieved context.
- Source references for answer traceability.
- Duplicate document detection.
- Persistent vector storage.
- API-key-based authentication.
- Automated unit and integration testing.

## 6. Technology Summary

- Python 3.11
- FastAPI
- Streamlit
- OpenAI API
- text-embedding-3-small
- gpt-4o-mini
- FAISS
- LangChain Text Splitters
- PyMuPDF
- python-docx
- Pytest
