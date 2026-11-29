# Enterprise Knowledge Agent — Testing Documentation

## 1. Overview

This document describes the testing strategy, test organization, execution commands, and validation results for the Enterprise Knowledge Agent.

The backend is tested using Pytest and HTTPX.

The testing approach includes:

- Unit testing
- API testing
- Service testing
- Integration testing
- Positive scenarios
- Negative scenarios
- Input validation
- Error handling
- FAISS persistence and document lifecycle validation

## 2. Testing Frameworks

| Tool | Purpose |
|---|---|
| Pytest | Test execution and assertions |
| HTTPX | HTTP client testing |
| FastAPI TestClient | API endpoint testing |
| unittest.mock | Mocking external dependencies |
| FAISS | Real vector database integration testing |

## 3. Test Directory Structure

```text
tests/
│
├── sample_documents/
│   ├── sample.md
│   └── sample.txt
│
├── test_auth.py
├── test_chunker.py
├── test_document_loader.py
├── test_document_management_integration.py
├── test_documents_api.py
├── test_embedding_service.py
├── test_generation_service.py
├── test_health_api.py
├── test_ingestion_service.py
├── test_qa_api.py
├── test_qa_service.py
├── test_retriever.py
├── test_settings.py
├── test_text_cleaner.py
└── test_vector_store.py
```

## 4. Unit Testing

Individual application components are tested independently.

### 4.1 Authentication Testing

File: `test_auth.py`

Validates API-key authentication behavior, including missing and invalid credentials.

### 4.2 Document Loader Testing

File: `test_document_loader.py`

Tests document loading and extraction behavior for supported formats, including invalid and unsupported input handling.

### 4.3 Text Cleaning Testing

File: `test_text_cleaner.py`

Validates text normalization and cleaning operations.

### 4.4 Chunking Testing

File: `test_chunker.py`

Tests document splitting, chunk metadata, and chunk generation behavior.

### 4.5 Embedding Service Testing

File: `test_embedding_service.py`

Tests embedding service behavior, input validation, and embedding response handling.

### 4.6 Vector Store Testing

File: `test_vector_store.py`

Tests FAISS vector storage, similarity search, metadata handling, persistence, loading, and deletion behavior.

### 4.7 Retrieval Testing

File: `test_retriever.py`

Tests retrieval behavior, similarity thresholds, and relevant context selection.

### 4.8 Generation Testing

File: `test_generation_service.py`

Tests grounded generation behavior, source references, and insufficient-context handling.

### 4.9 Service Testing

Files:

- `test_ingestion_service.py`
- `test_qa_service.py`

Tests document ingestion, document management, and question-answering service behavior.

## 5. API Testing

The API layer is tested using FastAPI TestClient and HTTPX.

### Test Files

- `test_health_api.py`
- `test_documents_api.py`
- `test_qa_api.py`

### API Scenarios

| Scenario | Expected Behavior |
|---|---|
| Health endpoint request | Successful health response |
| Document upload | Document is accepted and processed |
| Duplicate upload | Duplicate ingestion is skipped |
| Invalid file format | Request is rejected |
| Empty upload | Request is rejected |
| Oversized upload | HTTP 413 response |
| List documents | Indexed documents are returned |
| Get existing document | Document details are returned |
| Get missing document | HTTP 404 response |
| Delete existing document | Document vectors and metadata are deleted |
| Delete missing document | HTTP 404 response |
| Missing API key | HTTP 401 response |
| Invalid API key | HTTP 401 response |
| Valid question | Question-answering response is returned |
| Invalid question | Request validation or error response is returned |

## 6. Integration Testing

File: `test_document_management_integration.py`

The integration test validates document management using a real FAISS vector database rather than a mocked vector store.

### Integration Workflow

1. Create a temporary FAISS storage directory.
2. Initialize a real FAISS vector store.
3. Add document chunks and synthetic embeddings.
4. Persist the FAISS index and metadata.
5. List indexed documents.
6. Retrieve document details.
7. Perform similarity search.
8. Verify document hash lookup.
9. Delete the document.
10. Confirm vectors and metadata are removed.
11. Reload the vector database from disk.
12. Confirm the deleted document remains absent.

### Integration Test Validation

| Test Area | Expected Result |
|---|---|
| Vector insertion | Two vectors stored |
| Document listing | One document returned |
| Document details | Two chunks returned |
| Similarity search | Relevant chunk retrieved |
| Hash lookup | Existing document identified |
| Document deletion | Two vectors removed |
| Metadata deletion | Metadata becomes empty |
| Persistence | Index and metadata saved |
| Reload | Deleted document does not reappear |
| Post-deletion search | No results returned |

The integration test uses temporary storage and synthetic embeddings. It does not modify the application's actual vector database or require an OpenAI API call.

## 7. RAG Validation Scenarios

The question-answering workflow has also been exercised through the running application.

| Scenario | Expected Behavior | Observed Result |
|---|---|---|
| Question with available information | Correct grounded answer with source | Passed |
| Question with unavailable information | Insufficient-context response | Passed |
| Similar wording question | Relevant context retrieved | Passed |
| Irrelevant question | No unsupported answer | Passed |

These scenarios validate retrieval relevance and the application's ability to abstain when supporting context is unavailable.

## 8. Running the Tests

Activate the virtual environment:

```bash
source venv/bin/activate
```

Run the complete test suite:

```bash
python -m pytest -q
```

Run with detailed output:

```bash
python -m pytest -v
```

Run a specific test file:

```bash
python -m pytest tests/test_vector_store.py -v
```

Run the FAISS integration test:

```bash
python -m pytest tests/test_document_management_integration.py -v
```

## 9. Test Results

The latest complete backend test execution completed successfully.

**Total tests passed: 130**

| Test Category | Result |
|---|---|
| Unit tests | Passed |
| API tests | Passed |
| Service tests | Passed |
| FAISS integration test | Passed |
| Complete backend suite | 130 passed |

The complete suite was executed using:

```bash
python -m pytest -q
```

## 10. Testing Best Practices

- Use temporary directories for persistence tests.
- Avoid modifying production vector-store data during tests.
- Mock external services where appropriate.
- Use synthetic embeddings for isolated FAISS integration tests.
- Validate both successful and unsuccessful scenarios.
- Verify API authentication behavior.
- Test invalid inputs and error handling.
- Re-run the complete test suite after code changes.

## 11. Conclusion

The Enterprise Knowledge Agent backend has been validated through unit tests, API tests, service tests, RAG behavior checks, and real FAISS integration testing.

The latest complete automated test run reported 130 passing tests.

This testing strategy helps verify the reliability of document ingestion, retrieval, grounded answer generation, document management, API authentication, and vector database persistence.