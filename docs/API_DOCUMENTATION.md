# Enterprise Knowledge Agent — API Documentation

## 1. Overview

The Enterprise Knowledge Agent provides REST APIs for document ingestion, document management, health monitoring, and Retrieval-Augmented Generation (RAG)-based question answering.

The backend is developed using FastAPI.

**Base URL:**

```text
http://127.0.0.1:8000
```

**Interactive API Documentation:**

```text
http://127.0.0.1:8000/docs
```

## 2. Authentication

All document-management and question-answering endpoints require API-key authentication.

The API key must be included in the request header.

**Header:**

```http
X-API-Key: your_document_api_key
```

The key is configured through the `DOCUMENT_API_KEY` environment variable.

The application validates the supplied key using constant-time comparison.

### Authentication Errors

| HTTP Status | Description |
|---|---|
| 401 Unauthorized | API key is missing |
| 401 Unauthorized | API key is invalid |

Example error response:

```json
{
  "detail": "Missing API key."
}
```

## 3. API Endpoints

| Method | Endpoint | Authentication | Description |
|---|---|---|---|
| GET | `/` | Not required | Root endpoint |
| GET | `/health/` | Not required | Health check |
| POST | `/documents/upload` | Required | Upload and ingest a document |
| GET | `/documents/` | Required | List indexed documents |
| GET | `/documents/{document_id}` | Required | Retrieve document details |
| DELETE | `/documents/{document_id}` | Required | Delete an indexed document |
| POST | `/qa/ask` | Required | Ask a question using RAG |

---

## 4. Health Check API

### Endpoint

```http
GET /health/
```

### Description

Checks the availability of the backend health endpoint.

### Successful Response

The exact response structure is defined by the health endpoint implementation.

---

## 5. Document Upload API

### Endpoint

```http
POST /documents/upload
```

### Description

Uploads an enterprise document and processes it through the document ingestion pipeline.

Supported document formats:

- PDF
- DOCX
- TXT
- Markdown (MD)

The maximum upload size is controlled by `MAX_UPLOAD_SIZE_MB`.

### Request Headers

```http
X-API-Key: your_document_api_key
Content-Type: multipart/form-data
```

### Request Parameters

| Parameter | Type | Required | Description |
|---|---|---|---|
| file | File | Yes | Document to upload |

### Example Using cURL

```bash
curl -X POST \
  "http://127.0.0.1:8000/documents/upload" \
  -H "X-API-Key: your_document_api_key" \
  -F "file=@sample.txt"
```

### Successful Response — New Document

HTTP Status: `201 Created`

```json
{
  "message": "Document uploaded and ingested successfully.",
  "file_size_bytes": 250,
  "document_id": "generated-document-id",
  "filename": "sample.txt",
  "document_hash": "sha256-content-hash",
  "chunks_created": 1,
  "vectors_stored": 1,
  "status": "completed",
  "duplicate": false
}
```

The document ID, hash, and counts are illustrative response values.

### Successful Response — Duplicate Document

HTTP Status: `200 OK`

```json
{
  "message": "Document already exists. Duplicate ingestion skipped.",
  "file_size_bytes": 250,
  "document_id": "existing-document-id",
  "filename": "sample.txt",
  "document_hash": "sha256-content-hash",
  "chunks_created": 0,
  "vectors_stored": 0,
  "status": "already_exists",
  "duplicate": true
}
```

Duplicate detection uses SHA-256 content hashing.

### Upload Error Responses

| HTTP Status | Description |
|---|---|
| 400 | Missing filename |
| 400 | Invalid filename |
| 400 | Unsupported file format |
| 400 | Invalid document content |
| 400 | Empty uploaded file |
| 413 | Upload exceeds maximum file size |
| 401 | Missing or invalid API key |
| 422 | Document ingestion validation failure |
| 502 | Document ingestion failure |

---

## 6. List Documents API

### Endpoint

```http
GET /documents/
```

### Description

Returns all unique documents currently indexed in the FAISS knowledge base.

The response groups chunk metadata by document ID.

### Example Request

```bash
curl -X GET \
  "http://127.0.0.1:8000/documents/" \
  -H "X-API-Key: your_document_api_key"
```

### Successful Response

HTTP Status: `200 OK`

```json
{
  "total_documents": 2,
  "documents": [
    {
      "document_id": "document-id-001",
      "filename": "employee_handbook.pdf",
      "document_hash": "sha256-hash-001",
      "chunks_count": 5
    },
    {
      "document_id": "document-id-002",
      "filename": "company_policy.txt",
      "document_hash": "sha256-hash-002",
      "chunks_count": 3
    }
  ]
}
```

The values above are illustrative.

---

## 7. Get Document Details API

### Endpoint

```http
GET /documents/{document_id}
```

### Description

Retrieves metadata and chunk information for a specific indexed document.

### Path Parameters

| Parameter | Type | Required | Description |
|---|---|---|---|
| document_id | String | Yes | Unique document identifier |

### Example Request

```bash
curl -X GET \
  "http://127.0.0.1:8000/documents/document-id-001" \
  -H "X-API-Key: your_document_api_key"
```

### Successful Response

HTTP Status: `200 OK`

```json
{
  "document_id": "document-id-001",
  "filename": "employee_handbook.pdf",
  "document_hash": "sha256-hash-001",
  "chunks_count": 2,
  "chunks": [
    {
      "chunk_id": "chunk-001",
      "page_number": 1,
      "chunk_index": 0,
      "start_index": 0
    },
    {
      "chunk_id": "chunk-002",
      "page_number": 2,
      "chunk_index": 1,
      "start_index": 1000
    }
  ]
}
```

The values are illustrative. Page numbers can be null for document formats without page-level metadata.

### Error Responses

| HTTP Status | Description |
|---|---|
| 400 | Invalid document ID |
| 401 | Missing or invalid API key |
| 404 | Document not found |
| 500 | Unable to retrieve document details |

---

## 8. Delete Document API

### Endpoint

```http
DELETE /documents/{document_id}
```

### Description

Deletes all FAISS vectors and associated metadata belonging to a specific document.

The operation also persists the updated vector database.

**Important:** The original uploaded file is retained. This endpoint removes the indexed document, not the physical uploaded file.

### Example Request

```bash
curl -X DELETE \
  "http://127.0.0.1:8000/documents/document-id-001" \
  -H "X-API-Key: your_document_api_key"
```

### Successful Response

HTTP Status: `200 OK`

```json
{
  "message": "Document deleted successfully.",
  "document_id": "document-id-001",
  "filename": "employee_handbook.pdf",
  "deleted_chunks": 2,
  "status": "deleted"
}
```

### Error Responses

| HTTP Status | Description |
|---|---|
| 400 | Invalid document ID |
| 401 | Missing or invalid API key |
| 404 | Document not found |
| 500 | Unable to delete document |

---

## 9. Question Answering API

### Endpoint

```http
POST /qa/ask
```

### Description

Answers natural-language questions using the Retrieval-Augmented Generation pipeline.

The service retrieves relevant document chunks, evaluates their similarity, and generates an answer using the configured OpenAI chat model.

The response contains source information for traceability.

### Request Headers

```http
X-API-Key: your_document_api_key
Content-Type: application/json
```

### Request Body

```json
{
  "question": "How many annual leave days are employees entitled to?"
}
```

### Request Validation

| Field | Type | Required | Validation |
|---|---|---|---|
| question | String | Yes | Minimum 1 character |
| question | String | Yes | Maximum 2000 characters |

Leading and trailing whitespace is removed before validation.

### Example Request

```bash
curl -X POST \
  "http://127.0.0.1:8000/qa/ask" \
  -H "X-API-Key: your_document_api_key" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How many annual leave days are employees entitled to?"
  }'
```

### Successful Response — Answer Found

HTTP Status: `200 OK`

```json
{
  "question": "How many annual leave days are employees entitled to?",
  "answer":