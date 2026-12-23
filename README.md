# django-rag

A Django-based RAG knowledge base demo with local LLM generation, asynchronous PDF ingestion, Pinecone vector retrieval, and a template-based chat interface.

[![Screenshot of the demo interface](docs/screenshots/django-rag.png)](docs/screenshots/django-rag.png)

## Overview

This high-level sequence diagram illustrates the main interactions between components in the system:

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Django as Django Web App
    participant Redis as Redis / Celery Broker
    participant Worker as Celery Worker
    participant PyPDF as PyPDF
    participant Pinecone as Pinecone
    participant LLM as llama.cpp

    User->>Django: Upload PDF
    Django->>Django: Save document metadata and file
    Django->>Redis: Enqueue ingest_document_task
    Django-->>User: Return upload accepted / processing state

    Worker->>Redis: Consume ingest_document_task
    Worker->>PyPDF: Extract PDF text
    PyPDF-->>Worker: Page text
    Worker->>Worker: Chunk text for retrieval
    Worker->>LLM: Generate embeddings
    LLM-->>Worker: Embedding vectors
    Worker->>Pinecone: Upsert chunk vectors and metadata
    Worker->>Django: Update document status to ready

    User->>Django: Submit chat question
    Django->>LLM: Embed question
    LLM-->>Django: Query embedding
    Django->>Pinecone: Retrieve top matching chunks
    Pinecone-->>Django: Relevant context
    Django->>LLM: Send prompt with retrieved context
    LLM-->>Django: Answer from FrogNano-4B-2609-Q5_K_M
    Django-->>User: Return response with retrieved context basis
```

## What this demo does (and does not)

Everything runs locally: a llama.cpp router serves chat
(`FrogNano-4B-2609-Q5_K_M`) and embeddings (`embeddinggemma-2`) over an
OpenAI-compatible API, Pinecone runs in local mode, and there is no cloud
account, authentication, or multi-user isolation — the answer feed is shared
by design. It demonstrates PDF ingestion, chunking, vector retrieval, and
grounded answering. It does not include streaming, evaluation, or auth.

## Demo

Configure your environment variables in a `.env` file based on the provided `.env.example`.

```bash
cp .env.example .env
```

In order to test the demo, the repository includes a Docker Compose stack for PostgreSQL, Pinecone, Redis, the Django demo-app, and the Celery worker. Chat and embeddings come from an external llama.cpp router (`LLM_BASE_URL`, default `http://ml.erongo.internal:8080`); the router hot-swaps between the chat and embedding models, so the first request after a swap takes longer. Give the stack some time to settle and then head to `http://localhost:8000` to access the demo interface. You can upload PDFs, which will be processed asynchronously, and then ask questions about their content.

The default stack uses `LLM_EMBED_MODEL=embeddinggemma-2`, which produces 768-dimensional embeddings. If you switch embedding models, keep `PINECONE_DIMENSION` aligned with the model output and recreate the local index if it was already created with a different size.

```bash
docker compose up --build
```

## Troubleshooting

- **Documents stay Pending/Processing:** check the worker logs
  (`docker compose logs -f worker`). Ingestion needs the LLM router and
  Pinecone up.
- **"No indexed documents yet":** a document must reach Ready status before
  questions can be answered from it.
- **Dimension mismatch on startup:** `PINECONE_DIMENSION` must match the
  embedding model's output (768 for `embeddinggemma-2`). The local index is
  recreated automatically; a remote index is not.
- **Health check:** `GET /health/` reports the chat/embedding models and
  whether the LLM router is reachable.

## Development

```bash
uv run python manage.py test
uv run --extra dev ruff check .
```
