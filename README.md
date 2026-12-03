<div align="center">

# Lab RAG System

**Local-First Hybrid RAG & Multi-Tool AI Agent Platform**

*Combine PDF research paper retrieval, MSSQL semantic search, Python execution, and local LLMs behind an OpenAI-compatible FastAPI backend and Open WebUI.*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-Agent-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Milvus](https://img.shields.io/badge/Milvus-Vector_DB-00A1EA)](https://milvus.io/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-000000)](https://ollama.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

</div>

---

## Overview

**Lab RAG System** is a self-hosted Retrieval-Augmented Generation (RAG) platform designed for laboratory knowledge bases. Running entirely on local infrastructure with **Ollama** and **Milvus**, it allows users to query both unstructured research papers (PDFs) and structured enterprise database records (MSSQL) through a single conversational interface—without sending private data to external cloud APIs.

### Key Capabilities

- **PDF Research Paper RAG** — Parallel PDF ingestion (`PyPDFLoader` + `RecursiveCharacterTextSplitter`) indexed into Milvus for fast semantic citation retrieval.
- **Database Semantic Search** — Extracts structured records from Microsoft SQL Server (`pyodbc`) and embeds them into a dedicated Milvus collection for natural-language lookup.
- **Multi-Tool AI Agent** — A LangChain agent orchestrates document search, SQL vector lookup, live Python calculations (`Python_REPL`), and direct LLM reasoning.
- **OpenAI-Compatible API** — Exposes `/v1/models` and `/v1/chat/completions` (supporting both standard JSON and Server-Sent Events streaming, plus `?raw=true` direct LLM bypass) for drop-in compatibility with **Open WebUI** and OpenAI SDK clients.
- **100% Local & Private** — Powered by Ollama (`llama3.1:8b` and `nomic-embed-text` by default) and standalone Milvus.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Offline / Startup Ingestion"]
        PDF["PDF Papers<br/>data/pdf/*.pdf"] --> IngestPDF["scripts/ingest_pdfs.py<br/>Parallel Split & Embed"]
        SQL["MSSQL Server<br/>Structured Tables"] --> IngestSQL["scripts/ingest_sql.py<br/>pyodbc Extract & Embed"]
        IngestPDF --> Milvus[("Milvus Vector DB<br/>pdf_collection / sql_collection")]
        IngestSQL --> Milvus
    end

    subgraph Runtime["Query & Agent Runtime"]
        User["User / Open WebUI"] --> API["FastAPI Server<br/>/v1/chat/completions · /api/chat"]
        API --> Agent["LangChain Agent<br/>src/chains/agent_chain.py"]
        Agent --> T1["LabPaperSearch"]
        Agent --> T2["MSSQLVectorSearch"]
        Agent --> T3["Python_REPL"]
        Agent --> T4["LLMAnswer"]
        T1 --> Milvus
        T2 --> Milvus
        Agent <--> Ollama["Ollama Local LLM<br/>Generation & Embeddings"]
    end
```

---

## Agent Tools

The LangChain agent (`src/chains/agent_chain.py`) dynamically selects from four tools depending on the user's query:

| Tool | Source / Engine | Purpose |
| :--- | :--- | :--- |
| `LabPaperSearch` | Milvus (`pdf_collection`) | Retrieves top-k relevant snippets from indexed lab PDF papers. |
| `MSSQLVectorSearch` | Milvus (`sql_collection`) | Performs semantic similarity search over embedded MSSQL records. |
| `Python_REPL` | Local Python runtime | Runs dynamic calculations, quick data transformations, and numeric verification. |
| `LLMAnswer` | Ollama (`OLLAMA_MODEL`) | Handles general explanations and synthesis when retrieval is not required. |

---

## Project Structure

```text
.
├── src/
│   ├── config.py                 # Environment-driven configuration (Ollama, Milvus, MSSQL)
│   ├── app/
│   │   ├── main.py               # FastAPI entrypoint & CORS setup
│   │   ├── fastapi_adapter.py    # OpenAI-compatible /v1/models & /v1/chat/completions (SSE)
│   │   └── chat_routes.py        # Legacy /api/chat endpoint
│   └── chains/
│       └── agent_chain.py        # LangChain multi-tool agent & Milvus vector engines
├── scripts/
│   ├── ingest_pdfs.py            # Parallel PDF loader, chunker & Milvus indexer
│   └── ingest_sql.py             # MSSQL table extractor & Milvus indexer
├── tests/                        # Agent, collection, lab RAG, and smoke tests
├── docker_entrypoint.sh          # Container startup script (ingestion + uvicorn)
├── requirements.txt              # Python dependencies
└── .env.example                  # Environment variable template
```

---

## Services & Ports

| Service | Container Name | Default Port Mapping | Role |
| :--- | :--- | :--- | :--- |
| **RAG API** | `lab-rag-api-alan` | `8081:1010` | FastAPI backend (OpenAI-compatible & `/api/chat`) |
| **Open WebUI** | `openwebui-alan` | `3001:8080` | Browser chat frontend |
| **Ollama** | `ollama-alan` | `11434:11434` | Local LLM & embedding inference |
| **Milvus** | `milvus-standalone-alan` | `19531:19530` | Vector similarity search engine |
| **MinIO** | `milvus-minio-alan` | `9002:9000`, `9003:9001` | Object storage backend for Milvus |
| **etcd** | `milvus-etcd-alan` | internal | Metadata storage for Milvus |

---

## Quick Start

### Prerequisites

- **Docker** & **Docker Compose** (NVIDIA Container Toolkit recommended for GPU acceleration)
- **Python 3.10+** (for local ingestion or running tests outside Docker)
- Running **Ollama** instance with your chosen chat & embedding models pulled (e.g., `llama3.1:8b`, `nomic-embed-text`)

### 1. Clone & Configure

```bash
git clone https://github.com/alanlin8901/special-happiness.git
cd special-happiness
cp .env.example .env
```

Edit `.env` to match your Ollama, Milvus, and (optional) MSSQL settings.

### 2. Add Documents & Ingest Vectors

Place research PDFs into `data/pdf/`, then run the ingestion scripts (or let `docker_entrypoint.sh` run them on container startup):

```bash
# Index PDF documents into Milvus
python scripts/ingest_pdfs.py

# Index MSSQL records into Milvus (optional)
python scripts/ingest_sql.py
```

### 3. Run the API

**With Docker Compose:**

```bash
docker compose up -d
```

**Or locally with Uvicorn:**

```bash
pip install -r requirements.txt
uvicorn src.app.main:app --host 0.0.0.0 --port 8081 --reload
```

### Access Points

- **Open WebUI**: `http://localhost:3001`
- **FastAPI Server**: `http://localhost:8081` (Swagger docs at `/docs`)
- **Milvus**: `localhost:19531`
- **MinIO Console**: `http://localhost:9003`

---

## API Usage

### Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/v1/models` | Lists available model IDs for Open WebUI / OpenAI clients. |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat endpoint (`stream: true/false`, optional `?raw=true` to bypass agent tools). |
| `POST` | `/api/chat` | Direct JSON chat endpoint routed through the LangChain agent. |

### Examples

**List available models:**

```bash
curl http://localhost:8081/v1/models
```

**Non-streaming chat completion:**

```bash
curl -X POST http://localhost:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.1:8b",
    "messages": [{"role": "user", "content": "Summarize the key findings from our lab papers."}],
    "stream": false
  }'
```

**Streaming chat completion (SSE):**

```bash
curl -N -X POST http://localhost:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.1:8b",
    "messages": [{"role": "user", "content": "Search products in the Northwind database."}],
    "stream": true
  }'
```

---

## Configuration

All runtime settings are loaded via `src/config.py` from `.env`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OLLAMA_BASE_URL` | `http://ollama-alan:11434` | Ollama server endpoint |
| `OLLAMA_MODEL` | `llama3.1:8b` | Chat / reasoning model ID |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model for Milvus indexing & queries |
| `OLLAMA_TEMPERATURE` | `0.2` | Sampling temperature |
| `MILVUS_HOST` | `milvus-standalone-alan` | Milvus host |
| `MILVUS_PORT` | `19530` | Milvus gRPC port |
| `PDF_DIRECTORY_PATH` | `data/pdf` | Directory scanned for PDF files |
| `PDF_COLLECTION_NAME` | `pdf_collection` | Milvus collection for PDF chunks |
| `SQL_COLLECTION_NAME` | `sql_collection` | Milvus collection for MSSQL embeddings |
| `MSSQL_SERVER` / `MSSQL_DATABASE` / `MSSQL_USER` / `MSSQL_PASSWORD` | — | Optional Microsoft SQL Server credentials for `scripts/ingest_sql.py` |

---

## Testing

The `tests/` directory contains standalone verification scripts for Milvus collections, agent routing, and end-to-end smoke checks:

```bash
python tests/smoke_test.py
python tests/test_collection.py
python tests/test_agent.py
python tests/test_lab.py
```

---

## Troubleshooting

<details>
<summary><strong>Models do not appear in Open WebUI</strong></summary>

- Confirm Open WebUI points to the FastAPI OpenAI adapter URL (e.g., `OPENAI_API_BASE_URL=http://lab-rag-api-alan:1010/v1`).
- Verify `curl http://localhost:8081/v1/models` returns valid JSON with your `OLLAMA_MODEL`.
- Hard-refresh the Open WebUI browser tab.

</details>

<details>
<summary><strong>PDF or SQL search returns no results</strong></summary>

- Confirm ingestion succeeded (`python scripts/ingest_pdfs.py` / `python scripts/ingest_sql.py`).
- Verify the target collections (`PDF_COLLECTION_NAME`, `SQL_COLLECTION_NAME`) exist in Milvus via `python tests/test_collection.py`.
- Ensure `OLLAMA_EMBED_MODEL` is pulled in Ollama and matches the dimension (`EMBED_DIM`) used during indexing.

</details>

<details>
<summary><strong>Useful Docker Commands</strong></summary>

```bash
# Rebuild and restart the API container
docker compose build api && docker compose up -d api

# Follow API logs
docker logs -f lab-rag-api-alan

# Inspect running containers
docker ps --format "table {{.Names}}\t{{.Ports}}\t{{.Status}}"
```

</details>

---

## License

Released under the MIT License.
