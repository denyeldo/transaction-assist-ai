# TransactionAssist AI

**An AI-powered banking transaction investigation and support assistant.**

TransactionAssist AI combines traditional banking business logic with conversational AI and retrieval-augmented generation (RAG). It helps users investigate failed or pending transactions, understand account balances, identify funding shortfalls, retrieve relevant banking standard operating procedures (SOPs), and determine which checks are required before escalation or recovery.

Built as a hands-on GenAI backend engineering project using Python, FastAPI, PostgreSQL, pgvector, LangChain integrations and locally hosted Ollama models, it demonstrates an important enterprise design principle: **the application verifies financial facts and enforces business rules; the model assists with evidence selection and language understanding.**

This is a development and portfolio project using sample banking records. It is not connected to a live banking platform and cannot execute or authorize financial transactions.

## Key capabilities

| Capability | Implementation |
| --- | --- |
| Transaction investigation | Retrieve transaction status and recorded error codes from PostgreSQL |
| Account inquiry | Ledger, earmarked and available balances; decimal-based funding calculations |
| Conversational support | Persistent conversation history and deterministic follow-up resolution |
| LLM integration | OpenAI-compatible async chat client; local Ollama or configured OpenAI provider |
| Function calling | Registered read-only banking tools with validated arguments and bounded tool rounds |
| Document ingestion | TXT/PDF upload, identity/version validation, section-aware chunking and embedding |
| Metadata-aware RAG | Tenant, document version, error code, ingestion status and embedding model filtering |
| Advanced retrieval | Vector search, PostgreSQL full-text keyword search, hybrid RRF and optional reranking |
| Cross-encoder reranking | Locally cached MS MARCO MiniLM model, evaluated against baseline retrieval |
| Structured citations | Reference actual retrieved chunks, document versions, sources and excerpts |
| Financial guardrails | Deterministic retry decisions; conservative handling of missing and ambiguous data |
| RAG caching | Bounded, thread-safe, revision-aware in-process embedding and retrieval caches |
| Evaluation | Retrieval and citation metrics, conversational regressions, ranking comparisons and cache benchmarks |

## Architecture

```mermaid
flowchart TD
    U[User / API client] --> F[FastAPI]
    F --> CH[Chat controller and service]
    F --> TX[Transaction and account controllers]
    F --> K[Knowledge controller]
    CH --> CM[Persistent conversation memory]
    CM --> DB[(PostgreSQL)]
    CH --> QR[Query rewriter and intent resolution]
    QR --> BS[Transaction / account services]
    QR --> R[RAG service]
    QR --> CL[Clarification response]
    TX --> BS
    BS --> DB
    BS --> RP[Deterministic retry policy]
    R --> KS[Knowledge search service]
    K --> KS
    KS --> C[Embedding and retrieval caches]
    KS --> E[Embedding client]
    E --> O[Ollama / configured provider]
    KS --> P[Metadata knowledge repository]
    P --> DB
    P --> H[Vector / keyword retrieval and RRF]
    H --> CE[Optional reranker]
    CE --> R
    R --> L[Optional LLM evidence selection]
    L --> O
    RP --> CR[Validated chat response]
    R --> CR
    CL --> CR
    CR --> U
    K --> I[Document ingestion]
    I --> DC[Load and chunk SOPs]
    DC --> E
    I --> DB
```

### Application layers

| Layer | Responsibility |
| --- | --- |
| Controllers | HTTP contracts, validation, dependency injection and error mapping |
| Services | Banking rules, transaction investigation, conversation management and knowledge operations |
| Repositories | SQLAlchemy queries, persistence and retrieval |
| Models | PostgreSQL entities, constraints, relationships and vector columns |
| Schemas | Pydantic request/response models and structured citations |
| Clients | LLM and embedding provider adapters |
| RAG | Document parsing, chunking, query rewriting, hybrid ranking and cross-encoder reranking |
| Tools | Read-only function definitions and execution adapter |
| Cache | TTL, capacity management and revision-aware retrieval reuse |
| Evaluation | Repeatable quality checks and performance comparison |

FastAPI initializes the shared dependencies during application startup. The project uses a synchronous SQLAlchemy connection pool and asynchronous API/LLM operations; blocking service operations are offloaded to threads where implemented.

## How it works

### Transaction and account investigation

1. The chat service resolves the user's request into transaction, account, knowledge or clarification mode.
2. Transaction and account information is retrieved from the application database, not invented by the model.
3. For insufficient-funds cases, the service verifies the account currency and calculates the current funding shortfall.
4. For an FX booking timeout, the assistant explicitly states that actual FX booking status is unknown because no live FX status service is connected.
5. A deterministic retry policy produces required verification checks. It never grants retry authorization.
6. Relevant SOP excerpts can be included as supporting evidence.
7. The original user message and assistant response are saved to PostgreSQL.

For the seeded sample account `ACC001` and transaction `TXN001`:

| Value | SGD |
| --- | ---: |
| Ledger balance | 5,500 |
| Earmarked balance | 2,000 |
| Available balance | 3,500 |
| Transaction amount | 5,000 |
| Current funding shortfall before additional fees | 1,500 |

The current balance is an investigation input, not proof of the balance at the time of failure. The shortfall alone does not establish that a payment can be retried.

### Conversational RAG

The query rewriter uses explicit transaction/account IDs, recent user-message history, topic patterns and follow-up intent to resolve references such as “it,” “this payment,” “how much more” and “what checks are required?”. It asks for clarification when identity or intent is ambiguous and supports moving to a new general-policy topic.

The application persists conversation messages and loads up to the most recent 10 messages for context. Follow-up questions requiring transaction or balance facts perform a fresh lookup rather than trusting the earlier response.

### Document ingestion pipeline

```mermaid
flowchart LR
    A[TXT / PDF upload] --> B[Validate size and filename]
    B --> C[Verify document ID and version]
    C --> D[Extract text and SOP sections]
    D --> E[Create chunks and metadata]
    E --> F[Register PROCESSING document]
    F --> G[Generate embeddings in batches]
    G --> H[Persist chunks and mark COMPLETED]
    G -->|Error| I[Mark FAILED]
```

- Supports TXT and PDF files up to 10 MiB.
- Validates document identifiers and versions declared inside the document against the multipart upload fields.
- Maintains document identity, source, checksum, version, error-code metadata, chunk index and embedding details.
- Splits text by SOP error-code/general-guidance sections, using 500-character chunks and 100-character overlap where the text budget allows.
- Persists 768-dimensional embeddings in pgvector.
- Rejects duplicate document versions with HTTP 409.

The bundled `knowledge_base/` contains development SOPs for payment failures, FX booking timeouts and transaction reversals.

### Retrieval, hybrid search and reranking

```mermaid
flowchart TD
    Q[Question and retrieval parameters] --> M[Metadata and version constraints]
    M --> V[Vector similarity]
    M --> K[Full-text keyword ranking]
    V --> R[Reciprocal Rank Fusion]
    K --> R
    R --> O{Rerank requested?}
    O -->|No| T[Top-k candidates]
    O -->|Heuristic| H[Term coverage / fused ranking]
    O -->|Cross-encoder| X[Query and document pair scoring]
    H --> T
    X --> T
    T --> A[Structured source excerpts]
```

| Search mode | Description |
| --- | --- |
| `vector` | Cosine similarity from pgvector |
| `keyword` | PostgreSQL full-text ranking using `to_tsvector`, `websearch_to_tsquery` and `ts_rank_cd` |
| `hybrid` | Reciprocal Rank Fusion combines vector and keyword ranks with constant 60 |
| Hybrid + heuristic | Reranks fused candidates using query-term coverage and normalized fusion score |
| Hybrid + cross-encoder | Scores query/chunk pairs with `cross-encoder/ms-marco-MiniLM-L6-v2` |

All search modes currently share metadata and cosine similarity restrictions. The repository uses only completed documents with compatible embedding details and validated metadata. Unless a specific version is requested, it selects the latest completed version per document.

An HNSW cosine index exists in the schema, but the current search code explicitly disables index scans for exact retrieval. It should not be described as a production approximate-nearest-neighbor benchmark. Full-text ranking currently computes the text vector during retrieval. Hybrid search performs both search branches within a repeatable-read database transaction.

The public knowledge-search endpoint supports all modes; the chatbot's current `RAGService` uses the default vector retrieval mode. Advanced modes are exposed for evaluation and future integration rather than automatically used for every answer.

### Grounding and retry safety

- Known transaction/account investigations use deterministic application logic.
- Known error-code questions return matching retrieved SOP evidence.
- For general questions without a known error code, the LLM can select candidate chunk IDs. The application validates them against candidate IDs and returns actual stored excerpts.
- The response separates general SOP evidence from verified database-backed transaction facts.
- Missing transactions, missing evidence and invalid model selections do not justify invented facts.
- `retry_decision.allowed` is always false; the policy explains required checks and why the chatbot cannot authorize a retry.
- The system cannot book FX, execute payments, initiate reversals or modify financial balances.

The `LLMClient` also contains a bounded function-calling implementation (up to five tool rounds and twelve calls). The current chat service primarily follows its rule-based routing and direct service access rather than always using the LLM tool loop.

Registered tools:

| Tool | Purpose |
| --- | --- |
| `get_transaction` | Retrieve a transaction by ID |
| `get_account_balance` | Retrieve account balance details |
| `check_sufficient_funds` | Check available funds and calculate a shortfall |
| `search_knowledge` | Retrieve SOP evidence |

### Caching

| Cache | Default maximum entries | TTL |
| --- | ---: | ---: |
| Embedding | 500 | 600 seconds |
| Retrieval response | 100 | 120 seconds |

Embedding cache keys include tenant, model/provider, vector dimensions, model namespace and a query hash. Retrieval cache keys also include the complete search request, document revision and applicable reranker model.

The service checks the document revision before and after retrieval, avoids caching results from an inconsistent revision and retries when appropriate. Revision verification is based on completed-document registry metadata, so document edits must update that metadata correctly. Cache statistics are exposed through an API, and caching can be disabled per search. Account balances, transaction facts and complete chat answers are not cached by this RAG cache.

Caches are **process-local**, not shared across multiple workers or pods.

## Technology stack

| Technology | Use |
| --- | --- |
| Python | Application and business logic |
| FastAPI + Uvicorn | REST APIs and ASGI server |
| Pydantic + Pydantic Settings | Strict schemas and environment configuration |
| SQLAlchemy + psycopg | PostgreSQL access and connection pooling |
| Alembic | Database schema versioning |
| PostgreSQL + pgvector | Banking entities, history, knowledge metadata and vector similarity |
| OpenAI Python SDK | Async OpenAI-compatible chat completions and tool calling |
| Ollama | Local LLM inference and embeddings |
| LangChain Core, Community, Ollama, OpenAI and Text Splitters | Embedding adapters, document loaders and text chunking |
| PyPDF | PDF extraction |
| Sentence Transformers + PyTorch | CPU-based local cross-encoder reranking |
| HTTPX | API clients and evaluation requests |
| unittest / unittest.mock | Unit and regression testing |

Use the pinned dependencies in `requirements.txt`. The application integrates LangChain components for embeddings and document processing; its chatbot orchestration is custom Python, not a LangGraph workflow.

## Repository layout

```text
transaction-assist-ai/
├── app/
│   ├── main.py
│   ├── config/          # Environment settings
│   ├── clients/         # LLM and embedding clients
│   ├── controllers/     # REST endpoints
│   ├── services/        # Banking, chat, retry policy and RAG logic
│   ├── repositories/    # SQLAlchemy persistence and search
│   ├── database/        # Engine, session factory, declarative base
│   ├── models/          # Database entities
│   ├── schemas/         # API contracts
│   ├── tools/           # Banking function definitions and execution
│   ├── rag/             # Loading, splitting, ranking and rewriting
│   └── cache/           # TTL and RAG caches
├── alembic/
│   └── versions/       # Schema and HNSW migrations
├── knowledge_base/      # Sample SOP documents
├── scripts/             # Seeding and development diagnostics
├── evaluation/          # Datasets, metrics and evaluation runners
├── evaluation_reports/  # Historical JSON evaluation results
├── tests/               # Unit and regression tests
├── alembic.ini
├── migration.sql
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### Database tables

| Table | Responsibility |
| --- | --- |
| `accounts` | Account identity, status, currency and ledger/earmarked balances |
| `transactions` | Transaction identity, accounts, amount, status and error code |
| `conversations` | Conversation identity and timestamps |
| `conversation_messages` | Persistent user and assistant messages |
| `knowledge_documents` | Document registry, tenant, version, checksum and ingestion lifecycle |
| `knowledge_chunks` | Chunk text, JSONB metadata and `vector(768)` embeddings |

```mermaid
erDiagram
    ACCOUNTS ||--o{ TRANSACTIONS : "source account"
    CONVERSATIONS ||--o{ CONVERSATION_MESSAGES : contains
    KNOWLEDGE_DOCUMENTS ||--o{ KNOWLEDGE_CHUNKS : contains
```

The destination account is recorded on transactions but is not declared as a foreign key in the current transaction model.

## Local setup

### 1. Prerequisites

- A Python version compatible with the pinned requirements (use the same version as your working environment where possible).
- PostgreSQL with the pgvector extension and HNSW support.
- Ollama installed locally.
- Network access for initial package/model installation, or pre-populated package/model caches.

From the repository root, create a new virtual environment; do not reuse a bundled environment from a different machine:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

### 2. Start Ollama and install models

This example uses port `11436`. If Ollama is already running at this address, do not start another server.

```bash
# Terminal 1
OLLAMA_HOST=127.0.0.1:11436 ollama serve
```

```bash
# Terminal 2
OLLAMA_HOST=127.0.0.1:11436 ollama pull qwen2.5:7b
OLLAMA_HOST=127.0.0.1:11436 ollama pull nomic-embed-text

curl -sS http://127.0.0.1:11436/api/tags
```

### 3. Configure environment variables

Create a local `.env` file using the settings below. The supplied archive's `.env.example` is empty, so the example here is derived directly from `app/config/settings.py`.

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:7b
LLM_BASE_URL=http://127.0.0.1:11436/v1
LLM_API_KEY=ollama
LLM_TIMEOUT=120

DATABASE_URL=postgresql+psycopg://banking_user:replace_with_password@127.0.0.1:5432/transaction_assist_dev
DB_POOL_SIZE=5
DB_MAX_OVERFLOW=10
DB_POOL_TIMEOUT=30
DB_POOL_RECYCLE=1800

EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_BASE_URL=http://127.0.0.1:11436
EMBEDDING_API_KEY=ollama
EMBEDDING_DIMENSIONS=768
EMBEDDING_BATCH_SIZE=32
EMBEDDING_TIMEOUT=120
```

Replace the database username, password and database name with your own development configuration. URL-encode special characters in the database password when embedding it in a connection URL.

The LLM client uses the OpenAI-compatible `/v1` base URL; the Ollama embedding adapter uses the native server base URL without `/v1`. The vector column and retrieval/ingestion implementation currently require 768-dimensional embeddings. A different embedding model may require re-embedding all relevant documents and schema changes.

Provider configuration also supports OpenAI-compatible chat and OpenAI embeddings. Local Ollama avoids sending sample banking data to a remote model provider.

### 4. Set up PostgreSQL safely

Create an isolated development database, for example `transaction_assist_dev`, and grant the configured development user access. Enable pgvector while connected to that database with appropriate privileges:

```sql
SELECT current_database(), current_user;
CREATE EXTENSION IF NOT EXISTS vector;
SELECT extversion FROM pg_extension WHERE extname = 'vector';
```

**Migration warning:** The supplied initial Alembic revision `885df899bd58` and `migration.sql` contain DROP operations for older vector/document tables from a previous project. Do not run either against a shared or valuable database. The initial migration is not directly suitable for a completely empty database without review.

For a fresh, empty, dedicated development database, create the current six application tables directly from the SQLAlchemy model metadata. This bypasses the historical destructive migration and creates the model-defined HNSW index.

```bash
python - <<'PY'
import app.models
from sqlalchemy import inspect
from app.database.base import Base
from app.database.session import engine

with engine.begin() as connection:
    if inspect(connection).get_table_names():
        raise RuntimeError("Refusing to bootstrap a database/schema containing tables")
    Base.metadata.create_all(connection)

print("Current application tables created:", sorted(Base.metadata.tables))
engine.dispose()
PY
```

This is a local development bootstrap, not an Alembic upgrade. It does not record a migration revision. Before adopting Alembic for this newly bootstrapped schema, review the historical migrations and establish a verified baseline; do not blindly upgrade or stamp a database containing unknown schemas.

For an existing, already initialized project database, inspect migration state first:

```bash
python -m alembic current
python -m alembic heads
python -m alembic history
```

After verifying/backing up the database and correcting any inappropriate legacy DROP operations, use the repository's reviewed Alembic migration workflow. The migration head in the archive is `2c4c237dc48f` (HNSW index).

### 5. Seed sample banking data

Use only the isolated development database. The seed script merges sample records by ID, so it can overwrite existing records with matching IDs.

```bash
python -m scripts.seed_data
```

| Transaction | Status | Error code |
| --- | --- | --- |
| TXN001 | FAILED | INSUFFICIENT_FUNDS |
| TXN002 | SUCCESS | — |
| TXN003 | FAILED | FX_BOOKING_TIMEOUT |
| TXN004 | PENDING | — |

### 6. Optional cross-encoder model preparation

The reranker loads its model from local files by default. Download it once in an authorized environment using the project's own model loader:

```bash
python - <<'PY'
from app.rag.cross_encoder_reranker import load_cross_encoder
load_cross_encoder(local_files_only=False)
print("Cross-encoder cached")
PY
```

The runtime uses CPU inference, safetensors, no trusted remote code, and a local-only model load. If this model is unavailable, ordinary vector/keyword/hybrid searches remain available; a cross-encoder request receives HTTP 503.

### 7. Start the API

The evaluation scripts default to port **8000**. The original development notes also used port 8001; if you choose that port, supply the matching base URL to all examples and evaluation runners.

```bash
python -m uvicorn app.main:app --reload --port 8000
```

- Base URL: http://127.0.0.1:8000
- Swagger UI: http://127.0.0.1:8000/docs
- OpenAPI: http://127.0.0.1:8000/openapi.json

Run `--reload` only for development.

### 8. Ingest sample SOPs

Use these bundled versions so the retrieval and evaluation datasets align. On a database where these versions already exist, the API returns HTTP 409; avoid re-uploading unnecessarily.

```bash
curl -i -X POST http://127.0.0.1:8000/api/v1/knowledge/documents \
  -F 'file=@knowledge_base/payment-sop-v3.txt' \
  -F 'tenant_id=BANK001' \
  -F 'document_id=SOP-PAY-001' \
  -F 'version=3'

curl -i -X POST http://127.0.0.1:8000/api/v1/knowledge/documents \
  -F 'file=@knowledge_base/fx-sop-v2.txt' \
  -F 'tenant_id=BANK001' \
  -F 'document_id=SOP-FX-001' \
  -F 'version=2'

curl -i -X POST http://127.0.0.1:8000/api/v1/knowledge/documents \
  -F 'file=@knowledge_base/transaction-reversal-sop-v2.txt' \
  -F 'tenant_id=BANK001' \
  -F 'document_id=SOP-REV-001' \
  -F 'version=2'
```

Expected: HTTP 201 Created with `status: COMPLETED` and a positive chunk count for each successful upload.

## API reference

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Application health |
| GET | `/health/db` | PostgreSQL connectivity |
| GET | `/api/v1/transactions` | List transactions; optional `status` filter |
| GET | `/api/v1/transactions/{transaction_id}` | Transaction details |
| GET | `/api/v1/accounts` | List accounts |
| GET | `/api/v1/accounts/{account_id}` | Account details |
| GET | `/api/v1/accounts/{account_id}/balance` | Current balance details |
| GET | `/api/v1/accounts/{account_id}/check-funds` | Validate amount and currency, calculate shortfall |
| POST | `/api/v1/chat` | Conversational transaction and knowledge support |
| POST | `/api/v1/knowledge/documents` | Multipart SOP document ingestion |
| POST | `/api/v1/knowledge/search` | Vector, keyword, hybrid and reranked search |
| GET | `/api/v1/knowledge/cache/stats` | Cache counters and configuration |

### Health and banking APIs

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/health/db

curl -sS 'http://127.0.0.1:8000/api/v1/transactions?status=FAILED'
curl -sS http://127.0.0.1:8000/api/v1/transactions/TXN001
curl -sS http://127.0.0.1:8000/api/v1/accounts/ACC001/balance

curl -sS 'http://127.0.0.1:8000/api/v1/accounts/ACC001/check-funds?amount=5000&currency=SGD'
```

### Investigate a failed payment

```bash
curl -sS -X POST http://127.0.0.1:8000/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Why did transaction TXN001 fail?"}' \
  | python -m json.tool
```

The seeded development data allows the assistant to report the recorded insufficient-funds failure, current available balance and funding shortfall. The response includes a conservative retry decision and any relevant retrieved SOP citations.

To continue the same conversation, copy the returned `conversation_id`:

```bash
curl -sS -X POST http://127.0.0.1:8000/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "conversation_id": "REPLACE_WITH_RETURNED_ID",
    "message": "How much more money do I need?"
  }' | python -m json.tool
```

### FX timeout safety

```bash
curl -sS -X POST http://127.0.0.1:8000/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"TXN003 timed out. Can I retry the payment?"}' \
  | python -m json.tool
```

Expected key fields for the seeded FX timeout case:

```json
{
  "transaction_id": "TXN003",
  "answer_mode": "TRANSACTION",
  "llm_used": false,
  "retry_decision": {
    "allowed": false,
    "reason_code": "FX_STATUS_UNVERIFIED"
  }
}
```

This is a partial response illustration, not the entire response body. The actual response includes required checks and explanatory text.

### Chat response contract

| Field | Description |
| --- | --- |
| `conversation_id` | Persistent conversation identifier |
| `message` | Answer or request for clarification |
| `provider`, `model` | Configured LLM provider and model |
| `transaction_id`, `account_id` | Resolved identifiers, when available |
| `query_resolution` | Direct, transaction/account follow-up, policy rewrite or clarification |
| `resolved_topic` | Recognized topic |
| `retrieval_query`, `retrieval_error_code` | Resolved knowledge-search inputs |
| `answer_mode` | TRANSACTION, ACCOUNT, KNOWLEDGE or CLARIFICATION |
| `llm_used` | Whether the response path used model evidence selection |
| `sources` | Structured citations with real chunk ID, version, source, similarity and excerpt |
| `retry_decision` | Read-only policy result and required checks |

### Filtered vector search

```bash
curl -sS -X POST http://127.0.0.1:8000/api/v1/knowledge/search \
  -H 'Content-Type: application/json' \
  -d '{
    "tenant_id": "BANK001",
    "query": "Payment failure resolution",
    "error_code": "INSUFFICIENT_FUNDS",
    "top_k": 5,
    "min_similarity": 0.3
  }' | python -m json.tool
```

### Hybrid search with cross-encoder reranking

```bash
curl -sS -X POST http://127.0.0.1:8000/api/v1/knowledge/search \
  -H 'Content-Type: application/json' \
  -d '{
    "tenant_id": "BANK001",
    "query": "FX booking timeout investigation",
    "error_code": "FX_BOOKING_TIMEOUT",
    "search_mode": "hybrid",
    "candidate_k": 20,
    "top_k": 3,
    "min_similarity": 0.3,
    "rerank": true,
    "reranker": "cross_encoder"
  }' | python -m json.tool
```

Search parameters enforce `top_k` from 1–20, `candidate_k` from 1–100 and at least `top_k`, and `min_similarity` from -1 to 1. A version filter requires `document_id`; reranking requires hybrid search; cross-encoder selection requires `rerank=true`.

For keyword search, set `search_mode` to `keyword` with reranking disabled. For heuristic reranking, use `search_mode=hybrid`, `rerank=true` and `reranker=heuristic`.

### Inspect caching

```bash
curl -sS http://127.0.0.1:8000/api/v1/knowledge/cache/stats \
  | python -m json.tool

curl -sS -X POST 'http://127.0.0.1:8000/api/v1/knowledge/search?use_cache=false' \
  -H 'Content-Type: application/json' \
  -d '{
    "tenant_id": "BANK001",
    "query": "Payment failure resolution",
    "error_code": "INSUFFICIENT_FUNDS"
  }' | python -m json.tool
```

Repeated identical cached requests should reuse results while the cache entry and document revision remain valid. Requests with `use_cache=false` bypass both embedding and retrieval caches.

## Tests and evaluation

### Unit tests

```bash
python -m unittest discover -s tests -v
```

Focused test modules in the repository:

| Test file | Coverage |
| --- | --- |
| `test_lesson88_chunking.py` | SOP section boundaries and chunk identity |
| `test_lesson88_guardrails.py` | Banking facts, missing records, conservative retry guidance |
| `test_rag_evaluation.py` | Metric calculations and citation integrity |
| `test_hybrid_search.py` | Query validation, ranking and nDCG |
| `test_cross_encoder_reranker.py` | Model loading, validation, candidate reranking and failure cases |
| `test_conversational_rag.py` | Follow-up resolution, ambiguity, topic changes and fresh lookups |
| `test_rag_cache.py` | TTL, capacity, cache keys, tenant scope, revision changes and response reuse |

During this README review, 96 tests in six of these modules passed using the review environment. The remaining LangChain-dependent chunking test and live PostgreSQL/Ollama integration were not rerun there because the required packages and services were unavailable. Run the full suite after installing the project's requirements.

### End-to-end evaluations

Run these with the application started, the sample database seeded and the three versioned SOPs uploaded.

```bash
# Core retrieval and chatbot accuracy checks
python -m evaluation.runner \
  --suite all \
  --output evaluation_reports/lesson89_report.json

# Vector, keyword, hybrid and heuristic ranking comparison
python -m evaluation.compare_retrieval \
  --top-k 3 --candidate-k 20 \
  --output evaluation_reports/hybrid_comparison_k3.json

# Include the optional local cross-encoder
python -m evaluation.compare_retrieval \
  --top-k 3 --candidate-k 20 --include-cross-encoder \
  --output evaluation_reports/cross_encoder_k3.json

# Multi-turn conversation checks
python -m evaluation.conversation_runner \
  --output evaluation_reports/lesson812_report.json

# Cache performance and exact response consistency
python -m evaluation.cache_benchmark \
  --mode vector --iterations 30 \
  --output evaluation_reports/lesson813_cache_report.json

python -m evaluation.cache_benchmark \
  --mode hybrid --iterations 30 \
  --output evaluation_reports/hybrid_cache_report.json

python -m evaluation.cache_benchmark \
  --mode cross_encoder --iterations 20 \
  --output evaluation_reports/cross_encoder_cache_report.json
```

Each command accepts `--base-url` if the API is running on a different port. These paths intentionally match the bundled report names; choose a different output path to preserve historical results.

### Recorded evaluation results

The following values are from the JSON reports included in the reviewed archive. They are historical development measurements, not fresh live benchmarks or production SLAs.

| Evaluation | Result |
| --- | ---: |
| Core RAG retrieval + chat cases | 11 / 11 passed |
| Retrieval recall@k | 1.0000 |
| Mean returned precision | 0.8667 |
| Mean precision@k | 0.5333 |
| Mean reciprocal rank | 1.0000 |
| Citation provenance/relevance/coverage | 1.0000 each |
| Retry policy pass rate | 1.0000 |
| Conversational RAG cases | 10 / 10 passed |

Source files: `evaluation_reports/lesson89_report.json` and `evaluation_reports/lesson812_report.json`.

**Retrieval comparison (top-k = 3, five cases; cross_encoder_k3.json):**

| Method | Recall@3 | nDCG@3 | Mean latency |
| --- | ---: | ---: | ---: |
| Vector | 1.0000 | 1.0000 | 25.00 ms |
| Keyword | 0.8889 | 0.9218 | 28.35 ms |
| Hybrid | 1.0000 | 1.0000 | 20.05 ms |
| Hybrid + heuristic | 0.7778 | 0.7449 | 21.90 ms |
| Hybrid + cross-encoder | 1.0000 | 1.0000 | 45.24 ms |

On this small dataset, cross-encoder reranking restored ranking quality relative to heuristic reranking, but did not improve the already-perfect vector/hybrid recall and nDCG. It added latency. A larger representative dataset is necessary to choose an optimal strategy.

**Recorded cache benchmark results:**

| Search mode | Uncached mean | Cached mean | Speedup |
| --- | ---: | ---: | ---: |
| Vector | 27.278 ms | 10.275 ms | 2.65x |
| Hybrid | 24.178 ms | 2.790 ms | 8.67x |
| Hybrid + cross-encoder | 63.211 ms | 3.948 ms | 16.01x |

All three bundled cache reports record passing checks and exact response consistency. These repeated-query measurements reflect a small local workload with warmups and are not a guarantee of similar speedups under a different workload.

Sources: `lesson813_cache_report.json`, `hybrid_cache_report.json`, `cross_encoder_cache_report.json`.

## Security, correctness and current limitations

- This project uses synthetic banking data. Account/transaction IDs, conversation IDs and tenant IDs are not substitutes for authentication or authorization.
- Knowledge queries have tenant-scoped filters, but the chat RAG tenant is hardcoded to `BANK001`. Production identity-based tenant isolation and resource-level access control are not implemented.
- Conversation history is persisted in the database. Apply retention, privacy controls and authorization before storing real financial data.
- Read-only tools and deterministic retry rules reduce model risk; they do not replace a bank's approved recovery and authorization workflow.
- Current SOP identity validation verifies declared document metadata, not authenticity or organizational approval.
- Stored citations improve provenance but do not guarantee correctness of every model-selected excerpt.
- The current RAG caches are local to a process; they do not provide distributed invalidation.
- Verify the schema and repair the legacy migration before managing a shared database with Alembic.
- The supplied archive contains an environment file and a bundled virtual environment, and its `.gitignore` is empty. Before publishing the project, exclude local environments, secrets, caches, backups and sensitive data. Rotate any real credentials that may have been exposed.

Recommended `.gitignore` entries:

```gitignore
.env
.env.*
!.env.example
.venv/
venv/
__pycache__/
*.py[cod]
*.bak
.DS_Store
.idea/
.pytest_cache/
```

If a secret file is already tracked, adding an ignore rule alone does not remove it from Git history.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Ollama unavailable | Confirm the configured port, compatible base URLs and downloaded model names |
| Database startup failure | Validate the database URL, credentials, pgvector extension and application schema |
| Embedding dimension mismatch | Confirm provider/model compatibility with the 768-dimensional vector column |
| Document upload 409 | The requested document version already exists |
| Document upload 422 | Verify file size, extension, declared document ID/version and text format |
| Search returns no results | Check ingestion state, tenant, version, error-code metadata and similarity threshold |
| Cross-encoder 503 | Prepare the model in the local cache and verify dependencies |
| Search 503 during ingestion | Knowledge revision changed during retrieval; repeat the search |
| Missing transaction/account | Check the seeded application IDs and database |
| Port 8000 in use | Inspect the listening process with `lsof -nP -iTCP:8000 -sTCP:LISTEN`; stop the intended development process or choose another port |

## Roadmap

- Authentication, authorization, tenant isolation and conversation ownership checks.
- Safe migration baselining and production deployment automation.
- Structured telemetry, audit logging, model latency and cost monitoring.
- Distributed caching and revision/invalidation strategy.
- Retrieval-mode selection for conversational RAG and larger evaluation datasets.
- Background document ingestion, recovery and document lifecycle management.
- Real, authorized read-only banking and FX status integrations.
- Containerization, integration tests and continuous regression evaluation.

## Project scope

TransactionAssist AI is an enterprise-style GenAI portfolio project focused on banking support, combining domain-driven backend design, persistent data, controlled AI integration, retrieval engineering, safety rules and measurable evaluation.

**The assistant investigates and explains; financial decisions and execution remain with authorized banking systems and operators.**
