# Hybrid Code & Policy RAG with Citation Guard

A production-grade, zero-OpenAI **Hybrid RAG** system designed to answer questions across both **internal policy documents** and **source code** with strict grounding, deterministic citation verification, and explicit refusal handling.

Built with **FastAPI**, **ChromaDB**, **BM25**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder Reranking**, **HuggingFace Embeddings**, and **Groq (`ChatGroq`)**.

---

## Why This Project?

Standard vector-only RAG setups often fail on exact technical identifiers (such as policy IDs like `SEC-402` or function names like `verify_token`) and tend to hallucinate when the required evidence is missing.

This project solves both problems through a three-stage pipeline:

1. **Hybrid Retrieval (BM25 + ChromaDB + RRF):** Combines exact lexical matching with dense semantic search (`sentence-transformers/all-MiniLM-L6-v2`) using scale-invariant Reciprocal Rank Fusion.
2. **Cross-Encoder Reranking & Threshold Gate:** Re-scores `(query, chunk)` pairs using `cross-encoder/ms-marco-MiniLM-L-6-v2` and blocks weak/irrelevant chunks before calling the LLM.
3. **`CitationGuard` (Groq + Deterministic Verification):** Uses structured Pydantic outputs (`DraftAnswer`) with `ChatGroq` and verifies every `chunk_id`, `file_path`, `source_type`, and verbatim quote against the retrieved chunks—explicitly returning a `Refused` status if evidence is insufficient.

---

## Architecture

```text
data/raw (policies + code)
   │
   ▼
Loaders & Chunkers ──► ChromaDB (dense) + BM25 corpus (lexical)
                              │
                              ▼
                     Reciprocal Rank Fusion (RRF)
                              │
                              ▼
                 CrossEncoder Reranker (threshold gate)
                              │
                ┌─────────────┴─────────────┐
                ▼                           ▼
     Below Threshold / Refusal     CitationGuard (ChatGroq)
     (explicit refusal reason)     + chunk_id / quote verification
                                            │
                                            ▼
                                  FastAPI (/query, /ingest, /health, /ui)
```

---

## Features

* **Zero-OpenAI Stack:** Runs local HuggingFace embeddings and reranking alongside fast Groq LLM inference.
* **Strict Grounding & Refusal Logic:** Prevents hallucinations by refusing when reranker scores or quote-verification checks fail.
* **Automated Evaluation Harness:** Tracks `Recall@k`, `Citation Precision`, `Refusal Rate`, `Refusal Accuracy`, and average latency over `eval/golden_dataset.jsonl`.
* **Minimalist Query UI:** Single-file vanilla HTML/CSS console served directly at `/ui` with grounded/refused badges, verified citations, latency metrics, and a collapsible retrieval debug table.
* **CORS-Ready FastAPI Backend:** Configured with `CORSMiddleware` for local frontend development and clean REST endpoints.

---

## Evaluation Baseline

Latest baseline run (`python -m eval.run_eval --dataset eval/golden_dataset.jsonl --top-k 5`):

| Metric | Score | Notes |
| :--- | :--- | :--- |
| **Recall@5** | `0.60` | Baseline on initial sample corpus; expands as additional docs are indexed |
| **Citation Precision** | `1.00` | Every returned citation matched retrieved `chunk_id` and expected source paths |
| **Refusal Accuracy** | `0.625` | Includes false refusals from unindexed dataset files in initial sample corpus |
| **Avg Latency** | `686.44 ms` | End-to-end hybrid retrieval + reranking + Groq generation |

---

## Project Structure

```text
hybrid-code-policy-rag/
├── app/
│   ├── config.py                # Pydantic settings (.env loader)
│   ├── main.py                  # FastAPI app, CORS, /health, /ingest, /query, /ui
│   ├── schemas.py               # Request/response & DraftAnswer schemas
│   ├── generation/
│   │   └── citation_guard.py    # Groq structured output + quote/metadata checks
│   ├── ingestion/
│   │   ├── loaders.py           # Policy & code file loaders
│   │   ├── chunkers.py          # Source-aware chunking
│   │   ├── embeddings.py        # HuggingFace embeddings factory
│   │   └── indexer.py           # ChromaDB + BM25 index builder
│   └── retrieval/
│       ├── hybrid.py            # BM25 + Chroma RRF retriever
│       └── reranker.py          # Cross-Encoder reranker + threshold gate
├── data/
│   └── raw/                     # Sample policies and code files
├── eval/
│   ├── golden_dataset.jsonl     # Evaluation queries and expected labels
│   └── run_eval.py              # Automated evaluation pipeline
├── scripts/
│   ├── ingest_cli.py            # CLI to build & persist indexes
│   └── verify_retrieval.py      # Retrieval & reranking smoke test
├── ui/
│   └── index.html               # Single-file HTML/CSS query console
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone & Install Dependencies

```powershell
git clone https://github.com/abhisheknishad23/hybrid-code-policy-rag.git
cd hybrid-code-policy-rag

python -m venv lgenv
.\lgenv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment

Copy `.env.example` to `.env` and add your Groq API key:

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
GROQ_CHAT_MODEL=openai/gpt-oss-120b
EMBEDDING_PROVIDER=huggingface
HF_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RERANKER_THRESHOLD=0.15
```

### 3. Ingest Sample Data

*(First run downloads the two HuggingFace models and caches them locally.)*

```powershell
python -m scripts.ingest_cli
```

### 4. Verify Retrieval (Optional)

```powershell
python -m scripts.verify_retrieval
```

### 5. Run the API & Query UI

```powershell
uvicorn app.main:app --reload
```

* **Query UI:** `http://127.0.0.1:8000/ui`
* **Swagger Docs:** `http://127.0.0.1:8000/docs`
* **Health Check:** `http://127.0.0.1:8000/health`

### 6. Run Evaluation

```powershell
$env:HF_HUB_OFFLINE="1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING="1"
python -m eval.run_eval --dataset eval/golden_dataset.jsonl --top-k 5
```

Report is saved to `eval/results/latest_report.json`.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service metadata and available endpoints |
| `GET` | `/health` | Health check (`{"status": "ok"}`) |
| `POST` | `/ingest` | Loads `data/raw/`, chunks, and rebuilds ChromaDB + BM25 indexes |
| `POST` | `/query` | Runs hybrid retrieval, reranking, and `CitationGuard` verification |
| `GET` | `/ui` | Serves the minimalist HTML/CSS query console |

### Example `POST /query` Request

```json
{
  "query": "What is the password rotation requirement under SEC-402?",
  "source_type": "policy",
  "candidate_k": 20,
  "top_k": 5
}
```

---

