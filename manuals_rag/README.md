# Manuals RAG

Production-oriented document ingestion, retrieval, and grounded answering for technical manuals and related engineering documents.

## Stack

- FastAPI API gateway and admin/query APIs
- Postgres control plane
- Qdrant retrieval plane
- MinIO object storage
- Redis queueing and coordination
- Docling-first parsing with a PyMuPDF fallback for local bootstrap
- Custom normalization and hierarchical chunking
- Qwen3.5-backed structured metadata extraction with Pydantic validation and page-aware evidence grounding
- Hybrid dense+sparse retrieval with reranking
- Baseline deterministic query workflow plus bounded LangGraph and LlamaIndex multi-hop retrieval
- Static web UI served from a dedicated UI container

## Quick start

1. Copy `.env.example` to `.env`.
2. Install Python dependencies with `/home/john/Desktop/Programming/Document_Pipeline/.venv/bin/python -m pip install -r manuals_rag/requirements.txt`.
3. Start the stack with `docker compose -f manuals_rag/infra/compose/docker-compose.yml up -d --build`.
4. Run bootstrap with `manuals_rag/scripts/bootstrap/bootstrap_local.sh`.

## Recursive SharePoint-folder ingestion

Run the SharePoint/OneDrive client on the host that has access to the remote
folder, then point the importer at its locally synced or mounted directory.
The importer walks every subfolder, preserves each PDF's relative path as its
source filename, and reports unsupported files instead of silently ignoring
them:

```bash
python3 manuals_rag/scripts/ingest/ingest_sharepoint_folder.py \
  '/path/to/Team PROVIS - Employee Documents/Manuals, Setup Guides, Brochures' \
  --corpus-id manuals_internal_service_docs
```

Use `--dry-run` first to inspect the recursive file list. The current parser
supports PDFs; non-PDF files are reported under `skipped_non_pdf` until a
corresponding parser is added.

## Direct SharePoint Graph delta sync

For a server-side connector, use `scripts/ingest/sharepoint_graph_sync.py`.
This is separate from the local-folder importer: it obtains an Entra
client-credentials token, resolves the configured site/library folder, reads a
Graph delta feed, downloads changed PDFs, and sends them through the existing
Manuals RAG upload/ingest API. It persists only item IDs, relative paths,
ETags/content metadata, source URLs, and the delta checkpoint; secrets are not
written to the state file.

The Entra application should have application `Sites.Selected` and a
site-scoped read grant. Set the following through protected host environment
or secret storage (see `.env.example`), then run:

```bash
export SHAREPOINT_TENANT_ID='00000000-0000-0000-0000-000000000000'
export SHAREPOINT_CLIENT_ID='00000000-0000-0000-0000-000000000000'
export SHAREPOINT_CLIENT_SECRET='(host secret storage only)'
export SHAREPOINT_SITE_HOSTNAME='netorg15164193.sharepoint.com'
export SHAREPOINT_SITE_PATH='/sites/provisusa.com'
export SHAREPOINT_FOLDER_PATH='Employee Documents/Vision Engineer Training'
export MANUALS_RAG_API_BASE='http://127.0.0.1:8600'
export MANUALS_RAG_AUTH_TOKEN='(host secret storage only)'

PYTHONPATH=manuals_rag python3 manuals_rag/scripts/ingest/sharepoint_graph_sync.py --dry-run
PYTHONPATH=manuals_rag python3 manuals_rag/scripts/ingest/sharepoint_graph_sync.py
```

Use `--dry-run` for authenticated metadata/delta verification before upload.
Later runs use the saved delta link and skip unchanged ETags. Deletions are
reconciled in connector state and reported, but the current Manuals RAG API
has no document-delete endpoint, so indexed copies are not silently removed.
A failed item prevents the delta checkpoint from advancing so the next run
retries it.

## Repo layout

This repository follows the target layout from `.AGENT.md` under [`manuals_rag`](./manuals_rag).

## Metadata extraction

Document metadata extraction is model-backed and should not be replaced with filename or text-pattern heuristics. The current local model is `qwen3.5:9b` through Ollama, configured by `OLLAMA_METADATA_MODEL`.

Saved metadata lives in Postgres in `document_metadata_extractions` and is copied into retrieval chunk metadata for filtering and ranking. Extraction covers the full document in page-aware batches and records grounded quotes, page/section provenance, scoped firmware/software applicability, and normalized identifier aliases. Existing corpora can be updated independently of parsing with `manuals_rag/scripts/maintenance/backfill_document_metadata.py --apply --all`; production deployments should follow the staged metadata MRV rollout runbook.

Operator inspection is available in Streamlit at `http://127.0.0.1:8601/Document_Metadata`. More detail is in [`docs/architecture/metadata_extraction.md`](docs/architecture/metadata_extraction.md).

## Agentic retrieval comparison

The query API accepts `retrieval_orchestrator=baseline`, `langgraph_agent`, or
`llamaindex_agent`, plus a bounded `max_retrieval_hops`. Both agent backends use
the same retrieval tools and control policy so framework comparisons measure
orchestration overhead rather than different retrieval logic. See
[`docs/architecture/agentic_retrieval.md`](docs/architecture/agentic_retrieval.md).
