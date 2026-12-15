# Qwen Code harness integration

This integration makes the existing Manuals RAG API available to Qwen Code as
three read-only MCP tools. It does not add a second controller or duplicate
LangGraph/LlamaIndex logic. Manuals RAG remains responsible for corpus scope,
authorization, retrieval, evidence gates, provenance, citations, abstention,
budgets, and local Ollama model selection.

## Install and configure

From the repository root, install the optional bridge dependency in the same
environment used by Qwen Code:

```bash
python3 -m pip install -r requirements-qwen-code.txt
```

Copy `config/qwen-code.settings.example.json` into the Qwen Code project or
user settings and change `cwd` to this checkout. Qwen Code discovers MCP
servers from the `mcpServers` settings object. Keep the API token in a local
settings file or environment, not in source control.

The tools are:

- `manuals_rag_search`: source-chunk retrieval only.
- `manuals_rag_query`: grounded answer through `langgraph_agent` or
  `llamaindex_agent`.
- `manuals_rag_explain_retrieval`: applied filters and reranked evidence.

Use a corpus ID on every call. For local-only operation, keep the API pointed
at the local Manuals RAG API and configure that API's existing Ollama Qwen
models. The MCP process only forwards requests; it does not call a remote
model gateway.

## Operational boundary

The adapter exposes no document ingestion, mutation, benchmark, or arbitrary
HTTP tool. Evaluation still runs through the existing UI-visible job workflow,
with its run identity and watcher requirements. The MCP tools are therefore
appropriate for interactive Qwen Code retrieval while preserving the existing
production/evaluation paths.
