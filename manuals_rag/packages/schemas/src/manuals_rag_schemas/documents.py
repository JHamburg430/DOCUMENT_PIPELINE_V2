from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from manuals_rag_schemas.enums import ChunkType, DocumentKind, NodeType, ParseProfile


class SourceDocumentCreate(BaseModel):
    tenant_id: str
    corpus_id: str
    title: str
    manufacturer: str
    product_family: str | None = None
    product_model: str | None = None
    language: str = "en"
    document_kind: DocumentKind
    source_filename: str
    mime_type: str
    visibility_scope: str = "internal"
    permissions_tags: list[str] = Field(default_factory=list)


class LogicalNode(BaseModel):
    id: str
    document_version_id: str
    node_type: NodeType
    ordinal: int
    depth: int
    heading_text: str | None = None
    section_path_json: list[str] = Field(default_factory=list)
    page_from: int
    page_to: int
    # Page numbers are physical, one-based coordinates.  ``page_label`` is
    # the PDF's printed label when the source exposes one; it is deliberately
    # separate so a printed page 5-81 cannot be confused with physical page 168.
    page_label: str | None = None
    page_label_source: Literal["pdf_page_label", "physical_fallback", "unknown"] = "unknown"
    page_coordinate_system: Literal["physical_1_based"] = "physical_1_based"
    text_raw: str = ""
    text_normalized: str = ""
    table_json: dict[str, Any] | None = None
    caption_text: str | None = None
    warning_level: str | None = None
    procedure_step_number: int | None = None
    spec_name: str | None = None
    spec_value: str | None = None
    spec_unit: str | None = None
    keywords_json: list[str] = Field(default_factory=list)
    citability_score: float = 0.5
    token_count: int = 0


class RetrievalChunk(BaseModel):
    id: str
    document_version_id: str
    source_document_id: str
    logical_node_ids_json: list[str]
    chunk_type: ChunkType
    chunk_level: int
    title: str
    section_path_text: str
    page_from: int
    page_to: int
    content: str
    content_for_sparse: str
    content_for_dense: str
    content_for_rerank: str
    metadata_json: dict[str, Any]
    is_active: bool = True
    priority_score: float = 0.0


class ParseResult(BaseModel):
    profile: ParseProfile
    page_count: int
    docling_artifact: dict[str, Any]
    logical_nodes: list[LogicalNode]
    parse_warnings: list[str] = Field(default_factory=list)
    quality_score: float


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=12000)
    corpus_ids: list[str] = Field(min_length=1, max_length=16)
    filters: dict[str, list[str] | bool | str | int] = Field(default_factory=dict)
    response_mode: str = "answer_with_citations"
    retrieval_orchestrator: Literal["baseline", "langgraph_agent", "llamaindex_agent"] = "baseline"
    retrieval_policy: Literal["disabled", "shadow", "learned"] = "disabled"
    max_retrieval_hops: int = Field(default=4, ge=1, le=8)
    max_retrieval_seconds: float | None = Field(default=None, ge=5, le=300)
    include_source_assets: bool = False
    include_page_images: bool = False
    include_table_images: bool = False


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class ReactAgentRequest(BaseModel):
    query: str = Field(min_length=1, max_length=12000)
    corpus_ids: list[str] = Field(min_length=1, max_length=16)
    filters: dict[str, list[str] | bool | str | int] = Field(default_factory=dict)
    retrieval_orchestrator: Literal["langgraph_agent", "llamaindex_agent"] = "langgraph_agent"
    retrieval_policy: Literal["disabled", "shadow", "learned"] = "disabled"
    max_retrieval_hops: int = Field(default=6, ge=1, le=8)
    max_retrieval_seconds: float | None = Field(default=None, ge=5, le=300)
    max_tool_calls: int = Field(default=4, ge=1, le=6)
    session_id: str | None = Field(default=None, max_length=120)
    conversation_history: list[ConversationMessage] = Field(default_factory=list, max_length=12)
    session_memory: list[str] = Field(default_factory=list, max_length=20)


class SearchResult(BaseModel):
    chunk_id: str
    score: float
    title: str
    document_version_id: str
    source_document_id: str
    pages: list[int]
    section_path: list[str]
    content: str
    metadata: dict[str, Any]


class AnswerResponse(BaseModel):
    answer: str
    confidence: str
    used_documents: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    warnings: list[str]
    followup_questions: list[str]
    insufficient_evidence: bool
    evidence_gap: dict[str, Any] = Field(default_factory=dict)
