const API_BASE = "/api";
const DEFAULT_CORPUS = "manuals_vendor_keyence";
const AGENT_WORKBENCH_CORPUS = "rag_canary_ljs8000_docling_20261022_v2";
const STORAGE_KEY = "manuals-rag-last-eval-result";
const ASSET_VERSION = "20261106-evaluation-consolidated-001";
// The free Community Studio is the hosted deepset Studio service.
const HAYSTACK_STUDIO_URL = "https://studio.deepset.ai/";
const EVALUATION_REALTIME_FIXTURE = "/fixtures/evaluation-realtime.json";
const MATRIX_GENERATION_DEFAULTS_KEY = "manuals-rag-matrix-generation-defaults";
const AGENT_EVAL_SELECTIONS_KEY = "manuals-rag-agent-evaluation-selections-v2";
const AGENT_CHAT_SETTINGS_KEY = "manuals-rag-agent-chat-settings-v1";
const AGENT_CHAT_GENERATION_SETTINGS_KEY = "manuals-rag-agent-generation-settings-v1";
const AGENT_CHAT_SPLIT_KEY = "manuals-rag-agent-chat-splits-v1";
const AGENT_WORKBENCH_WIDTH_KEY = "manuals-rag-agent-workbench-width-v1";
const AGENT_DIAGNOSTICS_SPLIT_KEY = "manuals-rag-agent-diagnostics-split-v1";
const GLOBAL_CORPUS_SCOPE_KEY = "manuals-rag-global-corpus-scope-v1";
const MATRIX_GENERATION_DEFAULT_NUM_CTX = "4096";
const MATRIX_GENERATION_LEGACY_DEFAULT_NUM_CTX = new Set(["32768"]);
const MATRIX_GENERATION_DEFAULT_PROMPT = "Generate realistic engineer, technician, sales, support, or manager questions that are specific to the supplied source content. First use the document context to identify the product/device, parent article, feature area, and source-backed answer. Prefer concrete procedures, specs, limits, warnings, settings, table row subjects, units, symptoms, and user-visible product anchors when the source supports them. Optimize for useful retrieval questions, not exhaustive coverage of every parseable cell. Avoid vague questions, filename/document artifacts, and questions about storage format, display precision, parser coordinates, or internal representation unless clearly user-facing. If the source window cannot support a specific non-duplicative user-style question, return NONE.";
const MATRIX_GENERATION_LEGACY_DEFAULT_PROMPTS = new Set([
  "Generate realistic engineer, technician, sales, support, or manager questions that are specific to the supplied source content. First use the document context to identify the product/device, parent article, feature area, and source-backed answer. Prefer concrete procedures, specs, limits, warnings, settings, table row subjects, units, symptoms, and user-visible product anchors when the source supports them. Avoid vague questions that could match many places or nothing, and avoid filename/document artifacts. If the source window cannot support a specific non-duplicative user-style question, return NONE.",
  "Generate realistic engineer, technician, sales, support, or manager questions that are specific to the supplied source content. Avoid vague prompts that could match many places or nothing. Prefer concrete models, symptoms, procedures, specs, limits, warnings, table row subjects, and user-visible product anchors when the source supports them. If the source window cannot support a specific user-style question, return NONE.",
]);
const FETCH_RETRY_DELAYS_MS = [1000, 3000, 7000];
// Matrix snapshots can take longer while an answer-mode run is persisting its
// evidence, but they remain bounded. A 30-second budget prevents a normal
// refresh from being mistaken for a broken connection and retried in a storm.
const FETCH_REQUEST_TIMEOUT_MS = 30000;
const CODEX_ACTION_REQUESTS = new Set();
const MATRIX_JOB_POLL_MS = 2000;
const QUESTION_MATRIX_REFRESH_MS = 5000;
const OVERVIEW_POLL_MS = 5000;
const INFERENCE_ROUTING_POLL_MS = 1200;
const AGENT_CHAT_LIVE_POLL_MS = 2000;
const LOCAL_GET_MAX_CONCURRENCY = 8;
const AGENT_CHAT_START_TIMEOUT_MS = 30000;
const INGESTION_FALLBACK_POLL_MS = 1000;
const INGESTION_DISCOVERY_POLL_MS = 5000;
const PIPELINE_COMPONENTS = [
  { id: "ingestion_admission", label: "Ingestion & admission", runMode: "full", stageKeys: [], icon: "01" },
  { id: "metadata_scope", label: "Metadata & scope", runMode: "column", runColumn: "metadata", stageKeys: ["metadata"], icon: "02" },
  { id: "query_understanding", label: "Query understanding", runMode: "column", runColumn: "query_classify", stageKeys: ["query_classify", "filters"], icon: "03" },
  { id: "candidate_retrieval", label: "Candidate retrieval", runMode: "column", runColumn: "retrieval", stageKeys: ["dense", "sparse", "special", "fuse", "retrieval"], icon: "04" },
  { id: "rerank_evidence", label: "Rerank & evidence", runMode: "column", runColumn: "rerank", stageKeys: ["rerank", "assemble", "relevance"], icon: "05" },
  { id: "answer_grounding", label: "Answer grounding", runMode: "column", runColumn: "answer", stageKeys: ["answer_docs", "citations", "terms", "answer"], icon: "06" },
];
const PIPELINE_AGENT_CATEGORIES = [
  {
    id: "agent_structure",
    label: "Agent structure",
    description: "Planner/tool selection, hop sequencing, dependencies, and bounded controller behavior.",
    layers: ["tool_selection", "hop_dependencies"],
  },
  {
    id: "agent_context",
    label: "Context compaction",
    description: "Document retention, compact evidence context, and latency/token budget behavior.",
    layers: ["document_retention", "latency_token_cost"],
  },
  {
    id: "agent_memory",
    label: "Memory and continuity",
    description: "Whether useful scope and evidence state survive controller steps without leaking unsupported facts.",
    layers: ["hop_dependencies", "document_retention"],
  },
  {
    id: "agent_evidence",
    label: "Evidence controller",
    description: "Candidate recall, evidence sufficiency, citation binding, and document retention before synthesis.",
    layers: ["candidate_recall", "evidence_sufficiency", "document_retention"],
  },
  {
    id: "agent_grounding",
    label: "Grounded answer",
    description: "Final answer grounding, required evidence, and answer-level acceptance behavior.",
    layers: ["grounded_answer", "evidence_sufficiency"],
  },
];
const AGENT_REPAIR_FEEDBACK_OPTIONS = [
  { id: "wrong_answer", label: "Answer is incorrect" },
  { id: "incomplete_answer", label: "Answer is incomplete" },
  { id: "wrong_document_or_scope", label: "Wrong document or product scope" },
  { id: "missing_relevant_evidence", label: "Relevant evidence was missed" },
  { id: "wrong_citation_or_page", label: "Citation or page is wrong" },
  { id: "question_should_clarify", label: "The agent should have asked for clarification" },
  { id: "model_misunderstood_question", label: "The agent misunderstood the question" },
  { id: "other", label: "Other" },
];

const localGetQueue = [];
const localGetInFlight = new Map();
const activeReadControllers = new Set();
let localGetActive = 0;
let pageLifecycle = "active";
let recoveryInFlight = null;

let currentHaystackPipelinePayload = null;
let haystackPipelineControlsReady = false;

const state = {
  documents: [],
  latestRun: null,
  activeRun: null,
  currentEval: null,
  selectedEvalIndex: 0,
  selectedMatrixIndex: 0,
  selectedMatrixKey: null,
  questionMatrix: null,
  matrixJob: null,
  matrixJobTimer: null,
  questionMatrixRefreshTimer: null,
  questionMatrixLoadPromise: null,
  questionMatrixLoadVersion: 0,
  externalEvalTimer: null,
  researchMatrixTimer: null,
  matrixSort: { key: "number", direction: "asc" },
  matrixFilters: { text: "", run: "", type: "", anyStatus: "", stages: {} },
  matrixVisibleColumns: null,
  matrixVisibleColumnsCustomized: false,
  matrixScoredStageKeys: new Set(),
  running: false,
  runDebug: null,
  runDebugTimer: null,
  ingestionTimer: null,
  ingestion: {
    payload: null,
    selectedDocumentIds: new Set(),
    selectedRunId: null,
    selectedStepKey: null,
    followProgress: false,
  },
  agentLab: {
    runs: {},
    job: null,
    policyShadow: null,
    timer: null,
  },
  agentChat: {
    turns: [],
    selectedTurnId: null,
    job: null,
    policyShadow: null,
    timer: null,
    livePollTimer: null,
    traceTimer: null,
    sessionId: null,
    memoryCount: 0,
    repairRequests: {},
    evaluationQuestions: [],
    evaluationDataset: "",
    questionMatrixPayload: null,
    questionBankCollapsed: false,
  },
  agentMatrix: {
    payload: null,
    job: null,
    timer: null,
    replayVersion: 0,
    selectedCaseId: null,
  },
  policyLearning: {
    payload: null,
    job: null,
    timer: null,
  },
  pipelineSuite: {
    payload: null,
    timer: null,
    jobTimer: null,
    reconcileTimer: null,
    watchedJobId: "",
    job: null,
    inFlight: null,
    inFlightCorpusId: "",
    inFlightQuestionSelection: "",
    questionSelection: "all",
    scopeVersion: 0,
    runRequested: false,
    runJobId: "",
  },
  realtimeStreams: {},
  evalRuntime: null,
  productionReadiness: null,
  csrfToken: "",
  sessionExpiresAt: 0,
  sessionExpiryTimer: null,
  authenticated: true,
  applicationStarted: false,
  selectedCorpus: "",
  corpusOptions: [],
};

const MATRIX_STAGES = [
  {
    key: "query_classify",
    label: "Classify",
    description: "Pass when query classification completed in the debug trace; blank when no scored debug run has reached it.",
  },
  {
    key: "filters",
    label: "Filters",
    description: "Pass when metadata/search filters were built; blank when the run has not reached filter construction.",
  },
  {
    key: "dense",
    label: "Dense",
    description: "YES when the expected page or chunk evidence is present in the dense sample window. DOC_ONLY means only the manual matched and counts as fail.",
  },
  {
    key: "sparse",
    label: "Sparse",
    description: "YES when the expected page or chunk evidence is present in the sparse sample window. DOC_ONLY means only the manual matched and counts as fail.",
  },
  {
    key: "special",
    label: "Special",
    description: "YES when the expected page or chunk evidence is present in specialized/table search. DOC_ONLY means only the manual matched and counts as fail.",
  },
  {
    key: "fuse",
    label: "Fuse",
    description: "YES when fusion still contains the expected page or chunk evidence. DOC_ONLY means only the manual matched and counts as fail.",
  },
  {
    key: "rerank",
    label: "Rerank",
    description: "YES when reranking still contains the expected page or chunk evidence; it does not mean merely the correct manual survived.",
  },
  {
    key: "assemble",
    label: "Context",
    description: "YES when final context contains the expected page or chunk evidence; DOC_ONLY means the answer context is still too broad and counts as fail.",
  },
  {
    key: "metadata",
    label: "Doc Select",
    description: "Pass when metadata document selection ranked the expected manual in the scored top window. This is a routing diagnostic, not retrieval success by itself.",
  },
  {
    key: "retrieval",
    label: "Retrieval",
    description: "PASS only when final context retained the expected page or chunk evidence. The correct manual alone is DOC_ONLY upstream and FAIL here.",
  },
  {
    key: "relevance",
    label: "Relevance",
    description: "Pass when answer-input relevance judging completed after retrieval passed; blank when blocked or not scored.",
  },
  {
    key: "summaries",
    label: "Summaries",
    description: "Pass when evidence summaries completed after retrieval passed; blank when blocked or not scored.",
  },
  {
    key: "generation",
    label: "Generate",
    description: "Pass when answer generation completed after retrieval passed; blank when blocked or not scored.",
  },
  {
    key: "answer_docs",
    label: "Answer Docs",
    description: "Pass when the final answer used or cited every expected document; fail when an expected document is missing from the answer evidence/citations.",
  },
  {
    key: "citations",
    label: "Citations",
    description: "Pass when returned citation quote spans are supported by cited chunks; fail when a quote is unsupported or missing evidence.",
  },
  {
    key: "terms",
    label: "Terms",
    description: "Pass when the answer includes required source-backed terms/actions or model-judged required information; fail when required information is missing.",
  },
  {
    key: "answer",
    label: "Answer",
    description: "Pass when all answer scoring checks pass; fail when any answer-level failure reason remains.",
  },
];

function readSelectedCorpus() {
  try {
    return String(localStorage.getItem(GLOBAL_CORPUS_SCOPE_KEY) || "").trim();
  } catch (_) {
    return "";
  }
}

function selectedCorpusId() {
  return String(state.selectedCorpus || readSelectedCorpus() || AGENT_WORKBENCH_CORPUS).trim();
}

function corpusScopedPath(path) {
  const separator = path.includes("?") ? "&" : "?";
  return `${path}${separator}corpus_id=${encodeURIComponent(selectedCorpusId())}`;
}

function persistSelectedCorpus(corpusId) {
  const value = String(corpusId || "").trim();
  if (!value) return;
  state.selectedCorpus = value;
  try { localStorage.setItem(GLOBAL_CORPUS_SCOPE_KEY, value); } catch (_) { /* best effort */ }
}

function applySelectedCorpusToControls(corpusId = selectedCorpusId()) {
  const value = String(corpusId || "").trim();
  if (!value) return;
  state.selectedCorpus = value;
  [
    "agent-chat-corpus",
    "agent-corpus",
    "agent-matrix-corpus",
    "eval-corpus",
    "query-corpus",
    "ingestion-corpus",
  ].forEach((id) => {
    const node = $(id);
    if (node) node.value = value;
  });
  const selector = $("global-corpus-selector");
  if (selector && [...selector.options].some((option) => option.value === value)) selector.value = value;
  const note = $("global-corpus-scope-note");
  if (note) note.textContent = `All views and new runs are scoped to ${value}.`;
  renderAgentQuestionDrawerStatus();
}

async function loadCorpusScope() {
  const selector = $("global-corpus-selector");
  if (!selector) return;
  const discovered = new Map();
  const add = (corpusId, label = corpusId, count = null) => {
    const id = String(corpusId || "").trim();
    if (!id || discovered.has(id)) return;
    discovered.set(id, { id, label: String(label || id), count });
  };
  add(AGENT_WORKBENCH_CORPUS, `${AGENT_WORKBENCH_CORPUS} · current Workbench`, null);
  add(DEFAULT_CORPUS, `${DEFAULT_CORPUS} · shared question bank`, null);
  try {
    const documents = await apiJson("/debug/documents?limit=200");
    (Array.isArray(documents) ? documents : []).forEach((document) => {
      add(document.corpus_id, document.corpus_id, null);
    });
  } catch (_) {
    // Keep the known local scopes available when the upstream API is briefly unavailable.
  }
  const options = [...discovered.values()].sort((left, right) => left.id.localeCompare(right.id));
  state.corpusOptions = options;
  const saved = readSelectedCorpus();
  const selected = options.some((option) => option.id === saved)
    ? saved
    : options.some((option) => option.id === AGENT_WORKBENCH_CORPUS) ? AGENT_WORKBENCH_CORPUS : options[0]?.id;
  selector.innerHTML = options.length
    ? options.map((option) => `<option value="${escapeHtml(option.id)}">${escapeHtml(option.label)}</option>`).join("")
    : '<option value="">No corpus available</option>';
  if (selected) {
    persistSelectedCorpus(selected);
    applySelectedCorpusToControls(selected);
  }
}

async function changeGlobalCorpus(corpusId) {
  const value = String(corpusId || "").trim();
  if (!value || value === selectedCorpusId()) return;
  persistSelectedCorpus(value);
  applySelectedCorpusToControls(value);
  state.pipelineSuite.scopeVersion += 1;
  closeRunEventStream("pipeline-component-suite");
  state.pipelineSuite.watchedJobId = "";
  if (state.pipelineSuite.timer) clearTimeout(state.pipelineSuite.timer);
  if (state.pipelineSuite.jobTimer) clearTimeout(state.pipelineSuite.jobTimer);
  if (state.pipelineSuite.reconcileTimer) clearTimeout(state.pipelineSuite.reconcileTimer);
  state.pipelineSuite.timer = null;
  state.pipelineSuite.jobTimer = null;
  state.pipelineSuite.reconcileTimer = null;
  state.pipelineSuite.payload = null;
  state.pipelineSuite.job = null;
  state.pipelineSuite.questionSelection = "all";
  state.pipelineSuite.inFlightQuestionSelection = "";
  state.pipelineSuite.runRequested = false;
  state.pipelineSuite.runJobId = "";
  // Changing scope invalidates the selected response and question bank view;
  // it never starts a run or reuses a result from another corpus.
  state.agentChat.selectedTurnId = null;
  state.agentChat.evaluationQuestions = [];
  state.questionMatrix = null;
  const loads = [
    loadPipelineComponentSuite({ showActivity: true, label: "Loading selected corpus evaluation…" }),
    loadAgentChatQuestionPresets(),
    loadDocuments(),
  ];
  if (document.querySelector(".tab.active")?.dataset.tab === "ingestion") loads.push(loadIngestionStatus());
  await Promise.allSettled(loads);
}

function setupGlobalCorpusScope() {
  const selector = $("global-corpus-selector");
  if (!selector || selector.dataset.bound) return;
  selector.dataset.bound = "true";
  selector.addEventListener("change", () => changeGlobalCorpus(selector.value).catch((error) => {
    const note = $("global-corpus-scope-note");
    if (note) note.textContent = `Corpus scope refresh failed: ${error.message}`;
  }));
  applySelectedCorpusToControls(readSelectedCorpus() || AGENT_WORKBENCH_CORPUS);
}

const MATRIX_COLUMN_HINTS = {
  number: "Question number within the loaded matrix.",
  question: "Generated eval question and source dataset/run. The text is formed from source-backed chunks, not written by the answer agent.",
  generation_review: "Live question-generation reviewer status. Accepted questions pass, rejected questions fail, and generated candidates remain blank until review completes.",
  type: "Single means one evidence target; multi-step means several evidence targets; multi-doc means expected evidence spans more than one source document.",
};

const MATRIX_BASE_COLUMNS = [
  { key: "number", label: "#", description: MATRIX_COLUMN_HINTS.number },
  { key: "question", label: "Question", description: MATRIX_COLUMN_HINTS.question },
  { key: "generation_review", label: "Review", description: MATRIX_COLUMN_HINTS.generation_review },
  { key: "type", label: "Type", description: MATRIX_COLUMN_HINTS.type },
  { key: "dataset", label: "Dataset", description: "Question-bank dataset or analysis file that supplied this row." },
  { key: "run", label: "Run", description: "Latest saved run id, or the active live matrix job id while this row is being evaluated." },
];

const MATRIX_DEFAULT_VISIBLE_COLUMNS = Object.fromEntries(
  [...MATRIX_BASE_COLUMNS.map((column) => column.key), ...MATRIX_STAGES.map((stage) => stage.key)].map((key) => [key, true]),
);

function $(id) {
  return document.getElementById(id);
}

const uiActivityTokens = new Map();

function renderUiActivity() {
  const node = $("ui-activity-indicator");
  if (!node) return;
  const labels = [...uiActivityTokens.values()];
  node.hidden = !labels.length;
  const label = node.querySelector("[data-ui-activity-label]");
  if (label) label.textContent = labels[labels.length - 1] || "Working…";
  node.setAttribute("aria-busy", labels.length ? "true" : "false");
}

function beginUiActivity(label = "Working…") {
  const token = Symbol("ui-activity");
  uiActivityTokens.set(token, String(label));
  renderUiActivity();
  return () => {
    uiActivityTokens.delete(token);
    renderUiActivity();
  };
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function shortText(value, limit = 220) {
  const text = String(value ?? "").replace(/\s+/g, " ").trim();
  return text.length > limit ? `${text.slice(0, limit - 1).trim()}...` : text;
}

function readableValue(value) {
  if (value == null) return "";
  if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  if (Array.isArray(value)) {
    return value.map((item) => readableValue(item)).filter(Boolean).join(", ");
  }
  if (typeof value === "object") {
    for (const key of ["message", "detail", "reason", "error", "label", "status", "answer_preview", "query"]) {
      if (value[key] != null) {
        const nested = readableValue(value[key]);
        if (nested) return nested;
      }
    }
    try {
      return JSON.stringify(value);
    } catch {
      return "";
    }
  }
  return String(value);
}

function splitList(value) {
  return String(value || "")
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

function readinessStatusLabel(status) {
  return ({ complete: "Completed", completed: "Completed", running: "Running", blocked: "Blocked", unavailable: "Unavailable", pending: "Pending" })[status] || "Unavailable";
}

function renderProductionReadiness(payload = state.productionReadiness) {
  if (!payload) return;
  state.productionReadiness = payload;
  const milestones = payload.milestones || [];
  const completeCount = milestones.filter((item) => item.status === "complete").length;
  const active = milestones.find((item) => item.id === payload.active_milestone_id)
    || milestones.find((item) => item.status !== "complete");
  $("production-readiness-summary").textContent = [
    `${completeCount}/${milestones.length} gates complete`,
    active ? `Now: ${active.label}` : "Ready",
    payload.observed_at ? `updated ${new Date(payload.observed_at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}` : "",
  ].filter(Boolean).join(" · ");
  $("production-readiness-timeline").innerHTML = milestones.map((milestone, index) => {
    const completed = Math.max(0, Number(milestone.completed || 0));
    const total = Math.max(1, Number(milestone.total || 1));
    const percent = Math.min(100, Math.round((completed / total) * 100));
    // Keep the status and count as separate fields.  Using the status label
    // as the count for one-item gates produced confusing output such as
    // "BlockedBlocked" and "CompletedCompleted" in the compact timeline.
    const progressText = `${completed}/${total}`;
    const statusLabel = readinessStatusLabel(milestone.status);
    return `
      <button class="readiness-step ${escapeHtml(milestone.status || "pending")}" type="button"
        data-readiness-target="${escapeHtml(milestone.target || "evaluation")}" aria-label="Step ${index + 1}: ${escapeHtml(milestone.label)}. ${escapeHtml(statusLabel)}">
        <span class="readiness-node" aria-hidden="true">${milestone.status === "complete" ? "✓" : index + 1}</span>
        <span class="readiness-copy">
          <span class="readiness-step-meta"><span>${escapeHtml(statusLabel)}</span><strong>${escapeHtml(progressText)}</strong></span>
          <strong>${escapeHtml(milestone.label)}</strong>
          <small>${escapeHtml(milestone.detail || "")}${milestone.authority ? ` · ${escapeHtml(milestone.authority)}` : ""}</small>
          <span class="readiness-progress" aria-hidden="true"><span style="width:${percent}%"></span></span>
        </span>
      </button>`;
  }).join("");
  const evidence = $("production-readiness-evidence");
  if (evidence) {
    evidence.innerHTML = (payload.evidence_reports || []).map((report) => `
      <article class="readiness-evidence-card ${escapeHtml(report.status || "unavailable")}">
        <div><strong>${escapeHtml(report.label || report.id)}</strong><span class="readiness-evidence-status">${escapeHtml(readinessStatusLabel(report.status))}</span></div>
        <div class="readiness-evidence-meta"><span>${escapeHtml(report.authority || "provisional")}</span>${report.updated_at ? `<time>${escapeHtml(report.updated_at)}</time>` : ""}</div>
        <p>${escapeHtml(report.detail || "No saved report was found.")}</p>
        ${report.evidence ? `<code>${escapeHtml(report.evidence)}</code>` : ""}
      </article>`).join("") || `<div class="empty-state">No corpus-gate reports discovered.</div>`;
  }
  const agentReleaseStatus = $("agent-chat-release-status");
  if (agentReleaseStatus) {
    const validation = milestones.find((item) => item.id === "agent-validation");
    const enablement = milestones.find((item) => item.id === "production-enable");
    const releaseGates = milestones.find((item) => item.id === "release-gates");
    const validationText = validation?.status === "complete"
      ? `Accepted ${validation.completed}/${validation.total} on LangGraph and LlamaIndex`
      : validation?.detail || "Agent validation pending";
    const runtimeEnabled = enablement?.detail?.toLowerCase().includes("enabled in the runtime");
    const enablementText = enablement?.status === "complete"
      ? "Agentic retrieval enabled"
      : runtimeEnabled
        ? "Agentic retrieval enabled, release-gated"
        : "Agentic retrieval disabled";
    const releaseText = releaseGates?.status === "complete" ? "Production gates complete" : releaseGates?.detail;
    agentReleaseStatus.textContent = [validationText, enablementText, releaseText].filter(Boolean).join(" · ");
  }
  document.querySelectorAll("[data-readiness-target]").forEach((node) => node.addEventListener("click", () => {
    const target = node.dataset.readinessTarget;
    const tabName = ["ingestion", "agent-chat"].includes(target) ? target : "evaluation";
    document.querySelector(`.tab[data-tab="${tabName}"]`)?.click();
    requestAnimationFrame(() => document.getElementById(target)?.scrollIntoView({ behavior: "smooth", block: "start" }));
  }));
}

async function loadProductionReadiness() {
  const payload = await localJson(corpusScopedPath("/local/production-readiness"));
  renderProductionReadiness(payload);
}

function updateProductionReadinessAgentProgress(job, payload = state.agentMatrix.payload) {
  const readiness = state.productionReadiness;
  if (!readiness || !job) return;
  const milestone = (readiness.milestones || []).find((item) => item.id === "agent-validation");
  if (!milestone) return;
  const completed = Number(job.completed_questions ?? job.completed ?? 0);
  const total = Number(job.limit ?? job.total ?? payload?.rows?.length ?? 200);
  milestone.completed = completed;
  milestone.total = total;
  milestone.run_id = job.artifact_run_id || job.id || milestone.run_id;
  const status = String(job.status || "pending").toLowerCase();
  if (["queued", "running"].includes(status)) {
    milestone.status = "running";
    milestone.detail = `${completed}/${total} cases complete; results remain provisional until reconciliation.`;
  } else if (status === "completed") {
    const summary = payload?.summary || {};
    const langgraphPassed = Number(summary.langgraph?.agent_matrix_passed || 0);
    const llamaindexPassed = Number(summary.llamaindex?.agent_matrix_passed || 0);
    const fullyPassed = completed === total && Math.min(langgraphPassed, llamaindexPassed) === total;
    milestone.status = fullyPassed ? "complete" : "blocked";
    milestone.detail = `Reconciled ${completed}/${total}; LangGraph ${langgraphPassed}/${total}, LlamaIndex ${llamaindexPassed}/${total}.`;
  } else if (["failed", "cancelled", "canceled", "stopped"].includes(status)) {
    milestone.status = "blocked";
    milestone.detail = `Latest full-matrix run stopped with status ${status} at ${completed}/${total}.`;
  }
  readiness.observed_at = new Date().toISOString();
  readiness.active_milestone_id = (readiness.milestones.find((item) => item.status !== "complete") || readiness.milestones.at(-1))?.id;
  renderProductionReadiness(readiness);
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function isTransientFetchError(error) {
  const message = String(error?.message || "").toLowerCase();
  return error?.name === "AbortError" || error instanceof TypeError || message.includes("failed to fetch") || message.includes("networkerror") || message.includes("load failed");
}

function setConnectionStatus(message, mode = "idle") {
  const node = $("connection-status");
  if (!node) return;
  const text = String(message || "");
  const lower = text.toLowerCase();
  const resolvedMode = mode === "error" ? "error"
    : mode === "ready" || lower.includes("synchronized") || lower.includes("connected") ? "ready"
    : "running";
  if (resolvedMode === "running" && connectionStatusMode !== "running") {
    connectionStartedAt = performance.now();
  }
  connectionStatusMode = resolvedMode;
  node.className = `connection-status ${resolvedMode}`;
  const messageNode = node.querySelector("[data-connection-message]");
  if (messageNode) messageNode.textContent = text;
  else node.textContent = text;
  const elapsedNode = node.querySelector("[data-connection-elapsed]");
  if (elapsedNode) {
    const elapsed = Math.max(0, Math.round((performance.now() - connectionStartedAt) / 1000));
    elapsedNode.textContent = resolvedMode === "ready" ? "connected" : resolvedMode === "error" ? "disconnected" : `${elapsed}s`;
  }
  if (connectionStatusTimer) {
    clearInterval(connectionStatusTimer);
    connectionStatusTimer = null;
  }
  if (resolvedMode === "running") {
    connectionStatusTimer = setInterval(() => {
      const currentElapsed = node.querySelector("[data-connection-elapsed]");
      if (currentElapsed) currentElapsed.textContent = `${Math.max(0, Math.round((performance.now() - connectionStartedAt) / 1000))}s`;
    }, 1000);
  }
}

function stopAuthenticatedActivity() {
  if (connectionStatusTimer) {
    clearInterval(connectionStatusTimer);
    connectionStatusTimer = null;
  }
  if (overviewTimer) {
    clearInterval(overviewTimer);
    overviewTimer = null;
  }
  if (routingMonitorTimer) {
    clearInterval(routingMonitorTimer);
    routingMonitorTimer = null;
  }
  ["matrixJobTimer", "questionMatrixRefreshTimer", "externalEvalTimer", "runDebugTimer", "ingestionTimer", "researchMatrixTimer"].forEach((key) => {
    if (state[key]) clearTimeout(state[key]);
    state[key] = null;
  });
  [state.agentLab, state.agentChat, state.agentMatrix].forEach((group) => {
    if (group.timer) clearTimeout(group.timer);
    group.timer = null;
  });
  if (state.agentChat.traceTimer) {
    clearInterval(state.agentChat.traceTimer);
    state.agentChat.traceTimer = null;
  }
  if (state.agentChat.livePollTimer) {
    clearInterval(state.agentChat.livePollTimer);
    state.agentChat.livePollTimer = null;
  }
  Object.keys(state.realtimeStreams).forEach(closeRunEventStream);
}

function acceptAuthenticatedSession(payload) {
  state.csrfToken = String(payload.csrf_token || "");
  state.sessionExpiresAt = Number(payload.expires_at || 0);
  if (!state.csrfToken || !Number.isFinite(state.sessionExpiresAt)) {
    throw new Error("UI authentication did not establish a CSRF-protected session.");
  }
  state.authenticated = true;
  if (state.sessionExpiryTimer) clearTimeout(state.sessionExpiryTimer);
  const expiryDelay = Math.max(0, state.sessionExpiresAt * 1000 - Date.now() - 1000);
  state.sessionExpiryTimer = setTimeout(() => { state.csrfToken = ""; }, expiryDelay);
}

async function handleAuthenticatedResponse(response) {
  return response;
}

async function fetchWithRetry(url, options = {}, { retry = true } = {}) {
  let lastError = null;
  const delays = retry ? FETCH_RETRY_DELAYS_MS : [];
  for (let attempt = 0; attempt <= delays.length; attempt += 1) {
    try {
      const method = String(options.method || "GET").toUpperCase();
      const controller = typeof AbortController !== "undefined" && !options.signal && ["GET", "HEAD"].includes(method)
        ? new AbortController() : null;
      if (controller) activeReadControllers.add(controller);
      const timeout = controller ? setTimeout(() => controller.abort(), FETCH_REQUEST_TIMEOUT_MS) : null;
      let response;
      try {
        response = await fetch(url, controller ? { ...options, signal: controller.signal } : options);
      } finally {
        if (timeout) clearTimeout(timeout);
        if (controller) activeReadControllers.delete(controller);
      }
      if (retry && [502, 503, 504].includes(response.status) && attempt < delays.length) {
        const retryAfterSeconds = Number(response.headers.get("Retry-After"));
        const retryAfterMs = Number.isFinite(retryAfterSeconds) && retryAfterSeconds > 0
          ? retryAfterSeconds * 1000 : 0;
        const delay = Math.max(delays[attempt], retryAfterMs);
        setConnectionStatus(`API temporarily unavailable (${response.status}); retrying in ${(delay / 1000).toFixed(1)}s...`);
        await sleep(delay);
        continue;
      }
      if (retry && [502, 503, 504].includes(response.status)) {
        setConnectionStatus(`API unavailable (${response.status}) after ${attempt + 1} attempts; live state is preserved.`, "error");
      } else if (attempt > 0) {
        setConnectionStatus(`API connected at ${API_BASE}`, "ready");
      }
      return response;
    } catch (error) {
      lastError = error;
      if (!retry || !isTransientFetchError(error) || attempt >= delays.length) {
        if (retry && isTransientFetchError(error)) {
          setConnectionStatus(`Connection unavailable after ${attempt + 1} attempts; live state is preserved.`, "error");
        }
        throw error;
      }
      const delay = delays[attempt];
      setConnectionStatus(`Connection interrupted; retrying in ${(delay / 1000).toFixed(1)}s...`);
      await sleep(delay);
    }
  }
  throw lastError;
}

function shouldRetryRequest(method) {
  return ["GET", "HEAD"].includes(String(method || "GET").toUpperCase());
}

async function apiFetch(path, options = {}) {
  const method = options.method || "GET";
  const { retry, ...fetchOptions } = options;
  const response = await handleAuthenticatedResponse(await fetchWithRetry(`${API_BASE}${path}`, {
    ...fetchOptions,
    method,
    headers: {
      ...(fetchOptions.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(!shouldRetryRequest(method) && state.csrfToken ? { "X-CSRF-Token": state.csrfToken } : {}),
      ...(options.headers || {}),
    },
  }, { retry: retry ?? shouldRetryRequest(method) }));
  if (!response.ok) {
    const body = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${body}`);
  }
  return response;
}

async function apiJson(path, options = {}) {
  const response = await apiFetch(path, options);
  return response.json();
}

function pumpLocalGetQueue() {
  if (pageLifecycle !== "active") return;
  while (localGetActive < LOCAL_GET_MAX_CONCURRENCY && localGetQueue.length) {
    const request = localGetQueue.shift();
    localGetActive += 1;
    Promise.resolve()
      .then(request.run)
      .then(request.resolve, request.reject)
      .finally(() => {
        localGetActive = Math.max(0, localGetActive - 1);
        pumpLocalGetQueue();
      });
  }
}

async function localJson(path) {
  const key = String(path);
  const existing = localGetInFlight.get(key);
  if (existing) return existing;
  const promise = new Promise((resolve, reject) => {
    localGetQueue.push({
      run: async () => {
        const request = () => fetchWithRetry(path, { headers: { "Cache-Control": "no-cache" } }, { retry: true });
        let response = await request();
        if (response.status === 401 && await recoverSessionSilently()) response = await request();
        response = await handleAuthenticatedResponse(response);
        if (!response.ok) {
          const body = await response.text();
          throw new Error(`${response.status} ${response.statusText}: ${body}`);
        }
        return response.json();
      },
      resolve,
      reject,
    });
    pumpLocalGetQueue();
  });
  localGetInFlight.set(key, promise);
  promise.then(
    () => { if (localGetInFlight.get(key) === promise) localGetInFlight.delete(key); },
    () => { if (localGetInFlight.get(key) === promise) localGetInFlight.delete(key); },
  );
  return promise;
}

async function localPostJson(path, payload = {}) {
  const request = () => fetchWithRetry(path, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-cache",
      ...(state.csrfToken ? { "X-CSRF-Token": state.csrfToken } : {}),
    },
    body: JSON.stringify(payload),
  }, { retry: false });
  let response = await request();
  if (response.status === 401 && await recoverSessionSilently()) response = await request();
  response = await handleAuthenticatedResponse(response);
  if (!response.ok) {
    const body = await response.text();
    const error = new Error(`${response.status} ${response.statusText}: ${body}`);
    error.status = response.status;
    try { error.payload = JSON.parse(body); } catch (_) { error.payload = null; }
    throw error;
  }
  return response.json();
}

function renderHaystackPipeline(payload) {
  currentHaystackPipelinePayload = payload;
  const status = $("haystack-pipeline-status");
  const version = $("haystack-pipeline-version");
  const mode = $("haystack-pipeline-mode");
  const nodeCount = $("haystack-pipeline-node-count");
  const serialization = $("haystack-pipeline-serialization");
  const serializationHint = $("haystack-pipeline-serialization-hint");
  const graph = $("haystack-pipeline-mermaid");
  const components = $("haystack-pipeline-components");
  const yaml = $("haystack-pipeline-yaml");
  const note = $("haystack-pipeline-note");
  if (!status || !version || !mode || !nodeCount || !serialization || !graph || !components || !yaml) return;

  const available = payload?.haystack_available === true;
  const serializationStatus = String(payload?.serialization?.status || "unavailable");
  status.textContent = available ? "Available" : "Unavailable";
  status.className = `status-pill ${available ? "pass" : "fail"}`;
  version.textContent = available ? `v${payload.haystack_version || "unknown"}` : "Not installed";
  mode.textContent = payload?.source === "deepset_studio"
    ? `Imported from Studio · ${payload.filename || "YAML"}`
    : payload?.default_runtime === "current_agent_workbench"
    ? "Workbench remains the default runtime"
    : "Inspection graph";
  nodeCount.textContent = String((payload?.nodes || []).length);
  serialization.textContent = serializationStatus === "available" ? "Available" : "Graph only";
  serializationHint.textContent = serializationStatus === "available" ? "YAML loaded" : "No portable YAML";
  graph.textContent = payload?.mermaid || "No graph returned.";
  note.textContent = payload?.note || "This graph is read-only and does not change the active Workbench runtime.";
  yaml.textContent = payload?.serialization?.yaml || "The graph is available, but Haystack could not serialize these local adapter components.";
  components.innerHTML = (payload?.nodes || []).map((node) => `
    <article class="pipeline-component-card">
      <div class="pipeline-component-heading"><strong>${escapeHtml(node.label || node.id)}</strong><span class="status-pill idle">${escapeHtml(node.kind || "stage")}</span></div>
      <p>${escapeHtml(node.description || "")}</p>
      <code>${escapeHtml(node.source || "")}</code>
    </article>`).join("") || '<div class="empty-state">No pipeline components returned.</div>';
}

function haystackYamlFilename(payload = currentHaystackPipelinePayload) {
  const filename = String(payload?.filename || "manuals-rag-haystack-retrieval-v1.yaml").trim();
  return filename.toLowerCase().endsWith(".yaml") || filename.toLowerCase().endsWith(".yml")
    ? filename
    : `${filename}.yaml`;
}

function setHaystackImportStatus(message, mode = "idle") {
  const node = $("haystack-pipeline-import-status");
  if (!node) return;
  node.textContent = message;
  node.className = `status-pill ${mode}`;
}

async function downloadHaystackYaml({ openStudio = false } = {}) {
  let payload = currentHaystackPipelinePayload;
  if (!payload?.serialization?.yaml) {
    setHaystackImportStatus("Preparing portable YAML…", "running");
    payload = await localJson("/local/haystack-pipeline?serialize=1");
    renderHaystackPipeline(payload);
  }
  const yaml = payload?.serialization?.yaml;
  if (!yaml) {
    setHaystackImportStatus("No portable YAML is available for this pipeline.", "fail");
    return;
  }
  const blob = new Blob([yaml], { type: "application/yaml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = haystackYamlFilename();
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
  if (openStudio) {
    window.open(HAYSTACK_STUDIO_URL, "_blank", "noopener,noreferrer");
    setHaystackImportStatus("YAML downloaded; deepset Studio opened in a new tab.", "pass");
  } else {
    setHaystackImportStatus(`Downloaded ${link.download}.`, "pass");
  }
}

async function loadHaystackPipelineFiles() {
  const selector = $("haystack-pipeline-selector");
  if (!selector) return;
  try {
    const payload = await localJson("/local/haystack-pipelines");
    const options = ['<option value="__current__">Current retrieval graph</option>'];
    (payload?.pipelines || []).forEach((item) => {
      if (item?.validation?.status !== "valid") return;
      options.push(`<option value="${escapeHtml(item.filename)}">Studio: ${escapeHtml(item.filename)} · ${Number(item.component_count || 0)} components</option>`);
    });
    selector.innerHTML = options.join("");
  } catch (error) {
    setHaystackImportStatus(`Could not list Studio YAMLs: ${error.message}`, "fail");
  }
}

async function loadSelectedHaystackPipeline(filename) {
  if (!filename || filename === "__current__") {
    await loadHaystackPipeline();
    return;
  }
  const selector = $("haystack-pipeline-selector");
  if (selector) selector.disabled = true;
  setHaystackImportStatus(`Loading ${filename}…`, "running");
  try {
    const payload = await localJson(`/local/haystack-pipelines?name=${encodeURIComponent(filename)}`);
    renderHaystackPipeline(payload);
    setHaystackImportStatus(`Loaded ${filename}. Imported YAML is inspection-only.`, "pass");
  } catch (error) {
    setHaystackImportStatus(`Could not load ${filename}: ${error.message}`, "fail");
  } finally {
    if (selector) selector.disabled = false;
  }
}

async function importHaystackStudioYaml(file) {
  if (!file) return;
  setHaystackImportStatus(`Validating ${file.name}…`, "running");
  try {
    const yaml = await file.text();
    const payload = await localPostJson("/local/haystack-pipelines/import", {
      filename: file.name,
      yaml,
    });
    renderHaystackPipeline(payload.pipeline);
    await loadHaystackPipelineFiles();
    const selector = $("haystack-pipeline-selector");
    if (selector) selector.value = payload.pipeline.filename;
    setHaystackImportStatus(`${file.name} validated and imported.`, "pass");
  } catch (error) {
    setHaystackImportStatus(`Studio YAML rejected: ${error.message}`, "fail");
  }
}

function setupHaystackPipelineControls() {
  if (haystackPipelineControlsReady) return;
  const openStudio = $("haystack-open-studio");
  const download = $("haystack-download-yaml");
  const input = $("haystack-studio-yaml");
  const selector = $("haystack-pipeline-selector");
  if (!openStudio || !download || !input || !selector) return;
  haystackPipelineControlsReady = true;
  openStudio.addEventListener("click", () => downloadHaystackYaml({ openStudio: true }).catch((error) => setHaystackImportStatus(`YAML export failed: ${error.message}`, "fail")));
  download.addEventListener("click", () => downloadHaystackYaml().catch((error) => setHaystackImportStatus(`YAML export failed: ${error.message}`, "fail")));
  input.addEventListener("change", () => {
    const file = input.files?.[0];
    input.value = "";
    importHaystackStudioYaml(file).catch(console.error);
  });
  selector.addEventListener("change", () => loadSelectedHaystackPipeline(selector.value).catch(console.error));
}

async function loadHaystackPipeline() {
  setupHaystackPipelineControls();
  const status = $("haystack-pipeline-status");
  if (status) {
    status.textContent = "Loading";
    status.className = "status-pill running";
  }
  try {
    renderHaystackPipeline(await localJson("/local/haystack-pipeline"));
    await loadHaystackPipelineFiles();
  } catch (error) {
    if (status) {
      status.textContent = "Unavailable";
      status.className = "status-pill fail";
    }
    const graph = $("haystack-pipeline-mermaid");
    if (graph) graph.textContent = `Pipeline view unavailable: ${error.message}`;
  }
}

async function establishAuthenticatedSession(identityToken = "") {
  const response = await fetchWithRetry("/local/auth/session", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-cache",
      ...(identityToken ? { Authorization: `Bearer ${identityToken}` } : {}),
    },
    body: "{}",
  }, { retry: false });
  if (!response.ok) {
    const error = new Error(response.status === 401 ? "A valid, unexpired operator JWT is required." : `UI authentication failed (${response.status}).`);
    error.status = response.status;
    throw error;
  }
  const payload = await response.json();
  acceptAuthenticatedSession(payload);
}

async function recoverSessionSilently() {
  try {
    await establishAuthenticatedSession();
    return true;
  } catch (_) {
    return false;
  }
}

function closeRunEventStream(streamKey) {
  const active = state.realtimeStreams[streamKey];
  if (!active) return;
  active.source.close();
  delete state.realtimeStreams[streamKey];
}

function stopEvaluationRealtimeWatchers() {
  ["question-matrix", "external-evaluation", "agent-matrix", "pipeline-component-suite"].forEach(closeRunEventStream);
  ["matrixJobTimer", "externalEvalTimer", "researchMatrixTimer"].forEach((key) => {
    if (state[key]) clearTimeout(state[key]);
    state[key] = null;
  });
  if (state.pipelineSuite.timer) {
    clearTimeout(state.pipelineSuite.timer);
    state.pipelineSuite.timer = null;
  }
  if (state.pipelineSuite.jobTimer) {
    clearTimeout(state.pipelineSuite.jobTimer);
    state.pipelineSuite.jobTimer = null;
  }
  if (state.pipelineSuite.reconcileTimer) {
    clearTimeout(state.pipelineSuite.reconcileTimer);
    state.pipelineSuite.reconcileTimer = null;
  }
  state.pipelineSuite.watchedJobId = "";
  if (state.agentMatrix.timer) {
    clearTimeout(state.agentMatrix.timer);
    state.agentMatrix.timer = null;
  }
}

function isTerminalRunEnvelope(envelope) {
  const status = String(envelope?.status || "").toLowerCase();
  return Boolean(envelope?.completed) && (
    ["completed", "succeeded", "failed", "cancelled", "canceled", "stopped"].includes(status)
    || [
    "eval_completed",
    "eval_failed",
    "job_completed",
    "job_failed",
    "job_cancelled",
    "job_stopped_on_answer_failure",
    ].includes(envelope.phase)
  );
}

function isActiveJobStatus(status) {
  return ["queued", "running", "stopping"].includes(String(status || "").toLowerCase());
}

// SSE matrix-cell updates can arrive before the next persisted job snapshot.
// Keep live rows and progress chrome consistent by deriving a safe fallback
// from terminal question events when the snapshot counter is stale or absent.
function questionMatrixProgress(job = {}, questionRows = [], currentRun = null) {
  const completedCases = new Set();
  for (const event of Array.isArray(job.events) ? job.events : []) {
    if (event?.event !== "case_completed") continue;
    const identity = [event.dataset || "", event.case_id || "", event.question_number || event.query || ""].join("::");
    if (identity !== "::::") completedCases.add(identity);
  }
  const explicitCompleted = Number(job.completed_questions);
  const completed = Math.max(Number.isFinite(explicitCompleted) ? explicitCompleted : 0, completedCases.size);
  const total = [job.total_questions, currentRun?.total_questions, currentRun?.total, questionRows.length]
    .map(Number)
    .find((value) => Number.isFinite(value) && value > 0) || 0;
  return { completed, total };
}

function jobStatusMode(status) {
  const normalized = String(status || "").toLowerCase();
  if (isActiveJobStatus(normalized)) return "running";
  if (["completed", "complete", "succeeded"].includes(normalized)) return "pass";
  if (["failed", "error", "cancelled", "canceled", "stopped"].includes(normalized)) return "fail";
  return "idle";
}

function streamRunEvents(runId, {
  streamKey = runId,
  after = 0,
  onSnapshot = () => {},
  onEvent = () => {},
  reconcile = async () => {},
  fallback = async () => {},
} = {}) {
  closeRunEventStream(streamKey);
  return new Promise((resolve, reject) => {
    let finished = false;
    let consecutiveErrors = 0;
    let lastSequence = Number(after) || 0;
    const source = new EventSource(
      `/local/run-events/subscribe?run_id=${encodeURIComponent(runId)}&after=${lastSequence}&limit=1000`,
    );
    state.realtimeStreams[streamKey] = { source, runId };

    const finish = async (callback) => {
      if (finished) return;
      finished = true;
      closeRunEventStream(streamKey);
      try {
        await callback();
        resolve();
      } catch (error) {
        reject(error);
      }
    };

    source.addEventListener("snapshot", (message) => {
      consecutiveErrors = 0;
      const snapshot = JSON.parse(message.data);
      onSnapshot(snapshot);
      if (snapshot.terminal && Number(snapshot.last_sequence || 0) <= lastSequence) {
        finish(reconcile);
      }
    });
    source.addEventListener("run-event", (message) => {
      consecutiveErrors = 0;
      const envelope = JSON.parse(message.data);
      lastSequence = Math.max(lastSequence, Number(envelope.sequence) || 0);
      onEvent(envelope);
      if (isTerminalRunEnvelope(envelope)) finish(reconcile);
    });
    source.onerror = () => {
      if (finished) return;
      consecutiveErrors += 1;
      // Native EventSource reconnects with Last-Event-ID. Poll only after the
      // stream is permanently closed or repeated reconnects fail.
      if (source.readyState === EventSource.CLOSED || consecutiveErrors >= 3) {
        finish(fallback);
      }
    };
  });
}

function setStatus(message, mode = "idle") {
  const node = $("eval-status");
  node.textContent = message;
  node.className = `status-pill ${mode}`;
}

function renderMetrics(summary = {}) {
  const total = Number(summary.total_questions ?? 0);
  const retrievalCorrect = Number(summary.retrieval_correct ?? 0);
  const answersCorrect = Number(summary.answers_correct ?? 0);
  $("eval-summary").className = "metrics";
  $("eval-summary").innerHTML = [
    ["Rows", total],
    ["Retrieval", `${retrievalCorrect}/${total} (${Number(summary.retrieval_correct_percent ?? 0).toFixed(2)}%)`],
    ["Answers", `${answersCorrect}/${total} (${Number(summary.answers_correct_percent ?? 0).toFixed(2)}%)`],
    ["Failures", Math.max(0, total - answersCorrect)],
  ]
    .map(([label, value]) => `<div class="metric"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`)
    .join("");
}

function summarizeVisibleItems(items = []) {
  const total = items.length;
  const retrievalCorrect = items.filter((item) => itemRetrievalEvaluation(item).passed).length;
  const answersCorrect = items.filter((item) => item.answer_evaluation?.passed).length;
  return {
    total_questions: total,
    retrieval_correct: retrievalCorrect,
    retrieval_correct_percent: total ? (retrievalCorrect / total) * 100 : 0,
    answers_correct: answersCorrect,
    answers_correct_percent: total ? (answersCorrect / total) * 100 : 0,
  };
}

function itemRetrievalEvaluation(item = {}) {
  return item.retrieval_evaluation || item.evaluation || {};
}

function matrixCell(status, detail = "", label = "") {
  return { status, detail, label };
}

function questionTypeInfo(item = {}) {
  const caseData = item.case || {};
  const provided = item.question_type || {};
  const expectedEvidence = Array.isArray(caseData.expected_evidence) ? caseData.expected_evidence : [];
  const expectedDocIds = new Set(
    expectedEvidence
      .map((evidence) => evidence?.source_document_id || caseData.source_document_id)
      .filter(Boolean)
      .map(String),
  );
  const isMultiDoc = Boolean(provided.multi_document) || expectedDocIds.size > 1 || caseData.generation_method === "cross_document_same_field_evidence";
  const isMultiStep = Boolean(provided.multi_step) || caseData.retrieval_task === "multi_step_retrieval" || expectedEvidence.length > 1;
  const evidenceCount = Number(provided.expected_evidence_count || expectedEvidence.length || 1);
  let label = "Single";
  if (isMultiDoc) label = "Multi-doc";
  else if (isMultiStep) label = "Multi-step";
  const detailParts = [
    caseData.retrieval_task || "single_step_retrieval",
    caseData.generation_method,
    `${evidenceCount} expected evidence item${evidenceCount === 1 ? "" : "s"}`,
  ].filter(Boolean);
  return {
    label,
    className: isMultiDoc ? "multi-doc" : isMultiStep ? "multi-step" : "single",
    detail: detailParts.join(" | "),
  };
}

function buildMatrixCells(item = {}) {
  const caseData = item.case || {};
  const retrieval = itemRetrievalEvaluation(item);
  const metadata = retrieval.metadata_document_selection || {};
  const answerEval = item.answer_evaluation || {};
  const citation = answerEval.citation_fidelity || {};
  const termCheck = answerEval.term_check || {};
  const cells = {};
  let blocked = false;

  cells.question = caseData.query
    ? matrixCell("pass", caseData.benchmark_quality || caseData.generation_method || "loaded")
    : matrixCell("fail", "missing eval question");
  blocked = cells.question.status === "fail";

  if (blocked) {
    cells.metadata = matrixCell("blank");
    cells.retrieval = matrixCell("blank");
  } else if (metadata.attempted) {
    cells.metadata = matrixCell(metadata.passed ? "pass" : "fail", metadata.passed ? `rank ${metadata.rank ?? "?"}` : metadata.failure_category || "expected document not selected");
    cells.retrieval = matrixCell(retrieval.passed ? "pass" : "fail", retrieval.passed ? `retrieval passed: ${retrieval.match_reason || "expected evidence found"}` : retrieval.failure_category || "expected page/chunk evidence missing from retrieval");
    blocked = !retrieval.passed;
  } else {
    cells.metadata = matrixCell("blank", "not attempted");
    cells.retrieval = matrixCell(retrieval.passed ? "pass" : "fail", retrieval.passed ? `retrieval passed: ${retrieval.match_reason || "expected evidence found"}` : retrieval.failure_category || "expected page/chunk evidence missing from retrieval");
    blocked = !retrieval.passed;
  }

  if (blocked) {
    cells.answer_docs = matrixCell("blank", "blocked by retrieval");
    cells.citations = matrixCell("blank", "blocked by retrieval");
    cells.terms = matrixCell("blank", "blocked by retrieval");
    cells.answer = matrixCell("blank", "blocked by retrieval");
    return cells;
  }

  const hasAnswerEval = Object.keys(answerEval).length > 0;
  if (!hasAnswerEval) {
    cells.answer_docs = matrixCell("blank", "answer was not scored");
    cells.citations = matrixCell("blank", "answer was not scored");
    cells.terms = matrixCell("blank", "answer was not scored");
    cells.answer = matrixCell("blank", "answer was not scored");
    return cells;
  }

  cells.answer_docs = matrixCell(
    answerEval.expected_document_used !== false && !(answerEval.missing_document_ids || []).length ? "pass" : "fail",
    (answerEval.missing_document_ids || []).length
      ? `missing ${answerEval.missing_document_ids.length} expected document(s)`
      : "expected document used",
  );

  cells.citations = citation.checked
    ? matrixCell(citation.passed ? "pass" : "fail", citation.passed ? `${citation.checked_quote_count || 0} quote(s) checked` : "unsupported or missing citation evidence")
    : matrixCell("blank", "not checked");

  cells.terms = termCheck && Object.keys(termCheck).length
    ? matrixCell(termCheck.passed ? "pass" : "fail", termCheck.passed ? "required terms present" : "expected terms/actions missing")
    : matrixCell("blank", "not checked");

  cells.answer = matrixCell(answerEval.passed ? "pass" : "fail", (answerEval.failure_reasons || []).join(", ") || "overall answer score");
  return cells;
}

function blockAnswerMatrixCells(cells, detail = "blocked by failed retrieval/context") {
  ["relevance", "summaries", "generation", "answer_docs", "citations", "terms", "answer"].forEach((key) => {
    cells[key] = matrixCell("blank", detail);
  });
  return cells;
}

function gateAnswerCellsAfterRetrieval(cells) {
  if (cells?.retrieval?.status === "fail") return blockAnswerMatrixCells(cells);
  return cells;
}

function summarizeMatrixRows(items = []) {
  const totals = Object.fromEntries(MATRIX_STAGES.map((stage) => [stage.key, { pass: 0, fail: 0, blank: 0 }]));
  const rows = items.map((item, index) => {
    const cells = matrixCellsForItem(item);
    for (const stage of MATRIX_STAGES) {
      const cell = cells[stage.key] || {};
      const status = cell.status === "provisional" ? (cell.final_status || "blank") : (cell.status || "blank");
      totals[stage.key][status] += 1;
    }
    return { item, index, cells };
  });
  return { rows, totals };
}

function blankGeneratedQuestionCells() {
  return Object.fromEntries(
    MATRIX_STAGES.map((stage) => [
      stage.key,
      stage.key === "question"
        ? matrixCell("pass", "accepted during live question generation")
        : matrixCell("blank", "waiting for evaluation"),
    ]),
  );
}

function generatedCandidateCells(status, detail = "") {
  const cells = blankGeneratedQuestionCells();
  if (status === "accepted") {
    cells.question = matrixCell("pass", detail || "accepted by generation reviewer");
  } else if (status === "rejected") {
    cells.question = matrixCell("fail", detail || "rejected by generation reviewer");
  } else if (status === "reviewing") {
    cells.question = matrixCell("blank", detail || "under generation reviewer review");
  } else {
    cells.question = matrixCell("blank", detail || "generated candidate awaiting review");
  }
  return cells;
}

function generationReviewCell(status, detail = "") {
  if (status === "accepted") return matrixCell("pass", detail || "accepted by generation reviewer", "ACCEPT");
  if (status === "rejected") return matrixCell("fail", detail || "rejected by generation reviewer", "REJECT");
  if (status === "reviewing") return matrixCell("blank", detail || "under generation reviewer review", "REVIEW");
  if (status === "generated") return matrixCell("blank", detail || "generated candidate awaiting review", "PENDING");
  return matrixCell("blank", "not generated in the current live job", "");
}

function candidateKeyForQuestion(chunkId, question) {
  return `${chunkId || "chunk"}::${question || ""}`;
}

function liveGeneratedQuestionCandidatesFromEvents(job = {}) {
  const candidates = new Map();
  const events = Array.isArray(job.events) ? job.events : [];
  for (const event of events) {
    if (event.event === "question_generation_model_completed" && Array.isArray(event.preview)) {
      for (const question of event.preview) {
        const key = candidateKeyForQuestion(event.chunk_id, question);
        if (!candidates.has(key)) {
          candidates.set(key, {
            question,
            chunk_id: event.chunk_id,
            source_filename: event.source_filename,
            document_title: event.document_title,
            chunk_title: event.chunk_title,
            section_path: event.section_path,
            page_from: event.page_from,
            page_to: event.page_to,
            manufacturer: event.manufacturer,
            product_family: event.product_family,
            product_model: event.product_model,
            document_kind: event.document_kind,
            intent: event.intent,
            status: "generated",
            detail: "generated candidate awaiting review",
            timestamp: event.timestamp,
          });
        }
      }
      continue;
    }
    if (!event.question) continue;
    const key = candidateKeyForQuestion(event.chunk_id, event.question);
    const current = candidates.get(key) || {
      question: event.question,
      chunk_id: event.chunk_id,
      source_filename: event.source_filename,
      document_title: event.document_title,
      chunk_title: event.chunk_title,
      section_path: event.section_path,
      page_from: event.page_from,
      page_to: event.page_to,
      manufacturer: event.manufacturer,
      product_family: event.product_family,
      product_model: event.product_model,
      document_kind: event.document_kind,
      intent: event.intent,
      status: "generated",
      detail: "generated candidate awaiting review",
      timestamp: event.timestamp,
    };
    current.source_filename ||= event.source_filename;
    current.document_title ||= event.document_title;
    current.chunk_title ||= event.chunk_title;
    current.section_path ||= event.section_path;
    current.page_from ||= event.page_from;
    current.page_to ||= event.page_to;
    current.manufacturer ||= event.manufacturer;
    current.product_family ||= event.product_family;
    current.product_model ||= event.product_model;
    current.document_kind ||= event.document_kind;
    current.intent ||= event.intent;
    current.timestamp = event.timestamp || current.timestamp;
    if (event.event === "question_review_started") {
      current.status = "reviewing";
      current.detail = "under generation reviewer review";
    } else if (event.event === "question_review_completed") {
      current.status = event.approved ? "accepted" : "rejected";
      current.detail = event.feedback || (event.approved ? "accepted by generation reviewer" : "rejected by generation reviewer");
    } else if (event.event === "question_generation_rejected") {
      current.status = "rejected";
      current.detail = event.reason || "rejected by generation reviewer";
    } else if (event.event === "question_generation_accepted") {
      current.status = "accepted";
      current.detail = "accepted by generation reviewer";
    }
    candidates.set(key, current);
  }
  return Array.from(candidates.values());
}

function liveGeneratedQuestionRows() {
  const job = state.matrixJob || {};
  if (job.mode !== "generate_questions") return [];
  const acceptedQuestions = Array.isArray(job.generated_questions) ? job.generated_questions : [];
  const candidates = liveGeneratedQuestionCandidatesFromEvents(job);
  for (const question of acceptedQuestions) {
    const key = candidateKeyForQuestion(question.chunk_id, question.question);
    if (!candidates.some((candidate) => candidateKeyForQuestion(candidate.chunk_id, candidate.question) === key)) {
      candidates.push({ ...question, status: "accepted", detail: "accepted by generation reviewer" });
    }
  }
  const existingQuestionCount = Math.max(
    0,
    ...(Array.isArray(state.questionMatrix?.rows) ? state.questionMatrix.rows : [])
      .map((row) => Number(row?.question_number || 0))
      .filter(Number.isFinite),
  );
  return candidates.map((question, index) => ({
    key: `live-generated-question-${index + 1}-${question.chunk_id || "chunk"}`,
    dataset: "live question generation",
    dataset_status: "live",
    question_number: existingQuestionCount + index + 1,
    case: {
      query: question.question || "",
      retrieval_task: job.generation?.retrieval_task || "single_step_retrieval",
      generation_method: question.intent || "live_question_generation",
      source_chunk_id: question.chunk_id || "",
      source_filename: question.source_filename || "",
      document_title: question.document_title || "",
      chunk_title: question.chunk_title || "",
      section_path: question.section_path || "",
      page_from: question.page_from,
      page_to: question.page_to,
      manufacturer: question.manufacturer || "",
      product_family: question.product_family || "",
      product_model: question.product_model || "",
      document_kind: question.document_kind || "",
    },
    question_type: {
      multi_step: job.generation?.retrieval_task === "multi_step_retrieval",
      multi_document: question.intent === "cross_document",
      expected_evidence_count: job.generation?.retrieval_task === "multi_step_retrieval" ? 2 : 1,
    },
    latest_result: null,
    cells: generatedCandidateCells(question.status, question.detail),
    live_generated: true,
    live_generation_status: question.status,
    generation_review: generationReviewCell(question.status, question.detail),
  }));
}

function matrixItemsWithLiveGeneratedQuestions(payload) {
  const items = payload?.rows || [];
  return [...items, ...liveGeneratedQuestionRows()];
}

function matrixCellsForItem(item = {}) {
  const baseCells = item.cells || buildMatrixCells(item);
  const liveCells = state.matrixJob?.live_cells?.[item.key];
  return gateAnswerCellsAfterRetrieval(liveCells ? { ...baseCells, ...liveCells } : baseCells);
}

function matrixStatusLabel(cell = {}) {
  if (cell.label) return cell.label;
  if (cell.status === "pass") return "pass";
  if (cell.status === "fail") return "fail";
  return "";
}

function matrixCellClass(cell = {}) {
  const status = cell.status || "blank";
  const provisionalResult = status === "provisional" && ["pass", "fail"].includes(cell.final_status)
    ? ` provisional-${cell.final_status}`
    : "";
  return `${status}${provisionalResult}`;
}

function matrixVisibleColumns() {
  return { ...MATRIX_DEFAULT_VISIBLE_COLUMNS, ...(state.matrixVisibleColumns || {}) };
}

function scoredMatrixStageKeys(items = []) {
  const scored = new Set();
  for (const item of items) {
    const cells = matrixCellsForItem(item);
    for (const stage of MATRIX_STAGES) {
      if (["pass", "fail", "provisional"].includes(cells[stage.key]?.status)) scored.add(stage.key);
    }
  }
  return scored;
}

function applyMatrixDefaultColumnVisibility(items = []) {
  if (!items.length) {
    state.matrixScoredStageKeys = new Set();
    return;
  }
  const scoredStages = scoredMatrixStageKeys(items);
  state.matrixScoredStageKeys = scoredStages;
  if (state.matrixVisibleColumnsCustomized) {
    renderMatrixColumnControls();
    return;
  }
  state.matrixVisibleColumns = {
    ...Object.fromEntries(MATRIX_BASE_COLUMNS.map((column) => [column.key, true])),
    ...Object.fromEntries(MATRIX_STAGES.map((stage) => [stage.key, scoredStages.has(stage.key)])),
  };
  renderMatrixColumnControls();
}

function isMatrixStageScored(key) {
  return state.matrixScoredStageKeys?.has(key) === true;
}

function isMatrixColumnVisible(key) {
  return matrixVisibleColumns()[key] !== false;
}

function matrixColumnDefinitions() {
  return [
    ...MATRIX_BASE_COLUMNS,
    ...MATRIX_STAGES.map((stage) => ({ ...stage, stage: true })),
  ].filter((column) => isMatrixColumnVisible(column.key) && (!column.stage || isMatrixStageScored(column.key)));
}

function normalizedMatrixText(row) {
  const item = row.item || {};
  const caseData = item.case || {};
  const latest = item.latest_result || {};
  const answer = latest.answer?.answer || latest.query_debug_result?.answer?.answer || "";
  return [
    row.index + 1,
    caseData.query,
    item.query,
    item.dataset,
    latest.run_id,
    caseData.source_filename,
    caseData.document_title,
    caseData.product_model,
    caseData.product_family,
    caseData.section_path,
    answer,
    item.generation_review?.label,
    item.generation_review?.detail,
  ].join(" ").toLowerCase();
}

function matrixRunText(row) {
  const item = row.item || {};
  return [
    item.dataset,
    item.latest_result?.run_id,
    state.matrixJob?.live_cells?.[item.key] ? state.matrixJob?.id : "",
  ].filter(Boolean).join(" ").toLowerCase();
}

function matrixRowMatchesFilters(row) {
  const filters = state.matrixFilters || {};
  const text = String(filters.text || "").trim().toLowerCase();
  if (text && !normalizedMatrixText(row).includes(text)) return false;
  const run = String(filters.run || "").trim().toLowerCase();
  if (run && !matrixRunText(row).includes(run)) return false;
  const type = String(filters.type || "");
  if (type && questionTypeInfo(row.item).className !== type) return false;
  const anyStatus = String(filters.anyStatus || "");
  if (anyStatus && !MATRIX_STAGES.some((stage) => (row.cells[stage.key]?.status || "blank") === anyStatus)) return false;
  for (const [stageKey, status] of Object.entries(filters.stages || {})) {
    if (!status) continue;
    if ((row.cells[stageKey]?.status || "blank") !== status) return false;
  }
  return true;
}

function matrixSortValue(row, key) {
  const item = row.item || {};
  const caseData = item.case || {};
  const typeInfo = questionTypeInfo(item);
  if (key === "number") return row.index + 1;
  if (key === "question") return String(caseData.query || item.query || "").toLowerCase();
  if (key === "generation_review") return `${item.generation_review?.status || ""}:${item.generation_review?.label || ""}:${item.generation_review?.detail || ""}`.toLowerCase();
  if (key === "type") return typeInfo.label.toLowerCase();
  if (key === "dataset") return String(item.dataset || "").toLowerCase();
  if (key === "run") return String(item.latest_result?.run_id || (state.matrixJob?.live_cells?.[item.key] ? state.matrixJob?.id : "") || "").toLowerCase();
  const cell = row.cells[key] || matrixCell("blank");
  const rank = { fail: 0, blank: 1, pass: 2 }[cell.status] ?? 1;
  return `${rank}:${matrixStatusLabel(cell)}:${cell.detail || ""}`.toLowerCase();
}

function getMatrixViewRows(items = []) {
  const { rows } = summarizeMatrixRows(items);
  const filteredRows = rows.filter(matrixRowMatchesFilters);
  const sort = state.matrixSort || { key: "number", direction: "asc" };
  const direction = sort.direction === "desc" ? -1 : 1;
  filteredRows.sort((a, b) => {
    const aValue = matrixSortValue(a, sort.key);
    const bValue = matrixSortValue(b, sort.key);
    const comparison = typeof aValue === "number" && typeof bValue === "number"
      ? aValue - bValue
      : String(aValue).localeCompare(String(bValue), undefined, { numeric: true, sensitivity: "base" });
    return comparison === 0 ? a.index - b.index : comparison * direction;
  });
  const totals = Object.fromEntries(MATRIX_STAGES.map((stage) => [stage.key, { pass: 0, fail: 0, blank: 0 }]));
  for (const row of filteredRows) {
    for (const stage of MATRIX_STAGES) {
      const status = row.cells[stage.key]?.status || "blank";
      totals[stage.key][status] += 1;
    }
  }
  return { rows: filteredRows, totals };
}

function syncSelectedMatrixRow(rows = []) {
  if (!rows.length) return null;
  const selectedKey = state.selectedMatrixKey || state.questionMatrix?.rows?.[state.selectedMatrixIndex]?.key;
  const selected = rows.find((row) => row.item.key === selectedKey) || rows[0];
  state.selectedMatrixIndex = selected.index;
  state.selectedMatrixKey = selected.item.key;
  return selected;
}

function matrixSortButton(column) {
  const active = state.matrixSort?.key === column.key;
  const direction = active ? state.matrixSort.direction : "";
  const suffix = active ? (direction === "asc" ? " ↑" : " ↓") : "";
  return `<button class="matrix-sort" type="button" data-matrix-sort="${escapeHtml(column.key)}" title="${escapeHtml(column.description || "")}">${escapeHtml(column.label)}${suffix}</button>`;
}

function renderMatrixColumnControls() {
  const node = $("matrix-column-picker");
  if (!node) return;
  const visible = matrixVisibleColumns();
  const stageFilters = state.matrixFilters?.stages || {};
  const statusOptions = (value = "") => ["", "pass", "fail", "blank"]
    .map((status) => `<option value="${status}"${value === status ? " selected" : ""}>${status || "Any"}</option>`)
    .join("");
  node.innerHTML = `
    <div class="matrix-column-options">
      ${MATRIX_BASE_COLUMNS.map((column) => `
        <label class="inline-check">
          <input type="checkbox" data-matrix-visible="${escapeHtml(column.key)}"${visible[column.key] !== false ? " checked" : ""} />
          <span>${escapeHtml(column.label)}</span>
        </label>
      `).join("")}
      ${MATRIX_STAGES.map((stage) => `
        <label>
          <span class="matrix-column-filter-label">
            <input type="checkbox" data-matrix-visible="${escapeHtml(stage.key)}"${visible[stage.key] !== false && isMatrixStageScored(stage.key) ? " checked" : ""}${isMatrixStageScored(stage.key) ? "" : " disabled"} />
            ${escapeHtml(stage.label)}
          </span>
          <select data-matrix-stage-filter="${escapeHtml(stage.key)}"${isMatrixStageScored(stage.key) ? "" : " disabled"}>${statusOptions(stageFilters[stage.key] || "")}</select>
        </label>
      `).join("")}
    </div>
  `;
}

function applyMatrixFiltersFromControls() {
  state.matrixFilters.text = $("matrix-filter-text")?.value || "";
  state.matrixFilters.run = $("matrix-filter-run")?.value || "";
  state.matrixFilters.type = $("matrix-filter-type")?.value || "";
  state.matrixFilters.anyStatus = $("matrix-filter-status")?.value || "";
}

function renderMatrixSummary(totals = {}, totalRows = 0) {
  const node = $("matrix-summary");
  if (!totalRows) {
    node.className = "matrix-summary empty-state";
    node.textContent = "No evaluation loaded.";
    return;
  }
  node.className = "matrix-summary";
  const visibleStages = MATRIX_STAGES.filter((stage) => isMatrixStageScored(stage.key) && isMatrixColumnVisible(stage.key));
  if (!visibleStages.length) {
    node.className = "matrix-summary empty-state";
    node.textContent = "This run has no scored question-pipeline stages.";
    return;
  }
  node.innerHTML = visibleStages.map((stage) => {
    const counts = totals[stage.key] || { pass: 0, fail: 0, blank: 0 };
    const denominator = counts.pass + counts.fail;
    const passRate = denominator ? (counts.pass / denominator) * 100 : 0;
    const failRate = denominator ? (counts.fail / denominator) * 100 : 0;
    return `
      <article class="matrix-stat" title="${escapeHtml(stage.description)}">
        <span>${escapeHtml(stage.label)}</span>
        <strong>${denominator ? `${passRate.toFixed(0)}% pass` : "not scored"}</strong>
        <small>${escapeHtml(`${counts.pass} pass / ${counts.fail} fail${counts.blank ? ` / ${counts.blank} blank` : ""}`)}</small>
        <div class="matrix-bar" aria-label="${escapeHtml(`${stage.label}: ${passRate.toFixed(1)} percent pass, ${failRate.toFixed(1)} percent fail`)}">
          <i style="width: ${passRate}%"></i>
          <b style="width: ${failRate}%"></b>
        </div>
      </article>
    `;
  }).join("");
}

function renderMatrixRunOverview(job = state.matrixJob, currentRun = state.questionMatrix?.current_run) {
  const node = $("matrix-run-overview");
  if (!node) return;
  // Treat an empty object from an older/failed status response as no job.
  // `{}` is truthy in JavaScript and otherwise renders as unknown/running.
  job = job && typeof job === "object" && String(job.id || "").trim() ? job : null;
  const status = String(job?.status || currentRun?.status || "idle");
  const active = ["queued", "running", "stopping"].includes(status);
  if (!job && !active) {
    node.className = "matrix-run-overview idle";
    node.innerHTML = `
      <div class="run-overview-primary">
        <span class="run-overview-eyebrow">Current activity</span>
        <strong>No evaluation is running</strong>
        <small>The matrix below shows the latest reconciled results.</small>
      </div>
    `;
    return;
  }
  // `dataset_count` is the number of input artifacts (usually 1), not the
  // number of questions in an evaluation.  Using it here made a 100-question
  // run display "0 of 1" and "Question N of 1". Prefer the question count
  // exposed by the job, then the loaded matrix rows, and only use dataset
  // count as a last resort for generation jobs.
  const questionRows = Array.isArray(state.questionMatrix?.rows) ? state.questionMatrix.rows : [];
  const currentQuestion = Number(job?.current_question_number || 0);
  const progress = questionMatrixProgress(job, questionRows, currentRun);
  const totalQuestions = progress.total;
  const datasetTotal = Number(job?.dataset_count ?? currentRun?.total ?? 0);
  const total = totalQuestions || datasetTotal;
  const completedQuestions = progress.completed;
  const progressValue = totalQuestions
    ? Math.min(totalQuestions, Math.max(completedQuestions, currentQuestion ? currentQuestion - 1 : 0))
    : Number(job?.completed_datasets ?? currentRun?.completed ?? 0);
  const percent = total ? Math.min(100, Math.max(0, (progressValue / total) * 100)) : 0;
  const stageKey = job?.mode === "column" && job?.column && job.column !== "all"
    ? job.column
    : job?.current_stage_key || (job?.response_mode === "answer_with_citations" ? "answer" : "retrieval");
  const stageIndex = MATRIX_STAGES.findIndex((stage) => stage.key === stageKey);
  const stage = MATRIX_STAGES[stageIndex];
  const modeLabel = job?.mode === "generate_questions"
    ? "Question generation"
    : job?.mode === "column"
      ? `${stage?.label || job?.column || "Column"} evaluation`
      : "Full evaluation matrix";
  const positionLabel = totalQuestions
    ? `${progressValue} of ${totalQuestions} questions in progress`
    : total
      ? `${Number(job?.completed_datasets ?? currentRun?.completed ?? 0)} of ${total} complete`
    : currentQuestion
      ? `Question ${currentQuestion}`
      : "Preparing run";
  const nextLabel = currentQuestion
    ? `Question ${currentQuestion}${total ? ` of ${total}` : ""}`
    : (progressValue < total ? `Next question ${progressValue + 1}` : "Finalizing artifacts");
  const dataset = String(job?.current_dataset || currentRun?.artifact_run_id || "");
  node.className = `matrix-run-overview ${active ? "running" : status === "failed" ? "failed" : "complete"}`;
  node.innerHTML = `
    <div class="run-overview-primary">
      <span class="run-overview-eyebrow">${active ? "Currently running" : "Latest run"}</span>
      <strong>${escapeHtml(modeLabel)}</strong>
      <small>${escapeHtml(dataset ? shortText(dataset, 110) : "Synchronizing run metadata")}</small>
    </div>
    <div class="run-overview-metric">
      <span>Overall matrix</span>
      <strong>${escapeHtml(positionLabel)}</strong>
      <div class="run-overview-bar" role="progressbar" aria-label="Overall matrix progress" aria-valuemin="0" aria-valuemax="${total || 0}" aria-valuenow="${progressValue}"><i style="width:${percent.toFixed(2)}%"></i></div>
    </div>
    <div class="run-overview-metric">
      <span>Now processing</span>
      <strong>${escapeHtml(nextLabel)}</strong>
      <small>${escapeHtml(stage ? `Stage ${stageIndex + 1} of ${MATRIX_STAGES.length}: ${stage.label}` : status)}</small>
    </div>
    <span class="status-pill ${active ? "running" : status === "failed" ? "fail" : "pass"}">${active ? '<span class="ui-loading-mark" aria-hidden="true"></span>' : ""}${escapeHtml(status)}</span>
  `;
}

function renderQuestionMatrix(payload) {
  const baseItems = payload?.rows || [];
  const liveItems = liveGeneratedQuestionRows();
  const items = [...baseItems, ...liveItems];
  const loaded = Number(payload?.loaded_questions || baseItems.length || 0) + liveItems.length;
  const official = Number(payload?.official_total_questions || 0);
  const currentRun = payload?.current_run;
  const progress = questionMatrixProgress(state.matrixJob || {}, baseItems, currentRun);
  applyMatrixDefaultColumnVisibility(items);
  renderMatrixRunOverview(state.matrixJob, currentRun);
  const countText = currentRun?.status === "running"
    ? `${progress.completed} / ${Number(progress.total || currentRun.total || loaded || 0)} current-run questions`
    : official && official !== loaded
    ? `${loaded} loaded / ${official} official`
    : `${loaded || official || 0} questions`;
  const sourceText = currentRun
    ? `${currentRun.status === "running" ? "current" : "latest completed"} run ${currentRun.artifact_run_id}`
    : payload?.manifest_path || "question-bank manifest";
  $("matrix-run-id").textContent = payload ? `${countText} from ${sourceText}` : "Loading question-bank matrix...";
  if (!items.length) {
    renderMatrixSummary({}, 0);
    $("matrix-table").innerHTML = "";
    $("matrix-detail").innerHTML = "";
    return;
  }
  const { rows, totals } = getMatrixViewRows(items);
  const selectedRow = syncSelectedMatrixRow(rows);
  renderMatrixSummary(totals, rows.length);
  const columns = matrixColumnDefinitions();
  const activeStage = currentMatrixStageKey();
  const hiddenCount = MATRIX_BASE_COLUMNS.length + MATRIX_STAGES.length - columns.length;
  const filterBits = [
    state.matrixFilters.text ? `text: ${state.matrixFilters.text}` : "",
    state.matrixFilters.run ? `run/analysis: ${state.matrixFilters.run}` : "",
    state.matrixFilters.type ? `type: ${state.matrixFilters.type.replace("_", "-")}` : "",
    state.matrixFilters.anyStatus ? `any stage: ${state.matrixFilters.anyStatus}` : "",
    ...Object.entries(state.matrixFilters.stages || {}).filter(([, value]) => value).map(([key, value]) => `${MATRIX_STAGES.find((stage) => stage.key === key)?.label || key}: ${value}`),
    hiddenCount ? `${hiddenCount} hidden column(s)` : "",
  ].filter(Boolean);
  $("matrix-run-id").textContent = `${countText} from ${sourceText}${filterBits.length ? ` | showing ${rows.length} filtered | ${filterBits.join(" | ")}` : ""}`;
  $("matrix-table").innerHTML = `
    <table class="matrix-grid">
      <thead>
        <tr>
          ${columns.map((column) => `<th class="${column.key === activeStage ? "current-stage-column" : ""}">${matrixSortButton(column)}</th>`).join("")}
        </tr>
      </thead>
      <tbody>
        ${rows.map(({ item, index, cells }) => {
          const selected = item.key === selectedRow?.item.key ? " selected" : "";
          const caseData = item.case || {};
          const typeInfo = questionTypeInfo(item);
          const activeRow = isCurrentMatrixJobRow(item);
          return `
            <tr class="clickable${selected}${activeRow ? " current-run-row" : ""}" data-matrix-index="${index}" data-matrix-key="${escapeHtml(item.key || "")}">
              ${columns.map((column) => {
                if (column.key === "number") return `<td data-label="#"><span>${index + 1}</span>${activeRow ? '<small class="matrix-current-badge">Running</small>' : ""}</td>`;
                if (column.key === "question") {
                  const questionContext = [
                    caseData.product_model,
                    caseData.product_family,
                    caseData.document_title || caseData.chunk_title,
                    caseData.section_path,
                    caseData.page_from ? `p. ${caseData.page_from}${caseData.page_to && caseData.page_to !== caseData.page_from ? `-${caseData.page_to}` : ""}` : "",
                    caseData.source_filename,
                  ].filter(Boolean).join(" | ");
                  return `<td class="matrix-text-cell" data-label="Question">
                    <strong>${escapeHtml(shortText(caseData.query || item.query, 160))}</strong>
                    <small>${escapeHtml(questionContext)}</small>
                  </td>`;
                }
                if (column.key === "generation_review") {
                  const cell = item.generation_review || matrixCell("blank", "not generated in the current live job");
                  return `<td data-label="Review" title="${escapeHtml(cell.detail || MATRIX_COLUMN_HINTS.generation_review)}"><span class="matrix-cell ${escapeHtml(cell.status)}">${escapeHtml(cell.label || matrixStatusLabel(cell))}</span></td>`;
                }
                if (column.key === "type") {
                  return `<td data-label="Type" title="${escapeHtml(typeInfo.detail || MATRIX_COLUMN_HINTS.type)}"><span class="question-type ${escapeHtml(typeInfo.className)}">${escapeHtml(typeInfo.label)}</span></td>`;
                }
                if (column.key === "dataset") return `<td class="matrix-text-cell" data-label="Dataset">${escapeHtml(shortText(item.dataset || "", 80))}</td>`;
                if (column.key === "run") {
                  const runText = item.latest_result?.run_id || (activeRow && state.matrixJob?.id ? `live ${state.matrixJob.id}` : "");
                  return `<td class="matrix-text-cell" data-label="Run">${escapeHtml(runText)}</td>`;
                }
                const stage = column;
                const cell = cells[stage.key] || matrixCell("blank");
                const current = activeRow && stage.key === activeStage ? " current-run-cell" : "";
                return `<td data-label="${escapeHtml(stage.label)}" title="${escapeHtml(cell.detail || stage.description)}"><span class="matrix-cell ${escapeHtml(matrixCellClass(cell))}${current}" data-matrix-stage="${escapeHtml(stage.key)}">${escapeHtml(matrixStatusLabel(cell))}</span></td>`;
              }).join("")}
            </tr>
          `;
        }).join("")}
      </tbody>
    </table>
  `;
  document.querySelectorAll("[data-matrix-index]").forEach((row) => {
    row.addEventListener("click", () => {
      state.selectedMatrixIndex = Number(row.dataset.matrixIndex);
      state.selectedMatrixKey = row.dataset.matrixKey;
      renderQuestionMatrix(state.questionMatrix);
    });
  });
  document.querySelectorAll("[data-matrix-sort]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      const key = button.dataset.matrixSort;
      state.matrixSort = state.matrixSort?.key === key
        ? { key, direction: state.matrixSort.direction === "asc" ? "desc" : "asc" }
        : { key, direction: key === "number" ? "asc" : "desc" };
      renderQuestionMatrix(state.questionMatrix);
    });
  });
  if (selectedRow) {
    renderMatrixDetail(selectedRow);
  } else {
    $("matrix-detail").innerHTML = '<div class="empty-state">No rows match the current matrix filters.</div>';
  }
}

function matrixRowElementForKey(key) {
  return Array.from(document.querySelectorAll("[data-matrix-key]")).find((row) => row.dataset.matrixKey === String(key || ""));
}

function updateQuestionMatrixLiveState() {
  const items = matrixItemsWithLiveGeneratedQuestions(state.questionMatrix);
  if (!items.length) return;
  if (!$("matrix-table")?.querySelector(".matrix-grid")) {
    renderQuestionMatrix(state.questionMatrix);
    return;
  }
  const { rows, totals } = getMatrixViewRows(items);
  const renderedKeys = Array.from(document.querySelectorAll("[data-matrix-key]")).map((row) => row.dataset.matrixKey);
  const nextKeys = rows.map((row) => String(row.item.key || ""));
  if (renderedKeys.length !== nextKeys.length || renderedKeys.some((key, index) => key !== nextKeys[index])) {
    renderQuestionMatrix(state.questionMatrix);
    return;
  }
  syncSelectedMatrixRow(rows);
  renderMatrixSummary(totals, rows.length);
  for (const { item, index, cells } of rows) {
    const rowElement = matrixRowElementForKey(item.key);
    if (!rowElement) {
      renderQuestionMatrix(state.questionMatrix);
      return;
    }
    rowElement.classList.toggle("selected", index === state.selectedMatrixIndex);
    rowElement.classList.toggle("current-run-row", isCurrentMatrixJobRow(item));
    const activeStage = currentMatrixStageKey();
    const activeRow = isCurrentMatrixJobRow(item);
    for (const stage of MATRIX_STAGES) {
      const cell = cells[stage.key] || matrixCell("blank");
      const cellElement = rowElement.querySelector(`[data-matrix-stage="${stage.key}"]`);
      if (!cellElement) continue;
      cellElement.className = `matrix-cell ${matrixCellClass(cell)}${activeRow && stage.key === activeStage ? " current-run-cell" : ""}`;
      cellElement.textContent = matrixStatusLabel(cell);
      cellElement.closest("td")?.setAttribute("title", cell.detail || stage.description);
    }
  }
}

function currentMatrixStageKey() {
  const job = state.matrixJob || {};
  if (job.mode === "column" && job.column && job.column !== "all") return job.column;
  return job.current_stage_key || (job.response_mode === "answer_with_citations" ? "answer" : "retrieval");
}

function isCurrentMatrixJobRow(item = {}) {
  const job = state.matrixJob || {};
  if (!["queued", "running"].includes(job.status)) return false;
  if (!job.current_dataset || item.dataset !== job.current_dataset) return false;
  if (!job.current_case_id && job.current_question_number) {
    return Number(item.question_number) === Number(job.current_question_number);
  }
  if (!job.current_case_id) return false;
  return item.key === (job.current_row_key || `${job.current_dataset}::${job.current_case_id}`);
}

const MATRIX_GENERATION_CONTROL_IDS = [
  "matrix-generation-task",
  "matrix-generation-family",
  "matrix-generation-count",
  "matrix-generation-offset",
  "matrix-generation-window",
  "matrix-generation-per-window",
  "matrix-generation-num-ctx",
  "matrix-generation-timeout",
  "matrix-generation-resume",
  "matrix-generation-prompt",
];

function readSavedMatrixGenerationDefaults() {
  try {
    const payload = JSON.parse(localStorage.getItem(MATRIX_GENERATION_DEFAULTS_KEY) || "{}");
    const defaults = payload && typeof payload === "object" ? payload : {};
    const savedPrompt = String(defaults["matrix-generation-prompt"] || "").trim();
    if (!savedPrompt || MATRIX_GENERATION_LEGACY_DEFAULT_PROMPTS.has(savedPrompt)) {
      defaults["matrix-generation-prompt"] = MATRIX_GENERATION_DEFAULT_PROMPT;
    }
    const savedNumCtx = String(defaults["matrix-generation-num-ctx"] || "").trim();
    if (!savedNumCtx || MATRIX_GENERATION_LEGACY_DEFAULT_NUM_CTX.has(savedNumCtx)) {
      defaults["matrix-generation-num-ctx"] = MATRIX_GENERATION_DEFAULT_NUM_CTX;
    }
    return defaults;
  } catch {
    return { "matrix-generation-prompt": MATRIX_GENERATION_DEFAULT_PROMPT, "matrix-generation-num-ctx": MATRIX_GENERATION_DEFAULT_NUM_CTX };
  }
}

function applyMatrixGenerationDefaults() {
  const defaults = readSavedMatrixGenerationDefaults();
  for (const id of MATRIX_GENERATION_CONTROL_IDS) {
    const node = $(id);
    if (!node || !(id in defaults)) continue;
    if (node.type === "checkbox") {
      node.checked = Boolean(defaults[id]);
    } else {
      node.value = String(defaults[id] ?? "");
    }
  }
}

function collectMatrixGenerationDefaults() {
  const defaults = {};
  for (const id of MATRIX_GENERATION_CONTROL_IDS) {
    const node = $(id);
    if (!node) continue;
    defaults[id] = node.type === "checkbox" ? Boolean(node.checked) : node.value;
  }
  return defaults;
}

function saveMatrixGenerationDefaults() {
  localStorage.setItem(MATRIX_GENERATION_DEFAULTS_KEY, JSON.stringify(collectMatrixGenerationDefaults()));
}

function setGenerationFieldEnabled(wrapper, enabled) {
  wrapper.hidden = !enabled;
  wrapper.querySelectorAll("input, select, textarea").forEach((control) => {
    control.disabled = !enabled;
  });
}

function updateMatrixGenerationControlVisibility() {
  const task = $("matrix-generation-task")?.value || "single_step_retrieval";
  const isSingleStep = task === "single_step_retrieval";
  document.querySelectorAll("[data-generation-field]").forEach((wrapper) => {
    const mode = wrapper.dataset.generationField;
    const enabled =
      mode === "always" ||
      (mode === "single" && isSingleStep) ||
      (mode === "multi" && !isSingleStep) ||
      (mode === "single-llm" && isSingleStep);
    setGenerationFieldEnabled(wrapper, enabled);
  });
}

function setupMatrixControls() {
  const savedAgentSelections = (() => { try { return JSON.parse(localStorage.getItem(AGENT_EVAL_SELECTIONS_KEY) || "{}"); } catch { return {}; } })();
  for (const [id, key] of [["agent-matrix-dataset", "dataset"], ["agent-matrix-limit", "limit"], ["agent-matrix-hops", "max_hops"], ["agent-matrix-corpus", "corpus_id"]]) {
    const node = $(id);
    if (node && savedAgentSelections[key] != null) node.value = String(savedAgentSelections[key]);
  }
  const select = $("matrix-column");
  if (select) {
    select.innerHTML = MATRIX_STAGES.map((stage) => `<option value="${escapeHtml(stage.key)}">${escapeHtml(stage.label)}</option>`).join("");
    select.value = "retrieval";
  }
  applyMatrixGenerationDefaults();
  MATRIX_GENERATION_CONTROL_IDS.forEach((id) => {
    $(id)?.addEventListener("input", () => {
      saveMatrixGenerationDefaults();
      updateMatrixGenerationControlVisibility();
    });
    $(id)?.addEventListener("change", () => {
      saveMatrixGenerationDefaults();
      updateMatrixGenerationControlVisibility();
    });
  });
  updateMatrixGenerationControlVisibility();
  $("agent-matrix-use-answerable-suite")?.addEventListener("click", () => {
    const dataset = "tests/fixtures/ljs8000_docling_v2_answerable_agent_eval_v1.jsonl";
    $("agent-matrix-dataset").value = dataset;
    $("agent-matrix-limit").value = "2";
    $("agent-matrix-hops").value = "6";
    $("agent-matrix-corpus").value = "rag_canary_ljs8000_docling_20261022_v2";
    const value = {
      dataset,
      limit: "2",
      max_hops: "6",
      corpus_id: "rag_canary_ljs8000_docling_20261022_v2",
      no_llm: Boolean($("agent-matrix-no-llm")?.checked),
    };
    localStorage.setItem(AGENT_EVAL_SELECTIONS_KEY, JSON.stringify(value));
    $("agent-matrix-status").textContent = "Source-verified suite selected";
  });
  ["agent-matrix-dataset", "agent-matrix-limit", "agent-matrix-hops", "agent-matrix-corpus", "agent-matrix-no-llm"].forEach((id) => {
    $(id)?.addEventListener("change", () => {
      const value = {};
      for (const [field, key] of [["agent-matrix-dataset", "dataset"], ["agent-matrix-limit", "limit"], ["agent-matrix-hops", "max_hops"], ["agent-matrix-corpus", "corpus_id"]]) value[key] = $(field)?.value || "";
      value.no_llm = Boolean($("agent-matrix-no-llm")?.checked);
      localStorage.setItem(AGENT_EVAL_SELECTIONS_KEY, JSON.stringify({ ...savedAgentSelections, ...value }));
    });
  });
  state.matrixVisibleColumns = { ...MATRIX_DEFAULT_VISIBLE_COLUMNS };
  state.matrixVisibleColumnsCustomized = false;
  renderMatrixColumnControls();
  $("matrix-run-all-bank")?.addEventListener("click", () => startMatrixJob({ mode: "all_bank" }));
  $("matrix-run-column")?.addEventListener("click", () => startMatrixJob({ mode: "column", column: $("matrix-column")?.value || "retrieval" }));
  $("matrix-generate-questions")?.addEventListener("click", startQuestionGenerationJob);
  $("matrix-clear-questions")?.addEventListener("click", clearGeneratedQuestions);
  $("matrix-reset-bank")?.addEventListener("click", resetQuestionBank);
  $("matrix-refresh")?.addEventListener("click", loadQuestionMatrix);
  // Reconcile even when a job starts after this page was opened. The SSE
  // watcher can only be attached after an active job is discovered; without
  // this watchdog an already-open page remained on the previous run forever.
  if (!state.questionMatrixRefreshTimer) {
    state.questionMatrixRefreshTimer = setInterval(() => {
      if (document.querySelector(".tab.active")?.dataset.tab !== "evaluation") return;
      loadQuestionMatrix().catch(console.error);
    }, QUESTION_MATRIX_REFRESH_MS);
  }
  $("matrix-clear-results")?.addEventListener("click", clearMatrixResults);
  $("matrix-stop")?.addEventListener("click", stopMatrixJob);
  ["matrix-filter-text", "matrix-filter-run", "matrix-filter-type", "matrix-filter-status"].forEach((id) => {
    $(id)?.addEventListener("input", () => {
      applyMatrixFiltersFromControls();
      if (state.questionMatrix) renderQuestionMatrix(state.questionMatrix);
    });
    $(id)?.addEventListener("change", () => {
      applyMatrixFiltersFromControls();
      if (state.questionMatrix) renderQuestionMatrix(state.questionMatrix);
    });
  });
  $("matrix-clear-filters")?.addEventListener("click", () => {
    ["matrix-filter-text", "matrix-filter-run", "matrix-filter-type", "matrix-filter-status"].forEach((id) => {
      if ($(id)) $(id).value = "";
    });
    state.matrixFilters = { text: "", run: "", type: "", anyStatus: "", stages: {} };
    renderMatrixColumnControls();
    if (state.questionMatrix) renderQuestionMatrix(state.questionMatrix);
  });
  $("matrix-column-picker")?.addEventListener("change", (event) => {
    const visibleKey = event.target.dataset.matrixVisible;
    const stageFilterKey = event.target.dataset.matrixStageFilter;
    if (visibleKey) {
      state.matrixVisibleColumns[visibleKey] = event.target.checked;
      state.matrixVisibleColumnsCustomized = true;
    }
    if (stageFilterKey) {
      state.matrixFilters.stages[stageFilterKey] = event.target.value;
    }
    if (state.questionMatrix) renderQuestionMatrix(state.questionMatrix);
  });
  renderMatrixJobStatus(null);
}

function setMatrixControlsBusy(busy) {
  ["matrix-run-all-bank", "matrix-run-column", "matrix-clear-results", "matrix-generate-questions", "matrix-clear-questions", "matrix-reset-bank"].forEach((id) => {
    const button = $(id);
    if (button) button.disabled = busy;
  });
  const stopButton = $("matrix-stop");
  if (stopButton) stopButton.disabled = !busy;
  ["matrix-column", "matrix-use-model-judge", "matrix-stop-on-answer-failure"].forEach((id) => {
    const control = $(id);
    if (control) control.disabled = busy;
  });
}

function renderMatrixJobStatus(job) {
  const node = $("matrix-action-status");
  if (!node) return;
  renderMatrixRunOverview(job);
  renderAgentQuestionDrawerStatus();
  if (!job) {
    node.className = "empty-state";
    node.textContent = "No matrix job running.";
    setMatrixControlsBusy(false);
    return;
  }
  const completed = Number(job.completed_datasets || 0);
  const total = Number(job.dataset_count || 0);
  const modeLabel = job.mode === "generate_questions"
    ? "Generate questions"
    : (job.mode === "column" ? `Column: ${MATRIX_STAGES.find((stage) => stage.key === job.column)?.label || job.column}` : "All bank");
  const judgeText = job.use_model_judge ? "model judge on" : "model judge off";
  const stopText = job.response_mode === "answer_with_citations"
    ? (job.stop_on_answer_failure ? "stop on answer failure" : "continue after answer failures")
    : "";
  const generationText = job.generation
    ? `${job.generation.retrieval_task === "multi_step_retrieval" ? "multi-step" : "single-step"} | ${job.generation.max_questions || 0} questions | offset ${job.generation.chunk_offset || 0} | attempt window ${job.generation.chunk_window || "all"} | ${job.generation.previous_question_dataset_count || 0} history files`
    : "";
  const questionText = job.current_question_number ? `question ${job.current_question_number}` : "";
  const recoveredText = job.recovered ? "recovered after UI restart" : "";
  const recentEvents = Array.isArray(job.events) ? job.events.slice(-6) : [];
  const generatedQuestions = Array.isArray(job.generated_questions) ? job.generated_questions : [];
  const visibleQuestions = generatedQuestions.slice(-25).reverse();
  const eventDetailText = (event) => {
    const preview = Array.isArray(event.preview)
      ? event.preview.map((item) => readableValue(item)).filter(Boolean).join(", ")
      : readableValue(event.preview);
    return [
      readableValue(event.matrix_key || event.step),
      readableValue(event.label || event.status),
      event.question_number ? `q${readableValue(event.question_number)}` : "",
      event.generated_count != null ? `${readableValue(event.generated_count)} generated` : "",
      event.accepted_count != null ? `${readableValue(event.accepted_count)} accepted` : "",
      event.approved != null ? `approved: ${Boolean(event.approved)}` : "",
      event.done ? "done" : "",
      readableValue(event.question || preview || event.feedback || event.reason),
      readableValue(event.source_filename),
    ].filter(Boolean).join(" | ");
  };
  node.className = job.status === "failed" ? "error-box" : "empty-state";
  node.innerHTML = `
    <strong>${escapeHtml(modeLabel)} ${escapeHtml(job.status || "queued")}</strong>
    <span>${escapeHtml(generationText || [
      `${completed}/${total} datasets`,
      job.response_mode || "",
      judgeText,
      stopText,
    ].filter(Boolean).join(" | "))}</span>
    ${job.current_dataset ? `<small>${escapeHtml([job.current_dataset, questionText].filter(Boolean).join(" | "))}</small>` : ""}
    ${job.event_log_path ? `<small>${escapeHtml(`history: ${job.event_log_path}`)}</small>` : ""}
    ${recoveredText ? `<small>${escapeHtml(recoveredText)}</small>` : ""}
    ${job.error ? `<small>${escapeHtml(job.error)}</small>` : ""}
    ${recentEvents.length ? `
      <ol class="matrix-event-tail">
        ${recentEvents.map((event) => `
          <li>
            <span>${escapeHtml(event.timestamp || "")}</span>
            <strong>${escapeHtml(event.event || "")}</strong>
            <small>${escapeHtml(eventDetailText(event))}</small>
          </li>
        `).join("")}
      </ol>
    ` : ""}
    ${visibleQuestions.length ? `
      <div class="generated-question-list">
        <strong>Generated questions (${Number(job.generated_question_count || generatedQuestions.length)})</strong>
        <ol>
          ${visibleQuestions.map((item) => `
            <li>
              <span>
                <span class="matrix-cell ${escapeHtml(item.review_status === "accepted" || item.status === "accepted" ? "pass" : "blank")}">${escapeHtml(item.review_label || (item.review_status === "accepted" || item.status === "accepted" ? "ACCEPT" : "PENDING"))}</span>
                ${escapeHtml(item.question || "")}
              </span>
              <small>${escapeHtml([item.source_filename, item.section_path, item.chunk_id, item.intent].filter(Boolean).join(" | "))}</small>
            </li>
          `).join("")}
        </ol>
      </div>
    ` : ""}
  `;
  const busy = ["queued", "running", "stopping"].includes(job.status);
  setMatrixControlsBusy(busy);
  const fullAgentButton = $("run-full-agent-evaluation");
  if (fullAgentButton) {
    fullAgentButton.disabled = busy;
    fullAgentButton.setAttribute("aria-busy", busy ? "true" : "false");
    fullAgentButton.textContent = busy && job.evaluation_engine === "react_controller"
      ? "Full Agent Running"
      : "Run full agent evaluation";
  }
}

async function pollMatrixJob(jobId) {
  try {
    const job = await localJson(`/local/question-matrix/jobs/${encodeURIComponent(jobId)}`);
    state.matrixJob = job;
    renderMatrixJobStatus(job);
    renderAgentQuestionDrawerStatus();
    if (state.questionMatrix) updateQuestionMatrixLiveState();
    if (["queued", "running", "stopping"].includes(job.status)) {
      state.matrixJobTimer = setTimeout(() => pollMatrixJob(jobId), MATRIX_JOB_POLL_MS);
      return;
    }
    if (job.current_row_key) state.selectedMatrixKey = job.current_row_key;
    await loadQuestionMatrix();
    await loadAgentChatQuestionPresets();
  } catch (error) {
    renderMatrixJobStatus({ status: "failed", error: error.message, dataset_count: state.matrixJob?.dataset_count || 0, completed_datasets: state.matrixJob?.completed_datasets || 0 });
  }
}

function applyQuestionMatrixEnvelope(envelope) {
  const job = state.matrixJob;
  if (!job || job.id !== envelope.run_id) return;
  const payload = envelope.payload || {};
  job.status = envelope.status || job.status;
  if (envelope.phase === "matrix_cell") {
    const caseId = String(payload.case_id || "");
    const matrixKey = String(payload.matrix_key || "");
    if (caseId && matrixKey) {
      job.live_cells ||= {};
      job.live_cells[caseId] ||= {};
      job.live_cells[caseId][matrixKey] = {
        ...(payload.cell || {}),
        status: "provisional",
        final_status: ["pass", "fail"].includes(payload.cell?.status) ? payload.cell.status : undefined,
        label: ["pass", "fail"].includes(payload.cell?.status) ? `${payload.cell.status.toUpperCase()}*` : "LIVE",
        detail: `${payload.cell?.detail || payload.cell?.label || matrixKey} · provisional until terminal reconciliation`,
      };
      job.current_row_key = caseId;
      job.current_stage_key = matrixKey;
    }
  } else if (payload.event) {
    job.events = [...(job.events || []), payload].slice(-200);
    if (payload.case_id != null) job.current_case_id = payload.case_id;
    if (payload.dataset != null) job.current_dataset = payload.dataset;
    if (payload.matrix_key != null) job.current_stage_key = payload.matrix_key;
    if (payload.question_number != null) job.current_question_number = payload.question_number;
    // The SSE stream can deliver a terminal case event before the next
    // persisted job snapshot. Keep the visible counters aligned with the
    // authoritative job contract instead of leaving Overview/Workbench one
    // case behind while the run is still healthy.
    if (payload.event === "case_completed") {
      job._completedEventKeys ||= new Set();
      const completedKey = [payload.dataset || "", payload.case_id || "", payload.question_number || ""].join("::");
      if (!job._completedEventKeys.has(completedKey)) {
        job._completedEventKeys.add(completedKey);
        const eventCompleted = Number(payload.completed_questions);
        const currentCompleted = Number(job.completed_questions || 0);
        job.completed_questions = Number.isFinite(eventCompleted) && eventCompleted >= 0
          ? Math.max(currentCompleted, eventCompleted)
          : currentCompleted + 1;
      }
      if (payload.completed_datasets != null) job.completed_datasets = Number(payload.completed_datasets);
    }
  }
  renderMatrixJobStatus(job);
  renderAgentQuestionDrawerStatus();
  if (state.questionMatrix) updateQuestionMatrixLiveState();
}

function watchMatrixJob(jobId) {
  if (state.matrixJobTimer) clearTimeout(state.matrixJobTimer);
  state.matrixJobTimer = null;
  return streamRunEvents(jobId, {
    streamKey: "question-matrix",
    onEvent: applyQuestionMatrixEnvelope,
    reconcile: async () => {
      state.matrixJob = await localJson(`/local/question-matrix/jobs/${encodeURIComponent(jobId)}`);
      renderMatrixJobStatus(state.matrixJob);
      renderAgentQuestionDrawerStatus();
      if (state.matrixJob.current_row_key) state.selectedMatrixKey = state.matrixJob.current_row_key;
      if (!$('question-matrix-workspace')?.hidden) await loadQuestionMatrix();
      await loadPipelineComponentSuite();
      if (!["queued", "running", "stopping"].includes(String(state.matrixJob.status || ""))) {
        await loadAgentChatQuestionPresets();
      }
    },
    fallback: async () => pollMatrixJob(jobId),
  });
}

async function adoptExistingQuestionMatrixJob(error) {
  const detail = String(error?.payload?.detail || error?.message || "");
  if (!/matrix job .* is already running/i.test(detail)) return false;
  const match = detail.match(/Matrix job\s+([A-Za-z0-9._-]+)\s+is already running/i);
  const jobId = match?.[1] || "";
  try {
    if (jobId) {
      const job = await localJson(`/local/question-matrix/jobs/${encodeURIComponent(jobId)}`);
      state.matrixJob = job;
      renderMatrixJobStatus(job);
      renderAgentQuestionDrawerStatus();
      if (["queued", "running", "stopping"].includes(String(job.status || ""))) {
        watchMatrixJob(job.id).catch(console.error);
      }
      return true;
    }
    // If the API did not include the active ID, use the authoritative matrix
    // payload, which carries active_job when one exists.
    await loadQuestionMatrix();
    await loadAgentChatQuestionPresets();
    return Boolean(state.matrixJob && ["queued", "running", "stopping"].includes(String(state.matrixJob.status || "")));
  } catch (_) {
    return false;
  }
}

async function startMatrixJob({ mode, column = "retrieval" }) {
  if (state.matrixJob && ["queued", "running", "stopping"].includes(state.matrixJob.status)) {
    renderMatrixJobStatus(state.matrixJob);
    return { job: state.matrixJob, reused: true };
  }
  if (state.matrixJobTimer) clearTimeout(state.matrixJobTimer);
  const useModelJudge = Boolean($("matrix-use-model-judge")?.checked);
  const stopOnAnswerFailure = Boolean($("matrix-stop-on-answer-failure")?.checked);
  renderMatrixJobStatus({ status: "queued", mode, column: mode === "column" ? column : "all", corpus_id: selectedCorpusId(), use_model_judge: useModelJudge, stop_on_answer_failure: stopOnAnswerFailure, dataset_count: 0, completed_datasets: 0 });
  try {
    const job = await localPostJson("/local/question-matrix/run", {
      mode,
      column,
      corpus_id: selectedCorpusId(),
      use_model_judge: useModelJudge,
      stop_on_answer_failure: stopOnAnswerFailure,
    });
    state.matrixJob = job;
    renderMatrixJobStatus(job);
    watchMatrixJob(job.id).catch((error) => renderMatrixJobStatus({ ...job, status: "failed", error: error.message }));
    return { job, reused: false };
  } catch (error) {
    if (await adoptExistingQuestionMatrixJob(error)) return { job: state.matrixJob, reused: true };
    renderMatrixJobStatus({ status: "failed", mode, column, corpus_id: selectedCorpusId(), use_model_judge: useModelJudge, stop_on_answer_failure: stopOnAnswerFailure, error: error.message, dataset_count: 0, completed_datasets: 0 });
    return { job: null, reused: false, error };
  }
}

function intFromControl(id, fallback) {
  const value = Number.parseInt($(id)?.value || "", 10);
  return Number.isFinite(value) ? value : fallback;
}

function questionGenerationPayload() {
  const retrievalTask = $("matrix-generation-task")?.value || "single_step_retrieval";
  const isSingleStep = retrievalTask === "single_step_retrieval";
  return {
    retrieval_task: retrievalTask,
    multi_step_case_family: isSingleStep ? "all" : ($("matrix-generation-family")?.value || "all"),
    max_questions: intFromControl("matrix-generation-count", 20),
    chunk_offset: intFromControl("matrix-generation-offset", 0),
    chunk_window: intFromControl("matrix-generation-window", 0),
    questions_per_window: isSingleStep ? intFromControl("matrix-generation-per-window", 1) : 1,
    num_ctx: isSingleStep ? intFromControl("matrix-generation-num-ctx", Number(MATRIX_GENERATION_DEFAULT_NUM_CTX)) : 0,
    per_query_timeout_seconds: intFromControl("matrix-generation-timeout", 60),
    warmup_queries: 0,
    resume_previous_questions: isSingleStep && Boolean($("matrix-generation-resume")?.checked),
    use_llm_generation: isSingleStep,
    prompt_guidance: isSingleStep ? ($("matrix-generation-prompt")?.value || "") : "",
    corpus_id: selectedCorpusId(),
  };
}

async function startQuestionGenerationJob() {
  if (state.matrixJob && ["queued", "running", "stopping"].includes(state.matrixJob.status)) {
    renderMatrixJobStatus(state.matrixJob);
    return;
  }
  if (state.matrixJobTimer) clearTimeout(state.matrixJobTimer);
  const payload = questionGenerationPayload();
  renderMatrixJobStatus({ status: "queued", mode: "generate_questions", generation: payload, dataset_count: 1, completed_datasets: 0 });
  try {
    const job = await localPostJson("/local/question-matrix/generate", payload);
    state.matrixJob = job;
    renderMatrixJobStatus(job);
    watchMatrixJob(job.id).catch((error) => renderMatrixJobStatus({ ...job, status: "failed", error: error.message }));
  } catch (error) {
    renderMatrixJobStatus({ status: "failed", mode: "generate_questions", generation: payload, error: error.message, dataset_count: 1, completed_datasets: 0 });
  }
}

async function stopMatrixJob() {
  const jobId = state.matrixJob?.id;
  if (!jobId || !["queued", "running", "stopping"].includes(state.matrixJob?.status)) return;
  try {
    const job = await localPostJson(`/local/question-matrix/jobs/${encodeURIComponent(jobId)}/stop`, {});
    state.matrixJob = job;
    renderMatrixJobStatus(job);
    watchMatrixJob(jobId).catch((error) => renderMatrixJobStatus({ ...job, status: "failed", error: error.message }));
  } catch (error) {
    renderMatrixJobStatus({ ...state.matrixJob, status: "failed", error: error.message });
  }
}

async function clearMatrixResults() {
  if (state.matrixJob && ["queued", "running", "stopping"].includes(state.matrixJob.status)) {
    renderMatrixJobStatus(state.matrixJob);
    return;
  }
  if (!window.confirm("Clear saved matrix results and job history?")) return;
  try {
    const result = await localPostJson("/local/question-matrix/clear", {});
    if (state.matrixJobTimer) clearTimeout(state.matrixJobTimer);
    state.matrixJobTimer = null;
    state.matrixJob = null;
    renderMatrixJobStatus(null);
    await loadQuestionMatrix();
    $("matrix-action-status").textContent = `Cleared ${result.total_deleted || 0} saved result file(s).`;
  } catch (error) {
    renderMatrixJobStatus({ status: "failed", error: error.message, dataset_count: 0, completed_datasets: 0 });
  }
}

async function clearGeneratedQuestions() {
  if (state.matrixJob && ["queued", "running", "stopping"].includes(state.matrixJob.status)) {
    renderMatrixJobStatus(state.matrixJob);
    return;
  }
  if (!window.confirm("Clear all questions from the matrix view? Question-bank files and the manifest will be kept.")) return;
  try {
    const result = await localPostJson("/local/question-matrix/questions/clear", {});
    if (state.matrixJobTimer) clearTimeout(state.matrixJobTimer);
    state.matrixJobTimer = null;
    state.matrixJob = null;
    state.selectedMatrixKey = null;
    state.selectedMatrixIndex = 0;
    const resumeControl = $("matrix-generation-resume");
    if (resumeControl) {
      resumeControl.checked = false;
      saveMatrixGenerationDefaults();
    }
    renderMatrixJobStatus(null);
    await loadQuestionMatrix();
    $("matrix-action-status").textContent = `Cleared question list. Removed ${result.total_deleted || 0} generated question dataset(s).`;
  } catch (error) {
    renderMatrixJobStatus({ status: "failed", error: error.message, dataset_count: 0, completed_datasets: 0 });
  }
}

async function resetQuestionBank() {
  if (state.matrixJob && ["queued", "running", "stopping"].includes(state.matrixJob.status)) {
    renderMatrixJobStatus(state.matrixJob);
    return;
  }
  const confirmation = window.prompt("This will reset the official question bank and move listed bank files into a timestamped backup folder. Type RESET BANK to continue.");
  if (confirmation !== "RESET BANK") return;
  try {
    const result = await localPostJson("/local/question-matrix/bank/reset", {});
    if (state.matrixJobTimer) clearTimeout(state.matrixJobTimer);
    state.matrixJobTimer = null;
    state.matrixJob = null;
    state.selectedMatrixKey = null;
    state.selectedMatrixIndex = 0;
    renderMatrixJobStatus(null);
    await loadQuestionMatrix();
    $("matrix-action-status").textContent = `Reset question bank. Moved ${result.total_moved || 0} file(s) to ${result.backup_dir || "backup"}.`;
  } catch (error) {
    renderMatrixJobStatus({ status: "failed", error: error.message, dataset_count: 0, completed_datasets: 0 });
  }
}

function renderMatrixDetail(row) {
  if (!row) {
    $("matrix-detail").innerHTML = "";
    return;
  }
  const item = row.item || {};
  const liveCells = state.matrixJob?.live_cells?.[item.key];
  const liveResult = state.matrixJob?.live_results?.[item.key];
  const liveEvents = Array.isArray(state.matrixJob?.events)
    ? state.matrixJob.events.filter((event) => event.case_id === item.key).slice(-20)
    : [];
  const isLiveRow = Boolean(liveCells);
  const latestItem = liveResult
    ? {
        evaluation: liveResult.evaluation,
        answer: liveResult.answer,
        answer_evaluation: liveResult.answer_evaluation,
        query_debug_result: liveResult.query_debug_result,
      }
    : item.latest_result
    ? {
        evaluation: item.latest_result.evaluation,
        answer: item.latest_result.answer,
        answer_evaluation: item.latest_result.answer_evaluation,
        query_debug_result: item.latest_result.query_debug_result,
      }
    : item;
  const hasSavedRetrieval = latestItem.evaluation && Object.keys(latestItem.evaluation).length > 0;
  const hasSavedAnswerEval = latestItem.answer_evaluation && Object.keys(latestItem.answer_evaluation).length > 0;
  const generatedAnswer = latestItem.answer || latestItem.query_debug_result?.answer || {};
  const retrieval = isLiveRow && !hasSavedRetrieval
    ? {
        source: "live matrix cells",
        retrieval: row.cells.retrieval || matrixCell("blank"),
        dense: row.cells.dense || matrixCell("blank"),
        sparse: row.cells.sparse || matrixCell("blank"),
        special: row.cells.special || matrixCell("blank"),
        fuse: row.cells.fuse || matrixCell("blank"),
        rerank: row.cells.rerank || matrixCell("blank"),
        context: row.cells.assemble || matrixCell("blank"),
        doc_select: row.cells.metadata || matrixCell("blank"),
      }
    : itemRetrievalEvaluation(latestItem);
  const answerEval = isLiveRow && !hasSavedAnswerEval
    ? {
        source: "live matrix cells",
        relevance: row.cells.relevance || matrixCell("blank"),
        summaries: row.cells.summaries || matrixCell("blank"),
        generation: row.cells.generation || matrixCell("blank"),
        answer_docs: row.cells.answer_docs || matrixCell("blank"),
        citations: row.cells.citations || matrixCell("blank"),
        terms: row.cells.terms || matrixCell("blank"),
        answer: row.cells.answer || matrixCell("blank"),
      }
    : latestItem.answer_evaluation || {};
  const diagnosticJudge = answerEval.llm_required_information || answerEval.term_check?.llm_required_information || null;
  const debugResult = latestItem.query_debug_result || {};
  const pipelineStages = Array.isArray(debugResult.stages) ? debugResult.stages : [];
  const caseData = item.case || latestItem.case || {};
  const latestRunText = item.latest_result?.run_id || (isLiveRow && state.matrixJob?.id ? `live ${state.matrixJob.id}` : "not scored yet");
  $("matrix-detail").innerHTML = `
    <section class="detail">
      <h3>Question ${row.index + 1}</h3>
      <p class="question">${escapeHtml(caseData.query || item.query || "")}</p>
      <dl>
        <dt>Dataset</dt><dd>${escapeHtml(item.dataset || "")}</dd>
        <dt>Dataset #</dt><dd>${escapeHtml(item.question_number || "")}</dd>
        <dt>Latest Run</dt><dd>${escapeHtml(latestRunText)}</dd>
        <dt>Source</dt><dd>${escapeHtml(caseData.source_filename || "")}</dd>
      </dl>
      <div class="matrix-cell-details">
        ${(() => {
          const typeInfo = questionTypeInfo(item);
          return `<div class="matrix-cell-detail"><span>Type</span><strong>${escapeHtml(typeInfo.label)}</strong><small>${escapeHtml(typeInfo.detail)}</small></div>`;
        })()}
        ${MATRIX_STAGES.map((stage) => {
          const cell = row.cells[stage.key] || matrixCell("blank");
          const displayStatus = cell.label || (cell.status === "blank" ? "N/A" : cell.status);
          return `<div class="matrix-cell-detail ${escapeHtml(cell.status)}"><span>${escapeHtml(stage.label)}</span><strong>${escapeHtml(displayStatus)}</strong><small>${escapeHtml(cell.detail || stage.description)}</small></div>`;
        }).join("")}
      </div>
      <div class="split">
        <div>
          <h4>Retrieval Evaluation</h4>
          <pre>${escapeHtml(JSON.stringify(retrieval, null, 2))}</pre>
        </div>
        <div>
          <h4>Answer Evaluation</h4>
          <pre>${escapeHtml(JSON.stringify(answerEval, null, 2))}</pre>
        </div>
      </div>
      ${generatedAnswer.answer ? `
        <h4>Generated Answer</h4>
        <p class="answer-text">${escapeHtml(generatedAnswer.answer)}</p>
        ${renderAnswerValidationOutcome(generatedAnswer)}
        ${Array.isArray(generatedAnswer.warnings) && generatedAnswer.warnings.length ? `<div class="empty-state">${escapeHtml(generatedAnswer.warnings.filter((warning) => warning !== ANSWER_VALIDATION_FALLBACK_WARNING).join(" "))}</div>` : ""}
        ${Array.isArray(generatedAnswer.citations) && generatedAnswer.citations.length ? `<h4>Citations</h4>${renderCitations(generatedAnswer.citations)}` : ""}
        <details>
          <summary>Raw answer JSON</summary>
          <pre>${escapeHtml(JSON.stringify(generatedAnswer, null, 2))}</pre>
        </details>
      ` : isLiveRow ? '<div class="empty-state">No generated answer recorded for this row yet.</div>' : ""}
      ${diagnosticJudge ? `
        <h4>Diagnostic Model Judge</h4>
        <pre>${escapeHtml(JSON.stringify(diagnosticJudge, null, 2))}</pre>
      ` : ""}
      ${pipelineStages.length ? `
        <h4>Pipeline Stages</h4>
        <table>
          <thead><tr><th>Stage</th><th>Samples</th><th>Duration</th></tr></thead>
          <tbody>
            ${pipelineStages.map((stage) => `
              <tr>
                <td data-label="Stage">${escapeHtml(stage.label || stage.name)}</td>
                <td data-label="Samples">${escapeHtml((stage.samples || []).length)}</td>
                <td data-label="Duration">${escapeHtml(debugResult.step_timings_ms?.[stage.name] != null ? `${debugResult.step_timings_ms[stage.name]} ms` : "")}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      ` : isLiveRow ? "" : '<div class="empty-state">No debug pipeline stages were stored for this result.</div>'}
      ${liveEvents.length ? `
        <h4>Live Job Events</h4>
        <table>
          <thead><tr><th>Time</th><th>Event</th><th>Stage</th><th>Status</th></tr></thead>
          <tbody>
            ${liveEvents.map((event) => `
              <tr>
                <td data-label="Time">${escapeHtml(event.timestamp || "")}</td>
                <td data-label="Event">${escapeHtml(event.event || "")}</td>
                <td data-label="Stage">${escapeHtml(event.matrix_key || event.step || "")}</td>
                <td data-label="Status">${escapeHtml([event.label || event.status, event.detail].filter(Boolean).join(" | "))}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      ` : isLiveRow ? '<div class="empty-state">No live events recorded for this row yet.</div>' : ""}
    </section>
  `;
}

function scheduleExternalEvaluationRefresh() {
  if (state.externalEvalTimer) clearTimeout(state.externalEvalTimer);
  state.externalEvalTimer = setTimeout(() => {
    state.externalEvalTimer = null;
    loadQuestionMatrix().catch(console.error);
  }, 50);
}

async function pollExternalEvaluation(runId) {
  const payload = await localJson(corpusScopedPath("/local/question-matrix"));
  state.questionMatrix = payload;
  renderQuestionMatrix(payload);
  const currentRun = payload.current_run;
  if (currentRun?.id === runId && currentRun.status === "running") {
    state.externalEvalTimer = setTimeout(() => pollExternalEvaluation(runId).catch(console.error), MATRIX_JOB_POLL_MS);
  }
}

function watchExternalEvaluation(runId) {
  return streamRunEvents(runId, {
    streamKey: "external-evaluation",
    onEvent: scheduleExternalEvaluationRefresh,
    reconcile: async () => loadQuestionMatrix(),
    fallback: async () => pollExternalEvaluation(runId),
  });
}

async function loadQuestionMatrix() {
  if (state.questionMatrixLoadPromise) return state.questionMatrixLoadPromise;
  const request = loadQuestionMatrixOnce();
  state.questionMatrixLoadPromise = request;
  try {
    return await request;
  } finally {
    if (state.questionMatrixLoadPromise === request) state.questionMatrixLoadPromise = null;
  }
}

async function loadQuestionMatrixOnce() {
  const loadVersion = ++state.questionMatrixLoadVersion;
  // Keep the currently rendered cards visible while a background refresh is
  // in flight. Replacing them with a loading label every few seconds made
  // live status cards visibly flicker.
  if (!state.questionMatrix) {
    $("matrix-summary").className = "matrix-summary empty-state";
    $("matrix-summary").textContent = "Loading question bank matrix...";
  }
  try {
    const payload = await localJson(corpusScopedPath("/local/question-matrix"));
    if (loadVersion !== state.questionMatrixLoadVersion) return;
    state.questionMatrix = payload;
    const liveJob = payload.active_job && String(payload.active_job.id || "").trim()
      ? payload.active_job
      : null;
    if (liveJob) {
      const wasDifferentJob = state.matrixJob?.id !== liveJob.id;
      state.matrixJob = liveJob;
      renderMatrixJobStatus(liveJob);
      if (["queued", "running", "stopping"].includes(liveJob.status) && (wasDifferentJob || !state.realtimeStreams["question-matrix"])) {
        if (state.matrixJobTimer) clearTimeout(state.matrixJobTimer);
        watchMatrixJob(liveJob.id).catch(console.error);
      }
    } else {
      // The server payload is authoritative. Do not retain a prior job in
      // memory when the server reports no active job; retaining it made the
      // page display an old completed run as if it were current.
      state.matrixJob = null;
      renderMatrixJobStatus(null);
    }
    renderQuestionMatrix(payload);
    const currentRun = payload.current_run;
    const activeExternalStream = state.realtimeStreams["external-evaluation"];
    if (currentRun?.status === "running" && activeExternalStream?.runId !== currentRun.id) {
      watchExternalEvaluation(currentRun.id).catch(console.error);
    } else if (currentRun?.status !== "running" && activeExternalStream) {
      closeRunEventStream("external-evaluation");
    }
  } catch (error) {
    if (loadVersion !== state.questionMatrixLoadVersion) return;
    $("matrix-summary").className = "matrix-summary empty-state";
    $("matrix-summary").innerHTML = `<div class="error-box">${escapeHtml(error.message)}</div>`;
    $("matrix-table").innerHTML = "";
    $("matrix-detail").innerHTML = "";
  }
}

function renderEvalTable(payload) {
  const items = payload?.items || [];
  if (!items.length) {
    $("eval-table").innerHTML = '<div class="empty-state">No evaluation items returned.</div>';
    $("eval-detail").innerHTML = "";
    return;
  }
  $("eval-table").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>Question</th>
          <th>Retrieval</th>
          <th>Rank</th>
          <th>Answer</th>
          <th>Failures</th>
          <th>Answer Preview</th>
        </tr>
      </thead>
      <tbody>
        ${items
          .map((item, index) => {
            const retrieval = itemRetrievalEvaluation(item);
            const answerEval = item.answer_evaluation || {};
            const selected = index === state.selectedEvalIndex ? " selected" : "";
            return `
              <tr class="clickable${selected}" data-eval-index="${index}">
                <td data-label="#">${index + 1}</td>
                <td data-label="Question">${escapeHtml(item.case?.query)}</td>
                <td data-label="Retrieval"><span class="badge ${retrieval.passed ? "pass" : "fail"}">${retrieval.passed ? "pass" : "fail"}</span></td>
                <td data-label="Rank">${escapeHtml(retrieval.rank ?? "not found")}</td>
                <td data-label="Answer"><span class="badge ${answerEval.passed ? "pass" : "fail"}">${answerEval.passed ? "pass" : "fail"}</span></td>
                <td data-label="Failures">${escapeHtml((answerEval.failure_reasons || []).join(", "))}</td>
                <td data-label="Answer Preview">${escapeHtml(shortText(item.answer?.answer, 180))}</td>
              </tr>
            `;
          })
          .join("")}
      </tbody>
    </table>
  `;
  document.querySelectorAll("[data-eval-index]").forEach((row) => {
    row.addEventListener("click", () => {
      state.selectedEvalIndex = Number(row.dataset.evalIndex);
      renderEval(state.currentEval);
    });
  });
}

function renderList(items) {
  if (!items?.length) return '<span class="muted">none</span>';
  return `<ul>${items.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`;
}

function statusCount(rows = [], status) {
  return rows
    .filter((item) => item.status === status || item.ingest_status === status)
    .reduce((total, item) => total + Number(item.count || 0), 0);
}

function renderCitations(citations = []) {
  if (!citations.length) return '<div class="muted">No citations returned.</div>';
  return `
    <table>
      <thead><tr><th>Document</th><th>Chunk</th><th>Pages</th></tr></thead>
      <tbody>
        ${citations
          .map(
            (citation) => `
              <tr>
                <td data-label="Document">${escapeHtml(citation.document_id)}</td>
                <td data-label="Chunk">${escapeHtml(citation.chunk_id)}</td>
                <td data-label="Pages">${escapeHtml((citation.pages || []).join(", "))}</td>
              </tr>
            `,
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderEvidenceGap(gap) {
  if (!gap || gap.status !== "insufficient") return "";
  const missing = gap.missing_facets?.length
    ? `<div><strong>Missing facets:</strong> ${escapeHtml(gap.missing_facets.join(", "))}</div>`
    : "";
  const errors = gap.retrieval_errors?.length
    ? `<div><strong>Search limits:</strong> ${renderList(gap.retrieval_errors)}</div>`
    : "";
  return `<div class="evidence-gap"><strong>Why no answer was returned</strong><p>${escapeHtml(gap.reason || "The evidence contract was not satisfied.")}</p>${missing}${errors}<div><strong>Passages reviewed:</strong> ${Number(gap.candidate_passage_count || 0)} · <strong>Citations:</strong> ${Number(gap.citation_count || 0)}</div><p><strong>Next step:</strong> ${escapeHtml(gap.next_step || "Provide more specific product, version, or facet information.")}</p></div>`;
}

const ANSWER_VALIDATION_FALLBACK_WARNING = "Generated answer was not sufficiently supported by retrieved evidence; using retrieval-grounded fallback.";

function answerValidationFailureLabel(reason) {
  const labels = {
    answer_evidence_overlap: "answer wording did not sufficiently overlap the retained evidence",
    answer_too_terse_for_structured_evidence: "answer was too brief for the structured evidence",
    abstention_replaced_by_multiple_grounded_passages: "answer abstained even though multiple grounded passages were available",
    comparison_answer_overcautious: "answer was overcautious for a comparison request",
    citation_quote_not_supported: "one or more citation quotes did not match the cited chunk",
    answer_relationship_not_supported: "the stated relationship was not proven by the cited evidence",
    troubleshooting_anchor_missing: "the answer did not preserve the troubleshooting anchor",
    matching_troubleshooting_row_missing: "the answer did not use the matching troubleshooting row",
    comparison_troubleshooting_side_row_missing: "the answer omitted a required troubleshooting side",
    comparison_model_side_missing: "the answer omitted a retrieved model side",
    quantity_request_not_addressed: "the requested quantity was not addressed",
    configuration_location_not_addressed: "the requested configuration location was not addressed",
  };
  return labels[reason] || String(reason || "an unspecified final-answer check").replaceAll("_", " ");
}

function renderAnswerValidationOutcome(answer = {}) {
  const gap = answer?.evidence_gap || {};
  if (gap.status !== "fallback_applied") return "";
  const accepted = gap.fallback_accepted === true && gap.final_status === "grounded_fallback_accepted";
  const failures = Array.isArray(gap.validation_failures) ? gap.validation_failures : [];
  const fallbackFailures = Array.isArray(gap.fallback_validation_failures) ? gap.fallback_validation_failures : [];
  const original = failures.length
    ? `<ul>${failures.map((reason) => `<li>${escapeHtml(answerValidationFailureLabel(reason))}</li>`).join("")}</ul>`
    : "<p>No individual validator detail was recorded for the original answer.</p>";
  const remaining = fallbackFailures.length
    ? `<p><strong>Remaining fallback checks:</strong></p><ul>${fallbackFailures.map((reason) => `<li>${escapeHtml(answerValidationFailureLabel(reason))}</li>`).join("")}</ul>`
    : "";
  return `<section class="answer-validation-outcome ${accepted ? "accepted" : "review"}" aria-live="polite">
    <div class="answer-validation-title"><span class="answer-validation-icon">${accepted ? "✓" : "!"}</span><strong>${accepted ? "Grounded fallback accepted" : "Fallback requires review"}</strong></div>
    <p>The controller-confirmed evidence was retained. The original generated answer was replaced because it failed these final-answer checks:</p>
    ${original}
    ${remaining}
  </section>`;
}

function renderTopResults(results = []) {
  if (!results.length) return '<div class="empty-state">No top search results recorded.</div>';
  return `
    <table>
      <thead><tr><th>Rank</th><th>Score</th><th>Title</th><th>Pages</th><th>Preview</th></tr></thead>
      <tbody>
        ${results
          .map(
            (result, index) => `
              <tr>
                <td data-label="Rank">${index + 1}</td>
                <td data-label="Score">${Number(result.score ?? 0).toFixed(4)}</td>
                <td data-label="Title">${escapeHtml(result.title)}</td>
                <td data-label="Pages">${escapeHtml((result.pages || []).join(", "))}</td>
                <td data-label="Preview">${escapeHtml(shortText(result.content || result.content_preview, 260))}</td>
              </tr>
            `,
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function getQuestionTrace(runtime, questionIndex) {
  const key = String(questionIndex || "unknown");
  runtime.questions[key] ||= {
    index: questionIndex,
    total: null,
    case: null,
    status: "pending",
    llmCalls: {},
    retrieved: [],
    answer: null,
  };
  return runtime.questions[key];
}

function summarizeLlmCall(call = {}) {
  const text = String(call.text || "").trim();
  if (!text) return "";
  try {
    const parsed = JSON.parse(text);
    if (parsed.answer) return parsed.answer;
    if (parsed.summary) return parsed.summary;
    return JSON.stringify(parsed, null, 2);
  } catch {
    return text;
  }
}

function renderQuestionTrace(runtime) {
  const node = $("question-trace");
  if (!runtime) {
    $("trace-status").textContent = "No active trace.";
    node.className = "question-trace empty-state";
    node.textContent = "Run or resume an eval to inspect each question.";
    return;
  }
  const traces = Object.values(runtime.questions).sort((a, b) => Number(a.index || 0) - Number(b.index || 0));
  $("trace-status").textContent = traces.length ? `${traces.length} questions seen` : "Waiting for questions.";
  if (!traces.length) {
    node.className = "question-trace empty-state";
    node.textContent = "Waiting for the first eval question.";
    return;
  }
  node.className = "question-trace";
  node.innerHTML = traces
    .map((trace, traceIndex) => {
      const caseData = trace.case || {};
      const llmCalls = Object.entries(trace.llmCalls || {});
      const open = trace.status === "running" || traceIndex === traces.length - 1;
      return `
        <details class="trace-card" ${open ? "open" : ""}>
          <summary>
            <span>Question ${escapeHtml(trace.index)}${trace.total ? `/${escapeHtml(trace.total)}` : ""}</span>
            <span class="badge ${trace.status === "completed" ? "pass" : ""}">${escapeHtml(trace.status)}</span>
          </summary>
          <div class="trace-grid">
            <section>
              <h4>Source Chunk</h4>
              <dl>
                <dt>Document</dt><dd>${escapeHtml(caseData.source_filename || "")}</dd>
                <dt>Pages</dt><dd>${escapeHtml([caseData.page_from, caseData.page_to].filter(Boolean).join("-"))}</dd>
                <dt>Chunk</dt><dd>${escapeHtml(caseData.source_chunk_id || "")}</dd>
                <dt>Terms</dt><dd>${escapeHtml((caseData.expected_terms || []).join(", "))}</dd>
              </dl>
              <pre>${escapeHtml(caseData.expected_snippet || "")}</pre>
            </section>
            <section>
              <h4>Generated Question</h4>
              <p class="question">${escapeHtml(caseData.query || "")}</p>
              <h4>Generated Answer</h4>
              <p class="answer-text">${escapeHtml(trace.answer?.answer || "")}</p>
            </section>
          </div>
          <h4>Retrieved Content</h4>
          ${renderTopResults((trace.retrieved || []).slice(0, 5))}
          <h4>Model Streams</h4>
          <div class="trace-streams">
            ${
              llmCalls.length
                ? llmCalls
                    .map(([callId, call]) => `
                      <article class="model-call">
                        <div class="model-meta">${escapeHtml(call.label || callId)} | ${escapeHtml(call.model || "")} | ${escapeHtml(call.status || "running")}</div>
                        <pre>${escapeHtml(summarizeLlmCall(call))}</pre>
                      </article>
                    `)
                    .join("")
                : '<div class="empty-state">No model generation has started for this question yet.</div>'
            }
          </div>
        </details>
      `;
    })
    .join("");
}

function scheduleQuestionTraceRender(runtime) {
  if (runtime.traceRenderTimer) return;
  runtime.traceRenderTimer = setTimeout(() => {
    runtime.traceRenderTimer = null;
    renderQuestionTrace(runtime);
  }, 250);
}

function renderEvalDetail(payload) {
  const item = payload?.items?.[state.selectedEvalIndex];
  if (!item) {
    $("eval-detail").innerHTML = "";
    return;
  }
  const caseData = item.case || {};
  const answer = item.answer || {};
  const retrieval = itemRetrievalEvaluation(item);
  const answerEval = item.answer_evaluation || {};
  const termCheck = answerEval.term_check || {};
  $("eval-detail").innerHTML = `
    <section class="detail">
      <h3>Question ${state.selectedEvalIndex + 1}</h3>
      <p class="question">${escapeHtml(caseData.query)}</p>
      <div class="metrics compact">
        <div class="metric"><span>Retrieval</span><strong>${retrieval.passed ? "pass" : "fail"}</strong></div>
        <div class="metric"><span>Rank</span><strong>${escapeHtml(retrieval.rank ?? "not found")}</strong></div>
        <div class="metric"><span>Answer</span><strong>${answerEval.passed ? "pass" : "fail"}</strong></div>
        <div class="metric"><span>Expected Terms</span><strong>${termCheck.passed ? "pass" : "fail"}</strong></div>
      </div>
      <div class="split">
        <div>
          <h4>Expected</h4>
          <dl>
            <dt>Document</dt><dd>${escapeHtml(caseData.source_filename)}</dd>
            <dt>Title</dt><dd>${escapeHtml(caseData.source_title)}</dd>
            <dt>Pages</dt><dd>${escapeHtml([caseData.page_from, caseData.page_to].filter(Boolean).join("-"))}</dd>
            <dt>Terms</dt><dd>${escapeHtml((caseData.expected_terms || []).join(", "))}</dd>
          </dl>
          <h4>Expected Snippet</h4>
          <pre>${escapeHtml(caseData.expected_snippet)}</pre>
        </div>
        <div>
          <h4>Generated Answer</h4>
          <p class="answer-text">${escapeHtml(answer.answer || "")}</p>
          <h4>Citations</h4>
          ${renderCitations(answer.citations || [])}
          <h4>Failure Reasons</h4>
          ${renderList([...(retrieval.failure_reasons || []), ...(answerEval.failure_reasons || [])])}
        </div>
      </div>
      <h4>Top Search Results</h4>
      ${renderTopResults(item.top_results || [])}
      <details>
        <summary>Raw selected item JSON</summary>
        <pre>${escapeHtml(JSON.stringify(item, null, 2))}</pre>
      </details>
    </section>
  `;
}

function renderEval(payload, meta = {}) {
  if (!payload) return;
  const items = payload.items || [];
  payload = { ...payload, summary: summarizeVisibleItems(items) };
  state.currentEval = payload;
  if (state.selectedEvalIndex >= items.length) state.selectedEvalIndex = 0;
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ payload, meta, savedAt: new Date().toISOString() }));
  $("result-run-id").textContent = meta.id ? `Run ${meta.id}` : payload.run_id ? `Run ${payload.run_id}` : "";
  renderMetrics(payload.summary || {});
  renderEvalTable(payload);
  renderEvalDetail(payload);
}

function runtimeFromEvalResult(payload, runId = null) {
  const runtime = createEvalRuntime();
  runtime.runId = runId || payload?.run_id || null;
  for (const [index, item] of (payload?.items || []).entries()) {
    const trace = getQuestionTrace(runtime, index + 1);
    trace.total = payload.items.length;
    trace.case = item.case || null;
    trace.status = "completed";
    trace.retrieved = item.top_results || [];
    trace.answer = item.answer || null;
  }
  return runtime;
}

function renderCompletedEvalRun(run, source) {
  if (!run?.result_json) return;
  state.selectedEvalIndex = 0;
  renderEval(run.result_json, { id: run.id, updated_at: run.updated_at, source });
  const runtime = runtimeFromEvalResult(run.result_json, run.id);
  state.evalRuntime = runtime;
  $("model-output").innerHTML = "";
  renderQuestionTrace(runtime);
}

function renderProgress(stepSequence = [], stepState = {}, detailState = progressState.details, expandedSteps = progressState.expanded) {
  if (!stepSequence.length) {
    $("progress-list").innerHTML = '<div class="empty-state">No active question progress.</div>';
    return;
  }
  $("progress-list").innerHTML = stepSequence
    .map((step, index) => {
      const status = stepState[step.name]?.status || "pending";
      const isExpanded = expandedSteps.has(step.name);
      return `<div class="progress-item ${status}${isExpanded ? " expanded" : ""}">
        <button type="button" class="progress-row ${status}" data-progress-step="${escapeHtml(step.name)}" aria-expanded="${isExpanded ? "true" : "false"}">
          <span><span class="progress-index">${index + 1}</span>. ${escapeHtml(step.label)}</span>
          <strong>${escapeHtml(status)}</strong>
        </button>
        ${isExpanded ? renderProgressStepDetails(step, detailState[step.name]) : ""}
      </div>`;
    })
    .join("");
}

function renderProgressStepDetails(step, detail = null) {
  const rows = detail?.events || [];
  const tokenCount = Number(detail?.tokens || 0);
  if (!rows.length && !tokenCount) {
    return `<div class="progress-details"><div class="muted">No events recorded for ${escapeHtml(step.label)} yet.</div></div>`;
  }
  const eventRows = rows
    .map((item) => {
      const bits = [item.event, item.model ? `model: ${item.model}` : "", item.callId ? `call: ${item.callId}` : "", item.duration ? item.duration : ""]
        .filter(Boolean)
        .map(escapeHtml)
        .join(" · ");
      const body = [item.label, item.error ? `Error: ${item.error}` : "", item.response ? `Response: ${item.response}` : ""].filter(Boolean).map(escapeHtml).join("<br>");
      const payload = renderProgressPayload(step.name, item);
      return `<div class="progress-detail-row"><strong>${bits}</strong>${body ? `<span>${body}</span>` : ""}${payload}</div>`;
    })
    .join("");
  const tokenRow = tokenCount ? `<div class="progress-detail-row"><strong>llm_token</strong><span>${tokenCount} streamed tokens</span></div>` : "";
  return `<div class="progress-details">${eventRows}${tokenRow}</div>`;
}

function renderProgressPayload(stepName, item) {
  const payload = item.payloadObject;
  if (item.event === "step_completed" && !payload) {
    return '<div class="progress-empty">No step payload was received for this completed step.</div>';
  }
  if (!payload || typeof payload !== "object") {
    return item.payload ? `<pre class="progress-payload">${escapeHtml(item.payload)}</pre>` : "";
  }
  const summaryRows = [];
  for (const [label, value] of [
    ["count", payload.count],
    ["candidate_count", payload.candidate_count],
    ["prioritized_count", payload.prioritized_count],
    ["summary_count", payload.summary_count],
    ["total_content_chars", payload.total_content_chars],
  ]) {
    if (value !== undefined && value !== null) summaryRows.push(`<span>${escapeHtml(label)}: ${escapeHtml(value)}</span>`);
  }
  if (payload.analysis) summaryRows.push(`<span>analysis: ${escapeHtml(JSON.stringify(payload.analysis))}</span>`);
  if (payload.filters) summaryRows.push(`<span>filters: ${escapeHtml(JSON.stringify(payload.filters))}</span>`);
  const samples = Array.isArray(payload.samples) ? payload.samples : [];
  const sampleRows = samples
    .map((sample, index) => {
      const title = sample.title || sample.chunk_id || `sample ${index + 1}`;
      const pages = Array.isArray(sample.pages) && sample.pages.length ? `pages ${sample.pages.join(", ")}` : "";
      const meta = [sample.chunk_type, sample.retrieval_stage, pages].filter(Boolean).join(" · ");
      const reason = sample.relevance_verdict || sample.relevance_reason ? `<div>${escapeHtml([sample.relevance_verdict, sample.relevance_reason].filter(Boolean).join(": "))}</div>` : "";
      const preview = sample.content_preview || sample.summary || sample.content || "";
      return `<div class="progress-sample">
        <strong>${index + 1}. ${escapeHtml(title)}</strong>
        ${meta ? `<span>${escapeHtml(meta)}</span>` : ""}
        ${reason}
        ${preview ? `<p>${escapeHtml(shortText(preview, 420))}</p>` : ""}
      </div>`;
    })
    .join("");
  const judgments = Array.isArray(payload.judgments) && !samples.length
    ? payload.judgments
        .map((judgment, index) => `<div class="progress-sample"><strong>${index + 1}. ${escapeHtml(judgment.chunk_id || "judgment")}</strong><span>${escapeHtml(judgment.verdict || "")}</span><p>${escapeHtml(judgment.reason || "")}</p></div>`)
        .join("")
    : "";
  const summaries = Array.isArray(payload.summaries)
    ? payload.summaries
        .map((summary, index) => `<div class="progress-sample"><strong>${index + 1}. ${escapeHtml(summary.title || summary.chunk_id || "summary")}</strong><span>${escapeHtml((summary.pages || []).length ? `pages ${summary.pages.join(", ")}` : "")}</span><p>${escapeHtml(shortText(summary.summary || "", 520))}</p></div>`)
        .join("")
    : "";
  const answer = payload.answer?.answer ? `<div class="progress-answer"><strong>answer</strong><p>${escapeHtml(payload.answer.answer)}</p></div>` : "";
  const warnings = Array.isArray(payload.answer?.warnings) && payload.answer.warnings.length ? `<div class="progress-empty">${escapeHtml(payload.answer.warnings.join(" "))}</div>` : "";
  const raw = item.payload ? `<details class="progress-raw"><summary>Raw step payload</summary><pre class="progress-payload">${escapeHtml(item.payload)}</pre></details>` : "";
  return `${summaryRows.length ? `<div class="progress-summary">${summaryRows.join("")}</div>` : ""}${sampleRows}${judgments}${summaries}${answer}${warnings}${raw}`;
}

function formatProgressPayload(payload) {
  if (!payload || typeof payload !== "object") return "";
  const text = JSON.stringify(payload, null, 2);
  return text.length > 2400 ? `${text.slice(0, 2400).trim()}\n...` : text;
}

function recordProgressDetail(queryEvent) {
  const stepName = queryEvent.step;
  if (!stepName) return;
  const detail = (progressState.details[stepName] ||= { events: [], tokens: 0 });
  if (queryEvent.event === "llm_token") {
    detail.tokens = Number(detail.tokens || 0) + 1;
    return;
  }
  detail.events.push({
    event: queryEvent.event,
    label: queryEvent.label || "",
    model: queryEvent.model || "",
    callId: queryEvent.call_id || "",
    duration: queryEvent.duration_ms != null ? `${Number(queryEvent.duration_ms).toFixed(0)} ms` : "",
    error: queryEvent.error || "",
    response: queryEvent.raw_response ? shortText(queryEvent.raw_response, 800) : "",
    payloadObject: queryEvent.payload || queryEvent.diagnostics || null,
    payload: formatProgressPayload(queryEvent.payload || queryEvent.diagnostics),
  });
  detail.events = detail.events.slice(-12);
}

function toggleProgressStep(stepName) {
  if (!stepName) return;
  if (progressState.expanded.has(stepName)) {
    progressState.expanded.delete(stepName);
  } else {
    progressState.expanded.add(stepName);
  }
  renderProgress(progressState.sequence, progressState.state);
}

function renderEvalWarnings(warnings = []) {
  if (!warnings.length) return;
  $("progress-list").innerHTML = warnings
    .map((warning) => `<div class="error-box">${escapeHtml(warning)}</div>`)
    .join("");
}

function resetRunDebug(payload, sampleLimit) {
  state.runDebug = {
    startedAt: Date.now(),
    requestUrl: `${API_BASE}/eval/end-to-end-run?sample_limit=${sampleLimit}`,
    payload,
    sampleLimit,
    runId: null,
    httpStatus: null,
    bytes: 0,
    chunks: 0,
    events: 0,
    lastEvent: "not connected",
    lastEventAt: null,
    lines: [],
  };
  $("run-debug-log").textContent = "";
  appendRunDebug("Prepared eval request", { requestUrl: state.runDebug.requestUrl, payload });
  renderRunDebug();
}

function displayRecoverableFetchError(targetId, error) {
  const message = isTransientFetchError(error)
    ? "Connection interrupted while the browser was resuming. Refreshing run state..."
    : error.message;
  $(targetId).innerHTML = `<div class="error-box">${escapeHtml(message)}</div>`;
}

function appendRunDebug(message, details = null) {
  if (!state.runDebug) return;
  const elapsed = ((Date.now() - state.runDebug.startedAt) / 1000).toFixed(1);
  const suffix = details ? ` ${JSON.stringify(details)}` : "";
  state.runDebug.lines.push(`[+${elapsed}s] ${message}${suffix}`);
  state.runDebug.lines = state.runDebug.lines.slice(-80);
  $("run-debug-log").textContent = state.runDebug.lines.join("\n");
  $("run-debug-log").scrollTop = $("run-debug-log").scrollHeight;
}

function updateRunDebug(patch = {}) {
  if (!state.runDebug) return;
  Object.assign(state.runDebug, patch);
  renderRunDebug();
}

function renderRunDebug() {
  const debug = state.runDebug;
  if (!debug) {
    $("run-debug-summary").className = "debug-summary empty-state";
    $("run-debug-summary").textContent = "No active run.";
    return;
  }
  const elapsed = ((Date.now() - debug.startedAt) / 1000).toFixed(1);
  const lastAge = debug.lastEventAt ? `${((Date.now() - debug.lastEventAt) / 1000).toFixed(1)}s ago` : "never";
  $("run-debug-summary").className = "debug-summary metrics compact";
  $("run-debug-summary").innerHTML = [
    ["Run", debug.runId || "pending"],
    ["HTTP", debug.httpStatus || "opening"],
    ["Events", debug.events],
    ["Bytes", debug.bytes],
    ["Chunks", debug.chunks],
    ["Last Event", debug.lastEvent],
    ["Last Seen", lastAge],
    ["Elapsed", `${elapsed}s`],
  ]
    .map(([label, value]) => `<div class="metric"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`)
    .join("");
}

function summarizeEvent(event) {
  const queryEvent = event.query_event || {};
  return {
    event: event.event,
    run_id: event.run_id,
    question_index: event.question_index,
    total_questions: event.total_questions,
    nested_event: queryEvent.event,
    step: queryEvent.step,
    call_id: queryEvent.call_id,
    label: queryEvent.label,
    model: queryEvent.model,
    error: event.error || queryEvent.error,
  };
}

function createEvalRuntime() {
  return {
    llmOutputs: {},
    questions: {},
    traceRenderTimer: null,
    stepSequence: [],
    stepState: {},
    finalResult: null,
    runId: null,
    lastEventIndex: 0,
  };
}

function processEvalEvent(event, runtime, source = "stream", eventIndex = null) {
  runtime.runId = event.run_id || runtime.runId;
  if (eventIndex !== null) {
    runtime.lastEventIndex = Math.max(runtime.lastEventIndex, Number(eventIndex) || 0);
  }
  if (state.runDebug) {
    updateRunDebug({
      runId: runtime.runId,
      events: state.runDebug.events + 1,
      lastEvent: event.query_event?.event ? `${event.event}:${event.query_event.event}` : event.event,
      lastEventAt: Date.now(),
    });
    if (event.query_event?.event !== "llm_token") {
      appendRunDebug(`Event from ${source}`, summarizeEvent(event));
    }
  }
  handleEvalEvent(event, {
    runtime,
    llmOutputs: runtime.llmOutputs,
    stepSequenceRef: (value) => (runtime.stepSequence = value),
    stepStateRef: (value) => (runtime.stepState = value),
  });
  if (event.event === "eval_completed") runtime.finalResult = event.result;
}

async function pollRunToCompletion(runtime) {
  if (!runtime.runId) return;
  appendRunDebug("Polling persisted run", { runId: runtime.runId, after: runtime.lastEventIndex });
  setStatus(`Reconnected to run ${runtime.runId}`, "running");
  const deadline = Date.now() + 20 * 60 * 1000;
  while (Date.now() < deadline) {
    const rows = await localJson(`/local/run-events?run_id=${encodeURIComponent(runtime.runId)}&after=${runtime.lastEventIndex}&limit=1000`);
    appendRunDebug("Polled run events", { count: rows.length, after: runtime.lastEventIndex });
    for (const row of rows) {
      processEvalEvent(row.event_json, runtime, "poll", row.event_index);
    }
    const run = await apiJson(`/runs/${runtime.runId}?include_result=false`);
    if (run.status === "completed") {
      const completedRun = await apiJson(`/runs/${runtime.runId}`);
      appendRunDebug("Persisted run completed", { status: run.status, eventsSeen: runtime.lastEventIndex });
      runtime.finalResult = completedRun.result_json;
      setStatus("Completed", "complete");
      renderCompletedEvalRun(completedRun, "persisted run after polling");
      await loadLatestRun();
      return;
    }
    if (run.status === "failed") {
      throw new Error(run.error || "Persisted run failed");
    }
    if (rows.length >= 1000) {
      await new Promise((resolve) => setTimeout(resolve, 0));
      continue;
    }
    await new Promise((resolve) => setTimeout(resolve, 2000));
  }
  throw new Error(`Timed out waiting for persisted run ${runtime.runId}`);
}

async function streamEvalRunToCompletion(runtime) {
  appendRunDebug("Opening persisted run EventSource", {
    runId: runtime.runId,
    after: runtime.lastEventIndex,
  });
  await streamRunEvents(runtime.runId, {
    streamKey: "evaluation",
    after: runtime.lastEventIndex,
    onSnapshot: (snapshot) => {
      updateRunDebug({ httpStatus: "SSE connected" });
      appendRunDebug("SSE snapshot", {
        status: snapshot.status,
        lastSequence: snapshot.last_sequence,
      });
    },
    onEvent: (envelope) => {
      processEvalEvent(envelope.payload, runtime, "sse", envelope.sequence);
    },
    reconcile: async () => {
      appendRunDebug("SSE terminal event; reconciling persisted result", {
        after: runtime.lastEventIndex,
      });
      await pollRunToCompletion(runtime);
    },
    fallback: async () => {
      appendRunDebug("SSE unavailable; falling back to polling", {
        after: runtime.lastEventIndex,
      });
      await pollRunToCompletion(runtime);
    },
  });
}

async function resumeEvalRun(runId) {
  if (!runId || state.running) return;
  state.running = true;
  $("run-eval").disabled = true;
  $("model-output").innerHTML = "";
  $("progress-list").innerHTML = "";
  renderQuestionTrace(null);
  state.selectedEvalIndex = 0;
  resetRunDebug({ resumed_run_id: runId }, Number($("sample-limit").value || 10));
  appendRunDebug("Resuming persisted run", { runId });
  if (state.runDebugTimer) clearInterval(state.runDebugTimer);
  state.runDebugTimer = setInterval(renderRunDebug, 1000);
  const runtime = createEvalRuntime();
  runtime.runId = runId;
  state.evalRuntime = runtime;
  try {
    const run = await apiJson(`/runs/${runId}?include_result=false`);
    updateRunDebug({ runId, httpStatus: "polling persisted run" });
    if (run.status === "completed") {
      const completedRun = await apiJson(`/runs/${runId}`);
      renderCompletedEvalRun(completedRun, "history");
      setStatus(run.status === "completed" ? "Loaded completed run" : `Loaded ${run.status} run`, run.status === "failed" ? "error" : "complete");
      return;
    }
    if (run.progress_json?.event) {
      processEvalEvent(run.progress_json, runtime, "progress");
    }
    await streamEvalRunToCompletion(runtime);
  } catch (error) {
    appendRunDebug("Resume failed", { message: error.message, name: error.name });
    setStatus("Failed", "error");
    displayRecoverableFetchError("progress-list", error);
  } finally {
    if (state.runDebugTimer) {
      clearInterval(state.runDebugTimer);
      state.runDebugTimer = null;
    }
    renderRunDebug();
    state.running = false;
    $("run-eval").disabled = false;
  }
}

function appendModelOutput(callId, call) {
  const node = $("model-output");
  const scrollTop = node.scrollTop;
  const scrollLeft = node.scrollLeft;
  let block = node.querySelector(`[data-call-id="${CSS.escape(callId)}"]`);
  if (!block) {
    block = document.createElement("div");
    block.className = "model-call";
    block.dataset.callId = callId;
    node.appendChild(block);
  }
  let body = `<div class="model-meta">${escapeHtml(call.label || callId)} | ${escapeHtml(call.model || "")} | ${escapeHtml(call.status || "running")}</div>`;
  const text = String(call.text || "");
  try {
    const parsed = JSON.parse(text);
    body += parsed.answer ? `<p>${escapeHtml(parsed.answer)}</p>` : "";
    if (parsed.citations?.length) body += renderCitations(parsed.citations);
    body += `<details><summary>Raw model payload</summary><pre>${escapeHtml(JSON.stringify(parsed, null, 2))}</pre></details>`;
  } catch {
    body += `<pre>${escapeHtml(text)}</pre>`;
  }
  block.innerHTML = body;
  node.scrollTop = scrollTop;
  node.scrollLeft = scrollLeft;
}

function updateQuestionTrace(event, runtime) {
  let immediate = true;
  if (event.event === "eval_started") {
    runtime.questions = {};
    renderQuestionTrace(runtime);
    return;
  }
  if (!event.question_index) return;
  const trace = getQuestionTrace(runtime, event.question_index);
  if (event.total_questions) trace.total = event.total_questions;

  if (event.event === "eval_question_started") {
    trace.case = event.case || trace.case;
    trace.status = "running";
  } else if (event.event === "eval_query_event") {
    const queryEvent = event.query_event || {};
    if (queryEvent.event === "llm_call_started") {
      trace.llmCalls[queryEvent.call_id] = {
        label: queryEvent.label,
        model: queryEvent.model,
        status: "running",
        purpose: queryEvent.purpose,
        text: "",
      };
    } else if (queryEvent.event === "llm_token") {
      const call = (trace.llmCalls[queryEvent.call_id] ||= { status: "running", text: "" });
      call.text = `${call.text || ""}${queryEvent.token || ""}`;
      immediate = false;
    } else if (queryEvent.event === "llm_call_completed") {
      const call = (trace.llmCalls[queryEvent.call_id] ||= { text: "" });
      call.label = queryEvent.label || call.label;
      call.model = queryEvent.model || call.model;
      call.status = "completed";
      call.text = queryEvent.raw_response || call.text || "";
    } else if (queryEvent.event === "llm_call_failed") {
      const call = (trace.llmCalls[queryEvent.call_id] ||= { text: "" });
      call.status = "failed";
      call.text = queryEvent.error || call.text || "";
    } else if (queryEvent.event === "step_completed" && queryEvent.payload?.answer) {
      trace.answer = queryEvent.payload.answer;
    } else if (queryEvent.event === "run_completed" && queryEvent.result) {
      trace.retrieved = queryEvent.result.stages?.find((stage) => stage.name === "retrieval_results")?.samples || trace.retrieved;
      trace.answer = queryEvent.result.answer || trace.answer;
    }
  } else if (event.event === "eval_question_completed") {
    trace.status = "completed";
    trace.case = event.item?.case || trace.case;
    trace.answer = event.item?.answer || trace.answer;
    trace.retrieved = event.item?.top_results || trace.retrieved;
  } else if (event.event === "eval_failed") {
    trace.status = "failed";
  }
  if (immediate) {
    renderQuestionTrace(runtime);
  } else {
    scheduleQuestionTraceRender(runtime);
  }
}

async function runEval() {
  if (state.running) return;
  state.running = true;
  $("run-eval").disabled = true;
  $("model-output").innerHTML = "";
  $("progress-list").innerHTML = "";
  renderQuestionTrace(null);
  state.currentEval = null;
  $("eval-summary").className = "metrics empty-state";
  $("eval-summary").textContent = "No evaluation loaded.";
  $("eval-table").innerHTML = "";
  $("eval-detail").innerHTML = "";
  setStatus("Starting", "running");
  const documentId = $("eval-document").value;
  let scope = $("eval-scope").value;
  if (documentId && scope !== "document") {
    scope = "document";
    $("eval-scope").value = "document";
  }
  const payload = {
    corpus_ids: [selectedCorpusId()],
    document_id: scope === "document" ? documentId : null,
    max_questions: Number($("eval-max-questions").value || 8),
    use_llm_generation: $("eval-llm-generation").checked,
  };
  if (scope === "document" && !documentId) {
    setStatus("Choose a document", "error");
    state.running = false;
    $("run-eval").disabled = false;
    return;
  }
  const sampleLimit = Number($("sample-limit").value || 10);
  resetRunDebug(payload, sampleLimit);
  if (state.runDebugTimer) clearInterval(state.runDebugTimer);
  state.runDebugTimer = setInterval(renderRunDebug, 1000);
  const runtime = createEvalRuntime();
  state.evalRuntime = runtime;
  try {
    appendRunDebug("Starting persisted run");
    const started = await apiJson(`/eval/end-to-end-run?sample_limit=${sampleLimit}`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    runtime.runId = started.run_id;
    updateRunDebug({ runId: runtime.runId, httpStatus: "started" });
    appendRunDebug("Persisted run started", started);
    processEvalEvent({ event: "eval_queued", run_id: runtime.runId, scope: { corpus_ids: payload.corpus_ids, document_id: payload.document_id }, sample_limit: sampleLimit }, runtime, "start");
    await streamEvalRunToCompletion(runtime);
  } catch (error) {
    appendRunDebug("Run failed", { message: error.message, name: error.name });
    if (runtime.runId) {
      try {
        await pollRunToCompletion(runtime);
      } catch (pollError) {
        appendRunDebug("Polling failed", { message: pollError.message, name: pollError.name });
        setStatus("Failed", "error");
        $("progress-list").innerHTML = `<div class="error-box">${escapeHtml(pollError.message)}</div>`;
      }
    } else {
      setStatus("Failed", "error");
      $("progress-list").innerHTML = `<div class="error-box">${escapeHtml(error.message)}</div>`;
    }
  } finally {
    appendRunDebug("Run controls released");
    if (state.runDebugTimer) {
      clearInterval(state.runDebugTimer);
      state.runDebugTimer = null;
    }
    renderRunDebug();
    state.running = false;
    $("run-eval").disabled = false;
  }
}

function handleEvalEvent(event, refs) {
  if (event.event === "eval_queued") {
    setStatus(`Run ${event.run_id}: preparing questions`, "running");
    $("progress-list").innerHTML = '<div class="empty-state">Preparing evaluation questions.</div>';
  } else if (event.event === "eval_started") {
    state.currentEval = { summary: summarizeVisibleItems([]), items: [], warnings: event.warnings || [] };
    renderMetrics(state.currentEval.summary);
    $("eval-table").innerHTML = '<div class="empty-state">Waiting for completed questions.</div>';
    $("eval-detail").innerHTML = "";
    setStatus(`Run ${event.run_id}: ${event.total_questions} questions`, "running");
    renderEvalWarnings(event.warnings || []);
  } else if (event.event === "eval_question_started") {
    setStatus(`Question ${event.question_index}/${event.total_questions}`, "running");
  } else if (event.event === "eval_query_event") {
    const queryEvent = event.query_event || {};
    if (queryEvent.event === "run_started") {
      refs.stepSequenceRef(queryEvent.step_sequence || []);
      refs.stepStateRef({});
      renderProgress(queryEvent.step_sequence || [], {});
    } else if (queryEvent.event === "step_started") {
      const current = Object.fromEntries([...document.querySelectorAll(".progress-row")].map((row) => [row.textContent, row.className]));
      void current;
    }
    updateNestedProgress(queryEvent);
    updateModelOutput(event.question_index, queryEvent, refs.llmOutputs);
  } else if (event.event === "eval_question_completed") {
    renderEval({ summary: event.summary, items: [...(state.currentEval?.items || []), event.item], warnings: [] }, { id: event.run_id, source: "partial run" });
  } else if (event.event === "eval_failed") {
    setStatus(event.error || "Failed", "error");
  }
  if (refs.runtime) updateQuestionTrace(event, refs.runtime);
}

const progressState = { sequence: [], state: {}, details: {}, expanded: new Set() };

function updateNestedProgress(queryEvent) {
  if (queryEvent.event === "run_started") {
    progressState.sequence = queryEvent.step_sequence || [];
    progressState.state = {};
    progressState.details = {};
    progressState.expanded = new Set();
  } else if (queryEvent.event === "step_started") {
    recordProgressDetail(queryEvent);
    progressState.state[queryEvent.step] = { ...(progressState.state[queryEvent.step] || {}), status: "running" };
  } else if (queryEvent.event === "step_completed") {
    recordProgressDetail(queryEvent);
    progressState.state[queryEvent.step] = { ...(progressState.state[queryEvent.step] || {}), status: "completed" };
  } else {
    recordProgressDetail(queryEvent);
  }
  renderProgress(progressState.sequence, progressState.state);
}

function updateModelOutput(questionIndex, queryEvent, llmOutputs) {
  const nested = queryEvent.event;
  const baseId = `q${questionIndex}:${queryEvent.call_id}`;
  if (nested === "llm_call_started") {
    llmOutputs[baseId] = { label: queryEvent.label, model: queryEvent.model, status: "running", text: "" };
    appendModelOutput(baseId, llmOutputs[baseId]);
  } else if (nested === "llm_token") {
    const call = (llmOutputs[baseId] ||= { status: "running", text: "" });
    call.text = `${call.text || ""}${queryEvent.token || ""}`;
    appendModelOutput(baseId, call);
  } else if (nested === "llm_call_completed") {
    const call = (llmOutputs[baseId] ||= { text: "" });
    call.label = queryEvent.label || call.label;
    call.model = queryEvent.model || call.model;
    call.status = "completed";
    call.text = queryEvent.raw_response || call.text || "";
    appendModelOutput(baseId, call);
  }
}

async function loadDocuments() {
  const documents = await apiJson("/debug/documents?limit=200");
  state.documents = (Array.isArray(documents) ? documents : [])
    .filter((document) => String(document.corpus_id || "") === selectedCorpusId());
  const select = $("eval-document");
  select.innerHTML = '<option value="">Choose document...</option>';
  for (const doc of state.documents) {
    const option = document.createElement("option");
    option.value = doc.document_id;
    option.textContent = `${doc.title || doc.source_filename} | ${doc.source_filename}`;
    select.appendChild(option);
  }
}

async function loadLatestRun() {
  const runs = await apiJson("/runs?run_type=end_to_end_eval&limit=25&include_result=false");
  state.activeRun = runs.find((run) => run.status === "running" || run.status === "queued") || null;
  const latestCompleted = runs.find((run) => run.status === "completed" && Number(run.progress_json?.summary?.total_questions || 0) > 0) || null;
  state.latestRun = state.activeRun || latestCompleted || runs[0] || null;
  if (!state.latestRun) {
    $("latest-run").innerHTML = "No eval runs yet.";
    $("load-latest").textContent = "Open Run";
    $("load-latest").disabled = true;
    return;
  }
  const progress = state.latestRun.progress_json || {};
  const summary = progress.summary || {};
  const items = Number(summary.total_questions || 0);
  const isActive = state.latestRun.status === "running" || state.latestRun.status === "queued";
  const completedHtml = isActive && latestCompleted
    ? `<div class="muted">Last completed: ${escapeHtml(latestCompleted.id)} (${Number(latestCompleted.progress_json?.summary?.total_questions || 0)} rows)</div>`
    : "";
  $("load-latest").textContent = isActive ? "Resume Active Run" : "Load Run Output";
  $("load-latest").disabled = false;
  $("latest-run").innerHTML = `
    <div><strong>${escapeHtml(state.latestRun.id)}</strong></div>
    <div>${isActive ? "Active eval" : "Most recent eval output"}</div>
    <div>Status ${escapeHtml(state.latestRun.status)}</div>
    <div>Updated ${escapeHtml(state.latestRun.updated_at)}</div>
    <div>${items ? `${items} rows | ${Number(summary.retrieval_correct_percent || 0).toFixed(2)}% retrieval | ${Number(summary.answers_correct_percent || 0).toFixed(2)}% answers` : "Output pending"}</div>
    ${completedHtml}
  `;
}

async function loadLatestResults() {
  if (!state.latestRun?.id) return;
  if (state.latestRun.status === "running" || state.latestRun.status === "queued") {
    await resumeEvalRun(state.latestRun.id);
    return;
  }
  const run = await apiJson(`/runs/${state.latestRun.id}`);
  if (!run.result_json) return;
  state.latestRun = run;
  renderCompletedEvalRun(run, "latest persisted completed run");
  setStatus("Loaded latest completed run", "complete");
}

function runSummaryText(run) {
  const summary = run.progress_json?.summary || {};
  const total = Number(summary.total_questions || 0);
  if (!total) return "0 rows";
  return `${total} rows | R ${Number(summary.retrieval_correct_percent || 0).toFixed(0)}% | A ${Number(summary.answers_correct_percent || 0).toFixed(0)}%`;
}

async function runQuery() {
  const node = $("answer");
  node.textContent = "Running...";
  try {
    const payload = await apiJson("/query", {
      method: "POST",
      body: JSON.stringify({
        query: $("query").value.trim(),
        corpus_ids: [selectedCorpusId()],
        filters: {},
        response_mode: "answer_with_citations",
      }),
    });
    node.innerHTML = `
      <h3>Answer</h3>
      <p>${escapeHtml(payload.answer || "")}</p>
      <h3>Citations</h3>
      ${renderCitations(payload.citations || [])}
      <details><summary>Raw answer JSON</summary><pre>${escapeHtml(JSON.stringify(payload, null, 2))}</pre></details>
    `;
  } catch (error) {
    node.innerHTML = `<div class="error-box">${escapeHtml(error.message)}</div>`;
  }
}

function agentBackendLabel(backend) {
  return backend === "langgraph_agent" ? "LangGraph" : "LlamaIndex";
}

function agentEventLabel(event) {
  return {
    run_started: "Run started",
    plan_completed: "Plan created",
    tool_selected: "Retrieval tool selected",
    hop_started: "Retrieval started",
    hop_completed: "Evidence assessed",
    recovery_scheduled: "Recovery scheduled",
    retrieval_completed: "Retrieval complete",
    answer_started: "Answer generation started",
    answer_completed: "Answer generated",
    run_completed: "Run complete",
    run_failed: "Run failed",
    react_started: "ReAct loop started",
    tool_call_started: "Tool call started",
    tool_call_completed: "Tool call completed",
    react_finish_selected: "Agent selected final answer",
    react_completed: "ReAct loop complete",
  }[event] || event;
}

function renderAgentEvidence(results = []) {
  if (!results.length) return '<div class="empty-state">No evidence returned for this hop.</div>';
  return `
    <div class="agent-evidence-list">
      ${results.slice(0, 10).map((result, index) => `
        <details class="agent-evidence" ${index === 0 ? "open" : ""}>
          <summary>
            <span>${escapeHtml(result.title || result.source_document_id || result.chunk_id)}</span>
            <span class="model-meta">p. ${escapeHtml((result.pages || []).join(", ") || "—")} · ${Number(result.score || 0).toFixed(3)}</span>
          </summary>
          <div class="model-meta">${escapeHtml((result.section_path || []).join(" › "))}</div>
          ${result.metadata?.query_applicability?.state && result.metadata.query_applicability.state !== "not_requested" ? `<div class="model-meta">Requested version: ${escapeHtml(result.metadata.query_applicability.state)}</div>` : ""}
          <p>${escapeHtml(result.content || "")}</p>
          <div class="model-meta">Chunk ${escapeHtml(result.chunk_id || "")}</div>
        </details>
      `).join("")}
    </div>
  `;
}

function renderAgentRun(run) {
  const elapsed = run.completedAt
    ? run.completedAt - run.startedAt
    : performance.now() - run.startedAt;
  const plan = run.plan || {};
  const hops = Object.values(run.hops || {});
  const trace = run.trace || {};
  const statusClass = run.status === "completed" ? "pass" : run.status === "failed" ? "fail" : "running";
  return `
    <article class="panel agent-run-card" data-agent-backend="${escapeHtml(run.backend)}">
      <div class="section-heading agent-run-heading">
        <div>
          <h2>${escapeHtml(agentBackendLabel(run.backend))}</h2>
          <div class="model-meta">${escapeHtml(run.policy || "policy pending")} · ${escapeHtml(plan.mode || "waiting for plan")} · ${escapeHtml(String(Math.max(0, elapsed / 1000).toFixed(1)))}s</div>
        </div>
        <span class="status-pill ${statusClass}">${escapeHtml(run.status)}</span>
      </div>
      ${plan.hops ? `
        <section class="agent-plan">
          <h3>Plan</h3>
          <p>${escapeHtml(plan.rationale || "No rationale returned.")}</p>
          <ol>${plan.hops.map((hop) => `<li><strong>${escapeHtml(hop.hop_id)}</strong> · ${escapeHtml(hop.strategy)} · ${escapeHtml(hop.objective)}${hop.depends_on?.length ? ` <span class="model-meta">after ${escapeHtml(hop.depends_on.join(", "))}</span>` : ""}</li>`).join("")}</ol>
        </section>
      ` : '<div class="empty-state">Waiting for planner output…</div>'}
      ${renderLiveController(run)}
      ${renderAgentContextSnapshot(run)}
      <section>
        <h3>Live hops</h3>
        <div class="agent-hop-list">
          ${hops.length ? hops.map((hop) => `
        <details class="agent-hop" open>
              <summary>
                <span>${escapeHtml(hop.hop_id)} · ${escapeHtml(hop.strategy || "pending")}</span>
                <span class="badge ${hop.sufficient === true ? "pass" : hop.sufficient === false ? "fail" : ""}">${escapeHtml(hop.status)}${hop.sufficient != null ? ` · ${hop.sufficient ? "sufficient" : "insufficient"}` : ""}</span>
              </summary>
              <dl class="agent-hop-meta">
                <div><dt>Objective</dt><dd>${escapeHtml(hop.objective || "")}</dd></div>
                <div><dt>Executed query</dt><dd>${escapeHtml(hop.executed_query || hop.query || "")}</dd></div>
                <div><dt>Strategy</dt><dd>${escapeHtml(hop.strategy || "")}${hop.planned_strategy && hop.planned_strategy !== hop.strategy ? ` (planned ${escapeHtml(hop.planned_strategy)})` : ""}</dd></div>
                <div><dt>Coverage</dt><dd>${hop.assessment?.query_term_coverage != null ? `${(Number(hop.assessment.query_term_coverage) * 100).toFixed(0)}%` : "—"}</dd></div>
              </dl>
              ${renderAgentEvidence(hop.results || [])}
            </details>
          `).join("") : '<div class="empty-state">Waiting for the first retrieval hop…</div>'}
        </div>
      </section>
      ${trace.stop_reason ? `
        <section class="agent-verdict ${trace.sufficient ? "pass" : "fail"}">
          <strong>${trace.sufficient ? "Evidence sufficient" : "Evidence insufficient"}</strong>
          <span>${escapeHtml(trace.stop_reason)} · ${escapeHtml(trace.completed_hops?.length || 0)} hop(s) · ${Number(trace.duration_ms || 0).toFixed(0)} ms retrieval</span>
        </section>
      ` : ""}
      <section>
        <h3>Answer</h3>
        ${run.answer ? `
          <div class="model-meta">${run.answer.insufficient_evidence ? "Incomplete answer / abstained" : "Answer returned"}</div>
          <p class="answer-text">${escapeHtml(run.answer.answer || "")}</p>
          ${renderEvidenceGap(run.answer.evidence_gap)}
          ${renderCitations(run.answer.citations || [])}
          ${renderAnswerValidationOutcome(run.answer)}
          ${run.answer.warnings?.filter((warning) => warning !== ANSWER_VALIDATION_FALLBACK_WARNING).length ? `<div class="warning-box">${renderList(run.answer.warnings.filter((warning) => warning !== ANSWER_VALIDATION_FALLBACK_WARNING))}</div>` : ""}
        ` : '<div class="empty-state">Answer generation has not completed.</div>'}
      </section>
      <details class="agent-event-log">
        <summary>Event log (${run.events.length})</summary>
        <ol>${run.events.map((event) => `<li><span class="model-meta">+${((event.receivedAt - run.startedAt) / 1000).toFixed(1)}s</span> ${escapeHtml(agentEventLabel(event.event))}${event.error ? ` · <span class="error-text">${escapeHtml(event.error)}</span>` : ""}</li>`).join("")}</ol>
      </details>
    </article>
  `;
}

function renderAgentContextSnapshot(run) {
  const snapshot = run?.contextSnapshot || {};
  if (!snapshot.schema) {
    return '<section class="agent-context-snapshot empty-state">Waiting for the first typed context checkpoint…</section>';
  }
  const count = (key) => Array.isArray(snapshot[key]) ? snapshot[key].length : 0;
  const missing = Array.isArray(snapshot.missing_evidence) ? snapshot.missing_evidence : [];
  return `<section class="agent-context-snapshot">
    <div class="section-heading"><div><h3>Agent context checkpoint</h3><p class="model-meta">${escapeHtml(snapshot.status || "running")} · step ${Number(snapshot.step || 0)}</p></div><span class="badge">${escapeHtml(snapshot.schema)}</span></div>
    <div class="controller-counts"><span class="confirmed">${count("verified_evidence")} verified</span><span>${count("candidate_leads")} leads</span><span class="rejected">${count("rejected_evidence")} rejected</span><span class="unresolved">${missing.length} missing</span></div>
    <p class="model-meta"><strong>Next action:</strong> ${escapeHtml(snapshot.next_action?.query || snapshot.next_action?.action || "none")}</p>
    ${missing.length ? `<ul class="agent-context-missing">${missing.slice(0, 6).map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>` : '<p class="muted">No missing-evidence reason has been recorded at this checkpoint.</p>'}
    <details><summary>Full bounded context snapshot</summary>${renderDebugJson(snapshot)}</details>
  </section>`;
}

function renderAgentLab() {
  const runs = Object.values(state.agentLab.runs);
  const node = $("agent-results");
  if (!runs.length) {
    node.innerHTML = '<div class="empty-state">Run a question to compare the agent backends and inspect every retrieval hop.</div>';
    return;
  }
  node.className = `agent-results ${runs.length > 1 ? "compare" : ""}`;
  const shadow = state.agentLab.policyShadow;
  const shadowPanel = shadow ? `<section class="agent-policy-shadow" data-agent-policy-shadow>
    <div><strong>RL policy ${shadow.execution === "enabled" ? "execution" : "shadow"}</strong><span class="status-pill">${shadow.execution === "enabled" ? "enabled" : "read-only"}</span></div>
    <p>${shadow.recommendation ? `Recommendation for hop 1: <strong>${escapeHtml(shadow.recommendation)}</strong>` : "No learned recommendation yet; collect evaluated traces first."}</p>
    <small>Policy version ${Number(shadow.policy_version || 0)} · ${Number(shadow.updates || 0)} online updates · ${shadow.execution === "enabled" ? "learned strategy applied" : "execution disabled"}</small>
  </section>` : "";
  node.innerHTML = shadowPanel + runs.map(renderAgentRun).join("");
  runs.forEach((run) => Object.values(run.hops || {}).forEach((hop) => { hop.renderedOnce = true; }));
  const running = runs.filter((run) => run.status === "running").length;
  const failed = runs.filter((run) => run.status === "failed").length;
  const status = $("agent-lab-status");
  status.textContent = running ? `${running} backend${running === 1 ? "" : "s"} running` : failed ? `${failed} failed` : "Complete";
  status.className = `status-pill ${running ? "running" : failed ? "fail" : "pass"}`;
  renderVerificationLedger();
}

function renderLiveController(run) {
  const controller = run?.controller || {};
  const counts = controller.notebook_counts || {};
  const notebook = Array.isArray(controller.evidence_notebook) ? controller.evidence_notebook : [];
  const view = controller.controlled_ledger_view || {};
  const next = controller.next_required_action || view.next_required_action || "Waiting for the first search";
  const facets = Array.isArray(controller.verification_facets) ? controller.verification_facets : [];
  const related = Array.isArray(view.related_evidence) ? view.related_evidence : [];
  const facetRows = facets.map((facet) => `<span class="controller-facet ${facet.status === "confirmed" ? "confirmed" : "unconfirmed"}">${escapeHtml(facet.facet_id || "facet")} · ${escapeHtml(facet.status || "pending")}</span>`).join("");
  return `<section class="live-controller" data-live-controller aria-live="polite">
    <div class="live-controller-header"><div><h4>Completion ledger</h4><p class="model-meta">${escapeHtml(controller.stage || "planning")}${controller.active_hop_id ? ` · ${escapeHtml(controller.active_hop_id)}` : ""}</p></div><span class="controller-next">Next: ${escapeHtml(next)}</span></div>
    <div class="controller-counts"><span class="confirmed">${Number(counts.confirmed || 0)} confirmed</span><span class="unresolved">${Number(counts.unresolved || 0)} unresolved</span><span>${Number(counts.active_candidates || 0)} candidates</span><span class="rejected">${Number(counts.rejected_candidates || 0)} rejected</span></div>
    <div class="controller-facets">${facetRows || '<span class="muted">Facets will appear after planning.</span>'}</div>
    ${related.length ? `<details><summary>Retained context evidence · ${related.length} supporting leads</summary><ul class="controller-related-evidence">${related.slice(0, 12).map((item) => `<li><span class="controller-related-role">${escapeHtml(item.evidence_role || "candidate")}</span><strong>${escapeHtml(item.chunk_id || "")}</strong><span>p. ${escapeHtml((item.pages || []).join(", ") || "?")}</span><p>${escapeHtml(item.content_excerpt || "")}</p></li>`).join("")}</ul></details>` : ""}
    <details><summary>Structured completion state</summary><pre class="controller-json">${escapeHtml(JSON.stringify({verified_claims: view.verified_claims || [], unresolved_facets: view.unresolved_facets || [], related_evidence: view.related_evidence || [], temporary_evidence_graph: view.temporary_evidence_graph || {}}, null, 2))}</pre></details>
  </section>`;
}

function renderAgentNotebook(run) {
  const events = Array.isArray(run?.events) ? run.events : [];
  const plan = run?.plan || {};
  const controller = run?.controller || {};
  const structuredEvidenceNotes = Array.isArray(controller.evidence_notebook) && controller.evidence_notebook.length
    ? controller.evidence_notebook
    : (Array.isArray(run?.trace?.evidence_notebook) ? run.trace.evidence_notebook : []);
  const notebookDecisionEvents = new Set([
    "pre_search_scope_satisfied",
    "pre_search_decision",
    "coverage_followup_selected",
    "coverage_review",
    "coverage_decision_overridden",
    "claim_verified",
    "answerability_decision",
  ]);
  const text = (value) => typeof value === "string" ? value : value == null ? "" : JSON.stringify(value);
  const notes = [];
  let currentEvent = null;
  const push = (event, stage, title, note, detail, tone = "info", full = null) => {
    if (!note && !detail) return;
    notes.push({
      event,
      stage,
      title,
      note: String(note || ""),
      detail: String(detail || ""),
      tone,
      full: full || currentEvent || event,
    });
  };
  if (plan.hops?.length) {
    push(
      "plan_completed",
      "plan",
      "Plan recorded",
      plan.rationale || `Prepared ${plan.hops.length} retrieval step${plan.hops.length === 1 ? "" : "s"}.`,
      plan.hops.map((hop) => `${hop.hop_id}: ${hop.objective || hop.query || "retrieval"}`).join(" · "),
      "info",
      { plan },
    );
  }

  // The controller's evidence_notebook is the agent's actual source-linked
  // working memory.  Render it as notes; completion counts and event history
  // belong to the controller-state panes beside this view.
  structuredEvidenceNotes.slice(-12).forEach((entry) => {
    const direct = entry.classification === "direct_support";
    const title = direct ? "Evidence note · direct support" : "Evidence note · lead";
    const source = entry.title || entry.document_id || "selected manual";
    const pages = Array.isArray(entry.pages) && entry.pages.length ? `p. ${entry.pages.join(", ")}` : "page not recorded";
    push("evidence_note", "search", title, entry.source_excerpt || "The agent retained this source-linked passage for review.", `${source} · ${pages}`, direct ? "success" : "warning", entry);
  });

  for (const event of events) {
    currentEvent = event;
    const name = String(event.event || "");
    // Avoid rebuilding the controller log in the notebook.  Before the
    // structured evidence notes arrive, retain only decisions that explain
    // why the agent is searching or continuing; lifecycle/tool/final records
    // remain exclusively in Controller log and Controller state.
    if (!notebookDecisionEvents.has(name)) continue;
    const step = event.step ? ` · step ${event.step}` : "";
    if (name === "react_started") {
      push(name, "plan", "Controller started", "Building a bounded retrieval plan and evidence notebook.", `Tool budget: ${event.max_tool_calls || "—"}`, "active");
    } else if (name === "pre_search_scope_satisfied") {
      push(name, "plan", "Scope confirmed", "The selected corpus supplies the product scope, so no clarification was needed.", event.corpus_id, "success");
    } else if (name === "pre_search_decision") {
      push(name, "plan", `Scope decision${step}`, event.rationale || event.decision || "Pre-search decision recorded.", event.missing_context ? `Missing context: ${event.missing_context}` : "", event.decision === "clarify" ? "warning" : "success");
    } else if (name === "coverage_followup_selected") {
      push(name, "recover", `Follow-up search selected${step}`, event.rationale || "The controller identified an unverified aspect and scheduled a focused search.", event.query || "", "active");
    } else if (name === "coverage_review" || name === "coverage_decision_overridden") {
      const decision = event.decision || (name === "coverage_decision_overridden" ? "continue_search" : "reviewed");
      push(name, "verify", `Coverage review: ${decision}${step}`, event.rationale || event.reason || "Coverage was reviewed against the retained evidence.", event.next_query || event.query || (event.missing_facets || []).join(", "), decision === "answer_ready" ? "success" : "warning");
    } else if (name === "tool_call_started") {
      push(name, "search", `Search tool started${step}`, event.rationale || "The agent is querying the selected corpus.", event.input?.query || event.query || "", "active");
    } else if (name === "tool_call_completed") {
      push(name, "search", `Search tool ${event.status === "error" ? "failed" : "returned"}${step}`, event.status === "error" ? (event.error || "The retrieval tool returned an error.") : `${event.citation_count || 0} citation${event.citation_count === 1 ? "" : "s"} returned.`, "", event.status === "error" ? "error" : "success");
    } else if (name === "hop_started") {
      push(name, "search", `Retrieval hop started: ${event.hop_id || "hop"}`, event.objective || "Searching for evidence for the current facet.", event.executed_query || event.planned_query || "", "active");
    } else if (name === "hop_completed") {
      push(name, "verify", `Hop assessed: ${event.hop_id || "hop"}`, event.sufficient === true ? "Evidence passed the hop sufficiency check." : "Evidence was retained, but the completion gate still needs more confirmation.", `${event.result_count || 0} passage${event.result_count === 1 ? "" : "s"} returned`, event.sufficient === true ? "success" : "warning");
    } else if (name === "claim_verified") {
      const verification = event.verification || {};
      push(name, "verify", "Evidence decision", verification.rationale || verification.reason || event.trust_state || "The verifier classified the retrieved evidence.", verification.missing_facets?.length ? `Missing facets: ${verification.missing_facets.join(", ")}` : "", event.trust_state === "verified" ? "success" : "warning");
    } else if (name === "answerability_decision") {
      push(name, "verify", `Answerability decision${step}`, event.reason || event.decision || "The controller assessed whether the retained evidence can answer the request.", (event.missing_facets || []).join(", "), event.decision === "answer" || event.answerable === true ? "success" : "warning");
    } else if (name === "react_finish_selected") {
      push(name, "answer", "Answer gate selected", event.rationale || "The agent selected a finalization path after reviewing the notebook.", event.step ? `Controller step ${event.step}` : "", "success");
    } else if (name === "answerability_terminal") {
      push(name, "answer", "Answer gate closed", event.question || event.finish_reason || "The agent stopped without enough grounded evidence.", "No unsupported synthesis was allowed.", "warning");
    } else if (name === "answer_completed" || name === "run_completed") {
      push(name, "answer", "Answer recorded", name === "run_completed" ? "The run reached a terminal state." : "The answer was assembled from the accepted evidence.", "", "success");
    } else if (name === "run_failed") {
      push(name, "answer", "Run failed", event.error || "The run ended with an error before a grounded answer was produced.", "", "error");
    }
  }
  const visible = notes.slice(-18).reverse();
  return `<section class="agent-notebook" aria-label="Live agent notebook">
    <div class="agent-notebook-header"><div><h3>Agent notebook</h3><p>Source-linked working notes from retrieval. Completion counts and event history are shown in Controller state.</p></div><span class="agent-notebook-live"><span class="activity-dot"></span>${run?.status === "running" ? "updating live" : "final record"}</span></div>
    ${visible.length ? `<ol class="agent-notebook-list" data-agent-notebook-list data-scroll-key="agent-diagnostics-notebook">${visible.map((item) => `<li class="agent-notebook-entry ${item.tone}"><div class="agent-notebook-entry-head"><span class="agent-notebook-stage">${escapeHtml(item.stage)}</span><strong>${escapeHtml(item.title)}</strong><span class="agent-notebook-event">${escapeHtml(agentEventLabel(item.event))}</span></div><p>${escapeHtml(item.note)}</p>${item.detail ? `<small>${escapeHtml(item.detail)}</small>` : ""}<details class="agent-notebook-entry-details"><summary>Full details</summary>${renderDebugJson(item.full)}</details></li>`).join("")}</ol>` : '<div class="agent-notebook-empty">Waiting for the controller to write its first note…</div>'}
  </section>`;
}

function renderVerificationLedger() {
  const runs = Object.values(state.agentLab.runs || {});
  const run = runs[runs.length - 1];
  const status = $("verification-ledger-status");
  const summary = $("verification-ledger-summary");
  const table = $("verification-ledger-table");
  const details = $("verification-ledger-details");
  if (!status || !summary || !table || !details) return;
  const trace = run?.trace || {};
  const facets = trace.verification_facets || [];
  if (!run || !facets.length) {
    status.textContent = "No run loaded";
    status.className = "status-pill";
    summary.className = "matrix-summary empty-state";
    summary.textContent = "Run a question from the Evaluation → Live Agent Retrieval Lab to populate this page.";
    table.innerHTML = "";
    details.innerHTML = "";
    return;
  }
  const confirmed = facets.filter((facet) => facet.status === "confirmed").length;
  const required = facets.filter((facet) => facet.required !== false).length;
  const gateOpen = trace.sufficient === true && confirmed === required;
  status.textContent = gateOpen ? "Gate open" : "Gate blocked";
  status.className = `status-pill ${gateOpen ? "pass" : "fail"}`;
  summary.className = "matrix-summary";
  summary.innerHTML = `<strong>${gateOpen ? "Synthesis permitted" : "Synthesis blocked"}</strong> · ${confirmed}/${required} required facets confirmed · ${escapeHtml(trace.stop_reason || "in progress")} · ${escapeHtml(run.backend || "agent")}`;
  table.innerHTML = `<table class="matrix-table"><thead><tr><th>Facet</th><th>Requirement</th><th>Status</th><th>Evidence chunks</th><th>Missing / contradictions</th></tr></thead><tbody>${facets.map((facet) => `<tr><td>${escapeHtml(facet.facet_id)}</td><td>${escapeHtml(facet.requirement)}</td><td><span class="status-pill ${facet.status === "confirmed" ? "pass" : "fail"}">${escapeHtml(facet.status)}</span></td><td>${escapeHtml((facet.evidence_chunk_ids || []).join(", ") || "—")}</td><td>${escapeHtml([...(facet.missing || []), ...(facet.contradictions || [])].join(", ") || "—")}</td></tr>`).join("")}</tbody></table>`;
  details.innerHTML = facets.map((facet) => `<article class="ledger-facet"><h3>${escapeHtml(facet.facet_id)} · ${escapeHtml(facet.status)}</h3>${(facet.evidence || []).length ? `<ul>${facet.evidence.map((item) => `<li><code>${escapeHtml(item.chunk_id)}</code> ${escapeHtml(item.quote || "No retained quote")}</li>`).join("")}</ul>` : '<p class="muted">No retained evidence.</p>'}${facet.confirmed_value ? `<p><strong>Confirmed value:</strong> ${escapeHtml(facet.confirmed_value)}</p>` : ""}</article>`).join("");
}

function applyAgentEvent(run, event, shouldRender = true) {
  event.receivedAt ??= performance.now();
  run.events.push(event);
  if (event.context_snapshot && typeof event.context_snapshot === "object") {
    run.contextSnapshot = event.context_snapshot;
  }
  run.toolCalls ??= [];
  if (event.event === "tool_call_started") {
    run.toolCalls.push({ ...event, status: "running" });
  }
  if (event.event === "tool_call_completed") {
    const call = [...run.toolCalls].reverse().find((item) => item.step === event.step && item.tool === event.tool);
    if (call) Object.assign(call, event, { status: event.status === "error" ? "failed" : "completed" });
  }
  if (event.event === "rag_tool_event" && event.source) {
    applyAgentEvent(run, { ...event.source, receivedAt: event.receivedAt, toolStep: event.step }, false);
  }
  if (event.policy) run.policy = event.policy;
  if (event.event === "controller_state") {
    run.controller = {
      stage: event.stage,
      active_hop_id: event.active_hop_id,
      pending_hop_ids: event.pending_hop_ids || [],
      completed_hop_ids: event.completed_hop_ids || [],
      verification_facets: event.verification_facets || [],
      evidence_notebook: event.evidence_notebook || [],
      controlled_ledger_view: event.controlled_ledger_view || {},
      notebook_counts: event.notebook_counts || {},
      next_required_action: event.next_required_action || "",
    };
    run.trace = { ...(run.trace || {}), verification_facets: event.verification_facets || run.trace?.verification_facets || [], evidence_notebook: event.evidence_notebook || run.trace?.evidence_notebook || [], controlled_ledger_view: event.controlled_ledger_view || run.trace?.controlled_ledger_view || {} };
  }
  if (event.event === "plan_completed") run.plan = event.plan;
  if (event.event === "hop_started") {
    run.hops[event.hop_id] = { ...event, status: "running", results: [] };
    run.controller = { ...(run.controller || {}), stage: "retrieval", active_hop_id: event.hop_id, next_required_action: "retrieve_and_assess_evidence" };
  }
  if (event.event === "hop_completed") {
    run.hops[event.hop_id] = {
      ...(run.hops[event.hop_id] || {}),
      ...(event.ledger_entry || {}),
      assessment: event.assessment,
      results: event.results || [],
      sufficient: event.sufficient,
      status: "completed",
    };
    run.trace = { ...(run.trace || {}), verification_facets: event.verification_facets || run.trace?.verification_facets || [] };
    run.controller = {
      ...(run.controller || {}),
      stage: "verification",
      active_hop_id: event.hop_id,
      verification_facets: event.verification_facets || [],
      evidence_notebook: event.evidence_notebook || event.assessment?.notebook_entries || [],
      controlled_ledger_view: event.controlled_ledger_view || run.controller?.controlled_ledger_view || {},
      notebook_counts: {
        confirmed: (event.controlled_ledger_view?.verified_claims || []).length,
        unresolved: (event.controlled_ledger_view?.unresolved_facets || []).length,
        active_candidates: (event.controlled_ledger_view?.active_candidates || []).length,
        rejected_candidates: (event.controlled_ledger_view?.rejected_candidates || []).length,
      },
      next_required_action: event.controlled_ledger_view?.next_required_action || "",
    };
  }
  if (event.event === "recovery_scheduled") {
    run.hops[event.hop_id] = { ...event, status: "scheduled", results: [] };
    run.controller = { ...(run.controller || {}), stage: "recovery", active_hop_id: event.hop_id, next_required_action: "retrieve_additional_evidence" };
  }
  if (event.event === "retrieval_completed") run.trace = event.trace || {};
  const syncAnswerTrace = (answer) => {
    if (!answer || typeof answer !== "object") return;
    run.answer = answer;
    const trace = answer.retrieval_trace;
    if (!trace || typeof trace !== "object") return;
    run.trace = { ...(run.trace || {}), ...trace };
    if (Array.isArray(trace.verification_facets) || trace.controlled_ledger_view || trace.evidence_notebook) {
      run.controller = {
        ...(run.controller || {}),
        stage: trace.sufficient === true ? "answer" : (run.controller?.stage || "verification"),
        verification_facets: trace.verification_facets || run.controller?.verification_facets || [],
        evidence_notebook: trace.evidence_notebook || run.controller?.evidence_notebook || [],
        controlled_ledger_view: trace.controlled_ledger_view || run.controller?.controlled_ledger_view || {},
        next_required_action: trace.sufficient === true ? "answer_complete" : (run.controller?.next_required_action || ""),
      };
    }
  };
  if (event.event === "answer_completed") syncAnswerTrace(event.answer);
  if (event.event === "run_completed") {
    const result = event.result || run.answer;
    syncAnswerTrace(result?.answer && typeof result.answer === "object" ? result.answer : result);
    run.status = "completed";
    run.completedAt = event.receivedAt;
  }
  if (event.event === "run_failed") {
    run.status = "failed";
    run.error = event.error;
    run.completedAt = event.receivedAt;
  }
  if (shouldRender) renderAgentLab();
}

function agentRunFromJob(job) {
  const backend = job?.backends?.[0] || Object.keys(job?.runs || {})[0] || "langgraph_agent";
  const snapshot = job?.runs?.[backend] || {};
  const nowEpoch = Date.now() / 1000;
  const startedEpoch = Number(job?.started_at_epoch || nowEpoch);
  const startedAt = performance.now() - Math.max(0, nowEpoch - startedEpoch) * 1000;
  const run = {
    backend,
    maxRetrievalSeconds: Number(job?.max_retrieval_seconds || 60),
    status: snapshot.status === "queued" ? "running" : (snapshot.status || job?.status || "running"),
    startedAt,
    completedAt: job?.completed_at_epoch
      ? startedAt + Math.max(0, Number(job.completed_at_epoch) - startedEpoch) * 1000
      : null,
    events: [],
    hops: {},
    plan: null,
    trace: null,
    answer: null,
    error: snapshot.error || job?.error || null,
    toolCalls: [],
    contextSnapshot: snapshot.checkpoint || null,
  };
  (snapshot.events || []).forEach((rawEvent) => {
    const event = { ...rawEvent };
    event.receivedAt = event.received_at_epoch
      ? startedAt + Math.max(0, Number(event.received_at_epoch) - startedEpoch) * 1000
      : performance.now();
    applyAgentEvent(run, event, false);
  });
  return run;
}

function renderDebugJson(value, empty = "No structured debug data was emitted for this decision.") {
  if (value == null || (typeof value === "object" && !Object.keys(value).length)) {
    return `<p class="agent-debug-empty">${escapeHtml(empty)}</p>`;
  }
  let text = "";
  try {
    text = JSON.stringify(value, null, 2);
  } catch (error) {
    text = String(value);
  }
  return `<pre class="agent-debug-json">${escapeHtml(text)}</pre>`;
}

function renderAnswerReasoning(run) {
  const answer = run?.answer || {};
  const trace = run?.trace || answer.retrieval_trace || {};
  const context = answer.debug_final_decision_context || trace.debug_final_decision_context;
  const agentTrace = answer.agent_trace || {};
  const gate = answer.evidence_gate || context?.evidence_gate || {};
  return `<details class="agent-answer-reasoning">
    <summary>Answer reasoning &amp; final decision context</summary>
    <p class="agent-debug-disclaimer">Structured controller/model output is shown for debugging. Hidden chain-of-thought is not exposed.</p>
    <dl class="agent-reasoning-facts">
      <div><dt>Finalization path</dt><dd>${escapeHtml(agentTrace.finalization || context?.finalization || "not recorded")}</dd></div>
      <div><dt>Evidence gate</dt><dd>${escapeHtml(gate.status || (trace.sufficient === true ? "open" : "blocked / not recorded"))}</dd></div>
      <div><dt>Decision reason</dt><dd>${escapeHtml(trace.stop_reason || context?.decision_reason || answer.evidence_gap?.reason || "No concise reason was emitted.")}</dd></div>
    </dl>
    <details class="agent-debug-subdetails"><summary>Structured final context received by the decision layer</summary>${renderDebugJson(context)}</details>
    <details class="agent-debug-subdetails"><summary>Retrieval verification record</summary>${renderDebugJson({verification_facets: trace.verification_facets || [], evidence_notebook: trace.evidence_notebook || [], controlled_ledger_view: trace.controlled_ledger_view || {}, context_assembly: trace.context_assembly || {}, required_fact_ledger: trace.required_fact_ledger || {}})}</details>
  </details>`;
}

function renderAgentDecisionLog(run) {
  const decisions = (run?.events || []).filter((event) => [
    "pre_search_scope_satisfied",
    "pre_search_decision",
    "answerability_decision",
    "react_finish_selected",
  ].includes(event.event));
  if (!decisions.length) return '<div class="agent-trace-empty">No structured controller decisions have been emitted yet.</div>';
  const text = (value) => typeof value === "string" ? value : value == null ? "" : JSON.stringify(value, null, 2);
  return `<section class="agent-decision-log">
    <div class="agent-trace-section-title">Controller decision log</div>
    <p class="agent-debug-disclaimer">These are structured controller/model decisions. Hidden chain-of-thought is not exposed.</p>
    <ol>${decisions.map((event) => {
      const details = event.event === "pre_search_decision"
        ? [
          ["Decision", event.decision],
          ["Rationale", event.rationale],
          ["Missing context", event.missing_context],
        ]
        : event.event === "answerability_decision"
          ? [["Decision", event.decision], ["Reason", event.reason], ["Missing facets", event.missing_facets]]
          : event.event === "react_finish_selected"
            ? [["Finalization rationale", event.rationale], ["Step", event.step]]
            : [["Decision", event.reason || "scope accepted"], ["Corpus", event.corpus_id]];
      return `<li class="agent-decision-item"><strong>${escapeHtml(agentEventLabel(event.event))}</strong>${details.filter(([, value]) => value != null && value !== "" && (!Array.isArray(value) || value.length)).map(([label, value]) => `<div><span class="model-meta">${escapeHtml(label)}</span><p>${escapeHtml(text(value))}</p></div>`).join("")}</li>`;
    }).join("")}</ol>
  </section>`;
}

function renderLiveCompletionLedger(run, { embedded = false } = {}) {
  const controller = run?.controller || {};
  const counts = controller.notebook_counts || {};
  const view = controller.controlled_ledger_view || {};
  const next = controller.next_required_action || view.next_required_action || "Waiting for the first search";
  const facets = Array.isArray(controller.verification_facets) ? controller.verification_facets : [];
  const related = Array.isArray(view.related_evidence) ? view.related_evidence : [];
  const facetRows = facets.map((facet) => `<span class="controller-facet ${facet.status === "confirmed" ? "confirmed" : "unconfirmed"}">${escapeHtml(facet.facet_id || "facet")} · ${escapeHtml(facet.status || "pending")}</span>`).join("");
  return `<section class="live-completion-ledger" data-completion-ledger aria-live="polite">
    ${embedded ? `<div class="controller-state-section-heading"><strong>Completion ledger</strong><span class="controller-next">Next: ${escapeHtml(next)}</span></div>` : `<div class="live-controller-header"><div><h4>Completion ledger</h4><p class="model-meta">${escapeHtml(controller.stage || "planning")}${controller.active_hop_id ? ` · ${escapeHtml(controller.active_hop_id)}` : ""}</p></div><span class="controller-next">Next: ${escapeHtml(next)}</span></div>`}
    <div class="completion-ledger-scroll" data-scroll-key="agent-diagnostics-ledger">
      <div class="completion-ledger-summary-row">
        <div class="controller-counts"><span class="confirmed">${Number(counts.confirmed || 0)} confirmed</span><span class="unresolved">${Number(counts.unresolved || 0)} unresolved</span><span>${Number(counts.active_candidates || 0)} candidates</span><span class="rejected">${Number(counts.rejected_candidates || 0)} rejected</span></div>
        <div class="controller-facets">${facetRows || "<span class=\"muted\">Facets will appear after planning.</span>"}</div>
        <div class="completion-ledger-details" aria-label="Completion ledger details">
          ${related.length ? `<details><summary>Retained context · ${related.length}</summary><ul class="controller-related-evidence">${related.slice(0, 12).map((item) => `<li><span class="controller-related-role">${escapeHtml(item.evidence_role || "candidate")}</span><strong>${escapeHtml(item.chunk_id || "")}</strong><span>p. ${escapeHtml((item.pages || []).join(", ") || "?")}</span><p>${escapeHtml(item.content_excerpt || "")}</p></li>`).join("")}</ul></details>` : ""}
          <details><summary>Structured state</summary><pre class="controller-json">${escapeHtml(JSON.stringify({verified_claims: view.verified_claims || [], unresolved_facets: view.unresolved_facets || [], related_evidence: view.related_evidence || [], temporary_evidence_graph: view.temporary_evidence_graph || {}}, null, 2))}</pre></details>
        </div>
      </div>
    </div>
  </section>`;
}

function renderLiveControllerLog(run, { embedded = false } = {}) {
  const eventNames = new Set(["controller_state", "react_started", "tool_budget_assigned", "pre_search_scope_satisfied", "pre_search_decision", "tool_call_started", "tool_call_completed", "hop_started", "hop_completed", "claim_verified", "coverage_review", "coverage_followup_selected", "coverage_followup_skipped", "answerability_decision", "answerability_terminal", "react_finish_selected", "react_completed", "answer_completed", "run_completed", "run_failed"]);
  const events = (run?.events || []).filter((event) => eventNames.has(event.event)).slice(-32).reverse();
  const value = (item) => typeof item === "string" ? item : item == null ? "" : JSON.stringify(item, null, 2);
  const eventSummary = (event) => {
    if (event.event === "controller_state") return `stage=${event.stage || "planning"}${event.active_hop_id ? ` · hop=${event.active_hop_id}` : ""}`;
    if (event.event === "tool_call_started") return event.input?.query || event.query || "retrieval tool started";
    if (event.event === "tool_call_completed") return event.status === "error" ? (event.error || "retrieval tool failed") : `${event.citation_count || 0} citation(s) returned`;
    if (event.event === "hop_started") return event.executed_query || event.planned_query || event.objective || "retrieval hop started";
    if (event.event === "hop_completed") return `${event.result_count || 0} passage(s) · ${event.sufficient === true ? "sufficient" : "needs review"}`;
    if (event.event === "pre_search_decision") return event.rationale || event.decision || "pre-search decision recorded";
    if (event.event === "answerability_decision") return event.reason || event.decision || "answerability decision recorded";
    if (event.event === "claim_verified") return event.verification?.rationale || event.verification?.reason || event.trust_state || "claim verification recorded";
    if (event.event === "coverage_review") return event.rationale || event.reason || event.decision || "coverage reviewed";
    if (event.event === "coverage_followup_selected") return event.query || event.rationale || "follow-up search selected";
    if (event.event === "coverage_followup_skipped") return event.reason || event.rationale || "follow-up search was not selected";
    if (event.event === "answerability_terminal") return event.reason || event.question || "answer gate closed";
    if (event.event === "tool_budget_assigned") return `${event.max_seconds || "—"} seconds · ${event.max_tool_calls || "—"} tool calls assigned`;
    if (event.event === "react_started") return "controller started";
    if (event.event === "react_completed") return event.status || "controller completed";
    if (event.event === "react_finish_selected") return event.rationale || "answer gate selected";
    if (event.event === "run_failed") return event.error || "run failed";
    if (event.event === "answer_completed") return "answer assembled from retained evidence";
    if (event.event === "run_completed") return "run reached a terminal state";
    return event.reason || event.message || "structured controller event";
  };
  return `<section class="live-controller-log" data-controller-log aria-live="polite">
    ${embedded ? `<div class="controller-state-section-heading"><strong>Controller log</strong><span class="controller-log-count">${events.length} event${events.length === 1 ? "" : "s"}</span></div>` : `<div class="live-controller-header"><div><h4>Controller log</h4><p class="model-meta">Structured decisions, tool calls, and gate transitions</p></div><span class="controller-log-count">${events.length} event${events.length === 1 ? "" : "s"}</span></div>`}
    <div class="controller-log-scroll" data-scroll-key="agent-diagnostics-controller-log">${events.length ? `<ol class="controller-log-list">${events.map((event) => `<li class="controller-log-entry ${event.event === "run_failed" || event.status === "error" ? "error" : event.event === "answer_completed" || event.event === "run_completed" ? "success" : ""}"><div><span class="controller-log-stage">${escapeHtml(agentEventLabel(event.event))}</span>${event.step ? `<span class="controller-log-step">step ${escapeHtml(event.step)}</span>` : ""}</div><p class="controller-log-summary">${escapeHtml(eventSummary(event))}</p><details class="controller-log-payload"><summary>Full details</summary><pre>${escapeHtml(value(event))}</pre></details></li>`).join("")}</ol>` : "<div class=\"agent-notebook-empty\">Waiting for the controller to emit its first decision…</div>"}</div>
  </section>`;
}

function renderLiveControllerState(run) {
  return `<section class="live-controller-state" data-controller-state aria-live="polite">
    <header class="controller-state-header"><div><h4>Controller state</h4><p class="model-meta">Current completion gate and the decisions that produced it</p></div></header>
    <div class="controller-state-body" data-scroll-key="agent-diagnostics-controller-state">
      ${renderLiveCompletionLedger(run, { embedded: true })}
      ${renderLiveControllerLog(run, { embedded: true })}
    </div>
  </section>`;
}

function renderAgentChatTrace(run, options = {}) {
  const showEvidenceDetails = $('agent-chat-show-trace')?.checked !== false;
  const plan = run.plan || {};
  const hops = Object.values(run.hops || {});
  const toolCalls = run.toolCalls || [];
  const activeTool = toolCalls.find((call) => call.status === "running");
  const activeSeconds = activeTool?.receivedAt
    ? Math.max(0, (performance.now() - activeTool.receivedAt) / 1000)
    : 0;
  const runBudget = Number(run.maxRetrievalSeconds || 180);
  const budgetRemaining = Math.max(0, runBudget - activeSeconds);
  const traceValue = (value) => typeof value === "string" ? value : value == null ? "" : JSON.stringify(value, null, 2);
  const currentStage = String(run.controller?.stage || (run.status === "completed" ? "answer" : "planning")).toLowerCase();
  const stageNames = ["planning", "retrieval", "verification", "recovery", "answer"];
  const stageIndex = currentStage.includes("answer") || currentStage.includes("complete") ? 4
    : currentStage.includes("recover") ? 3
      : currentStage.includes("verif") || currentStage.includes("claim") ? 2
        : currentStage.includes("retriev") || currentStage.includes("hop") ? 1 : 0;
  const inlineStageRail = `<div class="agent-inline-stage-rail" aria-label="Controller stages">${stageNames.map((stage, index) => `<span class="${index < stageIndex ? "complete" : index === stageIndex ? "active" : ""}"><b>${String(index + 1).padStart(2, "0")}</b>${escapeHtml(stage)}</span>`).join("")}</div>`;
  const renderSearchResults = (hop) => {
    const results = Array.isArray(hop.results) ? hop.results.slice(0, 8) : [];
    const assessmentById = new Map(
      (hop.assessment?.result_assessments || []).map((item) => [String(item.chunk_id), item]),
    );
    const verification = hop.assessment?.verification || {};
    const supporting = new Set((verification.supporting_chunk_ids || []).map(String));
    const leads = new Set((verification.lead_chunk_ids || []).map(String));
    const conflicts = new Set((verification.conflicting_chunk_ids || []).map(String));
    const selectedAnswerIds = new Set(
      (run.answer?.citations || []).map((item) => String(item?.chunk_id || "")).filter(Boolean),
    );
    const verifiedIds = new Set(
      (run.trace?.verification_facets || [])
        .flatMap((facet) => facet?.status === "confirmed" ? (facet.evidence_chunk_ids || []) : [])
        .map(String),
    );
    const controllerEvidenceReason = (assessment, verdict, id) => {
      if (assessment.verification?.rationale || assessment.verification?.reason || assessment.reason || assessment.relevance_reason) {
        return {
          label: "Model/verifier rationale",
          text: assessment.verification?.rationale || assessment.verification?.reason || assessment.reason || assessment.relevance_reason,
        };
      }
      if (assessment.scope_supported === false) return { label: "Controller decision", text: "Rejected because the retrieved passage was outside the requested corpus, product, version, or facet scope." };
      if (conflicts.has(id)) return { label: "Controller decision", text: "Rejected because the verifier classified this chunk as conflicting evidence." };
      if (selectedAnswerIds.has(id) || verifiedIds.has(id)) return { label: "Controller decision", text: "Confirmed because this chunk was retained by a confirmed facet or cited by the final answer." };
      if (supporting.has(id)) return { label: "Controller decision", text: "Retained as supporting evidence by the verifier, but it was not selected as final-answer evidence." };
      if (leads.has(id)) return { label: "Controller decision", text: "Retained as a lead for follow-up retrieval; a lead is not sufficient proof by itself." };
      if (assessment.missing_facets?.length) return { label: "Controller decision", text: `Not promoted because required facets remain unresolved: ${assessment.missing_facets.join(", ")}.` };
      return { label: "Controller decision", text: "Returned for traceability, but no supporting or confirming verification decision was recorded for this chunk." };
    };
    if (!results.length) return '<div class="agent-trace-empty">No returned passages recorded for this search.</div>';
    return `
      <section class="agent-search-results">
        <div class="agent-trace-section-title">Search results and evidence evaluation</div>
        <ul class="agent-search-result-list">
          ${results.map((result) => {
            const id = String(result.chunk_id || "");
            const assessment = assessmentById.get(id) || {};
            const verdict = selectedAnswerIds.has(id) || verifiedIds.has(id)
              ? ["confirmed", "selected answer evidence"]
              : supporting.has(id)
              ? ["confirmed", "citation candidate"]
              : conflicts.has(id)
                ? ["rejected", "conflicting evidence"]
                : leads.has(id)
                  ? ["lead", "partial lead"]
                  : [assessment.claim_supported === true ? "candidate" : "not-promoted", assessment.claim_supported === true ? "scope match; not selected" : "not selected by verifier"];
            const excerpt = shortText(String(result.content || "").replace(/\\s+/g, " "), 260);
            const verificationReason = controllerEvidenceReason(assessment, verdict, id);
            return `<li class="agent-search-result ${verdict[0]}">
              <details class="agent-evidence-decision">
                <summary>
                  <div class="agent-search-result-head">
                    <strong>${escapeHtml(result.title || result.source_document_id || id || "Passage")}</strong>
                    <span class="agent-evidence-verdict ${verdict[0]}">${escapeHtml(verdict[1])}</span>
                  </div>
                  <div class="agent-search-result-meta">p. ${escapeHtml((result.pages || []).join(", ") || "—")} · score ${Number(result.score || 0).toFixed(3)} · ${escapeHtml(id)}</div>
                </summary>
                <p>${escapeHtml(excerpt || "No passage text returned.")}</p>
                <div class="agent-evidence-reasoning"><strong>${escapeHtml(verificationReason.label)}</strong><p>${escapeHtml(verificationReason.text)}</p></div>
                <small>${escapeHtml(assessment.missing_facets?.length ? `Missing facets: ${assessment.missing_facets.join(", ")}` : assessment.scope_supported === false ? "Outside requested scope" : verdict[0] === "confirmed" ? "Selected as answer evidence" : "Retained for traceability")}</small>
                <details class="agent-debug-subdetails"><summary>Structured assessment</summary>${renderDebugJson(assessment)}</details>
              </details>
            </li>`;
          }).join("")}
        </ul>
        ${results.length < (hop.results || []).length ? `<div class="agent-trace-empty">Showing first ${results.length} of ${(hop.results || []).length} returned passages.</div>` : ""}
      </section>`;
  };
  const renderSelectedAnswerEvidence = () => {
    const citations = Array.isArray(run.answer?.citations) ? run.answer.citations : [];
    if (!citations.length) return "";
    const allResults = Object.values(run.hops || {}).flatMap((hop) => Array.isArray(hop.results) ? hop.results : []);
    const byChunk = new Map(allResults.map((item) => [String(item.chunk_id || ""), item]));
    return `<section class="agent-selected-evidence">
      <div class="agent-trace-section-title">Evidence selected for the answer</div>
      <ul class="agent-search-result-list">${citations.map((citation) => {
        const id = String(citation.chunk_id || "");
        const result = byChunk.get(id) || {};
        const pages = citation.pages || result.pages || [];
        const documentId = citation.document_id || result.source_document_id || "—";
        const quote = citation.quote_span || citation.quote || result.content || "";
        return `<li class="agent-search-result confirmed">
          <details class="agent-evidence-decision">
            <summary><div class="agent-search-result-head"><strong>${escapeHtml(result.title || documentId)}</strong><span class="agent-evidence-verdict confirmed">used by answer</span></div><div class="agent-search-result-meta">p. ${escapeHtml(pages.join(", ") || "—")} · ${escapeHtml(id || "citation")}</div></summary>
            <p>${escapeHtml(shortText(String(quote).replace(/\s+/g, " "), 320) || "Citation recorded; passage preview unavailable.")}</p>
            <div class="agent-evidence-reasoning"><strong>Answer evidence decision</strong><p>Selected because this chunk was cited by the final answer and retained by the controller evidence gate.</p></div>
          </details>
        </li>`;
      }).join("")}</ul>
    </section>`;
  };
  const traceId = options.id ? ` id="${escapeHtml(options.id)}"` : "";
  const open = options.open !== false;
  return `
    <details class="agent-chat-trace"${traceId}${open ? " open" : ""}>
      <summary>${run.status === "running" ? "Live agent notebook" : "Agent notebook"} · ${escapeHtml(agentBackendLabel(run.backend))}</summary>
      ${inlineStageRail}
      <p class="agent-diagnostics-inline-note">The notebook, completion ledger, and controller log are shown in the diagnostics panel beside this response.</p>
      <section class="trace-answer-glance" aria-label="Answer glance">
        <strong>${run.answer ? (run.answer.insufficient_evidence ? "Answer gate: incomplete" : "Answer") : "Answer pending"}</strong>
        <p>${escapeHtml(run.answer?.answer || (run.status === "running" ? "The controller is still searching and verifying evidence." : "Collapse the trace for the full answer and source card."))}</p>
      </section>
      ${renderAnswerReasoning(run)}
      ${showEvidenceDetails ? `<details class="agent-evidence-details" open><summary>Evidence and search details</summary>
      ${renderSelectedAnswerEvidence()}
      ${activeTool ? `<div class="agent-trace-live-status ${activeSeconds >= runBudget * 0.75 ? "warning" : ""}">
        <span class="activity-dot"></span>
        <strong>Retrieval call active</strong>
        <span data-trace-clock data-trace-start="${activeTool.receivedAt}" data-trace-budget="${runBudget}">${activeSeconds.toFixed(0)}s elapsed · ${budgetRemaining.toFixed(0)}s remaining in the bounded run budget</span>
      </div>` : ""}
      <div class="agent-chat-tool-list">
        ${toolCalls.map((call) => `
          <div class="agent-chat-tool ${call.status === "failed" ? "fail" : call.status === "completed" ? "pass" : ""}">
            <strong>${escapeHtml(call.tool === "manuals_rag" ? "Manuals RAG" : "Calculator")}</strong>
            <span>Call ${escapeHtml(call.step || "")}</span>
            <small>${escapeHtml(traceValue(call.input || call.observation || call.status || ""))}</small>
          </div>
        `).join("") || '<div class="agent-chat-tool"><span>Preparing first Manuals RAG call…</span></div>'}
      </div>
      <div class="agent-chat-hop-strip">
        ${hops.map((hop) => `
          <div class="agent-chat-hop ${hop.sufficient === true ? "pass" : hop.sufficient === false ? "fail" : ""}">
            <strong>${escapeHtml(hop.hop_id || "hop")}</strong>
            <span>${escapeHtml(hop.strategy || hop.status || "pending")}</span>
            <small><strong>Search terms:</strong> ${escapeHtml(hop.executed_query || hop.query || hop.objective || "")}</small>
          </div>
          ${renderSearchResults(hop)}
        `).join("") || '<div class="agent-chat-hop"><span>Preparing retrieval…</span></div>'}
      </div>
      ${run.trace?.stop_reason ? `<p class="model-meta">${escapeHtml(run.trace.stop_reason)} · ${escapeHtml(run.trace.completed_hops?.length || 0)} hop(s) · ${Number(run.trace.duration_ms || 0).toFixed(0)} ms</p>` : ""}
      </details>` : '<p class="agent-evidence-details-collapsed">Evidence details are hidden; the notebook and completion ledger remain live.</p>'}
    </details>
  `;
}

function replaceHtmlPreservingScroll(node, html) {
  if (!node) return;
  const scrollState = captureScrollState(node);
  node.innerHTML = html;
  restoreScrollState(node, scrollState);
  requestAnimationFrame(() => {
    restoreScrollState(node, scrollState);
  });
}

function pinLiveTracePanelsToLatest() {
  // Live renders must not take control of a pane the operator is reading.
  // Scroll positions are captured and restored by replaceHtmlPreservingScroll.
}

function selectedAgentChatTurn() {
  const turns = state.agentChat.turns || [];
  const selected = turns.find((turn) => turn.jobId === state.agentChat.selectedTurnId);
  if (selected) return selected;
  return [...turns].reverse().find((turn) => turn.run || turn.status === "queued" || turn.status === "running") || null;
}

function renderAgentChatDiagnostics(turnOrRun = null) {
  const node = $("agent-chat-live-diagnostics");
  if (!node) return;
  const turn = turnOrRun && turnOrRun.jobId ? turnOrRun : null;
  const run = turn ? turn.run : turnOrRun;
  const query = turn?.query || run?.query || "";
  if (!turn && !run) {
    replaceHtmlPreservingScroll(node, '<div class="agent-diagnostics-empty"><strong>No response selected</strong><span>Select an agent response in the conversation to inspect its live run.</span></div>');
    return;
  }
  if (!run) {
    replaceHtmlPreservingScroll(node, `<div class="agent-diagnostics-selected"><span class="workbench-eyebrow">SELECTED RESPONSE</span><strong>${escapeHtml(query || "Agent question")}</strong><span class="status-pill running">Waiting for run data…</span></div><div class="agent-diagnostics-empty">The request is queued. The diagnostics panes will populate as soon as the controller emits its first event.</div>`);
    return;
  }
  const status = run.status === "running" ? "running" : run.status === "failed" ? "fail" : run.status === "completed" ? "pass" : "idle";
  const statusLabel = run.status === "running" ? "Live" : run.status === "failed" ? "Failed" : run.status === "completed" ? "Complete" : "Pending";
  replaceHtmlPreservingScroll(node, `
    <div class="agent-diagnostics-selected">
      <div><span class="workbench-eyebrow">SELECTED RESPONSE</span><strong>${escapeHtml(query || "Agent question")}</strong></div>
      <span class="status-pill ${status}">${statusLabel}</span>
    </div>
    <div class="agent-trace-live-panels" aria-label="Live notebook and controller state">
      ${renderAgentNotebook(run)}
      <div class="agent-diagnostics-divider" data-agent-diagnostics-divider role="separator" aria-orientation="horizontal" aria-valuemin="25" aria-valuemax="75" aria-valuenow="44" tabindex="0" aria-label="Resize notebook and controller state" title="Drag to resize notebook and controller state"><span aria-hidden="true"></span></div>
      ${renderLiveControllerState(run)}
    </div>`);
  setupAgentDiagnosticsDivider();
  updateWorkbenchStage(run.controller?.stage || (run.status === "completed" ? "answer" : "planning"));
  pinLiveTracePanelsToLatest();
}

function agentUserError(message) {
  if (/\b503\b|Service Unavailable/i.test(String(message || ""))) {
    return "Agent queries are currently unavailable. No answer was generated. Please try again after the service is available.";
  }
  return String(message || "The request failed. No answer was generated.");
}

function agentRepairStatusLabel(request) {
  const replay = request.latest_regression?.status;
  if (replay === "passed") return "Fix verified by regression replay";
  if (replay === "failed") return "Regression check failed";
  if (replay === "blocked") return "Regression check blocked";
  if (request.latest_fix) return "Fix recorded; regression check pending";
  if (request.gateway_handoff_status === "failed") return "Gateway handoff failed; retry available";
  if (request.gateway_handoff_status === "pending") return "Saved; opening Gateway repair session…";
  if (request.gateway_handoff_status === "sent") return "Gateway repair session opened";
  return "Saved in app database; Gateway handoff not requested";
}

function renderAgentRepairFeedback(jobId, requestState = {}) {
  if (requestState.request) {
    const feedback = requestState.request.feedback;
    const selected = Array.isArray(feedback?.issue_codes) ? feedback.issue_codes : [];
    return `<div class="agent-repair-handoff agent-repair-saved"><strong>Feedback saved</strong><small>${escapeHtml(selected.join(", ") || "saved")}${feedback?.other_feedback ? ` · ${escapeHtml(feedback.other_feedback)}` : ""}</small></div>`;
  }
  if (requestState.pending) {
    return `<div class="agent-repair-handoff"><strong>Saving run and feedback…</strong><small role="status">The complete server-owned run is being stored before the repair handoff.</small></div>`;
  }
  if (requestState.error) {
    return `<div class="agent-repair-handoff"><strong>Feedback save failed</strong><small class="error-text">${escapeHtml(requestState.error)}</small></div>`;
  }
  return `<form class="agent-repair-feedback" data-agent-repair-form="${escapeHtml(jobId)}">
    <strong>What should be reviewed?</strong>
    <small>Select all that apply. This feedback is saved with the complete run and can become a regression case.</small>
    <div class="agent-repair-feedback-options">
      ${AGENT_REPAIR_FEEDBACK_OPTIONS.map((option) => `<label class="agent-repair-feedback-option"><input type="checkbox" value="${escapeHtml(option.id)}" data-agent-repair-issue="${escapeHtml(option.id)}"><span>${escapeHtml(option.label)}</span></label>`).join("")}
    </div>
    <textarea data-agent-repair-other placeholder="If you selected Other, describe what went wrong…" maxlength="4000" hidden></textarea>
    <button type="submit" class="secondary-button">Save run &amp; feedback</button>
    <small role="status">The full run is stored in the app database; a Gateway repair handoff is queued after saving.</small>
  </form>`;
}

const agentRepairPollTimers = new Map();
function scheduleAgentRepairRefresh(jobId, request) {
  clearTimeout(agentRepairPollTimers.get(jobId));
  agentRepairPollTimers.delete(jobId);
  if (request?.gateway_handoff_status === "pending") {
    agentRepairPollTimers.set(jobId, setTimeout(() => loadAgentRepairRequest(jobId), 2000));
  }
}

function agentEvaluationQuestionsFromPayload(payload) {
  const seen = new Set();
  return (Array.isArray(payload?.rows) ? payload.rows : []).map((row, index) => {
    const question = String(row?.question || row?.case?.query || "").trim();
    if (!question) return null;
    const key = question.toLocaleLowerCase();
    if (seen.has(key)) return null;
    seen.add(key);
    const cells = Object.values(row?.cells || {});
    const scored = cells.filter((cell) => ["pass", "fail", "provisional"].includes(String(cell?.status || "")));
    const hasFailure = scored.some((cell) => String(cell?.status || "") === "fail" || String(cell?.final_status || "") === "fail");
    const hasProvisional = scored.some((cell) => String(cell?.status || "") === "provisional");
    const outcome = hasFailure ? "fail" : hasProvisional ? "running" : scored.length && scored.every((cell) => String(cell?.status || "") === "pass") ? "pass" : "pending";
    return {
      number: Number(row?.number || row?.question_number || index + 1),
      caseId: String(row?.case_id || row?.case?.case_id || ""),
      question,
      category: String(row?.agent_case_category || row?.category || "").trim(),
      outcome,
      outcomeDetail: hasFailure
        ? "One or more evaluated stages failed."
        : outcome === "pass"
          ? "All recorded stages passed."
          : outcome === "running"
            ? "The current evaluation is still reconciling this question."
            : "Not evaluated in the current completed run.",
    };
  }).filter(Boolean);
}

function renderAgentQuestionMatrixDiagnostics(job = state.matrixJob) {
  const node = $("agent-chat-live-diagnostics");
  const isBatchRun = ["all_bank", "column"].includes(String(job?.mode || ""));
  if (!node || !isBatchRun) return;
  const events = Array.isArray(job.events) ? job.events : [];
  const progress = questionMatrixProgress(job, state.questionMatrix?.rows || [], state.questionMatrix?.current_run);
  const total = progress.total;
  const completed = progress.completed;
  const currentQuestion = Number(job.current_question_number || 0);
  const currentEvent = [...events].reverse().find((event) => Number(event.question_number || 0) === currentQuestion) || events.at(-1) || {};
  const query = currentEvent.query || currentEvent.question || (currentQuestion ? `Question ${currentQuestion}` : "Question-bank evaluation");
  const status = String(job.status || "queued");
  const statusLabel = status === "running" ? "Live" : status === "completed" ? "Complete" : status === "failed" ? "Failed" : "Queued";
  const visibleEvents = events.slice(-28).reverse();
  const displayEvent = (event) => event?.source && typeof event.source === "object" && event.source.event
    ? { ...event.source, question_number: event.question_number, controller_source: event.controller_source }
    : event;
  const eventReason = (event) => {
    const item = displayEvent(event);
    return item.detail || item.error || item.rationale || item.reason || item.executed_query || item.query || item.input || item.step || item.event?.replaceAll("_", " ") || "working";
  };
  const eventLabel = (event) => agentEventLabel(displayEvent(event).event || event.event || "event");
  const stateEvent = [...events].reverse().map(displayEvent).find((event) => event.event === "controller_state") || {};
  const controllerState = job.current_controller_state || stateEvent || {};
  const ledger = controllerState.controlled_ledger_view || {};
  const facets = controllerState.verification_facets || [];
  const confirmed = Number(controllerState.notebook_counts?.confirmed ?? ledger.verified_claims?.length ?? facets.filter((item) => item.status === "confirmed").length ?? 0);
  const unresolved = Number(controllerState.notebook_counts?.unresolved ?? ledger.unresolved_facets?.length ?? facets.filter((item) => item.status !== "confirmed").length ?? 0);
  const candidates = Number(controllerState.notebook_counts?.active_candidates ?? ledger.active_candidates?.length ?? 0);
  const rejected = Number(controllerState.notebook_counts?.rejected_candidates ?? ledger.rejected_candidates?.length ?? 0);
  const controllerSourceLabel = job.evaluation_engine === "react_controller" ? "Current ReAct evidence controller" : "Deterministic matrix pipeline";
  replaceHtmlPreservingScroll(node, `
    <div class="agent-diagnostics-selected">
      <div><span class="workbench-eyebrow">LIVE EVALUATION</span><strong>${escapeHtml(query)}</strong></div>
      <span class="status-pill ${status === "failed" ? "fail" : status === "completed" ? "pass" : "running"}">${statusLabel}</span>
    </div>
    <div class="agent-trace-live-panels" aria-label="Live question evaluation state">
      <section class="agent-notebook" aria-label="Live evaluation notebook">
        <div class="agent-notebook-header"><div><h3>Evaluation notebook</h3><p>${escapeHtml(controllerSourceLabel)} · structured notes for the selected question.</p></div><span class="agent-notebook-live"><span class="activity-dot"></span>${status === "running" ? "updating live" : "final record"}</span></div>
        ${visibleEvents.length ? `<ol class="agent-notebook-list" data-agent-notebook-list data-scroll-key="agent-diagnostics-notebook">${visibleEvents.map((event) => { const item = displayEvent(event); return `<li class="agent-notebook-entry ${item.status === "error" || item.event === "answer_blocked" || item.event === "run_failed" ? "warning" : item.event === "case_completed" || item.event === "run_completed" ? "success" : "active"}"><div class="agent-notebook-entry-head"><span class="agent-notebook-stage">${escapeHtml(item.stage || event.matrix_key || event.step || "controller")}</span><strong>${escapeHtml(eventLabel(event))}</strong><span class="agent-notebook-event">Q${escapeHtml(String(event.question_number || "?"))}</span></div><p>${escapeHtml(eventReason(event))}</p><details class="agent-notebook-entry-details"><summary>Full details</summary>${renderDebugJson(event)}</details></li>`; }).join("")}</ol>` : '<div class="agent-notebook-empty">Waiting for the controller to emit its first event…</div>'}
      </section>
      <div class="agent-diagnostics-divider" data-agent-diagnostics-divider role="separator" aria-orientation="horizontal" aria-valuemin="25" aria-valuemax="75" aria-valuenow="44" tabindex="0" aria-label="Resize evaluation notebook and controller state" title="Drag to resize evaluation notebook and controller state"><span aria-hidden="true"></span></div>
      <section class="live-controller-state" data-controller-state aria-label="Batch controller state">
        <header class="controller-state-header"><div><h4>Controller state</h4><p class="model-meta">${escapeHtml(controllerSourceLabel)} · live completion state for the selected question</p></div></header>
        <div class="controller-state-body">
          <section class="live-completion-ledger" data-completion-ledger aria-live="polite"><div class="controller-state-section-heading"><strong>Completion ledger</strong><span class="controller-next">${escapeHtml(controllerState.next_required_action || job.current_stage_key || "preparing")}</span></div><div class="completion-ledger-scroll"><div class="completion-ledger-summary-row"><div class="controller-counts"><span class="confirmed">${confirmed} confirmed</span><span class="unresolved">${unresolved} unresolved</span><span>${candidates} candidates</span><span class="rejected">${rejected} rejected</span><span>${completed}/${total || "?"} questions</span></div></div><details><summary>Structured controller state</summary>${renderDebugJson(controllerState)}</details></div></section>
          <section class="live-controller-log" data-controller-log aria-live="polite"><div class="controller-state-section-heading"><strong>Controller log</strong><span class="controller-log-count">${events.length} event${events.length === 1 ? "" : "s"}</span></div><div class="controller-log-scroll">${visibleEvents.length ? `<ol class="controller-log-list">${visibleEvents.map((event) => { const item = displayEvent(event); return `<li class="controller-log-entry ${item.status === "error" || item.event === "answer_blocked" || item.event === "run_failed" ? "error" : item.event === "case_completed" || item.event === "run_completed" ? "success" : ""}"><div><span class="controller-log-stage">${escapeHtml(eventLabel(event))}</span><span class="controller-log-step">Q${escapeHtml(String(event.question_number || "?"))}</span></div><p class="controller-log-summary">${escapeHtml(eventReason(event))}</p><details class="controller-log-payload"><summary>Full details</summary><pre>${escapeHtml(JSON.stringify(event, null, 2))}</pre></details></li>`; }).join("")}</ol>` : '<div class="agent-notebook-empty">Waiting for the controller to emit its first event…</div>'}</div></section>
        </div>
      </section>
    </div>`);
  setupAgentDiagnosticsDivider();
  updateWorkbenchStage(job.current_stage_key || "planning");
  pinLiveTracePanelsToLatest();
}

function questionGenerationStatusText(job) {
  const accepted = Number(job?.generated_question_count || 0);
  const configuredTarget = Number(job?.generation?.max_questions);
  const target = Number.isFinite(configuredTarget) && configuredTarget > 0 ? configuredTarget : "?";
  const scope = job?.corpus_id || job?.generation?.corpus_id || "selected corpus";
  const counts = `${accepted}/${target}`;
  if (job?.status === "failed") {
    return `Generation failed · ${counts} accepted · ${job.error || "see job details and retry after correction"}`;
  }
  if (job?.generation_outcome === "bounded_partial") {
    const reasons = {
      total_failure_budget_exhausted: "total failure budget exhausted",
      consecutive_failure_budget_exhausted: "consecutive failure budget exhausted",
    };
    const reason = reasons[job?.generation_stop_reason] || "finite generation-failure budget exhausted";
    return `Generation stopped · ${counts} accepted · finite generation-failure budget exhausted (${reason}) · ${scope}`;
  }
  if (job?.generation_outcome === "full_target") {
    return `Generation complete · ${counts} target questions accepted · ${scope}`;
  }
  // Historical jobs predate generation_outcome and retain their original wording.
  return `Generation complete · ${accepted} reviewed questions accepted · ${scope}`;
}

function renderAgentQuestionDrawerStatus() {
  const node = $("agent-chat-question-bank-status");
  const questions = state.agentChat.evaluationQuestions || [];
  const counts = Object.fromEntries(["pass", "fail", "running", "pending"].map((key) => [key, questions.filter((item) => item.outcome === key).length]));
  const job = state.matrixJob;
  const active = job && ["queued", "running", "stopping"].includes(String(job.status || ""));
  const isBatchRun = ["all_bank", "column"].includes(String(job?.mode || ""));
  const progress = questionMatrixProgress(job || {}, state.questionMatrix?.rows || [], state.questionMatrix?.current_run);
  const completedQuestions = progress.completed;
  const totalQuestions = progress.total;
  const runText = active
    ? isBatchRun
      ? ` · ${job.status} · ${completedQuestions}/${totalQuestions || "?"} questions`
      : ` · ${job.status} · ${job.generated_question_count || 0}/${job.generation?.max_questions || "?"} accepted question(s)`
    : job?.status === "completed" ? " · latest run complete" : "";
  if (node) node.textContent = `${questions.length} question${questions.length === 1 ? "" : "s"} · ${counts.pass} passed · ${counts.fail} failed · ${counts.pending} pending${runText}`;
  const jobStatus = $("agent-chat-question-job-status");
  if (jobStatus) {
    if (active) {
      const lastEvent = Array.isArray(job.events) ? job.events.at(-1) : null;
      const detail = lastEvent?.event ? ` · ${String(lastEvent.event).replaceAll("_", " ")}` : "";
      const scope = job.corpus_id || job.generation?.corpus_id || "selected corpus";
      jobStatus.className = "agent-chat-question-job-status active";
      jobStatus.textContent = isBatchRun
        ? `Evaluation ${job.status} · ${completedQuestions}/${totalQuestions || "?"} questions complete · ${scope}${detail}`
        : `Generation ${job.status} · ${job.generated_question_count || 0}/${job.generation?.max_questions || "?"} accepted · ${scope}${detail}`;
    } else if (job?.status === "completed") {
      jobStatus.className = job?.generation_outcome === "bounded_partial"
        ? "agent-chat-question-job-status partial"
        : "agent-chat-question-job-status complete";
      jobStatus.textContent = isBatchRun
        ? `Evaluation complete · ${completedQuestions}/${totalQuestions || "?"} questions processed · ${job.corpus_id || "selected corpus"}`
        : questionGenerationStatusText(job);
    } else if (job?.status === "failed") {
      jobStatus.className = "agent-chat-question-job-status failed";
      jobStatus.textContent = isBatchRun
        ? `Evaluation failed · ${job.error || "see job details and retry after correction"}`
        : questionGenerationStatusText(job);
    } else {
      jobStatus.className = "agent-chat-question-job-status";
      jobStatus.textContent = "No question-generation job started from this Workbench.";
    }
  }
  const scopeNode = $("agent-chat-generation-scope");
  if (scopeNode) {
    const corpus = String($("agent-chat-corpus")?.value || "").trim() || "selected Workbench corpus";
    const method = $("agent-chat-generation-task")?.value === "multi_step_retrieval"
      ? "Multi-step uses source-backed case generation"
      : "Single-step uses the local question model, source-claim validation, and a separate reviewer";
    scopeNode.textContent = `Source corpus: ${corpus} · ${method}; “Run all” uses the current ReAct evidence controller plus the model-judged evaluation path.`;
  }
  const busy = Boolean(active);
  ["agent-chat-generate-questions", "agent-chat-run-all-questions", "agent-chat-refresh-questions"].forEach((id) => {
    const button = $(id);
    if (button) button.disabled = busy && id !== "agent-chat-refresh-questions";
  });
  renderAgentQuestionRunOutput(job);
  renderAgentQuestionMatrixDiagnostics(job);
}

function renderAgentQuestionRunOutput(job = state.matrixJob) {
  const node = $("agent-chat-question-run-output");
  if (!node) return;
  const isBatchRun = ["all_bank", "column"].includes(String(job?.mode || ""));
  if (!job || !isBatchRun) {
    node.innerHTML = '<div class="agent-chat-question-run-empty">Run all questions to see each question, stage, and result here.</div>';
    return;
  }
  const events = Array.isArray(job.events) ? job.events : [];
  const caseEvents = new Map();
  for (const event of events) {
    if (!event?.case_id) continue;
    const key = `${event.dataset || ""}::${event.case_id}::${event.question_number || ""}`;
    if (["case_started", "step_started", "step_completed", "retrieval_scored", "query_stream_completed", "case_completed", "answer_blocked", "answer_scored"].includes(event.event)) {
      caseEvents.set(key, { ...(caseEvents.get(key) || {}), ...event });
    }
  }
  const rows = [...caseEvents.values()].slice(-12);
  const progress = questionMatrixProgress(job, state.questionMatrix?.rows || [], state.questionMatrix?.current_run);
  const completed = progress.completed;
  const total = progress.total;
  const current = job.current_question_number ? `Question ${job.current_question_number}${total ? ` of ${total}` : ""}` : "Preparing next question";
  const statusLabel = String(job.status || "queued").replaceAll("_", " ");
  node.innerHTML = `
    <div class="agent-chat-question-run-header"><strong>Live question output</strong><span>${escapeHtml(statusLabel)} · ${completed}${total ? `/${total}` : ""} complete</span></div>
    <div class="agent-chat-question-run-current">${escapeHtml(current)}</div>
    ${rows.length ? `<ol class="agent-chat-question-run-list">${rows.map((event) => {
      const complete = event.event === "case_completed";
      const failed = complete && (event.retrieval_passed === false || event.answer_passed === false);
      const outcome = !complete ? "RUNNING" : failed ? "FAIL" : "PASS";
      const outcomeClass = !complete ? "running" : failed ? "fail" : "pass";
      const failureReasons = readableValue(event.failure_reasons);
      const detail = readableValue(event.answer_preview || failureReasons || event.detail || readableValue(event.event)?.replaceAll("_", " ") || "working");
      return `<li class="${outcomeClass}"><span class="agent-chat-question-run-badge">${outcome}</span><span><strong>Q${escapeHtml(readableValue(event.question_number) || "?")}</strong> ${escapeHtml(shortText(readableValue(event.query || event.question || event.case_id), 150))}<small>${escapeHtml(shortText(detail, 220))}</small></span></li>`;
    }).join("")}</ol>` : '<div class="agent-chat-question-run-empty">Waiting for the first question event…</div>'}
  `;
}

function renderAgentChatQuestionPresets() {
  const questions = state.agentChat.evaluationQuestions || [];
  renderAgentQuestionDrawerStatus();
  const nodes = [$("agent-chat-question-presets"), $("agent-chat-question-presets-inline")].filter(Boolean);
  if (!nodes.length) return;
  const markup = questions.length ? questions.map((item) => `
    <button type="button" class="agent-chat-question" data-agent-suggestion="${escapeHtml(item.question)}" title="Use evaluation question ${item.number}">
      <span class="agent-chat-question-number">${escapeHtml(String(item.number).padStart(2, "0"))}</span>
      <span class="agent-chat-question-text">${escapeHtml(item.question)}</span>
      ${item.category ? `<span class="agent-chat-question-category">${escapeHtml(item.category.replaceAll("_", " "))}</span>` : ""}
      <span class="agent-chat-question-outcome ${escapeHtml(item.outcome)}">${escapeHtml(item.outcome === "pass" ? "PASS" : item.outcome === "fail" ? "FAIL" : item.outcome === "running" ? "RUNNING" : "PENDING")}</span>
    </button>
  `).join("") : '<div class="agent-chat-question-empty">No current evaluation questions are available.</div>';
  nodes.forEach((node) => { node.innerHTML = markup; });
  setupAgentChatSuggestions();
}

function collapseAgentQuestionBank() {
  if (state.agentChat.questionBankCollapsed) return;
  state.agentChat.questionBankCollapsed = true;
  renderAgentChat();
}

function renderAgentChatQuestionListState() {
  if (state.agentChat.questionBankCollapsed) {
    return '<div class="agent-chat-question-collapsed-note" role="status">Question list moved to the Questions drawer.</div>';
  }
  return `<section class="agent-chat-question-presets agent-chat-question-presets-inline" aria-labelledby="agent-chat-question-presets-inline-title">
    <div class="agent-chat-question-presets-heading">
      <h4 id="agent-chat-question-presets-inline-title">Evaluation questions</h4>
      <span>${state.agentChat.evaluationQuestions.length ? "Select a question from the current agent evaluation set." : "Loading evaluation questions…"}</span>
    </div>
    <div id="agent-chat-question-presets-inline" class="agent-chat-question-list" aria-live="polite">
      ${state.agentChat.evaluationQuestions.length ? "" : '<div class="agent-chat-question-empty">Loading evaluation questions…</div>'}
    </div>
  </section>`;
}

function renderAgentChatLiveReasoning(run) {
  // The notebook, completion ledger, and controller log live in the external diagnostics panel.
  const controller = run?.controller || {};
  const stage = String(controller.stage || (run?.status === "completed" ? "answer" : "planning"));
  const hop = controller.active_hop_id ? ` · ${controller.active_hop_id}` : "";
  const next = String(controller.next_required_action || "Waiting for the controller");
  const reasoningEvents = new Set([
    "pre_search_scope_satisfied",
    "pre_search_decision",
    "answerability_decision",
    "tool_call_started",
    "tool_call_completed",
    "hop_started",
    "hop_completed",
    "claim_verified",
    "coverage_review",
    "coverage_followup_selected",
    "react_finish_selected",
  ]);
  const event = [...(run?.events || [])].reverse().find((item) => reasoningEvents.has(item.event));
  const eventLabel = event ? agentEventLabel(event.event) : "Controller starting";
  const eventReason = event?.rationale
    || event?.reason
    || event?.verification?.rationale
    || event?.verification?.reason
    || event?.decision
    || event?.executed_query
    || event?.planned_query
    || event?.objective
    || (event?.event === "tool_call_started" ? "The agent is querying the selected manual for grounded evidence." : "The controller is preparing the next bounded retrieval step.");
  const isRunning = run?.status === "running";
  const title = isRunning ? "Live reasoning" : "Reasoning summary";
  return `<div class="agent-chat-current-step" aria-live="polite">
    <span class="agent-chat-current-step-label">Current step</span>
    <strong>${escapeHtml(stage.replaceAll("_", " "))}${escapeHtml(hop)}</strong>
    <small>Next: ${escapeHtml(next.replaceAll("_", " "))}</small>
  </div>
  <details class="agent-chat-live-reasoning"${isRunning ? " open" : ""}>
    <summary><span>${title}</span><small>${escapeHtml(eventLabel)}</small></summary>
    <p>${escapeHtml(String(eventReason))}</p>
    ${event?.missing_facets?.length ? `<small>Still unresolved: ${escapeHtml(event.missing_facets.join(", "))}</small>` : ""}
  </details>`;
}

function agentSelectableCorpusOptions(answer) {
  const seen = new Set();
  return (Array.isArray(answer?.corpus_options) ? answer.corpus_options : [])
    .filter((option) => option && String(option.corpus_id || "").trim())
    .filter((option) => {
      const corpusId = String(option.corpus_id).trim();
      if (seen.has(corpusId)) return false;
      seen.add(corpusId);
      return true;
    });
}

async function loadAgentChatQuestionPresets() {
  const errors = [];
  let selectedPayload = null;
  let questions = [];
  for (const endpoint of [corpusScopedPath("/local/question-matrix"), corpusScopedPath("/local/agent-matrix")]) {
    try {
      const payload = await localJson(endpoint);
      const candidateQuestions = agentEvaluationQuestionsFromPayload(payload);
      if (candidateQuestions.length) {
        selectedPayload = payload;
        questions = candidateQuestions;
        break;
      }
      selectedPayload ||= payload;
    } catch (error) {
      errors.push(`${endpoint}: ${error.message}`);
    }
  }
  if (questions.length || selectedPayload) {
    state.agentChat.evaluationQuestions = questions;
    state.agentChat.questionMatrixPayload = selectedPayload;
    state.agentChat.evaluationDataset = String(selectedPayload?.dataset || selectedPayload?.manifest_path || "");
    const activeJob = selectedPayload?.active_job;
    if (activeJob && ["queued", "running", "stopping"].includes(String(activeJob.status || ""))) {
      const wasDifferentJob = state.matrixJob?.id !== activeJob.id;
      state.matrixJob = activeJob;
      if (wasDifferentJob || !state.realtimeStreams["question-matrix"]) {
        watchMatrixJob(activeJob.id).catch((error) => renderAgentQuestionDrawerStatus({ status: "failed", error: error.message }));
      }
    }
    renderAgentChatQuestionPresets();
    return;
  }
  {
    state.agentChat.evaluationQuestions = [];
    const detail = errors.length ? errors.join(" · ") : "No question source returned data.";
    [$("agent-chat-question-presets"), $("agent-chat-question-presets-inline")]
      .filter(Boolean)
      .forEach((node) => { node.innerHTML = `<div class="agent-chat-question-empty">Evaluation questions unavailable: ${escapeHtml(detail)}</div>`; });
    renderAgentQuestionDrawerStatus();
  }
}

async function startWorkbenchQuestionGeneration() {
  if (state.matrixJob && ["queued", "running", "stopping"].includes(state.matrixJob.status)) {
    renderAgentQuestionDrawerStatus();
    return;
  }
  collapseAgentQuestionBank();
  const retrievalTask = $("agent-chat-generation-task")?.value || "single_step_retrieval";
  const count = Math.max(1, Math.min(100, intFromControl("agent-chat-generation-count", 10)));
  const timeout = Math.max(30, Math.min(3600, intFromControl("agent-chat-generation-timeout", 180)));
  const corpusId = selectedCorpusId();
  const payload = {
    corpus_id: corpusId,
    retrieval_task: retrievalTask,
    multi_step_case_family: "all",
    max_questions: count,
    chunk_offset: 0,
    chunk_window: 0,
    questions_per_window: 1,
    num_ctx: retrievalTask === "single_step_retrieval" ? Number(MATRIX_GENERATION_DEFAULT_NUM_CTX) : 0,
    per_query_timeout_seconds: 60,
    question_generation_timeout_seconds: timeout,
    warmup_queries: 0,
    resume_previous_questions: retrievalTask === "single_step_retrieval" && Boolean($("agent-chat-generation-resume")?.checked),
    use_llm_generation: retrievalTask === "single_step_retrieval",
    prompt_guidance: retrievalTask === "single_step_retrieval" ? MATRIX_GENERATION_DEFAULT_PROMPT : "",
  };
  // Render an actual queued state before the network request returns. This is
  // important when the UI/API semaphore is busy: the user must see that the
  // click was accepted rather than an apparently frozen page.
  state.matrixJob = {
    status: "queued",
    mode: "generate_questions",
    corpus_id: corpusId,
    generation: payload,
    generated_question_count: 0,
    dataset_count: 1,
    completed_datasets: 0,
    events: [],
  };
  const status = $("agent-chat-question-job-status");
  if (status) {
    status.className = "agent-chat-question-job-status active";
    status.textContent = `Submitting ${count} reviewed question${count === 1 ? "" : "s"} for ${corpusId || "the selected corpus"}…`;
  }
  renderAgentQuestionDrawerStatus();
  try {
    const job = await localPostJson("/local/question-matrix/generate", payload);
    state.matrixJob = job;
    renderMatrixJobStatus(job);
    renderAgentQuestionDrawerStatus();
    watchMatrixJob(job.id).catch((error) => renderMatrixJobStatus({ ...job, status: "failed", error: error.message }));
  } catch (error) {
    if (await adoptExistingQuestionMatrixJob(error)) return;
    const failedJob = { status: "failed", mode: "generate_questions", corpus_id: corpusId, generation: payload, error: error.message, dataset_count: 1, completed_datasets: 0 };
    state.matrixJob = failedJob;
    renderMatrixJobStatus(failedJob);
    renderAgentQuestionDrawerStatus();
  }
}

async function startWorkbenchQuestionRun() {
  if (state.matrixJob && ["queued", "running", "stopping"].includes(state.matrixJob.status)) {
    renderAgentQuestionDrawerStatus();
    return;
  }
  collapseAgentQuestionBank();
  state.matrixJob = {
    status: "queued",
    mode: "all_bank",
    corpus_id: selectedCorpusId(),
    response_mode: "answer_with_citations",
    evaluation_engine: "react_controller",
    use_model_judge: true,
    stop_on_answer_failure: false,
    dataset_count: 0,
    completed_datasets: 0,
    events: [],
  };
  const status = $("agent-chat-question-job-status");
  if (status) {
    status.className = "agent-chat-question-job-status active";
    status.textContent = "Submitting the full question bank to the model-judged evaluation path…";
  }
  renderAgentQuestionDrawerStatus();
  try {
    const job = await localPostJson("/local/question-matrix/run", {
      mode: "all_bank",
      corpus_id: selectedCorpusId(),
      use_model_judge: true,
      stop_on_answer_failure: false,
      evaluation_engine: "react_controller",
    });
    state.matrixJob = job;
    renderMatrixJobStatus(job);
    renderAgentQuestionDrawerStatus();
    watchMatrixJob(job.id).catch((error) => renderMatrixJobStatus({ ...job, status: "failed", error: error.message }));
  } catch (error) {
    if (await adoptExistingQuestionMatrixJob(error)) return;
    const failedJob = { status: "failed", mode: "all_bank", use_model_judge: true, error: error.message, dataset_count: 0, completed_datasets: 0 };
    state.matrixJob = failedJob;
    renderMatrixJobStatus(failedJob);
    renderAgentQuestionDrawerStatus();
  }
}

function setupAgentQuestionDrawer() {
  const toggle = $("agent-question-drawer-toggle");
  const panel = $("agent-question-drawer-panel");
  const close = $("agent-question-drawer-close");
  if (!toggle || !panel) return;
  const composer = $("agent-chat-form");
  const fitDrawerToComposer = () => {
    if (panel.hidden) return;
    const panelTop = panel.getBoundingClientRect().top;
    const composerTop = composer?.getBoundingClientRect().top ?? window.innerHeight;
    const availableHeight = Math.max(96, Math.floor(Math.min(composerTop, window.innerHeight) - panelTop - 8));
    panel.style.height = `${availableHeight}px`;
    panel.style.maxHeight = `${availableHeight}px`;
  };
  const setOpen = (open) => {
    panel.hidden = !open;
    toggle.setAttribute("aria-expanded", String(open));
    toggle.classList.toggle("open", open);
    toggle.querySelector("span")?.replaceChildren(document.createTextNode(open ? "◂" : "▸"));
    if (open) requestAnimationFrame(fitDrawerToComposer);
  };
  toggle.addEventListener("click", () => setOpen(panel.hidden));
  close?.addEventListener("click", () => setOpen(false));
  window.addEventListener("resize", fitDrawerToComposer, { passive: true });
  if (composer && typeof ResizeObserver === "function") {
    new ResizeObserver(fitDrawerToComposer).observe(composer);
  }
  $("agent-chat-generate-questions")?.addEventListener("click", () => startWorkbenchQuestionGeneration().catch(console.error));
  $("agent-chat-run-all-questions")?.addEventListener("click", () => startWorkbenchQuestionRun().catch(console.error));
  $("agent-chat-refresh-questions")?.addEventListener("click", () => loadAgentChatQuestionPresets().catch(console.error));
  try {
    const saved = JSON.parse(localStorage.getItem(AGENT_CHAT_GENERATION_SETTINGS_KEY) || "{}");
    for (const [id, fallback] of [["agent-chat-generation-count", "10"], ["agent-chat-generation-task", "single_step_retrieval"], ["agent-chat-generation-timeout", "180"]]) {
      const node = $(id);
      if (node) node.value = String(saved[id] ?? fallback);
    }
    const resume = $("agent-chat-generation-resume");
    if (resume && saved.resume != null) resume.checked = Boolean(saved.resume);
  } catch { /* localStorage is optional in restricted/private browser modes */ }
  ["agent-chat-generation-count", "agent-chat-generation-task", "agent-chat-generation-timeout", "agent-chat-generation-resume"].forEach((id) => {
    $(id)?.addEventListener("change", () => {
      try {
        localStorage.setItem(AGENT_CHAT_GENERATION_SETTINGS_KEY, JSON.stringify({
          "agent-chat-generation-count": $("agent-chat-generation-count")?.value || "10",
          "agent-chat-generation-task": $("agent-chat-generation-task")?.value || "single_step_retrieval",
          "agent-chat-generation-timeout": $("agent-chat-generation-timeout")?.value || "180",
          resume: Boolean($("agent-chat-generation-resume")?.checked),
        }));
      } catch { /* best effort only */ }
      renderAgentQuestionDrawerStatus();
    });
  });
  $("agent-chat-corpus")?.addEventListener("input", () => renderAgentQuestionDrawerStatus());
  setOpen(false);
}

function renderAgentChat() {
  const node = $("agent-chat-messages");
  const turns = state.agentChat.turns;
  const questionRunOutput = `
    <div id="agent-chat-question-run-output" class="agent-chat-question-run-output" aria-live="polite">
      <div class="agent-chat-question-run-empty">Run all questions to see each question, stage, and result here.</div>
    </div>`;
  const selectedTurn = selectedAgentChatTurn();
  if (selectedTurn && state.agentChat.selectedTurnId !== selectedTurn.jobId) {
    state.agentChat.selectedTurnId = selectedTurn.jobId;
  }
  if (!turns.length) {
    replaceHtmlPreservingScroll(node, `
      ${questionRunOutput}
      <div class="agent-chat-welcome">
        <h3>What do you need to find?</h3>
        <p>Ask about setup, wiring, specifications, troubleshooting, compatibility, or procedures in the indexed manuals.</p>
        ${renderAgentChatQuestionListState()}
      </div>`);
    setupAgentChatSuggestions();
    renderAgentChatQuestionPresets();
    renderAgentQuestionRunOutput(state.matrixJob);
    updateWorkbenchStage("planning");
    renderAgentChatDiagnostics(null);
    return;
  }
  replaceHtmlPreservingScroll(node, `${turns.map((turn, index) => {
    const run = turn.run;
    const answer = run?.answer;
    const policyShadow = turn.policyShadow || null;
    const running = !run || run.status === "running" || turn.status === "queued";
    const error = run?.error || turn.error;
    const corpusOptions = agentSelectableCorpusOptions(answer);
    return `
      <article class="agent-chat-turn">
        <div class="agent-chat-message user-message">
          <span class="agent-chat-role">You</span>
          <p>${escapeHtml(turn.query)}</p>
        </div>
        <div class="agent-chat-message assistant-message ${error ? "message-error" : ""} ${state.agentChat.selectedTurnId === turn.jobId ? "diagnostics-selected" : ""}" data-agent-diagnostics-message="${escapeHtml(turn.jobId)}">
          <span class="agent-chat-role">Manuals Agent</span>
          ${policyShadow ? `<section class="agent-policy-shadow" data-agent-policy-shadow>
            <div><strong>RL policy ${policyShadow.execution === "enabled" ? "execution" : "shadow"}</strong><span class="status-pill">${policyShadow.execution === "enabled" ? "enabled" : "read-only"}</span></div>
            <p>${policyShadow.recommendation ? `Recommendation for hop 1: <strong>${escapeHtml(policyShadow.recommendation)}</strong>` : "No learned recommendation yet; collect evaluated traces first."}</p>
            <small>Policy version ${Number(policyShadow.policy_version || 0)} · ${Number(policyShadow.updates || 0)} online updates · ${policyShadow.execution === "enabled" ? "learned strategy applied" : "execution disabled"}</small>
          </section>` : ""}
          ${running ? '<div class="agent-chat-thinking"><span class="activity-dot"></span> Searching and verifying evidence…</div>' : ""}
          ${run ? renderAgentChatLiveReasoning(run) : '<div class="agent-chat-current-step"><span class="agent-chat-current-step-label">Current step</span><strong>Queued</strong><small>Waiting for the controller to start.</small></div>'}
          ${error ? `<div class="error-box">${escapeHtml(agentUserError(error))}</div>` : ""}
          ${answer ? `
            <div class="model-meta">${answer.insufficient_evidence ? "Incomplete answer / abstained" : "Answer returned"}</div>
            <p class="answer-text">${escapeHtml(answer.answer || "No grounded answer was produced.")}</p>
            ${answer.followup_questions?.length ? `<section class="agent-followup-question"><strong>Clarification needed</strong><p>${escapeHtml(answer.followup_questions[0])}</p></section>` : ""}
            ${corpusOptions.length > 1 ? `<section class="agent-corpus-options"><strong>Select the manual to continue</strong><p>The request matches more than one indexed manual. Choose a scope; the same question will be rerun in this response.</p><div class="agent-corpus-option-list">${corpusOptions.map((option) => `<button type="button" class="secondary-button" data-agent-corpus="${escapeHtml(option.corpus_id)}" data-agent-corpus-query="${escapeHtml(turn.query)}" data-agent-corpus-turn="${escapeHtml(turn.jobId)}"><strong>${escapeHtml(option.label || option.corpus_id)}</strong>${option.source_filename ? `<small>${escapeHtml(option.source_filename)}</small>` : ""}</button>`).join("")}</div></section>` : ""}
            ${renderEvidenceGap(answer.evidence_gap)}
            ${answer.citations?.length ? `<section class="agent-chat-sources"><h4>Sources</h4>${renderCitations(answer.citations)}</section>` : ""}
            ${renderAnswerValidationOutcome(answer)}
            ${answer.warnings?.filter((warning) => warning !== ANSWER_VALIDATION_FALLBACK_WARNING).length ? `<div class="warning-box">${renderList(answer.warnings.filter((warning) => warning !== ANSWER_VALIDATION_FALLBACK_WARNING))}</div>` : ""}
          ` : (!running && !error ? '<div class="warning-box">The agent completed without a grounded answer.</div>' : "")}
          ${!running && run && !String(turn.jobId).startsWith("pending-") ? renderAgentRepairFeedback(turn.jobId, state.agentChat.repairRequests[turn.jobId] || {}) : ""}
        </div>
      </article>`;
  }).join("")}${questionRunOutput}`);
  renderAgentQuestionRunOutput(state.matrixJob);
  node.querySelectorAll("[data-agent-repair-form]").forEach((form) => {
    const other = form.querySelector("[data-agent-repair-other]");
    form.querySelectorAll('[data-agent-repair-issue="other"]').forEach((checkbox) => checkbox.addEventListener("change", () => {
      if (other) other.hidden = !checkbox.checked;
    }));
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const issueCodes = [...form.querySelectorAll("[data-agent-repair-issue]:checked")].map((input) => input.value);
      sendAgentRunForRepair(form.dataset.agentRepairForm, issueCodes, other?.value || "").catch(console.error);
    });
  });
  node.querySelectorAll("[data-agent-diagnostics-turn]").forEach((button) => button.addEventListener("click", () => {
    state.agentChat.selectedTurnId = button.dataset.agentDiagnosticsTurn;
    renderAgentChat();
    button.focus();
  }));
  node.querySelectorAll("[data-agent-diagnostics-message]").forEach((message) => message.addEventListener("click", (event) => {
    if (event.target.closest("button, a, details, summary, input, textarea, select")) return;
    state.agentChat.selectedTurnId = message.dataset.agentDiagnosticsMessage;
    renderAgentChat();
  }));
  node.querySelectorAll("[data-agent-corpus]").forEach((button) => button.addEventListener("click", () => {
    const corpusId = String(button.dataset.agentCorpus || "").trim();
    const query = String(button.dataset.agentCorpusQuery || "").trim();
    const turnId = String(button.dataset.agentCorpusTurn || "").trim();
    if (!corpusId || !query || !turnId) return;
    $("agent-chat-corpus").value = corpusId;
    sendAgentChatMessage(query, corpusId, turnId).catch(console.error);
  }));
  updateAgentTraceClocks();
  pinLiveTracePanelsToLatest();
  const activeTurn = selectedAgentChatTurn() || [...turns].reverse().find((turn) => turn.run);
  renderAgentChatDiagnostics(activeTurn || null);
  const controllerStage = activeTurn?.run?.controller?.stage || (activeTurn?.run?.status === "completed" ? "answer" : "planning");
  updateWorkbenchStage(controllerStage);
}

function updateAgentTraceClocks() {
  document.querySelectorAll("[data-trace-clock]").forEach((node) => {
    const startedAt = Number(node.dataset.traceStart || 0);
    const budget = Number(node.dataset.traceBudget || 180);
    if (!startedAt) return;
    const elapsed = Math.max(0, (performance.now() - startedAt) / 1000);
    node.textContent = `${elapsed.toFixed(0)}s elapsed · ${Math.max(0, budget - elapsed).toFixed(0)}s remaining in the bounded run budget`;
    node.parentElement?.classList.toggle("warning", elapsed >= budget * 0.75);
  });
}

function updateWorkbenchStage(stage) {
  const normalized = String(stage || "planning").toLowerCase();
  const mapped = normalized.includes("answer") || normalized.includes("complete") ? "answer"
    : normalized.includes("recover") ? "recovery"
      : normalized.includes("verif") || normalized.includes("claim") ? "verification"
        : normalized.includes("retriev") || normalized.includes("hop") ? "retrieval"
          : "planning";
  const order = ["planning", "retrieval", "verification", "recovery", "answer"];
  const currentIndex = Math.max(0, order.indexOf(mapped));
  document.querySelectorAll("[data-workbench-stage]").forEach((node) => {
    node.classList.toggle("active", node.dataset.workbenchStage === mapped);
    node.classList.toggle("complete", order.indexOf(node.dataset.workbenchStage) < currentIndex);
  });
}

async function loadAgentRepairRequest(jobId) {
  try {
    const response = await fetchWithRetry(
      `/local/agent-runs/repair-requests/${encodeURIComponent(jobId)}`,
      { headers: { "Cache-Control": "no-cache" } },
      { retry: false },
    );
    if (response.status === 404) return;
    if (!response.ok) return;
    const request = await response.json();
    state.agentChat.repairRequests[jobId] = { request };
    scheduleAgentRepairRefresh(jobId, request);
    renderAgentChat();
  } catch (error) {
    console.debug("Agent repair request lookup pending", error);
  }
}

async function sendAgentRunForRepair(jobId, issueCodes = [], otherFeedback = "") {
  state.agentChat.repairRequests[jobId] = { pending: true };
  renderAgentChat();
  try {
    const request = await localPostJson("/local/agent-runs/repair-requests", {
      run_id: jobId,
      issue_codes: issueCodes,
      other_feedback: otherFeedback,
    });
    state.agentChat.repairRequests[jobId] = { request };
    scheduleAgentRepairRefresh(jobId, request);
  } catch (error) {
    state.agentChat.repairRequests[jobId] = { error: error.message || "Could not save the run." };
  }
  renderAgentChat();
}

function hydrateAgentChatJob(job) {
  if (!job) return;
  state.agentChat.job = job;
  state.agentChat.policyShadow = job.policy_shadow || null;
  if ($("agent-chat-policy-mode")) $("agent-chat-policy-mode").value = job.policy_shadow?.mode || "shadow";
  state.agentChat.sessionId = job.session_id || state.agentChat.sessionId;
  state.agentChat.memoryCount = Number(job.session_memory_count || 0);
  $("agent-chat-memory-status").textContent = state.agentChat.memoryCount
    ? `${state.agentChat.memoryCount} session memor${state.agentChat.memoryCount === 1 ? "y" : "ies"}`
    : "Session memory empty";
  const run = agentRunFromJob(job);
  let turn = state.agentChat.turns.find((item) => item.jobId === job.id);
  if (!turn) {
    turn = { jobId: job.id, query: job.query || "Agent question", status: job.status, run, policyShadow: job.policy_shadow || null };
    state.agentChat.turns.push(turn);
    if (!state.agentChat.selectedTurnId) state.agentChat.selectedTurnId = job.id;
  } else {
    turn.status = job.status;
    turn.run = run;
    turn.policyShadow = job.policy_shadow || turn.policyShadow || null;
  }
  const active = isActiveJobStatus(job.status);
  $("agent-chat-send").disabled = active;
  const status = $("agent-chat-status");
  const mode = jobStatusMode(job.status);
  status.textContent = active ? "Working" : mode === "fail" ? "Failed" : mode === "pass" ? "Complete" : "Ready";
  status.className = `status-pill ${mode}`;
  renderAgentChat();
}

async function pollAgentChatJob(jobId) {
  if (state.agentChat.timer) clearTimeout(state.agentChat.timer);
  const job = await localJson(`/local/agent-runs/jobs/${encodeURIComponent(jobId)}`);
  hydrateAgentChatJob(job);
  if (isActiveJobStatus(job.status)) {
    state.agentChat.timer = setTimeout(() => pollAgentChatJob(jobId).catch((error) => {
      $("agent-chat-status").textContent = "Reconnect pending";
      $("agent-chat-status").className = "status-pill running";
      const turn = state.agentChat.turns.find((item) => item.jobId === jobId);
      if (turn) {
        turn.error = isTransientFetchError(error)
          ? "Live UI updates are reconnecting; the server-side agent run is preserved."
          : error.message;
      }
      renderAgentChat();
    }), MATRIX_JOB_POLL_MS);
    return;
  }
  state.agentChat.timer = null;
  $("agent-chat-send").disabled = false;
}

function stopAgentChatLivePoll() {
  if (state.agentChat.livePollTimer) {
    clearInterval(state.agentChat.livePollTimer);
    state.agentChat.livePollTimer = null;
  }
}

function watchAgentChatLiveState(jobId) {
  stopAgentChatLivePoll();
  const refresh = async () => {
    if (!state.agentChat.job || state.agentChat.job.id !== jobId) return;
    try {
      const job = await localJson(`/local/agent-runs/jobs/${encodeURIComponent(jobId)}`);
      if (!state.agentChat.job || state.agentChat.job.id !== jobId) return;
      hydrateAgentChatJob(job);
      if (!isActiveJobStatus(job.status)) stopAgentChatLivePoll();
    } catch (error) {
      // SSE remains the primary path; keep the bounded poll alive for transient
      // UI/API reconnects and let the terminal reconciliation report failures.
      console.debug("Agent live-state refresh pending", error);
    }
  };
  refresh();
  state.agentChat.livePollTimer = setInterval(refresh, AGENT_CHAT_LIVE_POLL_MS);
}

function applyAgentJobEnvelope(job, envelope) {
  const payload = envelope.payload || {};
  if (envelope.phase === "job_started") job.status = "running";
  if (isTerminalRunEnvelope(envelope)) job.status = envelope.status;
  const backend = payload.backend;
  const sourceEvent = payload.source;
  if (backend && job.runs?.[backend]) {
    const run = job.runs[backend];
    if (envelope.phase === "backend_started") run.status = "running";
    if (sourceEvent) {
      run.events = [...(run.events || []), sourceEvent];
      if (sourceEvent.event === "run_completed") run.status = "completed";
      if (sourceEvent.event === "run_failed") {
        run.status = "failed";
        run.error = sourceEvent.error;
      }
    }
  }
}

function watchAgentChatJob(jobId) {
  if (state.agentChat.timer) clearTimeout(state.agentChat.timer);
  state.agentChat.timer = null;
  watchAgentChatLiveState(jobId);
  return streamRunEvents(jobId, {
    streamKey: "agent-chat",
    onEvent: (envelope) => {
      if (!state.agentChat.job || state.agentChat.job.id !== jobId) return;
      applyAgentJobEnvelope(state.agentChat.job, envelope);
      hydrateAgentChatJob(state.agentChat.job);
    },
    reconcile: async () => hydrateAgentChatJob(
      await localJson(`/local/agent-runs/jobs/${encodeURIComponent(jobId)}`),
    ),
    fallback: async () => pollAgentChatJob(jobId),
  });
}

async function loadAgentChatJob() {
  const payload = await localJson("/local/agent-chat/current");
  // The server endpoint reports the latest chat job across the UI process.
  // Once the user starts a new conversation, never hydrate that new session
  // with a terminal or running job owned by the previous session.  The
  // initial page load has no client session yet, so it may still resume the
  // latest server-side run as before.
  const currentSessionId = String(state.agentChat.sessionId || "").trim();
  const returnedSessionId = String(payload.job?.session_id || "").trim();
  if (payload.job && currentSessionId && returnedSessionId && currentSessionId !== returnedSessionId) {
    return;
  }
  if (!payload.job) {
    const staleTurns = state.agentChat.turns.filter((turn) =>
      String(turn.jobId || "").startsWith("pending-") || isActiveJobStatus(turn.status)
    );
    staleTurns.forEach((turn) => {
      turn.status = "failed";
      turn.error = "The UI was reloaded before the agent job reached the server. No agent run is active.";
    });
    if (staleTurns.length) {
      $("agent-chat-send").disabled = false;
      $("agent-chat-status").textContent = "Recovered";
      $("agent-chat-status").className = "status-pill fail";
      renderAgentChat();
    }
    if (!state.agentChat.sessionId) {
      const sessionPayload = await localPostJson("/local/agent-chat/session", { action: "new" });
      state.agentChat.sessionId = sessionPayload.session.id;
    }
    return;
  }
  hydrateAgentChatJob(payload.job);
  if (!isActiveJobStatus(payload.job.status)) loadAgentRepairRequest(payload.job.id).catch(console.error);
  if (isActiveJobStatus(payload.job.status)) watchAgentChatJob(payload.job.id).catch(console.error);
}

async function reconcileActiveAgentChatJob(message = "An agent run is already active. Following the current run.") {
  try {
    const payload = await localJson("/local/agent-chat/current");
    if (payload.job && isActiveJobStatus(payload.job.status)) {
      state.agentChat.selectedTurnId = payload.job.id;
      hydrateAgentChatJob(payload.job);
      $("agent-chat-status").textContent = message;
      $("agent-chat-status").className = "status-pill running";
      await watchAgentChatJob(payload.job.id);
      return true;
    }
  } catch (error) {
    console.debug("Active agent reconciliation pending", error);
  }
  return false;
}

async function sendAgentChatMessage(queryOverride = "", corpusOverride = "", replaceTurnId = "") {
  const query = String(queryOverride || $("agent-chat-query").value).trim();
  if (!query) return;
  collapseAgentQuestionBank();
  if (!queryOverride) $("agent-chat-query").value = "";
  // The API permits only one live Agent-page run. Reconcile it before adding
  // anything to the conversation so a duplicate click cannot create a fake
  // queued bubble or overwrite the run that is already being observed.
  if (state.agentChat.job && isActiveJobStatus(state.agentChat.job.status)) {
    state.agentChat.selectedTurnId = state.agentChat.job.id;
    hydrateAgentChatJob(state.agentChat.job);
    $("agent-chat-status").textContent = "Following the active run";
    $("agent-chat-status").className = "status-pill running";
    await watchAgentChatJob(state.agentChat.job.id);
    return;
  }
  $("agent-chat-send").disabled = true;
  $("agent-chat-status").textContent = "Starting";
  $("agent-chat-status").className = "status-pill running";
  const existingTurn = replaceTurnId
    ? state.agentChat.turns.find((item) => item.jobId === replaceTurnId)
    : null;
  let startSettled = false;
  const startTimer = setTimeout(async () => {
    if (startSettled) return;
    try {
      const current = await localJson("/local/agent-chat/current");
      if (current.job && isActiveJobStatus(current.job.status)) {
        startSettled = true;
        if (existingTurn) {
          existingTurn.jobId = current.job.id;
          existingTurn.query = query;
          delete existingTurn.error;
        }
        hydrateAgentChatJob(current.job);
        await watchAgentChatJob(current.job.id);
        return;
      }
    } catch (_) {
      // The normal request path reports the concrete error if it returns.
    }
    if (startSettled) return;
    startSettled = true;
    $("agent-chat-send").disabled = false;
    $("agent-chat-status").textContent = "Start timed out";
    $("agent-chat-status").className = "status-pill fail";
    renderAgentChat();
  }, AGENT_CHAT_START_TIMEOUT_MS);
  try {
    const job = await localPostJson("/local/agent-chat/run", {
      query,
      corpus_ids: [String(corpusOverride || selectedCorpusId()).trim() || selectedCorpusId()],
      backends: [$('agent-chat-backend').value],
      retrieval_policy: $("agent-chat-policy-mode")?.value || "shadow",
      max_retrieval_hops: Math.max(1, Math.min(8, Number($("agent-chat-max-hops").value || 3))),
      max_tool_calls: Math.max(1, Math.min(6, Number($("agent-chat-max-tools").value || 2))),
      max_retrieval_seconds: Math.max(10, Math.min(300, Number($("agent-chat-max-seconds").value || 60))),
      session_id: state.agentChat.sessionId,
      memory_enabled: $("agent-chat-memory-enabled").checked,
    });
    startSettled = true;
    clearTimeout(startTimer);
    if (existingTurn) {
      // A manual choice is a continuation of the clarification response. Keep
      // one conversation bubble and replace its run in place instead of
      // appending the same question a second time.
      existingTurn.jobId = job.id;
      existingTurn.query = query;
      existingTurn.status = job.status;
      existingTurn.run = null;
      delete existingTurn.error;
    }
    hydrateAgentChatJob(job);
    await watchAgentChatJob(job.id);
  } catch (error) {
    startSettled = true;
    clearTimeout(startTimer);
    const detail = String(error.payload?.detail || error.message || "");
    if (/already active/i.test(detail) && await reconcileActiveAgentChatJob()) {
      $("agent-chat-send").disabled = true;
      renderAgentChat();
      return;
    }
    if (existingTurn) {
      existingTurn.status = "failed";
      existingTurn.error = detail;
    } else {
      state.agentChat.turns.push({ jobId: "agent-error-" + Date.now(), query, status: "failed", run: null, error: detail });
    }
    $("agent-chat-send").disabled = false;
    $("agent-chat-status").textContent = "Unavailable";
    $("agent-chat-status").className = "status-pill fail";
    renderAgentChat();
  }
}

function setupAgentChatSuggestions() {
  document.querySelectorAll("[data-agent-suggestion]").forEach((button) => {
    button.addEventListener("click", () => {
      collapseAgentQuestionBank();
      $("agent-chat-query").value = button.dataset.agentSuggestion;
      $("agent-chat-query").focus();
    });
  });
}

function restoreAgentChatSettings() {
  const fields = {
    hops: $("agent-chat-max-hops"),
    tools: $("agent-chat-max-tools"),
    seconds: $("agent-chat-max-seconds"),
  };
  try {
    const saved = JSON.parse(localStorage.getItem(AGENT_CHAT_SETTINGS_KEY) || "{}");
    const limits = { hops: [1, 8], tools: [1, 6], seconds: [10, 300] };
    Object.entries(fields).forEach(([key, field]) => {
      const value = Number(saved[key]);
      if (!field || !Number.isFinite(value)) return;
      const [minimum, maximum] = limits[key];
      field.value = String(Math.max(minimum, Math.min(maximum, Math.round(value))));
    });
  } catch (_) {
    // Ignore malformed browser state and retain the documented defaults.
  }
}

function persistAgentChatSettings() {
  const values = {
    hops: Number($("agent-chat-max-hops")?.value || 3),
    tools: Number($("agent-chat-max-tools")?.value || 2),
    seconds: Number($("agent-chat-max-seconds")?.value || 60),
  };
  try {
    localStorage.setItem(AGENT_CHAT_SETTINGS_KEY, JSON.stringify(values));
  } catch (_) {
    // Browser storage can be unavailable in private/embedded webviews.
  }
}

const AGENT_CHAT_SPLIT_DEFAULTS = Object.freeze({
  readiness: 8,
  hero: 72,
  composer: 87,
});

const AGENT_CHAT_SPLIT_LIMITS = Object.freeze({
  readiness: [6, 28],
  hero: [56, 160],
  composer: [72, 180],
});

function applyAgentChatSplits(values = AGENT_CHAT_SPLIT_DEFAULTS) {
  const root = document.documentElement;
  Object.entries(AGENT_CHAT_SPLIT_LIMITS).forEach(([key, [minimum, maximum]]) => {
    const candidate = Number(values[key]);
    const safe = Number.isFinite(candidate)
      ? Math.max(minimum, Math.min(maximum, Math.round(candidate)))
      : AGENT_CHAT_SPLIT_DEFAULTS[key];
    root.style.setProperty(`--rag-${key}-split`, `${safe}px`);
    document.querySelectorAll(`[data-layout-resizer="${key}"]`).forEach((bar) => {
      bar.setAttribute("aria-valuenow", String(safe));
    });
  });
}

function readAgentChatSplits() {
  let saved = {};
  try {
    saved = JSON.parse(localStorage.getItem(AGENT_CHAT_SPLIT_KEY) || "{}") || {};
  } catch (_) {
    saved = {};
  }
  return { ...AGENT_CHAT_SPLIT_DEFAULTS, ...saved };
}

function persistAgentChatSplits(values) {
  const normalized = {};
  Object.entries(AGENT_CHAT_SPLIT_LIMITS).forEach(([key, [minimum, maximum]]) => {
    const candidate = Number(values[key]);
    normalized[key] = Number.isFinite(candidate)
      ? Math.max(minimum, Math.min(maximum, Math.round(candidate)))
      : AGENT_CHAT_SPLIT_DEFAULTS[key];
  });
  applyAgentChatSplits(normalized);
  try {
    localStorage.setItem(AGENT_CHAT_SPLIT_KEY, JSON.stringify(normalized));
  } catch (_) {
    // Browser storage can be unavailable in private/embedded webviews.
  }
}

function setupWorkbenchResizers() {
  const current = readAgentChatSplits();
  applyAgentChatSplits(current);
  document.querySelectorAll("[data-layout-resizer]").forEach((bar) => {
    const key = bar.dataset.layoutResizer;
    if (!AGENT_CHAT_SPLIT_LIMITS[key]) return;
    let startY = 0;
    let startValue = 0;
    let pointerId = null;
    const update = (delta) => {
      current[key] = startValue + (key === "composer" ? -delta : delta);
      applyAgentChatSplits(current);
    };
    const finish = () => {
      if (pointerId !== null) {
        try { bar.releasePointerCapture(pointerId); } catch (_) { /* already released */ }
      }
      pointerId = null;
      persistAgentChatSplits(current);
      bar.classList.remove("is-dragging");
    };
    bar.addEventListener("pointerdown", (event) => {
      event.preventDefault();
      pointerId = event.pointerId;
      startY = event.clientY;
      startValue = Number(current[key]);
      bar.setPointerCapture?.(pointerId);
      bar.classList.add("is-dragging");
    });
    bar.addEventListener("pointermove", (event) => {
      if (pointerId !== event.pointerId) return;
      update(event.clientY - startY);
    });
    bar.addEventListener("pointerup", finish);
    bar.addEventListener("pointercancel", finish);
    bar.addEventListener("keydown", (event) => {
      const [minimum, maximum] = AGENT_CHAT_SPLIT_LIMITS[key];
      let next = Number(current[key]);
      if (event.key === "ArrowUp") next += key === "composer" ? 4 : -4;
      else if (event.key === "ArrowDown") next += key === "composer" ? -4 : 4;
      else if (event.key === "Home") next = minimum;
      else if (event.key === "End") next = maximum;
      else return;
      event.preventDefault();
      current[key] = next;
      persistAgentChatSplits(current);
    });
  });
}

const AGENT_WORKBENCH_WIDTH_DEFAULT = 56;
const AGENT_WORKBENCH_WIDTH_LIMITS = [35, 70];
const AGENT_DIAGNOSTICS_SPLIT_DEFAULT = 44;
const AGENT_DIAGNOSTICS_SPLIT_LIMITS = [25, 75];
let agentDiagnosticsSplitTransient = null;

function readAgentWorkbenchWidth() {
  try {
    const saved = Number(localStorage.getItem(AGENT_WORKBENCH_WIDTH_KEY));
    if (Number.isFinite(saved)) {
      return Math.max(AGENT_WORKBENCH_WIDTH_LIMITS[0], Math.min(AGENT_WORKBENCH_WIDTH_LIMITS[1], Math.round(saved)));
    }
  } catch (_) {
    // Browser storage can be unavailable in private/embedded webviews.
  }
  return AGENT_WORKBENCH_WIDTH_DEFAULT;
}

function applyAgentWorkbenchWidth(width) {
  const safe = Math.max(AGENT_WORKBENCH_WIDTH_LIMITS[0], Math.min(AGENT_WORKBENCH_WIDTH_LIMITS[1], Math.round(Number(width) || AGENT_WORKBENCH_WIDTH_DEFAULT)));
  document.querySelectorAll(".agent-workbench-grid").forEach((grid) => {
    grid.style.setProperty("--rag-workbench-chat-fr", `${safe}fr`);
    grid.style.setProperty("--rag-workbench-diagnostics-fr", `${100 - safe}fr`);
  });
  const divider = document.querySelector("[data-agent-workbench-divider]");
  divider?.setAttribute("aria-valuenow", String(safe));
  return safe;
}

function persistAgentWorkbenchWidth(width) {
  const safe = applyAgentWorkbenchWidth(width);
  try {
    localStorage.setItem(AGENT_WORKBENCH_WIDTH_KEY, String(safe));
  } catch (_) {
    // Browser storage can be unavailable in private/embedded webviews.
  }
}

function setupAgentWorkbenchDivider() {
  const divider = document.querySelector("[data-agent-workbench-divider]");
  const grid = divider?.closest(".agent-workbench-grid");
  if (!divider || !grid) return;
  let width = readAgentWorkbenchWidth();
  applyAgentWorkbenchWidth(width);
  let pointerId = null;
  let startX = 0;
  let startWidth = width;
  const finish = () => {
    if (pointerId !== null) {
      try { divider.releasePointerCapture(pointerId); } catch (_) { /* already released */ }
    }
    pointerId = null;
    persistAgentWorkbenchWidth(width);
    divider.classList.remove("is-dragging");
  };
  divider.addEventListener("pointerdown", (event) => {
    if (window.matchMedia("(max-width: 900px)").matches) return;
    event.preventDefault();
    pointerId = event.pointerId;
    startX = event.clientX;
    startWidth = width;
    divider.setPointerCapture?.(pointerId);
    divider.classList.add("is-dragging");
  });
  divider.addEventListener("pointermove", (event) => {
    if (pointerId !== event.pointerId) return;
    const rect = grid.getBoundingClientRect();
    const usable = Math.max(1, rect.width - 12 - 16);
    width = startWidth + ((event.clientX - startX) / usable) * 100;
    width = applyAgentWorkbenchWidth(width);
  });
  divider.addEventListener("pointerup", finish);
  divider.addEventListener("pointercancel", finish);
  divider.addEventListener("keydown", (event) => {
    let next = width;
    if (event.key === "ArrowLeft") next -= 2;
    else if (event.key === "ArrowRight") next += 2;
    else if (event.key === "Home") next = AGENT_WORKBENCH_WIDTH_LIMITS[0];
    else if (event.key === "End") next = AGENT_WORKBENCH_WIDTH_LIMITS[1];
    else return;
    event.preventDefault();
    width = next;
    persistAgentWorkbenchWidth(width);
  });
}

function readAgentDiagnosticsSplit() {
  if (Number.isFinite(agentDiagnosticsSplitTransient)) {
    return Math.max(AGENT_DIAGNOSTICS_SPLIT_LIMITS[0], Math.min(AGENT_DIAGNOSTICS_SPLIT_LIMITS[1], Math.round(agentDiagnosticsSplitTransient)));
  }
  try {
    const saved = Number(localStorage.getItem(AGENT_DIAGNOSTICS_SPLIT_KEY));
    if (Number.isFinite(saved)) {
      return Math.max(AGENT_DIAGNOSTICS_SPLIT_LIMITS[0], Math.min(AGENT_DIAGNOSTICS_SPLIT_LIMITS[1], Math.round(saved)));
    }
  } catch (_) {
    // Browser storage can be unavailable in private/embedded webviews.
  }
  return AGENT_DIAGNOSTICS_SPLIT_DEFAULT;
}

function applyAgentDiagnosticsSplit(value) {
  const safe = Math.max(AGENT_DIAGNOSTICS_SPLIT_LIMITS[0], Math.min(AGENT_DIAGNOSTICS_SPLIT_LIMITS[1], Math.round(Number(value) || AGENT_DIAGNOSTICS_SPLIT_DEFAULT)));
  agentDiagnosticsSplitTransient = safe;
  const panels = document.querySelectorAll(".agent-trace-live-panels");
  panels.forEach((panel) => {
    // The final diagnostics layout is flex-based, so these custom properties
    // are numeric flex-grow factors. Older grid declarations are superseded
    // by the final flex contract and must not receive an `fr` token here.
    panel.style.setProperty("--rag-diagnostics-notebook-fr", String(safe));
    panel.style.setProperty("--rag-diagnostics-controller-fr", String(100 - safe));
  });
  document.querySelectorAll("[data-agent-diagnostics-divider]").forEach((divider) => divider.setAttribute("aria-valuenow", String(safe)));
  return safe;
}

function persistAgentDiagnosticsSplit(value) {
  const safe = applyAgentDiagnosticsSplit(value);
  try {
    localStorage.setItem(AGENT_DIAGNOSTICS_SPLIT_KEY, String(safe));
  } catch (_) {
    // Browser storage can be unavailable in private/embedded webviews.
  }
}

function setupAgentDiagnosticsDivider() {
  const divider = document.querySelector("[data-agent-diagnostics-divider]");
  const panels = divider?.closest(".agent-trace-live-panels");
  if (!divider || !panels || divider.dataset.bound === "true") return;
  divider.dataset.bound = "true";
  let split = readAgentDiagnosticsSplit();
  applyAgentDiagnosticsSplit(split);
  let pointerId = null;
  let startY = 0;
  let startSplit = split;
  const finish = () => {
    if (pointerId !== null) {
      try { divider.releasePointerCapture(pointerId); } catch (_) { /* already released */ }
    }
    pointerId = null;
    persistAgentDiagnosticsSplit(split);
    divider.classList.remove("is-dragging");
    panels.classList.remove("is-resizing");
  };
  divider.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    event.stopPropagation();
    pointerId = event.pointerId;
    startY = event.clientY;
    startSplit = split;
    divider.setPointerCapture?.(pointerId);
    divider.classList.add("is-dragging");
    panels.classList.add("is-resizing");
  });
  divider.addEventListener("pointermove", (event) => {
    if (pointerId !== event.pointerId) return;
    const rect = panels.getBoundingClientRect();
    const usable = Math.max(1, rect.height - 10);
    split = applyAgentDiagnosticsSplit(startSplit + ((event.clientY - startY) / usable) * 100);
  });
  divider.addEventListener("pointerup", finish);
  divider.addEventListener("pointercancel", finish);
  divider.addEventListener("keydown", (event) => {
    let next = split;
    if (event.key === "ArrowUp" || event.key === "ArrowLeft") next -= 3;
    else if (event.key === "ArrowDown" || event.key === "ArrowRight") next += 3;
    else if (event.key === "Home") next = AGENT_DIAGNOSTICS_SPLIT_LIMITS[0];
    else if (event.key === "End") next = AGENT_DIAGNOSTICS_SPLIT_LIMITS[1];
    else return;
    event.preventDefault();
    split = next;
    persistAgentDiagnosticsSplit(split);
  });
}

async function resetAgentChat() {
  if (state.agentChat.timer) clearTimeout(state.agentChat.timer);
  state.agentChat.timer = null;
  stopAgentChatLivePoll();
  state.agentChat.turns = [];
  state.agentChat.selectedTurnId = null;
  state.agentChat.job = null;
  state.agentChat.policyShadow = null;
  state.agentChat.questionBankCollapsed = false;
  const payload = await localPostJson("/local/agent-chat/session", { action: "new" });
  state.agentChat.sessionId = payload.session.id;
  state.agentChat.memoryCount = 0;
  $("agent-chat-memory-status").textContent = "Session memory empty";
  $("agent-chat-send").disabled = false;
  $("agent-chat-status").textContent = "Ready";
  $("agent-chat-status").className = "status-pill";
  renderAgentChat();
  $("agent-chat-query").focus();
}

async function clearAgentChatMemory() {
  if (!state.agentChat.sessionId) await resetAgentChat();
  const payload = await localPostJson("/local/agent-chat/session", {
    action: "clear_memory",
    session_id: state.agentChat.sessionId,
  });
  state.agentChat.memoryCount = (payload.session.memory || []).length;
  $("agent-chat-memory-status").textContent = "Session memory empty";
}

function hydrateAgentLiveJob(job) {
  if (!job) return;
  state.agentLab.job = job;
  state.agentLab.policyShadow = job.policy_shadow || null;
  if (isActiveJobStatus(job.status) && $("agent-results-disclosure")) {
    $("agent-results-disclosure").open = true;
  }
  const nowEpoch = Date.now() / 1000;
  const startedEpoch = Number(job.started_at_epoch || nowEpoch);
  const startedAt = performance.now() - Math.max(0, nowEpoch - startedEpoch) * 1000;
  state.agentLab.runs = {};
  Object.entries(job.runs || {}).forEach(([backend, snapshot]) => {
    const run = {
      backend,
      status: snapshot.status === "queued" ? "running" : snapshot.status,
      startedAt,
      completedAt: job.completed_at_epoch
        ? startedAt + Math.max(0, Number(job.completed_at_epoch) - startedEpoch) * 1000
        : null,
      events: [],
      hops: {},
      plan: null,
      trace: null,
      answer: null,
      error: snapshot.error || null,
    };
    state.agentLab.runs[backend] = run;
    (snapshot.events || []).forEach((rawEvent) => {
      const event = { ...rawEvent };
      event.receivedAt = event.received_at_epoch
        ? startedAt + Math.max(0, Number(event.received_at_epoch) - startedEpoch) * 1000
        : performance.now();
      applyAgentEvent(run, event, false);
    });
    if (snapshot.status === "failed" && run.status !== "failed") {
      applyAgentEvent(run, { event: "run_failed", error: snapshot.error || "Agent run failed." }, false);
    }
  });
  $("agent-query").value = job.query || $("agent-query").value;
  $("agent-corpus").value = (job.corpus_ids || []).join(", ") || $("agent-corpus").value;
  $("agent-max-hops").value = job.max_retrieval_hops || $("agent-max-hops").value;
  if ($("agent-policy-mode")) $("agent-policy-mode").value = job.policy_shadow?.mode || "shadow";
  $("run-agent-test").disabled = isActiveJobStatus(job.status);
  renderAgentLab();
}

async function pollAgentLiveJob(jobId) {
  if (state.agentLab.timer) clearTimeout(state.agentLab.timer);
  const job = await localJson(`/local/agent-runs/jobs/${encodeURIComponent(jobId)}`);
  hydrateAgentLiveJob(job);
  if (isActiveJobStatus(job.status)) {
    state.agentLab.timer = setTimeout(() => pollAgentLiveJob(jobId).catch((error) => {
      $("agent-lab-status").textContent = `Sync pending: ${error.message}`;
      $("agent-lab-status").className = "status-pill running";
    }), MATRIX_JOB_POLL_MS);
    return;
  }
  state.agentLab.timer = null;
  $("run-agent-test").disabled = false;
}

function watchAgentLiveJob(jobId) {
  if (state.agentLab.timer) clearTimeout(state.agentLab.timer);
  state.agentLab.timer = null;
  return streamRunEvents(jobId, {
    streamKey: "agent-lab",
    onEvent: (envelope) => {
      const job = state.agentLab.job;
      if (!job || job.id !== jobId) return;
      applyAgentJobEnvelope(job, envelope);
      const backend = envelope.payload?.backend;
      const sourceEvent = envelope.payload?.source;
      if (backend && sourceEvent && state.agentLab.runs[backend]) {
        const event = { ...sourceEvent, receivedAt: performance.now() };
        applyAgentEvent(state.agentLab.runs[backend], event, false);
        renderAgentLab();
      } else if (envelope.phase === "job_started") {
        $("agent-lab-status").textContent = "Running · live event stream";
        $("agent-lab-status").className = "status-pill running";
      }
    },
    reconcile: async () => hydrateAgentLiveJob(
      await localJson(`/local/agent-runs/jobs/${encodeURIComponent(jobId)}`),
    ),
    fallback: async () => pollAgentLiveJob(jobId),
  });
}

async function loadAgentLiveJob() {
  const payload = await localJson(corpusScopedPath("/local/agent-runs/current"));
  if (!payload.job) return;
  hydrateAgentLiveJob(payload.job);
  if (isActiveJobStatus(payload.job.status)) {
    watchAgentLiveJob(payload.job.id).catch(console.error);
  }
}

async function runAgentTest() {
  const query = $("agent-query").value.trim();
  if (!query) {
    $("agent-lab-status").textContent = "Enter a question";
    $("agent-lab-status").className = "status-pill fail";
    return;
  }
  const selected = $("agent-backend").value;
  const backends = selected === "compare" ? ["langgraph_agent", "llamaindex_agent"] : [selected];
  const startedAt = performance.now();
  state.agentLab.runs = Object.fromEntries(backends.map((backend) => [backend, {
    backend,
    status: "running",
    startedAt,
    completedAt: null,
    events: [],
    hops: {},
    plan: null,
    trace: null,
    answer: null,
  }]));
  $("run-agent-test").disabled = true;
  renderAgentLab();
  const job = await localPostJson("/local/agent-runs/run", {
    query,
    corpus_ids: [selectedCorpusId()],
    backends,
    retrieval_policy: $("agent-policy-mode")?.value || "shadow",
    max_retrieval_hops: Math.max(1, Math.min(8, Number($("agent-max-hops").value || 6))),
  });
  hydrateAgentLiveJob(job);
  await watchAgentLiveJob(job.id);
}

const AGENT_MATRIX_LAYERS = [
  ["tool_selection", "Tool Select"],
  ["candidate_recall", "Candidate Recall"],
  ["document_retention", "Doc Retain"],
  ["hop_dependencies", "Hop / Dependency"],
  ["evidence_sufficiency", "Sufficiency"],
  ["grounded_answer", "Grounded Answer"],
  ["latency_token_cost", "Latency / Tokens"],
];

function agentMatrixCell(result, layer) {
  const backends = [["langgraph", "LG"], ["llamaindex", "LI"]];
  return backends.map(([backend, label]) => {
    const cell = result?.[backend]?.agent_evaluation?.cells?.[layer];
    const status = cell?.status || "blank";
    const checkpoint = result?.artifact_state === "checkpoint";
    const finalStatus = status === "provisional" && ["pass", "fail"].includes(cell?.final_status) ? cell.final_status : "";
    const displayStatus = checkpoint && ["pass", "fail"].includes(status)
      ? `provisional provisional-${status}`
      : `${status}${finalStatus ? ` provisional-${finalStatus}` : ""}`;
    const value = cell?.label || (status === "provisional" ? "LIVE" : "—");
    const displayValue = checkpoint && ["pass", "fail"].includes(status) ? `${value}*` : value;
    const provenance = checkpoint
      ? `Prior partial checkpoint ${result?.artifact_run_id || ""}; not terminal acceptance. `
      : "";
    return `<span class="matrix-cell ${escapeHtml(displayStatus)}" data-agent-matrix-backend="${backend}" data-agent-matrix-layer="${escapeHtml(layer)}" title="${escapeHtml(`${provenance}${cell?.detail || `${label} not evaluated`}`)}" aria-label="${escapeHtml(`${label} ${displayValue}`)}">${label} ${escapeHtml(displayValue)}</span>`;
  }).join(" ");
}

function ensureAgentMatrixResult(row, backend) {
  row.result ||= {};
  row.result[backend] ||= {};
  row.result[backend].agent_evaluation ||= { passed: false, cells: {} };
  row.result[backend].agent_evaluation.cells ||= {};
  return row.result[backend];
}

function applyAgentMatrixLiveCell(event) {
  const row = (state.agentMatrix.payload?.rows || []).find((item) => item.case_id === event.case_id);
  if (!row || !["langgraph", "llamaindex"].includes(event.backend)) return;
  const result = ensureAgentMatrixResult(row, event.backend);
  result.agent_evaluation.cells[event.layer] = { ...event.cell };
  if (event.answer) result.answer = event.answer;
  if (event.trace) result.trace = event.trace;
  if (event.elapsed_ms != null) result.elapsed_ms = event.elapsed_ms;
  if (event.passed != null) result.agent_evaluation.passed = Boolean(event.passed);

  const rowElement = Array.from(document.querySelectorAll("[data-agent-matrix-case]")).find((node) => node.dataset.agentMatrixCase === event.case_id);
  const cellElement = rowElement?.querySelector(`[data-agent-matrix-backend="${event.backend}"][data-agent-matrix-layer="${event.layer}"]`);
  if (cellElement) {
    const backendLabel = event.backend === "langgraph" ? "LG" : "LI";
    const status = event.cell?.status || "blank";
    cellElement.className = `matrix-cell ${matrixCellClass(event.cell)}`;
    cellElement.textContent = `${backendLabel} ${event.cell?.label || (status === "provisional" ? "LIVE" : "—")}`;
    cellElement.title = event.cell?.detail || `${backendLabel} not evaluated`;
    cellElement.setAttribute("aria-label", `${backendLabel} ${event.cell?.label || status}`);
  }
  if (state.agentMatrix.selectedCaseId === event.case_id) renderAgentMatrixDetail();
}

function applyAgentMatrixControllerStage(event) {
  const row = (state.agentMatrix.payload?.rows || []).find((item) => item.case_id === event.case_id);
  if (!row) return;
  const stage = String(event.controller_stage || event.stage || "running").toLowerCase();
  const labels = {
    planning: "PLAN",
    retrieving: "RETRIEVE",
    verification: "VERIFY",
    synthesis: "ANSWER",
    running: "LIVE",
  };
  const details = {
    planning: "Controller is planning the evidence graph.",
    retrieving: "Controller is retrieving candidate evidence.",
    verification: "Controller is checking evidence sufficiency and dependencies.",
    synthesis: "Controller is synthesizing the grounded answer.",
    running: "Controller is running this question.",
  };
  const activeLayer = {
    planning: "tool_selection",
    retrieving: "candidate_recall",
    verification: "evidence_sufficiency",
    synthesis: "grounded_answer",
  }[stage] || "latency_token_cost";
  for (const backend of ["langgraph", "llamaindex"]) {
    const result = ensureAgentMatrixResult(row, backend);
    for (const [layer] of AGENT_MATRIX_LAYERS) {
      const current = result.agent_evaluation.cells[layer];
      if (["pass", "fail"].includes(current?.status)) continue;
      result.agent_evaluation.cells[layer] = {
        status: "provisional",
        label: layer === activeLayer ? labels[stage] || "LIVE" : "WAIT",
        detail: layer === activeLayer ? details[stage] : `Waiting for controller stage: ${stage}.`,
      };
    }
  }
  renderAgentMatrix(state.agentMatrix.payload);
}

function mergeAgentMatrixJobSnapshot(job) {
  const payload = state.agentMatrix.payload;
  if (!payload) return;
  for (const [caseId, result] of Object.entries(job.live_results || {})) {
    const row = (payload.rows || []).find((item) => item.case_id === caseId);
    if (row) {
      const normalized = {};
      for (const backend of ["langgraph", "llamaindex"]) {
        const backendResult = result?.[backend];
        if (!backendResult) continue;
        normalized[backend] = backendResult.agent_evaluation
          ? backendResult
          : { agent_evaluation: backendResult };
      }
      row.result = { ...(row.result || {}), ...normalized };
    }
  }
  if (!isActiveJobStatus(job.status)) return;
  const pendingRow = (payload.rows || []).find((row) => row.case_id === job.current_case_id)
    || (payload.rows || [])[Math.max(0, Number(job.completed_questions || 0))];
  if (!pendingRow) return;
  for (const backend of ["langgraph", "llamaindex"]) {
    const result = ensureAgentMatrixResult(pendingRow, backend);
    for (const [layer, label] of AGENT_MATRIX_LAYERS) {
      result.agent_evaluation.cells[layer] ||= {
        status: "provisional",
        label: "—",
        detail: `${label} has not started for this question.`,
      };
    }
  }
  const currentStage = job.current_stage || (job.current_case_id ? "planning" : null);
  if (currentStage && pendingRow.case_id === job.current_case_id) {
    applyAgentMatrixControllerStage({ case_id: pendingRow.case_id, controller_stage: currentStage });
  }
}

async function replayAgentMatrixFixture() {
  const replayVersion = ++state.agentMatrix.replayVersion;
  const fixtureMode = new URLSearchParams(window.location.search).get("evaluationFixture") || "replay";
  const button = $("replay-agent-matrix-fixture");
  button.disabled = true;
  $("agent-matrix-status").textContent = "Loading fixture";
  $("agent-matrix-status").className = "status-pill running";
  try {
    const fixture = await localJson(EVALUATION_REALTIME_FIXTURE);
    if (fixture.question_summary) {
      renderMatrixSummary(fixture.question_summary, Number(fixture.question_rows || 1));
      $("matrix-run-id").textContent = "Fixture-backed question matrix · preserved stage progress bars";
    }
    state.agentMatrix.selectedCaseId = fixture.payload?.rows?.[0]?.case_id || null;
    renderAgentMatrix(structuredClone(fixture.payload));
    if (new URLSearchParams(window.location.search).get("focus") === "agent-matrix") {
      $("agent-matrix-workspace").scrollIntoView({ block: "start" });
    }
    for (const event of fixture.events || []) {
      if (fixtureMode === "provisional" && Number(event.sequence) > 14) break;
      await sleep(Math.max(0, Number(event.delay_ms || 0)));
      if (replayVersion !== state.agentMatrix.replayVersion) return;
      applyAgentMatrixLiveCell(event);
      $("agent-matrix-status").textContent = `${event.sequence}/${fixture.events.length} · ${event.case_id} · ${event.backend} · ${event.layer}`;
    }
    if (fixtureMode === "provisional") {
      $("agent-matrix-status").textContent = "Fixture paused · 14 provisional cells";
      $("agent-matrix-workspace").scrollIntoView({ block: "start" });
      return;
    }
    if (fixture.final_summary) state.agentMatrix.payload.summary = fixture.final_summary;
    renderAgentMatrix(state.agentMatrix.payload);
    if (new URLSearchParams(window.location.search).get("focus") === "agent-matrix") {
      $("agent-matrix-workspace").scrollIntoView({ block: "start" });
    }
    $("agent-matrix-status").textContent = "Fixture complete";
    $("agent-matrix-status").className = "status-pill pass";
  } catch (error) {
    $("agent-matrix-status").textContent = `Fixture failed: ${error.message}`;
    $("agent-matrix-status").className = "status-pill fail";
  } finally {
    if (replayVersion === state.agentMatrix.replayVersion) button.disabled = false;
  }
}

function renderAgentMatrix(payload) {
  state.agentMatrix.payload = payload;
  renderPipelineAgentEvaluations(payload);
  // The legacy matrix table is intentionally removed from the evaluation page;
  // the pipeline page consumes the same payload through the category renderer.
  // Keep the old renderer safe for saved fixture links and older views.
  const legacySummary = $("agent-matrix-summary");
  if (!legacySummary) return;
  $("agent-matrix-dataset").value = payload.dataset || $("agent-matrix-dataset").value;
  const rows = payload.rows || [];
  const summary = payload.summary || {};
  const categoryCounts = payload.category_counts || {};
  const checkpointRows = rows.filter((row) => row.result?.artifact_state === "checkpoint").length;
  if (rows.length) $("agent-matrix-limit").value = rows.length;
  const terminalRows = rows.filter((row) => {
    const result = row.result || {};
    if (result.artifact_state === "checkpoint") return false;
    return ["langgraph", "llamaindex"].every((backend) =>
      AGENT_MATRIX_LAYERS.every(([layer]) => ["pass", "fail"].includes(result?.[backend]?.agent_evaluation?.cells?.[layer]?.status)),
    );
  }).length;
  if (!payload.active_job && rows.length) {
    const status = $("agent-matrix-status");
    if (!status) return;
    const latestJob = payload.latest_job;
    if (latestJob?.status === "failed") {
      status.textContent = [
        "Failed",
        `${Number(latestJob.completed_questions || 0)}/${Number(latestJob.limit || rows.length)}`,
        latestJob.exit_code == null ? "" : `exit ${latestJob.exit_code}`,
      ].filter(Boolean).join(" · ");
      status.className = "status-pill fail";
    } else {
      status.textContent = terminalRows === rows.length ? `Complete · ${terminalRows}/${rows.length}` : `Results · ${terminalRows}/${rows.length} terminal`;
      status.className = `status-pill ${terminalRows === rows.length ? "pass" : "idle"}`;
    }
  }
  legacySummary.className = "matrix-summary";
  legacySummary.innerHTML = `
    <article class="matrix-stat"><span>Questions</span><strong>${rows.length}</strong><small>${escapeHtml(payload.dataset || "")}</small></article>
    <article class="matrix-stat"><span>LangGraph passed</span><strong>${escapeHtml(summary.langgraph?.agent_matrix_passed ?? "—")}</strong><small>complete agent rows</small></article>
    <article class="matrix-stat"><span>LlamaIndex passed</span><strong>${escapeHtml(summary.llamaindex?.agent_matrix_passed ?? "—")}</strong><small>complete agent rows</small></article>
    <article class="matrix-stat"><span>Coverage</span><strong>${Object.keys(categoryCounts).length || "—"}</strong><small>${escapeHtml(Object.entries(categoryCounts).map(([key, value]) => `${key}: ${value}`).join(" · ") || "categories pending")}${checkpointRows ? `<br>${checkpointRows} prior checkpoint row(s) marked *; visible but excluded from terminal acceptance` : ""}</small></article>
  `;
  if (!rows.length) {
    $("agent-matrix-table").innerHTML = '<div class="empty-state">The selected dataset has no questions.</div>';
    $("agent-matrix-detail").innerHTML = "";
    return;
  }
  $("agent-matrix-table").innerHTML = `
    <table class="matrix-grid agent-matrix-grid">
      <thead><tr><th>#</th><th>Category</th><th>Question</th>${AGENT_MATRIX_LAYERS.map(([, label]) => `<th>${escapeHtml(label)}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((row) => `
        <tr class="clickable${row.case_id === state.agentMatrix.selectedCaseId ? " selected-row" : ""}" data-agent-matrix-case="${escapeHtml(row.case_id)}">
          <td>${row.number}</td>
          <td><span class="status-pill">${escapeHtml(row.agent_case_category)}</span><small>${escapeHtml(row.expected_graph_mode)}${row.result?.artifact_state === "checkpoint" ? " · prior checkpoint" : ""}</small></td>
          <td class="matrix-text-cell"><strong>${escapeHtml(row.question)}</strong><small>${escapeHtml(row.retrieval_task)} · ${row.expected_evidence_count} evidence target(s) · ${row.expected_document_count} document(s)</small></td>
          ${AGENT_MATRIX_LAYERS.map(([key]) => `<td>${agentMatrixCell(row.result, key)}</td>`).join("")}
        </tr>
      `).join("")}</tbody>
    </table>`;
  document.querySelectorAll("[data-agent-matrix-case]").forEach((node) => node.addEventListener("click", () => {
    state.agentMatrix.selectedCaseId = node.dataset.agentMatrixCase;
    renderAgentMatrix(payload);
    renderAgentMatrixDetail();
  }));
  renderAgentMatrixDetail();
}

function renderAgentMatrixDetail() {
  const row = (state.agentMatrix.payload?.rows || []).find((item) => item.case_id === state.agentMatrix.selectedCaseId);
  if (!row?.result) {
    $("agent-matrix-detail").innerHTML = row
      ? '<div class="empty-state">This question has not been evaluated yet.</div>'
      : "";
    return;
  }
  $("agent-matrix-detail").innerHTML = `
    <section class="panel">
      <h3>${escapeHtml(row.question)}</h3>
      <p class="muted">${escapeHtml(row.agent_case_category)} · expected ${escapeHtml(row.expected_graph_mode || "unspecified")} evidence graph</p>
      ${["langgraph", "llamaindex"].map((backend) => {
        const result = row.result[backend] || {};
        const facets = result.trace?.verification_facets || [];
        const facetSourceRows = facets.flatMap((facet) => (facet.evidence || []).map((source) => ({ facet, source })));
        return `<details open><summary><strong>${escapeHtml(backend)}</strong> · ${result.agent_evaluation?.passed ? "PASS" : "FAIL"} · ${Number(result.elapsed_ms || 0).toFixed(0)} ms</summary>
          <p>${escapeHtml(result.answer?.answer || "No answer")}</p>
          <dl class="agent-matrix-stage-details">${AGENT_MATRIX_LAYERS.map(([key, label]) => `<div><dt>${escapeHtml(label)}</dt><dd>${escapeHtml(result.agent_evaluation?.cells?.[key]?.detail || "Not scored")}</dd></div>`).join("")}</dl>
          ${facets.length ? `<h4>Claim evidence and PDF source pages</h4><table><thead><tr><th>Claim</th><th>Status</th><th>Source</th><th>Page</th><th>Quote</th></tr></thead><tbody>${facetSourceRows.length ? facetSourceRows.map(({ facet, source }) => { const pages = source.pages || []; const links = pages.map((page) => `<a href="${escapeHtml(`/local/source-page?document_id=${encodeURIComponent(source.document_id || "")}&page=${encodeURIComponent(page)}&source_filename=${encodeURIComponent(source.source_filename || "")}`)}" target="_blank" rel="noopener">p. ${escapeHtml(page)}</a>`).join(", "); return `<tr><td>${escapeHtml(facet.requirement)}</td><td>${escapeHtml(facet.status)}</td><td>${escapeHtml(source.source_filename || source.title || source.document_id || "")}</td><td>${links || "—"}</td><td>${escapeHtml(source.quote || "")}</td></tr>`; }).join("") : `<tr><td colspan="5">No confirmed source rows recorded for this facet.</td></tr>`}</tbody></table>` : ""}
          <details><summary>Trace JSON</summary><pre>${escapeHtml(JSON.stringify(result.trace || {}, null, 2))}</pre></details>
        </details>`;
      }).join("")}
    </section>`;
}

async function loadAgentMatrix() {
  try {
    const payload = await localJson(corpusScopedPath("/local/agent-matrix"));
    renderAgentMatrix(payload);
    // Refresh-safe bootstrap: depending on which persisted snapshot won the
    // race with the writer, the active job may be exposed as active_job, job,
    // or latest_job. Prefer any active snapshot so a browser refresh never
    // falls back to the previous completed matrix while work is running.
    const bootstrapJob = [payload.active_job, payload.job, payload.latest_job]
      .find((candidate) => candidate && isActiveJobStatus(candidate.status));
    updateProductionReadinessAgentProgress(bootstrapJob || payload.latest_job, payload);
    if (bootstrapJob) {
      $("agent-matrix-workspace")?.setAttribute("open", "");
      state.agentMatrix.job = bootstrapJob;
      mergeAgentMatrixJobSnapshot(bootstrapJob);
      renderAgentMatrix(state.agentMatrix.payload);
      const status = $("agent-matrix-status");
      if (status) {
        status.textContent = [
          bootstrapJob.status,
          `${Number(bootstrapJob.completed_questions || 0)}/${Number(bootstrapJob.limit || 0)}`,
          bootstrapJob.current_case_id,
        ].filter(Boolean).join(" · ");
        status.className = "status-pill running";
      }
      if (!state.realtimeStreams["agent-matrix"]) watchAgentMatrixJob(bootstrapJob.id).catch(console.error);
    }
  } catch (error) {
    const summary = $("agent-matrix-summary");
    if (summary) {
      summary.className = "matrix-summary empty-state";
      summary.innerHTML = `<div class="error-box">${escapeHtml(error.message)}</div>`;
    }
    const categoryRoot = $("pipeline-agent-evaluation-categories");
    if (categoryRoot) categoryRoot.innerHTML = `<div class="error-box">Agent diagnostics unavailable: ${escapeHtml(error.message)}</div>`;
  }
}

async function pollAgentMatrixJob(jobId) {
  if (state.agentMatrix.timer) clearTimeout(state.agentMatrix.timer);
  const job = await localJson(`/local/agent-matrix/jobs/${encodeURIComponent(jobId)}`);
  state.agentMatrix.job = job;
  mergeAgentMatrixJobSnapshot(job);
  updateProductionReadinessAgentProgress(job);
  if (state.agentMatrix.payload) renderAgentMatrix(state.agentMatrix.payload);
  const status = $("agent-matrix-status");
  if (status) {
    status.textContent = [job.status, `${job.completed_questions}/${job.limit}`, job.current_case_id].filter(Boolean).join(" · ");
    status.className = `status-pill ${jobStatusMode(job.status)}`;
  }
  if (isActiveJobStatus(job.status)) {
    state.agentMatrix.timer = setTimeout(() => pollAgentMatrixJob(jobId).catch(console.error), MATRIX_JOB_POLL_MS);
    return;
  }
  $("run-agent-matrix")?.removeAttribute("disabled");
  await loadAgentMatrix();
}

function applyAgentMatrixEnvelope(envelope) {
  const job = state.agentMatrix.job;
  if (!job || job.id !== envelope.run_id) return;
  const event = envelope.payload || {};
  job.status = envelope.status || job.status;
  if (event.completed_questions != null) {
    job.completed_questions = Number(event.completed_questions || 0);
  }
  if (event.total_questions != null) {
    job.limit = Number(event.total_questions || job.limit || 0);
  }
  if (event.current_case_id) job.current_case_id = event.current_case_id;
  if (event.case_id) {
    job.current_case_id = event.case_id;
    job.completed_questions = Number(event.question_number || job.completed_questions || 0);
  }
  if (event.case_id && ["agent_case_started", "answer_started"].includes(envelope.phase)) {
    job.current_stage = envelope.phase === "agent_case_started" ? "planning" : "synthesis";
    applyAgentMatrixControllerStage({
      case_id: event.case_id,
      controller_stage: envelope.phase === "agent_case_started" ? "planning" : "synthesis",
    });
  }
  if (envelope.phase === "controller_stage" && event.case_id) {
    const stageName = String(event.stage || "").toLowerCase();
    const controllerStage = stageName.includes("plan") ? "planning"
      : stageName.includes("hop_started") || stageName.includes("recovery") ? "retrieving"
      : stageName.includes("claim_verified") || stageName.includes("hop_completed") ? "verification"
      : stageName.includes("retrieval_completed") ? "synthesis"
      : "running";
    job.current_stage = controllerStage;
    applyAgentMatrixControllerStage({
      case_id: event.case_id,
      backend: event.backend,
      controller_stage: controllerStage,
    });
  }
  if (envelope.phase === "agent_case_completed" && event.case_id) {
    for (const backend of ["langgraph", "llamaindex"]) {
      const result = event[backend] || {};
      const evaluation = result.agent_evaluation || result;
      for (const [layer] of AGENT_MATRIX_LAYERS) {
        const cell = evaluation.cells?.[layer];
        if (!cell) continue;
        applyAgentMatrixLiveCell({
          case_id: event.case_id,
          backend,
          layer,
          cell: {
            ...cell,
            status: "provisional",
            final_status: ["pass", "fail"].includes(cell.status) ? cell.status : undefined,
            label: ["pass", "fail"].includes(cell.status) ? `${cell.status.toUpperCase()}*` : "LIVE",
            detail: `${cell.detail || cell.label || layer} · provisional until terminal reconciliation`,
          },
          answer: result.answer,
          trace: result.trace,
          elapsed_ms: result.elapsed_ms,
          passed: evaluation.passed,
        });
      }
    }
  }
  const status = $("agent-matrix-status");
  const activeStage = job.current_stage || (job.current_case_id ? "planning" : "starting");
  if (status) {
    status.textContent = [job.status, `${job.completed_questions}/${job.limit}`, activeStage, job.current_case_id, "live"].filter(Boolean).join(" · ");
    status.className = "status-pill running";
  }
  updateProductionReadinessAgentProgress(job);
  if (envelope.phase === "agent_matrix_progress") loadAgentMatrix().catch(console.error);
}

function watchAgentMatrixJob(jobId) {
  if (state.agentMatrix.timer) clearTimeout(state.agentMatrix.timer);
  state.agentMatrix.timer = null;
  return streamRunEvents(jobId, {
    streamKey: "agent-matrix",
    onEvent: applyAgentMatrixEnvelope,
    reconcile: async () => {
      state.agentMatrix.job = await localJson(`/local/agent-matrix/jobs/${encodeURIComponent(jobId)}`);
      $("run-agent-matrix")?.removeAttribute("disabled");
      await loadAgentMatrix();
      const status = $("agent-matrix-status");
      if (status) {
        status.textContent = state.agentMatrix.job.status;
        status.className = `status-pill ${state.agentMatrix.job.status === "completed" ? "pass" : "fail"}`;
      }
    },
    fallback: async () => pollAgentMatrixJob(jobId),
  });
}

async function runAgentMatrix() {
  state.agentMatrix.replayVersion += 1;
  $("agent-matrix-workspace").open = true;
  $("run-agent-matrix").disabled = true;
  const job = await localPostJson("/local/agent-matrix/run", {
    dataset: $("agent-matrix-dataset").value.trim(),
    limit: Number($("agent-matrix-limit").value || 10),
    max_hops: Number($("agent-matrix-hops").value || 6),
    corpus_id: selectedCorpusId(),
    no_llm: $("agent-matrix-no-llm").checked,
  });
  state.agentMatrix.job = job;
  await watchAgentMatrixJob(job.id);
}

function pipelineSuiteStatusClass(status) {
  const value = String(status || "idle").toLowerCase();
  return value === "pass" ? "pass" : value === "fail" ? "fail" : value === "running" ? "running" : "idle";
}

function pipelineComponentIsRunning(component, activeJob) {
  if (!activeJob) return false;
  const stage = String(activeJob.current_stage_key || "").toLowerCase();
  return Boolean(stage && (component.stageKeys || []).includes(stage));
}

function pipelineComponentActivity(component, activeJob) {
  if (!activeJob || !isActiveJobStatus(activeJob.status)) return "idle";
  const stage = String(activeJob.current_stage_key || "").toLowerCase();
  const stageKeys = component.stageKeys || component.stage_keys || [];
  if (stage && stageKeys.map((key) => String(key).toLowerCase()).includes(stage)) return "running";
  // Readiness-only components are not executed by the question suite. Keep
  // their saved evidence visible without falsely claiming that it is running.
  if (!stageKeys.length) return "evidence";
  return "queued";
}

function formatPipelineTimestamp(value) {
  if (value == null || value === "") return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
}

function pipelineComponentDisplay(component, payload) {
  const summary = component.summary || {};
  const readiness = summary.readiness || null;
  // Metadata has both matrix-backed stages and readiness evidence. When the
  // matrix has no scored rows, use the nested readiness score instead of
  // displaying an unexplained dash.
  const primary = summary.score == null && readiness?.score != null ? readiness : summary;
  const pass = Number(primary.pass || 0);
  const fail = Number(primary.fail || 0);
  const blank = Number(primary.blank || 0);
  const scored = Number(primary.scored ?? (pass + fail));
  const total = Number(primary.checks ?? (pass + fail + blank));
  const reports = primary.reports || readiness?.reports || summary.reports || [];
  const authorityValues = reports.map((report) => (
    report.authority
    || (report.authoritative ? "authoritative" : "")
    || (String(report.evidence || "").startsWith("live:") ? "live" : "")
  )).filter(Boolean);
  const authority = authorityValues.length
    ? [...new Set(authorityValues)].join(" · ")
    : "not reported";
  const updated = reports
    .map((report) => report.updated_at)
    .filter(Boolean)
    .sort()
    .at(-1) || payload?.current_run?.updated_at || null;
  const score = primary.score == null ? "—" : `${Math.round(Number(primary.score) * 100)}%`;
  const checkLabel = `${pass}/${scored} scored · ${blank} not applicable · ${total} total`;
  const recallLabel = primary.recall_k
    ? `recall@${Number(primary.recall_k)}`
    : primary.score_basis === "readiness_reports" ? "readiness evidence" : "matrix checks";
  const previewLabel = summary.preview_score != null && primary !== summary
    ? `preview ${Math.round(Number(summary.preview_score) * 100)}%`
    : summary.preview_score != null && summary.recall_k
      ? `preview ${Math.round(Number(summary.preview_score) * 100)}%`
      : "";
  const readinessLabel = readiness && primary !== readiness
    ? `Readiness ${Number(readiness.pass || 0)}/${Number(readiness.scored || 0)} scored`
    : "";
  const timing = summary.mean_duration_ms == null ? null : `${Number(summary.mean_duration_ms).toFixed(0)} ms mean`;
  const source = component.source ? String(component.source).replaceAll("_", " ") : "evidence source not reported";
  return { summary, readiness, primary, reports, score, checkLabel, recallLabel, previewLabel, readinessLabel, timing, source, authority, updated };
}

function setPipelineSuiteRunFeedback(mode = "", message = "") {
  const node = $("pipeline-suite-run-feedback");
  if (!node) return;
  node.className = `pipeline-suite-run-feedback${mode ? ` ${mode}` : ""}`;
  node.innerHTML = message
    ? `${["starting", "running", "tracking"].includes(mode) ? '<span class="ui-loading-mark" aria-hidden="true"></span>' : ""}${escapeHtml(message)}`
    : "";
}

function setPipelineSuiteLoadState(loading, label = "Loading component suite…") {
  const node = $("pipeline-suite-load-status");
  const loadLabel = node?.querySelector("[data-pipeline-suite-load-label]");
  if (loadLabel) loadLabel.textContent = label;
  if (node) node.hidden = !loading;
  const button = $("refresh-pipeline-component-suite");
  if (button) {
    button.disabled = loading;
    button.setAttribute("aria-busy", loading ? "true" : "false");
  }
  const overview = $("pipeline-suite-overview");
  const cards = $("pipeline-suite-cards");
  if (loading && !state.pipelineSuite.payload && overview && cards) {
    overview.className = "pipeline-suite-overview loading";
    overview.innerHTML = '<div class="pipeline-suite-loading-card"><span class="ui-loading-mark large" aria-hidden="true"></span><span>Loading corpus-scoped component evidence…</span></div>';
    cards.innerHTML = "";
  }
}

function renderPipelineQuestionSelection(payload) {
  const selector = $("pipeline-question-selector");
  const selection = String(payload?.question_selection || "all");
  const options = Array.isArray(payload?.question_options) ? payload.question_options : [];
  const total = Number(payload?.total_question_count || options.length || 0);
  const failed = Number(payload?.failed_question_count || options.filter((option) => option.has_failure).length || 0);
  if (selector) {
    const questionOptions = options.map((option) => {
      const number = option.question_number == null ? "" : `Q${option.question_number} · `;
      const question = String(option.question || "").replace(/\s+/g, " ").trim();
      const failureMark = option.has_failure ? " · component issue" : "";
      return `<option value="${escapeHtml(option.key || "")}">${escapeHtml(`${number}${question || "Question text unavailable"}${failureMark}`)}</option>`;
    }).join("");
    selector.innerHTML = [
      `<option value="all">All questions · ${total}</option>`,
      `<option value="failed">Failed questions / component issues · ${failed}</option>`,
      questionOptions,
    ].join("");
    selector.value = [...selector.options].some((option) => option.value === selection) ? selection : "all";
    selector.disabled = !options.length;
  }
  const detail = $("pipeline-suite-selection-detail");
  if (!detail) return;
  if (selection === "all") {
    detail.innerHTML = `<strong>All questions</strong><span>Showing the aggregate across all ${total} question${total === 1 ? "" : "s"} in the selected corpus.</span>`;
    return;
  }
  if (selection === "failed") {
    detail.innerHTML = `<strong>Failed questions / component issues</strong><span>Showing component diagnostics aggregated across ${failed} question${failed === 1 ? "" : "s"} with at least one intermediate check issue. The end-to-end gate is shown separately above.</span>`;
    return;
  }
  const selected = payload?.selected_question;
  if (!selected) {
    detail.innerHTML = `<strong>Question unavailable</strong><span>The requested question was not found in the selected corpus; showing the all-question aggregate.</span>`;
    return;
  }
  const cells = Object.entries(selected.cells || {}).map(([key, cell]) => {
    const status = String(cell?.final_status || cell?.status || "blank").toLowerCase();
    return `<span class="pipeline-question-cell ${pipelineSuiteStatusClass(status)}"><span>${escapeHtml(key)}</span><strong>${escapeHtml(status)}</strong></span>`;
  }).join("");
  detail.innerHTML = `<div><strong>Question ${escapeHtml(selected.question_number ?? "")}</strong><span>${escapeHtml(selected.question || "Question text unavailable")}</span></div><div class="pipeline-question-cells">${cells || '<span class="muted">No stage cells recorded</span>'}</div>`;
}

function agentLayerSummary(payload, layer) {
  const cells = [];
  for (const row of payload?.rows || []) {
    for (const backend of ["langgraph", "llamaindex"]) {
      const cell = row.result?.[backend]?.agent_evaluation?.cells?.[layer];
      if (!cell) continue;
      const status = String(cell.final_status || cell.status || "blank").toLowerCase();
      cells.push({ status, detail: cell.detail || cell.label || "" });
    }
  }
  const scored = cells.filter((cell) => ["pass", "fail"].includes(cell.status));
  const running = cells.some((cell) => ["running", "provisional"].includes(cell.status));
  const pass = scored.filter((cell) => cell.status === "pass").length;
  const fail = scored.filter((cell) => cell.status === "fail").length;
  const status = running ? "running" : !scored.length ? "blank" : fail ? "fail" : "pass";
  return { status, pass, fail, scored: scored.length, total: cells.length, details: cells.map((cell) => cell.detail).filter(Boolean).slice(0, 3) };
}

function renderPipelineAgentEvaluations(payload = state.agentMatrix.payload) {
  const root = $("pipeline-agent-evaluation-categories");
  const statusNode = $("pipeline-agent-evaluations-status");
  if (!root) return;
  const activeJob = payload?.active_job && isActiveJobStatus(payload.active_job.status) ? payload.active_job : null;
  if (statusNode) {
    statusNode.textContent = activeJob ? "RUNNING" : payload?.rows?.length ? "Loaded" : "Not loaded";
    statusNode.className = `status-pill ${activeJob ? "running" : payload?.rows?.length ? "pass" : "idle"}`;
  }
  if (!payload?.rows?.length) {
    root.innerHTML = '<div class="empty-state">No agent diagnostic matrix is loaded yet. Run a diagnostic category to populate these checks.</div>';
    return;
  }
  root.innerHTML = PIPELINE_AGENT_CATEGORIES.map((category, index) => {
    const layerRows = category.layers.map((layer) => {
      const summary = agentLayerSummary(payload, layer);
      const label = AGENT_MATRIX_LAYERS.find(([key]) => key === layer)?.[1] || layer;
      const details = summary.details.length ? summary.details.join(" · ") : "No persisted result for this evaluation.";
      return `<div class="pipeline-agent-eval-row">
        <div><strong>${escapeHtml(label)}</strong><small>${escapeHtml(details)}</small></div>
        <span class="pipeline-agent-eval-score"><strong>${summary.scored ? `${summary.pass}/${summary.scored}` : "—"}</strong><span>${summary.scored ? (summary.fail ? "FAIL" : "PASS") : summary.status === "running" ? "RUNNING" : "PENDING"}</span></span>
        <span class="status-pill ${pipelineSuiteStatusClass(summary.status)}">${summary.status === "blank" ? "PENDING" : escapeHtml(summary.status.toUpperCase())}</span>
      </div>`;
    }).join("");
    const categorySummary = category.layers.map((layer) => agentLayerSummary(payload, layer));
    const scored = categorySummary.reduce((count, summary) => count + summary.scored, 0);
    const failed = categorySummary.reduce((count, summary) => count + summary.fail, 0);
    const categoryStatus = activeJob ? "running" : !scored ? "blank" : failed ? "fail" : "pass";
    return `<details class="pipeline-agent-category" ${index === 0 ? "open" : ""}>
      <summary><span class="pipeline-component-index">A${String(index + 1).padStart(2, "0")}</span><span class="pipeline-agent-category-title"><strong>${escapeHtml(category.label)}</strong><small>${escapeHtml(category.description)}</small></span><span class="pipeline-agent-category-result"><strong>${scored ? `${Math.max(0, scored - failed)}/${scored}` : "—"}</strong><span class="status-pill ${pipelineSuiteStatusClass(categoryStatus)}">${activeJob ? "RUNNING" : categoryStatus === "blank" ? "PENDING" : categoryStatus.toUpperCase()}</span></span></summary>
      <div class="pipeline-agent-category-body"><div class="pipeline-agent-eval-rows">${layerRows}</div><button type="button" class="secondary-button pipeline-agent-category-run" data-run-agent-category="${escapeHtml(category.id)}" ${activeJob ? "disabled" : ""}>${activeJob ? "Agent diagnostics running" : "Run this diagnostic category"}</button></div>
    </details>`;
  }).join("");
  root.querySelectorAll("[data-run-agent-category]").forEach((button) => {
    button.addEventListener("click", () => runAgentDiagnosticCategory(button.dataset.runAgentCategory).catch((error) => {
      setPipelineSuiteRunFeedback("failed", `Agent diagnostic failed to start: ${error.message}`);
    }));
  });
}

function renderPipelineComponentSuite(payload) {
  state.pipelineSuite.payload = payload;
  state.pipelineSuite.questionSelection = String(payload?.question_selection || state.pipelineSuite.questionSelection || "all");
  renderPipelineQuestionSelection(payload);
  const overview = $("pipeline-suite-overview");
  const cards = $("pipeline-suite-cards");
  const context = $("pipeline-suite-context");
  if (!overview || !cards) return;
  const active = payload?.active_component_job && isActiveJobStatus(payload.active_component_job.status) ? payload.active_component_job : null;
  const matrixActive = payload?.matrix_active_job && isActiveJobStatus(payload.matrix_active_job.status) ? payload.matrix_active_job : null;
  const latestComponentJob = payload?.latest_component_job || state.pipelineSuite.job;
  const components = payload?.components || [];
  const passing = components.filter((component) => component.status === "pass").length;
  const scored = components.filter((component) => Number(component.summary?.scored || 0) > 0).length;
  const questionCount = Number(payload?.question_count || 0);
  const totalQuestionCount = Number(payload?.total_question_count || questionCount);
  const selectionLabel = payload?.question_selection_label || "All questions";
  const endToEnd = payload?.end_to_end?.end_to_end || {};
  const retrievalGate = payload?.end_to_end?.retrieval || {};
  const answerGate = payload?.end_to_end?.answer || {};
  const endToEndPass = Number(endToEnd.pass || 0);
  const endToEndScored = Number(endToEnd.scored || 0);
  const gateDetail = endToEndScored
    ? `retrieval ${Number(retrievalGate.pass || 0)}/${Number(retrievalGate.scored || 0)} · answer ${Number(answerGate.pass || 0)}/${Number(answerGate.scored || 0)}`
    : "Final retrieval and answer gates are not scored yet";
  if (context) {
    context.textContent = `${payload?.corpus_id || "Selected corpus"} · ${selectionLabel} · ${questionCount}/${totalQuestionCount} question${totalQuestionCount === 1 ? "" : "s"}`;
  }
  const runButton = $("run-pipeline-component-suite");
  if (runButton) {
    runButton.disabled = Boolean(active);
    runButton.textContent = active ? "Components running" : "Run all components";
    runButton.setAttribute("aria-busy", active ? "true" : "false");
  }
  if (active) {
    const prefix = state.pipelineSuite.runRequested ? "Component checks running" : "Component suite already active";
    setPipelineSuiteRunFeedback(
      state.pipelineSuite.runRequested ? "running" : "tracking",
      `${prefix} · tracking ${active.id || "the active suite"} · full agent runs remain independent.`,
    );
  } else if (state.pipelineSuite.runRequested) {
    const terminal = String(latestComponentJob?.status || "completed").toLowerCase();
    setPipelineSuiteRunFeedback(
      terminal === "failed" ? "failed" : "complete",
      terminal === "failed" ? "Component suite finished with failures; review the component cards." : "Component suite finished; results refreshed.",
    );
    state.pipelineSuite.runRequested = false;
    state.pipelineSuite.runJobId = "";
  } else if (["completed", "failed", "cancelled", "canceled", "stopped"].includes(String(latestComponentJob?.status || "").toLowerCase())) {
    setPipelineSuiteRunFeedback(
      latestComponentJob.status === "completed" ? "complete" : "failed",
      latestComponentJob.status === "completed"
        ? `Component suite completed · ${latestComponentJob.completed_questions || 0}/${latestComponentJob.total_questions || 0} questions reconciled.`
        : `Component suite ${String(latestComponentJob.status).toLowerCase()}; review the component results.`,
    );
  } else if (matrixActive) {
    const matrixLabel = String(matrixActive.evaluation_engine || "").toLowerCase() === "react_controller"
      ? "Full agent run"
      : "Category evaluation";
    setPipelineSuiteRunFeedback(
      "tracking",
      `${matrixLabel} is already active · component checks can run independently, and a duplicate matrix run will not be started.`,
    );
  } else {
    setPipelineSuiteRunFeedback();
  }
  overview.className = "pipeline-suite-overview";
  overview.innerHTML = `
    <div class="pipeline-suite-stat pipeline-suite-stat-primary ${endToEnd.fail ? "fail" : endToEndScored && endToEndPass === endToEndScored ? "pass" : ""}"><span>End-to-end pass</span><strong>${endToEndScored ? `${endToEndPass}/${endToEndScored}` : "—"}</strong><small>${escapeHtml(gateDetail)} · persisted final evaluation</small></div>
    <div class="pipeline-suite-stat"><span>Components passing</span><strong>${passing}/${components.length || 0}</strong><small>${scored ? `${scored} component${scored === 1 ? " has" : "s have"} scored evidence` : "No component evidence scored yet"}</small></div>
    <div class="pipeline-suite-stat"><span>Question coverage</span><strong>${questionCount || "—"}${totalQuestionCount && questionCount !== totalQuestionCount ? `/${totalQuestionCount}` : ""}</strong><small>${escapeHtml(selectionLabel)} · selected corpus only</small></div>
    <div class="pipeline-suite-stat"><span>Current activity</span><strong>${active ? escapeHtml(active.status) : matrixActive ? (String(matrixActive.evaluation_engine || "").toLowerCase() === "react_controller" ? "Full agent run" : "Category evaluation") : "Idle"}</strong><small>${active ? `${escapeHtml(active.completed_questions ?? 0)}/${escapeHtml(active.total_questions ?? active.limit ?? 0)} questions · ${escapeHtml(active.current_stage_key || active.current_dataset || "starting")}` : matrixActive ? `Tracking ${escapeHtml(matrixActive.id || "the active evaluation")}; independent component checks can run here.` : "No component run active"}</small></div>
    <div class="pipeline-suite-stat"><span>Latest evidence</span><strong>${escapeHtml((payload?.latest_run_ids || [])[0] || "None")}</strong><small>${(payload?.latest_run_ids || []).length} reconciled run${(payload?.latest_run_ids || []).length === 1 ? "" : "s"}</small></div>`;
  const diagnosticNote = $("pipeline-suite-diagnostic-note");
  if (diagnosticNote) {
    diagnosticNote.innerHTML = endToEndScored
      ? `<strong>How to read this:</strong> End-to-end pass is the authoritative final gate. Dense, sparse, special, fusion, rerank, and assemble chips are intermediate diagnostics; a lane can miss the exact expected chunk while final retrieval still passes with retained answer-bearing evidence.`
      : `<strong>How to read this:</strong> Final retrieval and answer gates will appear after the selected-corpus run is reconciled. Intermediate component diagnostics may be partial while a run is active.`;
  }
  if (!components.length) {
    cards.innerHTML = `<div class="empty-state">No component definitions or question-bank evidence is available for this corpus.</div>`;
    return;
  }
  cards.innerHTML = components.map((component, index) => {
    const display = pipelineComponentDisplay(component, payload);
    const summary = display.summary;
    const activity = pipelineComponentActivity(component, active);
    const componentRunning = activity === "running";
    const stageRows = (summary.stages || []).map((stage) => {
      const stageKey = String(stage.key || "").toLowerCase();
      const stageRunning = componentRunning && stageKey === String(active.current_stage_key || "").toLowerCase();
      const stageWaiting = Boolean(active) && !stageRunning && stage.score == null;
      const stageNotApplicable = !active && stage.score == null && Number(stage.scored || 0) === 0 && Number(stage.blank || 0) > 0;
      const stageStatus = stageRunning ? "running" : stageWaiting ? "idle" : stageNotApplicable ? "idle" : stage.score == null ? "idle" : stage.score === 1 ? "pass" : stage.fail ? "fail" : "running";
      const statusLabel = stageRunning ? "RUNNING" : stageNotApplicable ? "N/A" : stage.score == null ? "PENDING" : stage.score === 1 ? "PASS" : stage.fail ? "FAIL" : `${Math.round(stage.score * 100)}%`;
      return `<div class="pipeline-eval-row ${pipelineSuiteStatusClass(stageStatus)}"><div><strong>${escapeHtml(stage.key)}</strong><small>${escapeHtml(stage.detail || stage.failure_examples?.[0] || "Selected-corpus component evaluation")}</small></div><span class="status-pill ${pipelineSuiteStatusClass(stageStatus)}">${escapeHtml(statusLabel)}</span><button type="button" class="secondary-button pipeline-eval-run" data-run-pipeline-eval="${escapeHtml(stageKey)}" ${active ? "disabled" : ""}>${active ? "Run when idle" : "Run eval"}</button></div>`;
    }).join("");
    const readinessRows = display.reports.map((report) => {
      const status = pipelineSuiteStatusClass(String(report.status || "idle").toLowerCase());
      const label = String(report.status || "pending").toLowerCase();
      return `<div class="pipeline-eval-row ${status}"><div><strong>${escapeHtml(report.label || report.id || "Readiness check")}</strong><small>${escapeHtml(report.detail || "Corpus readiness evidence")}</small></div><span class="status-pill ${status}">${escapeHtml(label.toUpperCase())}</span><span class="pipeline-eval-authority">${escapeHtml(report.authority || "evidence")}</span></div>`;
    }).join("");
    const issues = (component.issues || []).slice(0, 2).map((issue) => `<li>${escapeHtml(issue)}</li>`).join("");
    const declaredRunMode = component.runMode || component.run_mode || "full";
    const focusRequested = declaredRunMode === "column";
    const runLabel = focusRequested ? "Run category eval" : "Run readiness suite";
    const isRunning = Boolean(active);
    const cardStatus = active ? (componentRunning ? "running" : component.status === "fail" && activity === "evidence" ? "fail" : "idle") : component.status;
    const activityLabel = active
      ? componentRunning ? "RUNNING" : activity === "queued" ? "WAITING" : activity === "evidence" ? "EVIDENCE" : String(component.status || "idle").toUpperCase()
      : String(component.status || "idle").toUpperCase();
    const timingLabel = display.timing || "Timing not available";
    const readinessLabel = display.readinessLabel ? ` · ${display.readinessLabel}` : "";
    const recallLabel = display.recallLabel ? ` · ${display.recallLabel}` : "";
    const previewLabel = display.previewLabel ? ` · ${display.previewLabel}` : "";
    const freshnessLabel = display.updated ? `Updated ${formatPipelineTimestamp(display.updated)}` : "Freshness not reported";
    const runTitle = focusRequested
      ? "Run the selected category's debug evaluation. Expand this card to run individual checks."
      : "Run the selected corpus readiness/component suite.";
    return `<details class="pipeline-component-card ${pipelineSuiteStatusClass(cardStatus)}" data-pipeline-component="${escapeHtml(component.id)}" style="--pipeline-card-index:${index}" ${index < 2 ? "open" : ""}>
      <summary class="pipeline-component-card-summary"><div class="pipeline-component-card-top"><span class="pipeline-component-index">${escapeHtml(component.icon || String(index + 1).padStart(2, "0"))}</span><span class="status-pill ${pipelineSuiteStatusClass(cardStatus)}">${escapeHtml(activityLabel)}</span></div><div class="pipeline-component-summary-title"><h3>${escapeHtml(component.label)}</h3><span>${escapeHtml(display.score)} · ${escapeHtml(display.checkLabel)}</span></div><p>${escapeHtml(component.description || "")}</p></summary>
      <div class="pipeline-component-card-body"><div class="pipeline-component-score"><strong>${escapeHtml(display.score)}</strong><span>${escapeHtml(display.checkLabel)}${escapeHtml(recallLabel)}${escapeHtml(previewLabel)}${escapeHtml(readinessLabel)}</span></div><div class="pipeline-component-meta"><span>${escapeHtml(timingLabel)}</span><span>${escapeHtml(display.source)}</span></div><div class="pipeline-component-meta"><span>${escapeHtml(freshnessLabel)}</span><span>Authority: ${escapeHtml(display.authority)}</span></div>
      ${stageRows ? `<div class="pipeline-eval-list" aria-label="${escapeHtml(component.label)} evaluations">${stageRows}</div>` : `<div class="pipeline-eval-list" aria-label="${escapeHtml(component.label)} readiness evaluations">${readinessRows || `<div class="empty-state">No readiness evaluations recorded.</div>`}</div>`}
      ${issues ? `<ul class="pipeline-component-issues">${issues}</ul>` : `<div class="pipeline-component-issues empty">No recorded failures in the current evidence.</div>`}
      <button class="secondary-button pipeline-component-run" type="button" data-run-pipeline-component="${escapeHtml(component.id)}" title="${escapeHtml(runTitle)}" aria-label="${escapeHtml(runLabel)} for ${escapeHtml(component.label)}" ${isRunning ? "disabled" : ""}>${active ? "Run when idle" : runLabel}</button></div>
    </details>`;
  }).join("");
  cards.querySelectorAll("[data-run-pipeline-eval]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      runPipelineEvaluation(button.dataset.runPipelineEval).catch((error) => setPipelineSuiteRunFeedback("failed", `Evaluation failed to start: ${error.message}`));
    });
  });
  cards.querySelectorAll("[data-run-pipeline-component]").forEach((button) => {
    button.addEventListener("click", () => runPipelineComponent(button.dataset.runPipelineComponent).catch((error) => {
      setConnectionStatus(`Component suite failed to start: ${error.message}`, "fail");
    }));
  });
}

function applyPipelineSuiteEnvelope(envelope) {
  const job = state.pipelineSuite.job;
  if (!job || job.id !== envelope.run_id) return;
  const payload = envelope.payload || {};
  job.status = envelope.status || job.status;
  if (payload.event) {
    job.events = [...(job.events || []), payload].slice(-200);
    if (payload.case_id != null) job.current_case_id = payload.case_id;
    if (payload.dataset != null) job.current_dataset = payload.dataset;
    if (payload.matrix_key != null) job.current_stage_key = payload.matrix_key;
    if (payload.question_number != null) job.current_question_number = payload.question_number;
    if (payload.event === "case_completed") job.completed_questions = Number(job.completed_questions || 0) + 1;
  }
  const active = isActiveJobStatus(job.status);
  setPipelineSuiteRunFeedback(
    active ? "running" : jobStatusMode(job.status),
    active
      ? `Component checks running · ${job.completed_questions || 0}/${job.total_questions || 0} questions · ${job.current_stage_key || "starting"}. Full agent runs remain independent.`
      : `Component suite ${String(job.status || "finished").toLowerCase()}; results are being reconciled.`,
  );
}

async function pollPipelineSuiteJob(jobId) {
  try {
    const job = await localJson(`/local/pipeline-component-suite/jobs/${encodeURIComponent(jobId)}`);
    state.pipelineSuite.job = job;
    applyPipelineSuiteEnvelope({ run_id: jobId, status: job.status, payload: {} });
    if (isActiveJobStatus(job.status)) {
      state.pipelineSuite.jobTimer = setTimeout(() => pollPipelineSuiteJob(jobId), MATRIX_JOB_POLL_MS);
      return;
    }
    state.pipelineSuite.watchedJobId = "";
    await loadPipelineComponentSuite({ showActivity: true, label: "Reconciling component results…" });
  } catch (error) {
    setPipelineSuiteRunFeedback("failed", `Component suite status unavailable: ${error.message}`);
  }
}

function watchPipelineSuiteJob(jobId) {
  if (!jobId || state.pipelineSuite.watchedJobId === jobId) return;
  if (state.pipelineSuite.jobTimer) clearTimeout(state.pipelineSuite.jobTimer);
  state.pipelineSuite.watchedJobId = jobId;
  return streamRunEvents(jobId, {
    streamKey: "pipeline-component-suite",
    onSnapshot: (snapshot) => {
      if (snapshot?.metadata) state.pipelineSuite.job = snapshot.metadata;
    },
    onEvent: applyPipelineSuiteEnvelope,
    reconcile: async () => {
      state.pipelineSuite.job = await localJson(`/local/pipeline-component-suite/jobs/${encodeURIComponent(jobId)}`);
      state.pipelineSuite.watchedJobId = "";
      if (!isActiveJobStatus(state.pipelineSuite.job.status)) {
        const button = $("run-pipeline-component-suite");
        if (button) {
          button.disabled = false;
          button.textContent = "Run all components";
          button.setAttribute("aria-busy", "false");
        }
        setPipelineSuiteRunFeedback(
          state.pipelineSuite.job.status === "completed" ? "complete" : "failed",
          state.pipelineSuite.job.status === "completed"
            ? "Component suite completed; refreshing the stage breakdown."
            : `Component suite ${String(state.pipelineSuite.job.status || "failed").toLowerCase()}; review the run status.`,
        );
        state.pipelineSuite.runRequested = false;
      }
      try {
        await loadPipelineComponentSuite({ showActivity: true, label: "Reconciling component results…" });
      } catch (error) {
        if (state.pipelineSuite.reconcileTimer) clearTimeout(state.pipelineSuite.reconcileTimer);
        state.pipelineSuite.reconcileTimer = setTimeout(() => {
          state.pipelineSuite.reconcileTimer = null;
          loadPipelineComponentSuite({ showActivity: true, label: "Retrying component reconciliation…" }).catch(console.error);
        }, 5000);
        throw error;
      }
    },
    fallback: async () => pollPipelineSuiteJob(jobId),
  });
}

async function loadPipelineComponentSuite(options = {}) {
  const requestCorpusId = selectedCorpusId();
  const requestQuestionSelection = state.pipelineSuite.questionSelection || "all";
  const requestScopeVersion = state.pipelineSuite.scopeVersion;
  const showActivity = Boolean(options.showActivity);
  const activityDone = showActivity ? beginUiActivity(options.label || "Loading component suite…") : null;
  if (
    state.pipelineSuite.inFlight
    && state.pipelineSuite.inFlightCorpusId === requestCorpusId
    && state.pipelineSuite.inFlightQuestionSelection === requestQuestionSelection
  ) {
    try {
      return await state.pipelineSuite.inFlight;
    } finally {
      activityDone?.();
    }
  }
  if (showActivity) setPipelineSuiteLoadState(true, options.label || "Loading component suite…");
  const request = (async () => {
    try {
      const selectionQuery = requestQuestionSelection && requestQuestionSelection !== "all"
        ? `&question_selection=${encodeURIComponent(requestQuestionSelection)}`
        : "";
      const payload = await localJson(`/local/pipeline-component-suite?corpus_id=${encodeURIComponent(requestCorpusId)}${selectionQuery}`);
      // A corpus switch can leave an earlier request in flight. Never let its
      // response repaint the newly selected corpus or reattach its watcher.
      if (
        requestScopeVersion !== state.pipelineSuite.scopeVersion
        || requestCorpusId !== selectedCorpusId()
        || state.pipelineSuite.questionSelection !== requestQuestionSelection
        || String(payload?.corpus_id || "") !== requestCorpusId
        || String(payload?.question_selection || "all") !== requestQuestionSelection
      ) {
        return null;
      }
      renderPipelineComponentSuite(payload);
      if (state.pipelineSuite.timer) clearTimeout(state.pipelineSuite.timer);
      state.pipelineSuite.timer = null;
      const activeComponentJob = payload?.active_component_job;
      if (activeComponentJob && isActiveJobStatus(activeComponentJob.status)) {
        state.pipelineSuite.job = activeComponentJob;
        watchPipelineSuiteJob(activeComponentJob.id)?.catch(console.error);
        state.pipelineSuite.timer = setTimeout(() => {
          if (document.querySelector(".tab.active")?.dataset.tab !== "evaluation") return;
          loadPipelineComponentSuite().catch(console.error);
        }, QUESTION_MATRIX_REFRESH_MS);
      }
      return payload;
    } catch (error) {
      const context = $("pipeline-suite-context");
      const cards = $("pipeline-suite-cards");
      const isCurrentRequest = requestScopeVersion === state.pipelineSuite.scopeVersion && requestCorpusId === selectedCorpusId();
      if (isCurrentRequest && !state.pipelineSuite.payload) {
        if (context) context.textContent = `${requestCorpusId} · evaluation unavailable`;
        if (cards) cards.innerHTML = `<div class="empty-state">Component evidence is temporarily unavailable. Refresh to retry. <small>${escapeHtml(error.message || "Request failed")}</small></div>`;
      }
      throw error;
    } finally {
      const isCurrentRequest = state.pipelineSuite.inFlight === request;
      if (showActivity && isCurrentRequest) setPipelineSuiteLoadState(false);
      activityDone?.();
      if (isCurrentRequest) {
        state.pipelineSuite.inFlight = null;
        state.pipelineSuite.inFlightCorpusId = "";
        state.pipelineSuite.inFlightQuestionSelection = "";
      }
    }
  })();
  state.pipelineSuite.inFlight = request;
  state.pipelineSuite.inFlightCorpusId = requestCorpusId;
  state.pipelineSuite.inFlightQuestionSelection = requestQuestionSelection;
  return request;
}

async function runPipelineComponent(componentId) {
  const component = PIPELINE_COMPONENTS.find((item) => item.id === componentId);
  if (!component) return;
  if (component.runMode === "column" && component.runColumn) {
    return runPipelineEvaluation(component.runColumn);
  }
  const focusMessage = "Starting the selected-corpus readiness/component suite.";
  setPipelineSuiteRunFeedback("starting", focusMessage);
  await startPipelineComponentSuiteJob(componentId);
  await loadPipelineComponentSuite({ showActivity: true, label: "Refreshing component suite…" });
}

async function runPipelineEvaluation(column) {
  const stage = String(column || "").trim();
  if (!stage) return;
  if (state.matrixJob && isActiveJobStatus(state.matrixJob.status)) {
    setPipelineSuiteRunFeedback("tracking", `A category evaluation is already running · ${state.matrixJob.id}.`);
    return;
  }
  setPipelineSuiteRunFeedback("starting", `Starting ${stage} evaluation for the selected corpus…`);
  const result = await startMatrixJob({ mode: "column", column: stage });
  if (result?.job) {
    setPipelineSuiteRunFeedback("running", `${stage} evaluation started · ${result.job.id}. Other category results remain unchanged until this run completes.`);
  }
}

async function runFullAgentEvaluation() {
  const button = $("run-full-agent-evaluation");
  if (button) button.disabled = true;
  if (state.matrixJob && isActiveJobStatus(state.matrixJob.status)) {
    setPipelineSuiteRunFeedback("tracking", `A matrix evaluation is already running · ${state.matrixJob.id}.`);
    if (button) button.disabled = false;
    return;
  }
  setPipelineSuiteRunFeedback("starting", "Starting the separate full ReAct agent run over the selected question list…");
  try {
    const job = await localPostJson("/local/question-matrix/run", {
      mode: "all_bank",
      corpus_id: selectedCorpusId(),
      use_model_judge: false,
      stop_on_answer_failure: false,
      evaluation_engine: "react_controller",
    });
    state.matrixJob = job;
    renderMatrixJobStatus(job);
    setPipelineSuiteRunFeedback("running", `Full agent run started · ${job.id} · ${job.total_questions || 0} questions.`);
    watchMatrixJob(job.id).catch((error) => setPipelineSuiteRunFeedback("failed", `Full agent run failed: ${error.message}`));
  } catch (error) {
    setPipelineSuiteRunFeedback("failed", `Full agent run failed to start: ${error.message}`);
    throw error;
  } finally {
    if (button && (!state.matrixJob || !isActiveJobStatus(state.matrixJob.status))) button.disabled = false;
  }
}

async function runAgentDiagnosticCategory(categoryId) {
  if (state.agentMatrix.job && isActiveJobStatus(state.agentMatrix.job.status)) {
    setPipelineSuiteRunFeedback("tracking", `Agent diagnostics are already running · ${state.agentMatrix.job.id}.`);
    return;
  }
  const category = PIPELINE_AGENT_CATEGORIES.find((item) => item.id === categoryId);
  if (!category) return;
  setPipelineSuiteRunFeedback("starting", `Starting ${category.label} diagnostics…`);
  const job = await localPostJson("/local/agent-matrix/run", {
    dataset: "tests/fixtures/ljs8000_docling_v2_answerable_agent_eval_v1.jsonl",
    limit: 31,
    max_hops: 8,
    corpus_id: selectedCorpusId(),
    no_llm: false,
    focus_category: category.id,
  });
  state.agentMatrix.job = job;
  if (state.agentMatrix.payload) {
    renderPipelineAgentEvaluations({ ...state.agentMatrix.payload, active_job: job });
  }
  setPipelineSuiteRunFeedback("running", `${category.label} diagnostics started · ${job.id}. Layer results will remain visible independently.`);
  await watchAgentMatrixJob(job.id);
}

async function startPipelineComponentSuiteJob(componentId = "") {
  if (state.pipelineSuite.job && isActiveJobStatus(state.pipelineSuite.job.status)) {
    setPipelineSuiteRunFeedback("tracking", `Component suite is already running · tracking ${state.pipelineSuite.job.id}.`);
    return { job: state.pipelineSuite.job, reused: true };
  }
  const job = await localPostJson("/local/pipeline-component-suite/run", {
    corpus_id: selectedCorpusId(),
    component_id: componentId || undefined,
  });
  state.pipelineSuite.job = job;
  state.pipelineSuite.runJobId = job.id || "";
  state.pipelineSuite.runRequested = true;
  setPipelineSuiteRunFeedback("running", `Component checks started · tracking ${job.id || "the active suite"}. Full agent runs remain independent.`);
  watchPipelineSuiteJob(job.id)?.catch((error) => setPipelineSuiteRunFeedback("failed", `Component suite failed: ${error.message}`));
  return { job, reused: false };
}

async function runPipelineComponentSuite() {
  state.pipelineSuite.runRequested = true;
  setPipelineSuiteRunFeedback("starting", "Starting full component suite…");
  const activityDone = beginUiActivity("Starting full component suite…");
  try {
    const result = await startPipelineComponentSuiteJob();
    if (!result?.job) {
      state.pipelineSuite.runRequested = false;
      setPipelineSuiteRunFeedback("failed", `Component suite did not start: ${result?.error?.message || "no job was returned"}`);
      return;
    }
    state.pipelineSuite.runJobId = result.job.id || "";
    setPipelineSuiteRunFeedback(
      result.reused ? "tracking" : "running",
      result.reused
        ? `Component suite is already active · tracking ${result.job.id || "the existing suite"}.`
        : `Component checks started · tracking ${result.job.id || "active suite"}. Full agent runs remain independent.`,
    );
    await loadPipelineComponentSuite({ showActivity: true, label: "Refreshing component suite…" });
  } catch (error) {
    state.pipelineSuite.runRequested = false;
    setPipelineSuiteRunFeedback("failed", `Component suite failed to start: ${error.message}`);
    throw error;
  } finally {
    activityDone();
  }
}

function renderResearchAgentMatrix(payload) {
  const report = payload.report;
  const summary = report?.summary;
  const status = $("research-agent-matrix-status");
  const rows = report?.records || [];
  if (!report) {
    status.textContent = payload.active_job ? payload.active_job.status : "Not run";
    status.className = `status-pill ${payload.active_job ? "running" : "idle"}`;
    $("research-agent-matrix-summary").className = "matrix-summary empty-state";
    $("research-agent-matrix-summary").textContent = "No research-agent evaluation artifact loaded. Run the matrix to generate one.";
    $("research-agent-matrix-table").innerHTML = "";
    return;
  }
  const reportStatus = report.status || "incomplete";
  const reportLayer = report.layer || "all";
  const expectedCases = reportLayer === "all" ? 21 : (summary?.total || 0);
  const acceptanceOpen = reportStatus === "passed"
    && reportLayer === "all"
    && (summary?.total || 0) === expectedCases
    && (summary?.failed || 0) === 0
    && (summary?.not_run || 0) === 0;
  status.textContent = `${reportStatus} · ${summary?.passed || 0}/${summary?.total || 0} passed${reportLayer === "all" ? "" : ` · ${reportLayer}`}`;
  status.className = `status-pill ${reportStatus === "failed" ? "fail" : acceptanceOpen ? "pass" : "running"}`;
  $("research-agent-matrix-summary").className = "matrix-summary";
  $("research-agent-matrix-summary").innerHTML = `
    <article class="matrix-stat"><span>Total cases</span><strong>${summary?.total || 0}</strong><small>frozen SHA ${escapeHtml(String(report.dataset_sha256 || "").slice(0, 12))}…</small></article>
    <article class="matrix-stat"><span>Controller passed</span><strong>${summary?.passed || 0}</strong><small>${summary?.failed || 0} failed</small></article>
    <article class="matrix-stat"><span>Live not run</span><strong>${summary?.not_run || 0}</strong><small>not counted as passes</small></article>
    <article class="matrix-stat"><span>Acceptance gate</span><strong>${acceptanceOpen ? "OPEN" : "CLOSED"}</strong><small>${reportLayer === "all" ? "all cases must be verified" : `scope: ${escapeHtml(reportLayer)}`}</small></article>`;
  $("research-agent-matrix-table").innerHTML = `<table class="matrix-grid agent-matrix-grid"><thead><tr><th>Case</th><th>Layer</th><th>Category</th><th>Status</th><th>Observed / failure</th></tr></thead><tbody>${rows.map((row) => {
    const detail = row.failures?.join(", ") || row.reason || `${row.observed?.rag_call_count ?? "—"} RAG calls · ${row.observed?.distinct_rag_queries ?? "—"} distinct queries`;
    return `<tr><td><strong>${escapeHtml(row.case_id)}</strong><small>${escapeHtml(row.title || "")}</small></td><td>${escapeHtml(row.layer || "")}</td><td>${escapeHtml(row.category || "")}</td><td><span class="status-pill ${row.status === "pass" ? "pass" : row.status === "fail" ? "fail" : "idle"}">${escapeHtml(row.status || "unknown")}</span></td><td class="matrix-text-cell">${escapeHtml(detail)}</td></tr>`;
  }).join("")}</tbody></table>`;
}

async function loadResearchAgentMatrix() {
  const payload = await localJson("/local/research-agent-matrix");
  renderResearchAgentMatrix(payload);
  if (payload.active_job && isActiveJobStatus(payload.active_job.status)) {
    $("research-agent-matrix-status").textContent = payload.active_job.status;
    $("research-agent-matrix-status").className = "status-pill running";
    if (state.researchMatrixTimer) clearTimeout(state.researchMatrixTimer);
    state.researchMatrixTimer = setTimeout(() => loadResearchAgentMatrix().catch(console.error), MATRIX_JOB_POLL_MS);
  } else {
    state.researchMatrixTimer = null;
  }
}

async function runResearchAgentMatrix() {
  $("research-agent-matrix-workspace").open = true;
  $("run-research-agent-matrix").disabled = true;
  $("research-agent-matrix-status").textContent = "queued";
  $("research-agent-matrix-status").className = "status-pill running";
  try {
    const job = await localPostJson("/local/research-agent-matrix/run", { layer: $("research-agent-matrix-layer").value });
    const poll = async () => {
      const current = await localJson(`/local/research-agent-matrix/jobs/${encodeURIComponent(job.id)}`);
      if (isActiveJobStatus(current.status)) {
        if (state.researchMatrixTimer) clearTimeout(state.researchMatrixTimer);
        state.researchMatrixTimer = setTimeout(() => poll().catch(console.error), MATRIX_JOB_POLL_MS);
        return;
      }
      state.researchMatrixTimer = null;
      await loadResearchAgentMatrix();
      $("run-research-agent-matrix").disabled = false;
    };
    await poll();
  } catch (error) {
    $("research-agent-matrix-status").textContent = error.message;
    $("research-agent-matrix-status").className = "status-pill fail";
    $("run-research-agent-matrix").disabled = false;
  }
}

function renderRetrievalPolicyLearning(payload) {
  state.policyLearning.payload = payload;
  const report = payload?.report;
  const status = $("retrieval-policy-learning-status");
  const summaryNode = $("retrieval-policy-learning-summary");
  const tableNode = $("retrieval-policy-learning-table");
  const notesNode = $("retrieval-policy-learning-notes");
  if (!report) {
    status.textContent = payload?.active_job?.status || "Not run";
    status.className = `status-pill ${payload?.active_job ? "running" : "idle"}`;
    summaryNode.className = "matrix-summary empty-state";
    summaryNode.textContent = "No policy-learning artifact loaded. Run the shadow comparison after agent evaluation traces exist.";
    tableNode.innerHTML = "";
    notesNode.innerHTML = "";
    return;
  }
  const ready = report.status === "ready_for_shadow_review";
  const comparison = report.comparison || {};
  const actions = report.action_summary || {};
  status.textContent = `${report.status || "unknown"} · ${report.record_count || 0} records`;
  status.className = `status-pill ${ready ? "pass" : "idle"}`;
  summaryNode.className = "matrix-summary";
  summaryNode.innerHTML = `
    <article class="matrix-stat"><span>Scored records</span><strong>${escapeHtml(report.record_count ?? 0)}</strong><small>${escapeHtml(String((report.source_reports || []).length))} source report(s)</small></article>
    <article class="matrix-stat"><span>Observed actions</span><strong>${escapeHtml(report.observed_action_count ?? 0)}</strong><small>two or more needed for comparison</small></article>
    <article class="matrix-stat"><span>Recommendation coverage</span><strong>${escapeHtml(`${Math.round(Number(comparison.recommendation_coverage || 0) * 100)}%`)}</strong><small>${escapeHtml(`${comparison.comparable_records || 0} observational matches`)}</small></article>
    <article class="matrix-stat"><span>Production policy</span><strong>UNCHANGED</strong><small>shadow workflow only</small></article>`;
  const rows = Object.entries(actions).map(([action, info]) => `<tr><td><strong>${escapeHtml(action)}</strong></td><td>${escapeHtml(info.observations ?? 0)}</td><td>${info.mean_reward == null ? "—" : escapeHtml(Number(info.mean_reward).toFixed(3))}</td></tr>`).join("");
  tableNode.innerHTML = `<table class="matrix-grid agent-matrix-grid"><thead><tr><th>Action</th><th>Observed traces</th><th>Mean proxy reward</th></tr></thead><tbody>${rows || `<tr><td colspan="3">No observed retrieval actions were found in the saved reports.</td></tr>`}</tbody></table>`;
  notesNode.innerHTML = `<ul>${(report.notes || []).map((note) => `<li>${escapeHtml(note)}</li>`).join("")}</ul>`;
}

async function loadRetrievalPolicyLearning() {
  const payload = await localJson("/local/retrieval-policy-learning");
  renderRetrievalPolicyLearning(payload);
  const active = payload.active_job;
  if (active && isActiveJobStatus(active.status)) {
    state.policyLearning.job = active;
    $("retrieval-policy-learning-status").textContent = active.status;
    $("retrieval-policy-learning-status").className = "status-pill running";
    if (state.policyLearning.timer) clearTimeout(state.policyLearning.timer);
    state.policyLearning.timer = setTimeout(() => loadRetrievalPolicyLearning().catch(console.error), MATRIX_JOB_POLL_MS);
  }
}

async function runRetrievalPolicyLearning() {
  $("retrieval-policy-learning-workspace").hidden = false;
  $("run-retrieval-policy-learning").disabled = true;
  $("retrieval-policy-learning-status").textContent = "queued";
  $("retrieval-policy-learning-status").className = "status-pill running";
  try {
    const job = await localPostJson("/local/retrieval-policy-learning/run", { report_limit: 20 });
    state.policyLearning.job = job;
    const poll = async () => {
      const current = await localJson(`/local/retrieval-policy-learning/jobs/${encodeURIComponent(job.id)}`);
      state.policyLearning.job = current;
      if (isActiveJobStatus(current.status)) {
        $("retrieval-policy-learning-status").textContent = current.status;
        state.policyLearning.timer = setTimeout(() => poll().catch(console.error), MATRIX_JOB_POLL_MS);
        return;
      }
      await loadRetrievalPolicyLearning();
      $("run-retrieval-policy-learning").disabled = false;
    };
    await poll();
  } catch (error) {
    $("retrieval-policy-learning-status").textContent = error.message;
    $("retrieval-policy-learning-status").className = "status-pill fail";
    $("run-retrieval-policy-learning").disabled = false;
  }
}

async function loadHistory() {
  const runs = await apiJson("/runs?limit=50&include_result=false");
  $("history-table").innerHTML = `
    <table>
      <thead><tr><th>Updated</th><th>Type</th><th>Status</th><th>Summary</th><th>Run ID</th><th>Error</th></tr></thead>
      <tbody>
        ${runs
          .map(
            (run) => `
              <tr class="clickable" data-run-id="${run.id}">
                <td data-label="Updated">${escapeHtml(run.updated_at)}</td>
                <td data-label="Type">${escapeHtml(run.run_type)}</td>
                <td data-label="Status">${escapeHtml(run.status)}</td>
                <td data-label="Summary">${escapeHtml(runSummaryText(run))}</td>
                <td data-label="Run ID">${escapeHtml(run.id)}</td>
                <td data-label="Error">${escapeHtml(shortText(run.error, 120))}</td>
              </tr>
            `,
          )
          .join("")}
      </tbody>
    </table>
  `;
  document.querySelectorAll("[data-run-id]").forEach((row) => {
    row.addEventListener("click", async () => {
      const run = await apiJson(`/runs/${row.dataset.runId}`);
      $("history-detail").innerHTML = `<details open><summary>Run JSON</summary><pre>${escapeHtml(JSON.stringify(run, null, 2))}</pre></details>`;
    });
  });
}

async function recoverAfterPageReturn() {
  if (document.visibilityState && document.visibilityState !== "visible") return;
  if (recoveryInFlight) return recoveryInFlight;
  recoveryInFlight = (async () => {
    try {
      await loadProductionReadiness();
      const activeTab = document.querySelector(".tab.active")?.dataset.tab;
      if (activeTab === "evaluation") {
        await loadPipelineComponentSuite({ showActivity: true, label: "Refreshing evaluation state…" });
      }
      if (activeTab === "agent-chat") await loadAgentChatJob();
      if (activeTab === "ingestion") await maybePollIngestion();
      if (activeTab === "history") await loadHistory();
      setConnectionStatus("UI synchronized");
    } catch (error) {
      setConnectionStatus(`API reconnect pending: ${error.message}`, isTransientFetchError(error) ? "idle" : "error");
    } finally {
      recoveryInFlight = null;
    }
  })();
  return recoveryInFlight;
}

function ingestionStatusBadge(status) {
  const normalized = String(status || "unknown").toLowerCase();
  const mode = ["completed", "indexed", "parsed"].includes(normalized) ? "pass" : normalized === "failed" ? "fail" : "pending";
  return `<span class="badge ${mode}">${escapeHtml(normalized)}</span>`;
}

function ingestionMatches(row) {
  const documentId = $("ingestion-filter-document").value;
  const text = $("ingestion-filter-text").value.trim().toLowerCase();
  const status = $("ingestion-filter-status").value;
  if (documentId && String(row.document_id) !== documentId) return false;
  if (status && ![row.status, row.ingest_status].map((value) => String(value || "").toLowerCase()).includes(status)) return false;
  if (!text) return true;
  return [row.source_filename, row.corpus_id, row.document_id, row.run_id]
    .map((value) => String(value || "").toLowerCase())
    .some((value) => value.includes(text));
}

function filteredIngestionDocuments() {
  return (state.ingestion.payload?.recent_documents || []).filter(ingestionMatches);
}

function filteredIngestionRuns() {
  return (state.ingestion.payload?.recent_runs || []).filter(ingestionMatches);
}

function humanizeDetailKey(key) {
  return String(key || "")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (character) => character.toUpperCase());
}

function formatIngestionDuration(durationMs) {
  if (durationMs === null || durationMs === undefined) return '<span class="muted">Not reported</span>';
  const milliseconds = Number(durationMs);
  if (milliseconds < 1000) return `${escapeHtml(milliseconds.toFixed(1))} ms`;
  const seconds = milliseconds / 1000;
  if (seconds < 60) return `${escapeHtml(seconds.toFixed(1))} seconds`;
  return `${Math.floor(seconds / 60)} min ${escapeHtml((seconds % 60).toFixed(1))} sec`;
}

function renderIngestionDetailValue(value) {
  if (value === null || value === undefined || value === "") return '<span class="muted">Not reported</span>';
  if (Array.isArray(value)) {
    if (!value.length) return '<span class="muted">None</span>';
    return `<ul class="detail-list">${value.map((item) => `<li>${renderIngestionDetailValue(item)}</li>`).join("")}</ul>`;
  }
  if (typeof value === "object") {
    return `<dl class="detail-grid nested">${Object.entries(value)
      .map(([key, item]) => `<dt>${escapeHtml(humanizeDetailKey(key))}</dt><dd>${renderIngestionDetailValue(item)}</dd>`)
      .join("")}</dl>`;
  }
  if (typeof value === "boolean") return value ? "Yes" : "No";
  return escapeHtml(value);
}

function renderIngestionDocuments(rows) {
  if (!rows.length) return '<div class="empty-state">No documents match the current filters.</div>';
  return `
    <table class="ingestion-documents-table">
      <thead><tr><th class="selection-column">Select</th><th>Updated</th><th>Status</th><th>Corpus</th><th>File</th><th>Pages</th><th>Chunks</th></tr></thead>
      <tbody>${rows
        .map((row) => {
          const documentId = String(row.document_id);
          return `<tr>
            <td data-label="Select"><input class="row-checkbox" type="checkbox" data-ingestion-document="${escapeHtml(documentId)}" ${state.ingestion.selectedDocumentIds.has(documentId) ? "checked" : ""} aria-label="Select ${escapeHtml(row.source_filename)}" /></td>
            <td data-label="Updated">${escapeHtml(row.updated_at)}</td>
            <td data-label="Status">${ingestionStatusBadge(row.ingest_status)}</td>
            <td data-label="Corpus">${escapeHtml(row.corpus_id)}</td>
            <td data-label="File"><strong>${escapeHtml(row.source_filename)}</strong><small>${escapeHtml(documentId)}</small><button class="text-button" type="button" data-ingestion-graph="${escapeHtml(documentId)}">View graph</button></td>
            <td data-label="Pages">${escapeHtml(row.page_count ?? "")}</td>
            <td data-label="Chunks">${escapeHtml(row.chunk_count ?? 0)}</td>
          </tr>`;
        })
        .join("")}</tbody>
    </table>`;
}

function renderIngestionGraph(payload) {
  const target = $("ingestion-graph-view");
  const graph = payload?.graph || {};
  if (!payload?.available) {
    target.className = "ingestion-graph-view empty-state";
    target.textContent = "No persisted knowledge graph is available for this document version yet.";
    return;
  }
  const nodes = Array.isArray(graph.nodes) ? graph.nodes : [];
  const edges = Array.isArray(graph.edges) ? graph.edges : [];
  target.className = "ingestion-graph-view";
  target.innerHTML = `<div class="section-heading"><div><h4>${escapeHtml(payload.source_filename || "Knowledge graph")}</h4><p class="muted">${escapeHtml(payload.corpus_id || "")} · version ${escapeHtml(payload.version_id || "")}</p></div><strong>${nodes.length} nodes · ${edges.length} edges</strong></div>
    <div class="graph-columns"><div><h4>Nodes</h4><div class="graph-list">${nodes.map((node) => `<article><strong>${escapeHtml(node.id || node.type || "node")}</strong><small>${escapeHtml(node.type || "")}</small>${node.quote ? `<p>${escapeHtml(node.quote)}</p>` : ""}</article>`).join("") || '<span class="muted">No nodes</span>'}</div></div>
    <div><h4>Relationships</h4><div class="graph-list">${edges.map((edge) => `<article><strong>${escapeHtml(edge.from || "?")} → ${escapeHtml(edge.to || "?")}</strong><small>${escapeHtml(edge.relation || "related")}</small>${edge.evidence_id ? `<p>Evidence: ${escapeHtml(edge.evidence_id)}</p>` : ""}</article>`).join("") || '<span class="muted">No edges</span>'}</div></div></div>`;
}

async function loadIngestionGraph(documentId) {
  const target = $("ingestion-graph-view");
  target.className = "ingestion-graph-view empty-state";
  target.textContent = "Loading persisted knowledge graph...";
  try {
    renderIngestionGraph(await apiJson(`/debug/documents/${encodeURIComponent(documentId)}/knowledge-graph`));
  } catch (error) {
    target.innerHTML = `<span class="error-text">Graph load failed: ${escapeHtml(error.message)}</span>`;
  }
}

function renderIngestionStepDetail() {
  const target = $("ingestion-step-detail");
  const run = (state.ingestion.payload?.recent_runs || []).find((item) => String(item.run_id) === state.ingestion.selectedRunId);
  const step = (run?.steps || []).find((item) => item.step_key === state.ingestion.selectedStepKey);
  if (!run || !step) {
    target.className = "ingestion-step-detail empty-state";
    target.innerHTML = run && !(run.steps || []).length
      ? "This historical run predates detailed step tracking. New and re-ingested documents record every step."
      : "Select a run and then a step to inspect its details.";
    return;
  }
  const details = step.detail_json && typeof step.detail_json === "object" ? step.detail_json : {};
  target.className = "ingestion-step-detail";
  target.innerHTML = `
    <div class="section-heading"><div><h4>${escapeHtml(step.label)}</h4><p class="muted">${escapeHtml(run.source_filename)}</p></div>${ingestionStatusBadge(step.status)}</div>
    <dl class="detail-grid">
      <dt>Started</dt><dd>${renderIngestionDetailValue(step.started_at)}</dd>
      <dt>Completed</dt><dd>${renderIngestionDetailValue(step.completed_at)}</dd>
      <dt>Duration</dt><dd>${formatIngestionDuration(step.duration_ms)}</dd>
      ${step.error ? `<dt>Error</dt><dd class="error-text">${escapeHtml(step.error)}</dd>` : ""}
      ${Object.entries(details)
        .map(([key, value]) => `<dt>${escapeHtml(humanizeDetailKey(key))}</dt><dd>${renderIngestionDetailValue(value)}</dd>`)
        .join("")}
    </dl>
    <details class="ingestion-structured-output"><summary>View structured step output</summary><pre>${escapeHtml(JSON.stringify(details, null, 2))}</pre></details>`;
}

function renderIngestionExplorerResults(rows) {
  const target = $("ingestion-explorer-results");
  if (!rows.length) {
    target.innerHTML = '<div class="empty-state">No matching generated components were found.</div>';
    return;
  }
  target.innerHTML = `<div class="ingestion-explorer-results">${rows.map((row) => `
    <article class="ingestion-result-card">
      <div class="result-card-heading"><strong>${escapeHtml(row.component)}</strong><span>${escapeHtml(row.source_filename || "")}</span></div>
      <div class="result-card-meta">${escapeHtml(row.corpus_id || "")} · page ${escapeHtml(row.page_from ?? "document-level")} · ${escapeHtml(row.document_id || "")}</div>
      <pre>${escapeHtml(row.preview || "No preview available")}</pre>
    </article>`).join("")}</div>`;
}

async function searchIngestionExplorer() {
  const query = $("ingestion-explorer-query").value.trim();
  if (!query) return;
  const status = $("ingestion-explorer-status");
  status.textContent = "Searching persisted ingestion output...";
  try {
    const rows = await apiJson(`/debug/ingestion-search?q=${encodeURIComponent(query)}&limit=100`);
    status.textContent = `${rows.length} matching component${rows.length === 1 ? "" : "s"}.`;
    renderIngestionExplorerResults(rows);
  } catch (error) {
    status.innerHTML = `<span class="error-text">Search failed: ${escapeHtml(error.message)}</span>`;
  }
}

function renderIngestionRuns(rows) {
  if (!rows.length) return '<div class="empty-state">No ingestion runs match the current filters.</div>';
  const table = `
    <table class="ingestion-runs-table">
      <thead><tr><th>Updated</th><th>Status</th><th>File</th><th>Document</th><th>Pages</th><th>Chunks</th><th>Steps</th><th></th></tr></thead>
      <tbody>${rows
        .map((row) => {
          const selected = String(row.run_id) === state.ingestion.selectedRunId;
          const completedSteps = (row.steps || []).filter((step) => step.status === "completed").length;
          return `<tr class="${selected ? "selected-row" : ""}">
            <td data-label="Updated">${escapeHtml(row.updated_at)}</td>
            <td data-label="Status">${ingestionStatusBadge(row.status)}</td>
            <td data-label="File"><strong>${escapeHtml(row.source_filename)}</strong></td>
            <td data-label="Document">${ingestionStatusBadge(row.ingest_status)}</td>
            <td data-label="Pages">${escapeHtml(row.page_count ?? "")}</td>
            <td data-label="Chunks">${escapeHtml(row.chunk_count ?? 0)}</td>
            <td data-label="Steps">${row.step_count ? `${completedSteps}/${row.step_count}` : "Historical"}</td>
            <td class="ingestion-run-actions"><button class="secondary-button" type="button" data-ingestion-run="${escapeHtml(row.run_id)}">${selected ? "Selected" : "View steps"}</button>${String(row.status).toLowerCase() === "failed" && Number(row.page_count || 0) > 0 ? '<button class="secondary-button" type="button" data-replay-ingestion-run="${escapeHtml(row.run_id)}">Replay retained parse</button>' : ""}</td>
          </tr>`;
        })
        .join("")}</tbody>
    </table>`;
  const selectedRun = rows.find((row) => String(row.run_id) === state.ingestion.selectedRunId)
    || (state.ingestion.payload?.recent_runs || []).find((row) => String(row.run_id) === state.ingestion.selectedRunId);
  if (!selectedRun) return table;
  const steps = selectedRun.steps || [];
  const stepNavigation = steps.length
    ? `<div class="ingestion-step-track" role="list" aria-label="Ingestion steps">${steps
        .map((step) => `<button type="button" role="listitem" class="ingestion-step ${escapeHtml(step.status)} ${step.step_key === state.ingestion.selectedStepKey ? "active" : ""}" data-ingestion-step="${escapeHtml(step.step_key)}"><span class="step-marker" aria-hidden="true"></span><span>${escapeHtml(step.label)}</span><small>${escapeHtml(step.status)}</small></button>`)
        .join("")}</div>`
    : '<div class="empty-state">Detailed steps were not recorded for this historical run.</div>';
  return `${table}${stepNavigation}`;
}

function updateIngestionDocumentFilter(documents) {
  const selected = $("ingestion-filter-document").value;
  $("ingestion-filter-document").innerHTML = `<option value="">All documents</option>${documents
    .map((row) => `<option value="${escapeHtml(row.document_id)}">${escapeHtml(row.source_filename)} · ${escapeHtml(row.ingest_status)}</option>`)
    .join("")}`;
  if (documents.some((row) => String(row.document_id) === selected)) $("ingestion-filter-document").value = selected;
}

function updateIngestionSelectionActions() {
  const count = state.ingestion.selectedDocumentIds.size;
  const ingestButton = $("ingestion-ingest-selected");
  ingestButton.disabled = count === 0;
  ingestButton.textContent = count ? `Ingest selected (${count})` : "Ingest selected";
  const visibleIds = filteredIngestionDocuments().map((row) => String(row.document_id));
  const allVisibleSelected = visibleIds.length > 0 && visibleIds.every((id) => state.ingestion.selectedDocumentIds.has(id));
  $("ingestion-select-visible").textContent = allVisibleSelected ? "Clear visible" : "Select visible";
}

function bindIngestionInteractions() {
  document.querySelectorAll("[data-ingestion-document]").forEach((checkbox) => {
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) state.ingestion.selectedDocumentIds.add(checkbox.dataset.ingestionDocument);
      else state.ingestion.selectedDocumentIds.delete(checkbox.dataset.ingestionDocument);
      updateIngestionSelectionActions();
    });
  });
  document.querySelectorAll("[data-ingestion-run]").forEach((button) => {
    button.addEventListener("click", () => {
      state.ingestion.selectedRunId = button.dataset.ingestionRun;
      state.ingestion.followProgress = true;
      const run = (state.ingestion.payload?.recent_runs || []).find((item) => String(item.run_id) === state.ingestion.selectedRunId);
      const steps = run?.steps || [];
      state.ingestion.selectedStepKey = (steps.find((step) => step.status === "running" || step.status === "failed") || steps[0])?.step_key || null;
      renderIngestion();
    });
  });
  document.querySelectorAll("[data-replay-ingestion-run]").forEach((button) => {
    button.addEventListener("click", async () => {
      const runId = button.dataset.replayIngestionRun;
      button.disabled = true;
      button.textContent = "Queueing replay...";
      try {
        const result = await apiFetch(`/debug/ingestion/${encodeURIComponent(runId)}/replay-retained-artifact`, { method: "POST" });
        const payload = await result.json();
        if (!result.ok) throw new Error(payload.detail || "Replay could not be queued.");
        state.ingestion.selectedRunId = String(payload.run_id);
        state.ingestion.selectedStepKey = null;
        state.ingestion.followProgress = true;
        $("ingestion-action-status").innerHTML = `<span class="success-text">Retained parse replay queued as ${escapeHtml(payload.run_id)}. The original failed run remains preserved.</span>`;
        await loadIngestionStatus();
        watchIngestionRun(String(payload.run_id));
        scheduleIngestionPoll();
      } catch (error) {
        button.disabled = false;
        button.textContent = "Replay retained parse";
        $("ingestion-action-status").innerHTML = `<span class="error-text">Replay failed: ${escapeHtml(error.message)}</span>`;
      }
    });
  });
  document.querySelectorAll("[data-ingestion-graph]").forEach((button) => {
    button.addEventListener("click", () => loadIngestionGraph(button.dataset.ingestionGraph));
  });
  document.querySelectorAll("[data-ingestion-step]").forEach((button) => {
    button.addEventListener("click", () => {
      state.ingestion.selectedStepKey = button.dataset.ingestionStep;
      state.ingestion.followProgress = false;
      renderIngestion();
    });
  });
  const searchButton = $("ingestion-explorer-search");
  if (searchButton && !searchButton.dataset.bound) {
    searchButton.dataset.bound = "true";
    searchButton.addEventListener("click", () => searchIngestionExplorer());
    $("ingestion-explorer-query")?.addEventListener("keydown", (event) => {
      if (event.key === "Enter") searchIngestionExplorer();
    });
  }
}

function renderIngestion() {
  const documents = filteredIngestionDocuments();
  const runs = filteredIngestionRuns();
  $("ingestion-documents").innerHTML = renderIngestionDocuments(documents);
  $("ingestion-runs").innerHTML = renderIngestionRuns(runs);
  bindIngestionInteractions();
  updateIngestionSelectionActions();
  renderIngestionStepDetail();
}

async function uploadIngestionDocuments() {
  const files = Array.from($("ingestion-files").files || []);
  if (!files.length) {
    $("ingestion-action-status").innerHTML = '<span class="error-text">Choose at least one PDF document.</span>';
    return;
  }
  const button = $("ingestion-upload");
  button.disabled = true;
  $("ingestion-action-status").textContent = `Uploading ${files.length} document${files.length === 1 ? "" : "s"}...`;
  try {
    const form = new FormData();
    files.forEach((file) => form.append("files", file));
    form.append("corpus_id", selectedCorpusId());
    form.append("target_intent", "new_document_upload");
    const response = await apiFetch("/documents/upload", { method: "POST", body: form });
    const payload = await response.json();
    const uploaded = payload.uploaded || [];
    uploaded.forEach((item) => state.ingestion.selectedDocumentIds.add(String(item.document_id)));
    const duplicates = uploaded.filter((item) => item.duplicate).length;
    $("ingestion-action-status").innerHTML = `<span class="success-text">Added ${uploaded.length} document${uploaded.length === 1 ? "" : "s"}${duplicates ? ` (${duplicates} already uploaded)` : ""}. They are selected below; click Ingest selected to process them.</span>`;
    $("ingestion-files").value = "";
    await loadIngestionStatus();
  } catch (error) {
    $("ingestion-action-status").innerHTML = `<span class="error-text">Upload failed: ${escapeHtml(error.message)}</span>`;
  } finally {
    button.disabled = false;
  }
}

async function ingestSelectedDocuments() {
  const documentIds = [...state.ingestion.selectedDocumentIds];
  if (!documentIds.length) return;
  const button = $("ingestion-ingest-selected");
  button.disabled = true;
  const failures = [];
  let queuedRunIds = [];
  $("ingestion-action-status").textContent = `Queueing ${documentIds.length} document${documentIds.length === 1 ? "" : "s"}...`;
  try {
    const result = await localPostJson("/local/ingestion-runs/run", {
      document_ids: documentIds,
      target_intent: "existing_document_reingest",
    });
    queuedRunIds = (result.queued || []).map((item) => item.run_id).filter(Boolean).map(String);
    (result.failures || []).forEach((item) => failures.push(`${item.document_id}: ${item.error}`));
  } catch (error) { failures.push(error.message); }
  state.ingestion.selectedDocumentIds.clear();
  if (queuedRunIds.length) {
    state.ingestion.selectedRunId = queuedRunIds[queuedRunIds.length - 1];
    state.ingestion.selectedStepKey = null;
    state.ingestion.followProgress = true;
  }
  $("ingestion-action-status").innerHTML = failures.length
    ? `<span class="error-text">Queued ${documentIds.length - failures.length}; ${failures.length} failed.</span><ul class="detail-list">${failures.map((failure) => `<li>${escapeHtml(failure)}</li>`).join("")}</ul>`
    : `<span class="success-text">Queued ${documentIds.length} document${documentIds.length === 1 ? "" : "s"} for ingestion.</span>`;
  queuedRunIds.forEach((runId) => watchIngestionRun(runId));
  scheduleIngestionPoll();
}

async function loadIngestionStatus() {
  const payload = await apiJson(`/debug/ingestion-status?limit=200&corpus_id=${encodeURIComponent(selectedCorpusId())}`);
  state.ingestion.payload = payload;
  const docRows = payload.document_status || [];
  const runRows = payload.run_status || [];
  const queues = payload.queues || {};
  $("ingestion-summary").className = "metrics";
  $("ingestion-summary").innerHTML = [
    ["Indexed Docs", statusCount(docRows, "indexed")],
    ["Uploaded Docs", statusCount(docRows, "uploaded")],
    ["Queued Runs", statusCount(runRows, "queued")],
    ["Running Runs", statusCount(runRows, "running")],
    ["Completed Runs", statusCount(runRows, "completed")],
    ["Failed Runs", statusCount(runRows, "failed")],
    ["Ingest Queue", queues.ingest_jobs ?? 0],
    ["Embed Queue", queues.embed_jobs ?? 0],
  ]
    .map(([label, value]) => `<div class="metric"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`)
    .join("");
  updateIngestionDocumentFilter(payload.recent_documents || []);
  if (state.ingestion.followProgress && state.ingestion.selectedRunId) {
    const selectedRun = (payload.recent_runs || []).find((run) => String(run.run_id) === state.ingestion.selectedRunId);
    const steps = selectedRun?.steps || [];
    const liveStep = steps.find((step) => step.status === "running" || step.status === "failed")
      || [...steps].reverse().find((step) => step.status === "completed");
    if (liveStep) state.ingestion.selectedStepKey = liveStep.step_key;
    if (selectedRun && !["queued", "running"].includes(selectedRun.status)) state.ingestion.followProgress = false;
  }
  renderIngestion();
  (payload.recent_runs || [])
    .filter((run) => ["queued", "running"].includes(String(run.status).toLowerCase()))
    .forEach((run) => watchIngestionRun(String(run.run_id)));
}

function applyIngestionSnapshot(snapshot) {
  const payload = (state.ingestion.payload ||= { recent_runs: [], recent_documents: [] });
  const runs = (payload.recent_runs ||= []);
  const runIndex = runs.findIndex((run) => String(run.run_id) === String(snapshot.run_id));
  if (runIndex >= 0) runs[runIndex] = { ...runs[runIndex], ...snapshot };
  else runs.unshift(snapshot);

  const documentRow = (payload.recent_documents || []).find(
    (document) => String(document.document_id) === String(snapshot.document_id),
  );
  if (documentRow) {
    const runStatus = String(snapshot.status || "").toLowerCase();
    // A document can retain a historical failure while a newer recovery run
    // is queued/running.  The live run is authoritative until it reaches a
    // terminal state; otherwise the document table misleadingly shows FAIL.
    documentRow.ingest_status = ["queued", "running"].includes(runStatus)
      ? runStatus
      : snapshot.ingest_status;
    documentRow.updated_at = snapshot.updated_at;
  }
  if (state.ingestion.followProgress && String(snapshot.run_id) === state.ingestion.selectedRunId) {
    const steps = snapshot.steps || [];
    const liveStep = steps.find((step) => step.status === "running" || step.status === "failed")
      || [...steps].reverse().find((step) => step.status === "completed");
    if (liveStep) state.ingestion.selectedStepKey = liveStep.step_key;
    if (!["queued", "running"].includes(String(snapshot.status).toLowerCase())) state.ingestion.followProgress = false;
  }
  renderIngestion();
}

function watchIngestionRun(runId) {
  const streamKey = `ingestion:${runId}`;
  if (state.realtimeStreams[streamKey]?.runId === runId) return;
  closeRunEventStream(streamKey);
  let consecutiveErrors = 0;
  const source = new EventSource(`/local/ingestion-runs/${encodeURIComponent(runId)}/subscribe`);
  state.realtimeStreams[streamKey] = { source, runId };

  const applySnapshot = (message) => {
    consecutiveErrors = 0;
    const snapshot = JSON.parse(message.data);
    applyIngestionSnapshot(snapshot);
    if (["completed", "succeeded", "failed", "cancelled", "canceled", "stopped"].includes(String(snapshot.status).toLowerCase())) {
      closeRunEventStream(streamKey);
      scheduleIngestionPoll();
    }
  };
  source.addEventListener("snapshot", applySnapshot);
  source.addEventListener("ingestion-update", applySnapshot);
  source.onerror = () => {
    consecutiveErrors += 1;
    if (source.readyState === EventSource.CLOSED || consecutiveErrors >= 3) {
      closeRunEventStream(streamKey);
      scheduleIngestionPoll(INGESTION_FALLBACK_POLL_MS);
    }
  };
}

function scheduleIngestionPoll(delay = INGESTION_DISCOVERY_POLL_MS) {
  if (state.ingestionTimer) clearTimeout(state.ingestionTimer);
  state.ingestionTimer = setTimeout(() => maybePollIngestion(), delay);
}

async function maybePollIngestion() {
  if (state.ingestionTimer) clearTimeout(state.ingestionTimer);
  state.ingestionTimer = null;
  const active = document.querySelector(".tab.active")?.dataset.tab === "ingestion";
  if (!active) return;
  try {
    await loadIngestionStatus();
  } catch (error) {
    $("ingestion-summary").className = "metrics empty-state";
    $("ingestion-summary").innerHTML = `<div class="error-box">${escapeHtml(error.message)}</div>`;
  } finally {
    scheduleIngestionPoll();
  }
}

async function loadOnsiteAgentEval() {
  // The onsite evaluation panel is optional in the unified Workbench UI.
  // Keep its legacy loader inert when that panel is not rendered; otherwise
  // a missing limit input aborts evaluation-page initialization for every
  // other live view.
  if (!$("onsite-agent-eval")) return;
  const payload = await localJson("/local/onsite-agent-eval");
  const cases = payload.cases || [];
  const report = payload.latest_report;
  const active = payload.active_job;
  const status = $("onsite-agent-eval-status");
  const limit = $("onsite-agent-eval-limit");
  limit.max = String(cases.length || 1);
  if (Number(limit.value) > cases.length) limit.value = String(cases.length || 1);
  const summary = report?.summary || {};
  const records = new Map((report?.records || []).map((row) => [row.case_id, row]));
  const observedCells = (report?.records || []).flatMap((row) => Object.values(row.backends || {}));
  const observedCounts = Object.fromEntries(["pass", "fail", "error"].map((kind) => [kind, observedCells.filter((cell) => cell.status === kind).length]));
  if (active) {
    status.textContent = `Running · ${active.completed_cells}/${active.total_cells} cells`;
    status.className = "status-pill running";
  } else if (report?.status === "completed") {
    status.textContent = `Passed · ${summary.passed}/${summary.total}`;
    status.className = "status-pill pass";
  } else if (report?.status === "failed") {
    status.textContent = `Failed · ${summary.passed}/${summary.total} passed`;
    status.className = "status-pill fail";
  } else {
    status.textContent = "Not run";
    status.className = "status-pill idle";
  }
  $("run-onsite-agent-eval").disabled = Boolean(active) || !cases.length;
  $("onsite-agent-eval-summary").className = "matrix-summary";
  $("onsite-agent-eval-summary").innerHTML = `
    <article class="matrix-stat"><span>Source-backed questions</span><strong>${cases.length}</strong><small>${escapeHtml(payload.manifest?.corpus || "")}</small></article>
    <article class="matrix-stat"><span>Completed cells</span><strong>${active?.completed_cells ?? (report?.records?.length || 0) * 2}</strong><small>of ${active?.total_cells ?? summary.total ?? cases.length * 2} selected backend cells</small></article>
    <article class="matrix-stat"><span>Passed</span><strong>${report ? observedCounts.pass : "—"}</strong><small>${report?.status === "running" ? "Provisional; terminal reconciliation pending" : escapeHtml(report?.run_id || "No run yet")}</small></article>
    <article class="matrix-stat"><span>Failed / errored</span><strong>${report ? `${observedCounts.fail} / ${observedCounts.error}` : "—"}</strong><small>Distinct answer failures and stream errors</small></article>`;
  $("onsite-agent-eval-table").innerHTML = `<table class="matrix-grid agent-matrix-grid"><thead><tr><th>#</th><th>Area</th><th>Question / source</th><th>LangGraph</th><th>LlamaIndex</th></tr></thead><tbody>${cases.map((item, index) => {
    const record = records.get(item.case_id);
    const cell = (backend) => {
      const value = record?.backends?.[backend]?.status || (active && index < active.limit ? "pending" : "not run");
      return `<span class="status-pill ${value === "pass" ? "pass" : value === "fail" || value === "error" ? "fail" : "idle"}">${escapeHtml(value)}</span>`;
    };
    return `<tr class="clickable" data-onsite-case="${escapeHtml(item.case_id)}"><td>${index + 1}</td><td>${escapeHtml(item.category || "onsite")}</td><td class="matrix-text-cell"><strong>${escapeHtml(item.question)}</strong><small>${escapeHtml(item.source_filename || "")} · p. ${escapeHtml(item.page || "?")}</small></td><td>${cell("langgraph_agent")}</td><td>${cell("llamaindex_agent")}</td></tr>`;
  }).join("")}</tbody></table>`;
  document.querySelectorAll("[data-onsite-case]").forEach((node) => node.addEventListener("click", () => {
    const item = cases.find((candidate) => candidate.case_id === node.dataset.onsiteCase);
    const record = records.get(item.case_id);
    $("onsite-agent-eval-detail").innerHTML = `<section class="panel"><h3>${escapeHtml(item.question)}</h3><p class="muted">Source: ${escapeHtml(item.source_filename)} · p. ${escapeHtml(item.page)} · chunk ${escapeHtml(item.source_chunk_id)}</p><p><strong>Expected:</strong> ${escapeHtml(item.expected_answer || "See source-backed facets")}</p>${["langgraph_agent", "llamaindex_agent"].map((backend) => {
      const result = record?.backends?.[backend];
      return `<h4>${escapeHtml(backend)} · ${escapeHtml(result?.status || "not run")}</h4><p>${escapeHtml(result?.answer || result?.error || "No answer yet")}</p><small>${escapeHtml(result?.checks ? Object.entries(result.checks).map(([key, passed]) => `${key}: ${passed ? "pass" : "fail"}`).join(" · ") : "")}</small>`;
    }).join("")}</section>`;
  }));
  if (active) setTimeout(() => loadOnsiteAgentEval().catch(console.error), MATRIX_JOB_POLL_MS);
}

async function runOnsiteAgentEval() {
  const button = $("run-onsite-agent-eval");
  if (!button) return;
  button.disabled = true;
  try {
    await localPostJson("/local/onsite-agent-eval/run", { limit: Number($("onsite-agent-eval-limit").value) });
    await loadOnsiteAgentEval();
  } catch (error) {
    $("onsite-agent-eval-status").textContent = error.message;
    $("onsite-agent-eval-status").className = "status-pill fail";
    button.disabled = false;
  }
}

function setupEvaluationWorkspace() {
  const workspace = $("evaluation");
  const agentLab = $("agent-lab");
  const workbench = $("agent-chat");
  const diagnostics = workbench?.querySelector(".agent-diagnostics-column");
  if (!workspace || !agentLab || !workbench || !diagnostics || agentLab.parentElement === diagnostics) return;
  const questionMatrix = $("question-matrix-workspace");
  const onsiteAgentEval = $("onsite-agent-eval");
  const verificationLedger = $("verification-ledger");
  // The Workbench is now the single home for interactive agent runs. Keep the
  // legacy diagnostic nodes in the DOM for compatibility with saved links and
  // event handlers, but do not render a second copy of the same run state.
  agentLab.hidden = true;
  if (verificationLedger) verificationLedger.hidden = true;
  if (questionMatrix) {
    if (onsiteAgentEval) workspace.insertBefore(onsiteAgentEval, questionMatrix);
  }
  // Single-question controller diagnostics belong with the live Workbench.
  // Evaluation remains reserved for corpus-scoped pipeline quality evidence.
}

function setupTabs() {
  const requestedTab = new URLSearchParams(window.location.search).get("tab");
  const initialTab = ["overview", "evaluation", "agent-chat", "pipeline", "search", "ingestion", "history"].includes(requestedTab)
    ? requestedTab
    : "overview";
  document.querySelectorAll(".tab").forEach((item) => item.classList.toggle("active", item.dataset.tab === initialTab));
  document.querySelectorAll(".tab-panel").forEach((item) => item.classList.toggle("active", item.id === initialTab));
  document.body.classList.toggle("agent-workbench-fullscreen", initialTab === "agent-chat");
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((item) => item.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((item) => item.classList.remove("active"));
      tab.classList.add("active");
      $(tab.dataset.tab).classList.add("active");
      document.body.classList.toggle("agent-workbench-fullscreen", tab.dataset.tab === "agent-chat");
      if (tab.dataset.tab !== "overview") stopOverviewPolling();
      if (tab.dataset.tab !== "evaluation") stopEvaluationRealtimeWatchers();
      if (tab.dataset.tab === "evaluation") {
        loadPipelineComponentSuite({ showActivity: true, label: "Loading component suite…" }).catch(console.error);
        loadAgentMatrix().catch(console.error);
        if (tab.dataset.scrollTarget) {
          requestAnimationFrame(() => $(tab.dataset.scrollTarget)?.scrollIntoView({ behavior: "smooth", block: "start" }));
        }
      }
      if (tab.dataset.tab === "agent-chat") loadAgentChatJob().catch(console.error);
      if (tab.dataset.tab === "pipeline") loadHaystackPipeline().catch(console.error);
      if (tab.dataset.tab === "ingestion") maybePollIngestion();
      if (tab.dataset.tab === "history") loadHistory();
      if (tab.dataset.tab === "overview") startOverviewPolling();
    });
  });
  document.querySelectorAll("[data-open-workbench]").forEach((button) => {
    button.addEventListener("click", () => document.querySelector('.tab[data-tab="agent-chat"]')?.click());
  });
}

let overviewTimer = null;
let routingMonitorTimer = null;
let routingMonitorRefreshInFlight = false;
let connectionStatusTimer = null;
let connectionStartedAt = performance.now();
let connectionStatusMode = "idle";
let overviewModelEvents = [];

function routingPlacement(event) {
  const routing = event?.routing && typeof event.routing === "object" ? event.routing : {};
  const placement = routing.placement && typeof routing.placement === "object" ? routing.placement : {};
  const node = routing.node_id || routing.node || routing.worker_id || "unassigned";
  const mode = placement.mode || routing.mode || "placement pending";
  const backend = placement.backend || routing.backend || "—";
  const gpuIds = placement.gpu_ids || routing.gpu_ids || [];
  const gpus = Array.isArray(gpuIds) ? gpuIds.join(", ") : String(gpuIds || "—");
  return { node, mode, backend, gpus };
}

function renderRoutingEvent(event) {
  const placement = routingPlacement(event);
  const status = String(event?.status || "unknown").toLowerCase();
  const statusClass = status === "ok" ? "pass" : status === "error" ? "fail" : "running";
  const when = event?.ts ? new Date(event.ts).toLocaleTimeString() : "—";
  const duration = event?.duration_ms != null ? `${Number(event.duration_ms).toFixed(0)} ms` : "—";
  return `<article class="routing-event-card ${statusClass}">
    <div class="routing-event-top"><strong>${escapeHtml(event?.model || "Model")}</strong><span class="status-pill ${statusClass}">${escapeHtml(status)}</span></div>
    <div class="routing-event-meta"><span>${escapeHtml(event?.operation || "inference")} · ${escapeHtml(event?.purpose || "unspecified")}</span><time>${escapeHtml(when)}</time></div>
    <dl class="routing-event-fields">
      <div><dt>Node</dt><dd>${escapeHtml(String(placement.node))}</dd></div>
      <div><dt>GPU</dt><dd>${escapeHtml(placement.gpus)}</dd></div>
      <div><dt>Placement</dt><dd>${escapeHtml(String(placement.mode))}</dd></div>
      <div><dt>Backend</dt><dd>${escapeHtml(String(placement.backend))}</dd></div>
      <div><dt>Latency</dt><dd>${escapeHtml(duration)}</dd></div>
      <div><dt>Transport</dt><dd>${escapeHtml(event?.transport || "—")}</dd></div>
    </dl>
    ${event?.error ? `<p class="routing-event-error">${escapeHtml(event.error)}</p>` : ""}
  </article>`;
}

async function refreshInferenceRouting() {
  if (routingMonitorRefreshInFlight) return;
  routingMonitorRefreshInFlight = true;
  try {
    const payload = await localJson("/local/inference-routing?limit=40");
    const events = Array.isArray(payload?.events) ? payload.events : [];
    document.querySelectorAll(".routing-monitor-feed").forEach((feed) => {
      feed.innerHTML = events.length
        ? events.map(renderRoutingEvent).join("")
        : `<div class="empty-state">Waiting for routed model traffic…</div>`;
    });
    document.querySelectorAll(".live-monitor-status").forEach((status) => {
      status.className = "live-monitor-status live";
      status.innerHTML = `<span class="activity-dot"></span>${events.length ? `Live · ${events.length} recent calls` : "Live · waiting for calls"}`;
    });
  } catch (error) {
    document.querySelectorAll(".live-monitor-status").forEach((status) => {
      status.className = "live-monitor-status unavailable";
      status.innerHTML = `<span class="activity-dot"></span>Unavailable · ${escapeHtml(error.message || "request failed")}`;
    });
  } finally {
    routingMonitorRefreshInFlight = false;
  }
}

function startRoutingMonitor() {
  refreshInferenceRouting().catch(console.error);
  if (!routingMonitorTimer) routingMonitorTimer = setInterval(() => refreshInferenceRouting().catch(console.error), INFERENCE_ROUTING_POLL_MS);
}
function overviewStatus(value) {
  const status = String(value || "unknown").toLowerCase();
  const mode = ["completed", "complete", "succeeded"].includes(status) ? "pass"
    : ["failed", "error", "cancelled", "canceled", "stopped"].includes(status) ? "fail"
    : isActiveJobStatus(status) ? "running" : "idle";
  return `<span class="status-pill ${mode}">${escapeHtml(status)}</span>`;
}
function overviewJobStatus(job) {
  return String(job?.status || "").toLowerCase();
}
function captureScrollState(root) {
  if (!root) return new Map();
  const nodes = [root, ...root.querySelectorAll("[data-scroll-key]")];
  const state = new Map();
  nodes.forEach((node) => {
    const key = node.dataset?.scrollKey || node.id;
    if (!key || (node.scrollHeight <= node.clientHeight && node.scrollWidth <= node.clientWidth)) return;
    state.set(key, { top: node.scrollTop, left: node.scrollLeft });
  });
  return state;
}
function restoreScrollState(root, state) {
  if (!root || !state?.size) return;
  const nodes = [root, ...root.querySelectorAll("[data-scroll-key]")];
  nodes.forEach((node) => {
    const key = node.dataset?.scrollKey || node.id;
    const saved = key ? state.get(key) : null;
    if (!saved) return;
    node.scrollTop = saved.top;
    node.scrollLeft = saved.left;
  });
}
let overviewRefreshInFlight = false;

function overviewTraceEventName(event = {}) {
  return String(event.event || event.source_event || "event");
}

function overviewTraceQuery(event = {}) {
  const input = event.input;
  if (typeof input === "string" && input.trim()) return input;
  if (input && typeof input === "object" && typeof input.query === "string") return input.query;
  return event.query || "";
}

function overviewTraceSummary(event = {}) {
  const name = overviewTraceEventName(event);
  if (name === "pre_search_decision") return event.rationale || event.decision || "pre-search decision recorded";
  if (name === "tool_call_started") return overviewTraceQuery(event) || "retrieval tool started";
  if (name === "tool_call_completed") return event.status === "error" ? (event.error || "retrieval tool failed") : `${event.citation_count || event.result_count || 0} result(s) returned`;
  if (name === "plan_completed") return "retrieval plan created";
  if (name === "hop_started") return `${event.strategy || "retrieval"}${event.hop_id ? ` · ${event.hop_id}` : ""}`;
  if (name === "hop_completed") return `${event.result_count || 0} passage(s) · ${event.sufficient === true ? "sufficient" : "needs review"}`;
  if (name === "claim_verified") return "candidate evidence verified";
  if (name === "retrieval_completed") return "retrieval finished";
  if (name === "react_followup_required") return event.reason || "follow-up retrieval selected";
  if (name === "react_finish_selected") return event.rationale || "agent selected finalization";
  if (name === "answer_completed") return "answer assembled from retained evidence";
  if (name === "controller_case_scored") return event.evaluation_passed ? "retrieval evidence passed" : (event.failure_category || "retrieval evidence failed");
  if (name === "answer_scored") return event.answer_passed ? "answer and citations passed" : (Array.isArray(event.failure_reasons) ? event.failure_reasons.join(" · ") : "answer/citation checks failed");
  if (name === "case_completed") return event.answer_passed ? "question passed" : (Array.isArray(event.failure_reasons) ? event.failure_reasons.join(" · ") : "question completed with failures");
  if (name === "run_failed") return event.error || "run failed";
  if (name === "run_completed") return "question run completed";
  if (name === "dataset_started") return `${event.question_count || "?"} questions loaded`;
  if (name === "dataset_completed") return `dataset completed (${event.returncode === 0 ? "ok" : `exit ${event.returncode}`})`;
  return event.reason || event.rationale || event.message || "agent event recorded";
}

function renderOverviewAgentTrace(job) {
  const progress = $("overview-agent-progress");
  const history = $("overview-agent-history");
  const badge = $("overview-agent-run-badge");
  if (!progress || !history || !badge) return;
  if (!job || !job.id) {
    badge.className = "status-pill idle";
    badge.textContent = "No run loaded";
    progress.innerHTML = '<div class="empty-state">No evaluation run is available for this corpus.</div>';
    history.innerHTML = '<div class="empty-state">Previous question history will appear here.</div>';
    return;
  }
  const status = String(job.status || "unknown").toLowerCase();
  const active = isActiveJobStatus(status);
  const total = Number(job.total_questions || 0);
  const completed = Math.min(total || Number.MAX_SAFE_INTEGER, Math.max(0, Number(job.completed_questions || 0)));
  const currentQuestion = Number(job.current_question_number || 0);
  const percent = total ? Math.min(100, (completed / total) * 100) : 0;
  const events = Array.isArray(job.events) ? job.events : [];
  const currentEvents = currentQuestion ? events.filter((event) => Number(event.question_number || 0) === currentQuestion) : [];
  const currentEvent = currentEvents[currentEvents.length - 1] || {};
  const currentQuery = overviewTraceQuery(currentEvent) || job.current_query || "Waiting for the next question";
  const stage = job.current_stage_key || (job.response_mode === "answer_with_citations" ? "answer" : "retrieval");
  const mode = job.response_mode === "answer_with_citations" ? "answer + citations" : "retrieval diagnostic";
  badge.className = `status-pill ${active ? "running" : status === "failed" ? "fail" : "pass"}`;
  badge.textContent = active ? "Live" : status;
  progress.innerHTML = `
    <div class="overview-agent-summary">
      <div><span>Evaluation progress</span><strong>${completed}/${total || "?"} questions</strong><small>${escapeHtml(job.id)} · ${escapeHtml(mode)}${job.use_model_judge ? " · separate judge on" : ""}</small></div>
      <div class="overview-agent-current"><span>Now on</span><strong>${currentQuestion ? `Question ${currentQuestion}${total ? ` of ${total}` : ""}` : "Finalizing"}</strong><small>${escapeHtml(stage)} · ${escapeHtml(currentQuery)}</small></div>
    </div>
    <div class="overview-agent-progress-bar" role="progressbar" aria-label="Question evaluation progress" aria-valuemin="0" aria-valuemax="${total || 0}" aria-valuenow="${completed}"><i style="width:${percent.toFixed(2)}%"></i></div>
    <div class="overview-agent-meta"><span>Corpus: ${escapeHtml(job.corpus_id || "—")}</span><span>Dataset: ${escapeHtml(job.current_dataset || "baseline fixture / completed history")}</span><span>Last update: ${escapeHtml(job.updated_at || job.completed_at || "—")}</span></div>`;

  const groups = new Map();
  events.filter((event) => Number(event.question_number || 0) > 0).forEach((event) => {
    const number = Number(event.question_number);
    const item = groups.get(number) || { number, query: "", events: [] };
    item.events.push(event);
    item.query = item.query || overviewTraceQuery(event);
    groups.set(number, item);
  });
  const rows = [...groups.values()].sort((a, b) => a.number - b.number);
  if (!rows.length) {
    history.innerHTML = '<div class="empty-state">No question events have been recorded yet.</div>';
    return;
  }
  history.innerHTML = `<div class="overview-agent-history-header"><strong>Question history</strong><span>${rows.length} question${rows.length === 1 ? "" : "s"} with trace events</span></div><ol class="overview-agent-history-list">${rows.map((item) => {
    const last = item.events[item.events.length - 1] || {};
    const name = overviewTraceEventName(last);
    const passed = last.answer_passed === true;
    const failed = last.answer_passed === false || name === "run_failed";
    const tone = passed ? "success" : failed ? "warning" : item.number === currentQuestion ? "active" : "";
    const query = item.query || "Question text unavailable in event summary";
    const details = item.events.slice(-8).reverse().map((event) => `<li><span>${escapeHtml(agentEventLabel(overviewTraceEventName(event)))}</span><p>${escapeHtml(overviewTraceSummary(event))}</p></li>`).join("");
    return `<li class="overview-agent-history-item ${tone}"><div class="overview-agent-history-item-head"><strong>Q${item.number}</strong><span>${escapeHtml(name === "case_completed" ? (passed ? "passed" : "completed with failures") : agentEventLabel(name))}</span><small>${item.events.length} events</small></div><p class="overview-agent-question">${escapeHtml(query)}</p><details ${item.number === currentQuestion ? "open" : ""}><summary>Decision trace</summary><ol>${details}</ol></details></li>`;
  }).join("")}</ol>`;
}

async function refreshOverview() {
  if (overviewRefreshInFlight) return;
  overviewRefreshInFlight = true;
  try {
    await _refreshOverview();
  } finally {
    overviewRefreshInFlight = false;
  }
}

async function _refreshOverview() {
  const activity = $("overview-activity");
  const runs = $("overview-runs");
  const log = $("overview-log");
  if (!activity || !runs) return;
  const sources = await Promise.allSettled([
    localJson(corpusScopedPath("/local/question-matrix?summary=1")),
    localJson(corpusScopedPath("/local/agent-runs/current")),
    localJson(corpusScopedPath("/local/ingestion-runs")),
    localJson("/local/activity-log"),
  ]);
  const sourceState = (item) => item.status === "fulfilled"
    ? { payload: item.value, state: "ready", error: "" }
    : { payload: null, state: "unavailable", error: item.reason?.message || "request failed" };
  const [matrixSource, agentSource, ingestionSource, activityLogSource] = sources.map(sourceState);
  const matrix = matrixSource.payload;
  const agent = agentSource.payload;
  const ingestion = ingestionSource.payload;
  const activityLog = activityLogSource.payload;
  const overviewScroll = captureScrollState($("overview"));
  const liveMatrixJob = matrix?.active_job && String(matrix.active_job.id || "").trim()
    ? matrix.active_job
    : null;
  const traceJob = matrix?.trace_job && String(matrix.trace_job.id || "").trim()
    ? matrix.trace_job
    : (matrix?.latest_job && String(matrix.latest_job.id || "").trim() ? matrix.latest_job : liveMatrixJob);
  const items = [
    ["Ingestion / metadata", ingestion?.active_run || ingestion?.latest_run || ingestion?.active || null, "ingestion", ingestionSource],
    ["Full pipeline matrix", liveMatrixJob || (matrix?.job && String(matrix.job.id || "").trim() ? matrix.job : null), "question-matrix-workspace", matrixSource],
    ["Workbench controller trace", agent?.active_job || agent?.job || null, "agent-chat", agentSource],
  ];
  const outputFor = (job) => {
    if (!job) return "Waiting for a run…";
    const lines = [
      `run: ${job.id || job.run_id || "—"}`,
      `status: ${job.status || "unknown"}`,
      `stage: ${job.stage || job.current_stage || job.progress || "—"}`,
    ];
    if (job.source_filename) lines.push(`source: ${job.source_filename}`);
    if (job.failure_class) lines.push(`failure: ${job.failure_class}`);
    if (job.failure_reason) lines.push(`reason: ${job.failure_reason}`);
    if (job.updated_at) lines.push(`updated: ${job.updated_at}`);
    return lines.join("\n");
  };
  const detailFor = (job, source) => {
    if (source?.state === "unavailable") return `<div class="overview-unavailable"><strong>Unavailable</strong><span>${escapeHtml(source.error)}</span></div>`;
    if (!job) return `<div class="overview-idle">No active run</div>`;
    const progress = job.completed_questions != null && (job.limit != null || job.total_questions != null)
      ? `${job.completed_questions}/${job.limit ?? job.total_questions} questions`
      : null;
    const rows = [
      ["Run", job.id || job.run_id || "—"],
      ["Progress", progress],
      ["Stage", job.stage || job.current_stage || job.progress || job.status || "active"],
      ["Updated", job.updated_at || job.completed_at || null],
    ].filter(([, value]) => value);
    return `<dl class="overview-card-details">${rows.map(([key, value]) => `<div><dt>${escapeHtml(key)}</dt><dd>${escapeHtml(String(value))}</dd></div>`).join("")}</dl>`;
  };
  const activeJobs = items.filter(([, job, , source]) => source?.state === "ready" && isActiveJobStatus(overviewJobStatus(job)));
  const liveState = $("overview-live-state");
  if (liveState) {
    liveState.className = `overview-live-state ${activeJobs.length ? "running" : "idle"}`;
    liveState.innerHTML = activeJobs.length
      ? `<span class="overview-live-icon" aria-hidden="true"></span><strong>LIVE · ${activeJobs.length} RUN${activeJobs.length === 1 ? "" : "S"}</strong><span>${escapeHtml(activeJobs.map(([, job]) => job.id || job.run_id || "active").join(" · "))}</span>`
      : `<span class="overview-live-icon" aria-hidden="true"></span><strong>NO ACTIVE RUN</strong>`;
  }
  const runContext = $("overview-run-context");
  if (runContext) {
    const contextJob = liveMatrixJob || traceJob || (matrix?.job && String(matrix.job.id || matrix.job.run_id || "").trim() ? matrix.job : null);
    if (!contextJob) {
      runContext.className = "overview-run-context";
      runContext.innerHTML = "No question set is running.";
    } else {
      const status = String(contextJob.status || "unknown").toLowerCase();
      const diagnostic = String(contextJob.response_mode || "").toLowerCase() === "retrieval_only" || contextJob.use_model_judge === false;
      const commandDatasets = Array.isArray(contextJob.commands) ? contextJob.commands.map((item) => item?.dataset).filter(Boolean) : [];
      const setName = matrix?.question_set_id || contextJob.question_set_id || contextJob.dataset || matrix?.dataset || `question set · ${contextJob.dataset_count || commandDatasets.length || "?"} dataset${(contextJob.dataset_count || commandDatasets.length || 0) === 1 ? "" : "s"}`;
      const setVersion = matrix?.question_set_version || contextJob.question_set_version || `${contextJob.total_questions ?? contextJob.limit ?? "?"} loaded questions`;
      const progress = contextJob.completed_questions != null && (contextJob.total_questions != null || contextJob.limit != null)
        ? `${contextJob.completed_questions}/${contextJob.total_questions ?? contextJob.limit} questions`
        : "progress unavailable";
      const current = contextJob.current_case_id || contextJob.current_dataset || contextJob.current_stage_key || contextJob.stage || "waiting for first event";
      const mode = diagnostic ? "DIAGNOSTIC · retrieval-only" : `${contextJob.response_mode || "answer"}${contextJob.use_model_judge === false ? " · judge off" : " · evaluator on"}`;
      runContext.className = `overview-run-context ${isActiveJobStatus(status) ? "running" : ""}`;
      runContext.innerHTML = `<strong>${escapeHtml(status.toUpperCase())} · ${escapeHtml(mode)}</strong><span class="overview-run-context-line">Set: ${escapeHtml(String(setName))} · version: ${escapeHtml(String(setVersion))} · ${escapeHtml(progress)}</span><span class="overview-run-context-line">Run: ${escapeHtml(String(contextJob.id || contextJob.run_id || "—"))} · current: ${escapeHtml(String(current))}</span>`;
    }
  }
  renderOverviewAgentTrace(traceJob);
  activity.innerHTML = items.map(([label, job, target, source], index) => {
    const state = source?.state === "unavailable" ? "Unavailable" : job ? (job.stage || job.current_stage || job.status || "active") : "Idle";
    const stateClass = source?.state === "unavailable" ? "fail" : job ? overviewJobStatus(job) : "idle";
    const status = source?.state === "unavailable" ? `<span class="status-pill fail">unavailable</span>` : job ? overviewStatus(job.status || "running") : `<span class="status-pill idle">idle</span>`;
    return `<article class="metric-card overview-card ${stateClass === "running" || stateClass === "queued" ? "is-active" : ""}"><div class="overview-card-summary"><span class="muted">${escapeHtml(label)}</span><strong class="overview-card-state">${escapeHtml(state)}</strong><small>${status}</small><button type="button" class="overview-card-link" data-overview-target="${escapeHtml(target)}">Open workspace</button></div><div class="overview-card-output" data-scroll-key="overview-card-output-${index}">${detailFor(job, source)}</div></article>`;
  }).join("");
  activity.querySelectorAll("[data-overview-target]").forEach((button) => button.addEventListener("click", () => {
    const target = button.dataset.overviewTarget;
    document.querySelector('[data-tab="evaluation"]')?.click();
    document.querySelector(`[data-eval-view="${CSS.escape(target)}"]`)?.click();
  }));
  const improvementPanel = $("overview-improvement-loop");
  if (improvementPanel) {
    try {
      const improvement = await localJson("/local/improvement-loop");
      const records = improvement.records || [];
      const improvementScroll = captureScrollState(improvementPanel);
      improvementPanel.innerHTML = records.length ? records.map((record) => {
        const summary = record.summary || {};
        const clusters = Object.entries(summary.failure_classes || {}).map(([key, value]) => `${key}: ${value}`).join(" · ") || "no failures";
        const handoff = record.handoff || {};
        const codex = record.codex || {};
        const actions = Array.isArray(codex.options) ? codex.options : [];
        const selectedAction = (record.review || {}).selected_action || "";
        const actionButtons = actions.map((action) => `<div class="improvement-action-choice"><button type="button" class="improvement-action-button ${selectedAction === action.id ? "selected" : ""}" data-improvement-action="${escapeHtml(record.run_id || "")}" data-improvement-action-id="${escapeHtml(action.id)}">${escapeHtml(action.label)}</button><small>${escapeHtml(action.description || "")}</small></div>`).join("");
        const codexStatus = codex.status || (selectedAction ? "queued" : "not_requested");
        const codexResponse = codex.message || codex.response || (codex.error ? codex.error : codexStatus === "running" || codexStatus === "queued" ? "Codex is analyzing the evidence and generating the next action options…" : "Codex is preparing the first dynamic action menu…");
        const optionsMarkup = actionButtons || `<div class="improvement-options-pending">${escapeHtml(codexStatus === "unavailable" ? "Codex is unavailable; the durable handoff remains available." : "Codex is generating the next action options…")}</div>`;
        return `<article class="improvement-record"><div class="improvement-record-header"><div><strong>${escapeHtml(record.run_id || "unknown run")}</strong><small>${escapeHtml(record.dataset || "")}</small></div><span class="improvement-status">${escapeHtml(handoff.status || "pending_review")}</span></div><div class="improvement-summary"><div><span>Result</span><strong>${summary.passed_cases || 0} / ${summary.total_cases || 0} passed</strong></div><div><span>Failures</span><strong>${summary.failed_cases || 0}</strong></div></div><div class="improvement-clusters"><span>Failure clusters</span><strong>${escapeHtml(clusters)}</strong></div><div class="improvement-next"><span>Next step</span><p>${escapeHtml(handoff.next_action || handoff.recommended_next_step || "Codex will propose the next evidence-backed action.")}</p></div><div class="improvement-actions"><strong>Codex-generated next actions</strong>${optionsMarkup}</div><div class="improvement-action-status" data-improvement-status="${escapeHtml(record.run_id || "")}" role="status">${selectedAction ? `Codex: ${escapeHtml(selectedAction)}` : "Waiting for Codex to generate action options…"}</div><div class="improvement-codex-response"><div class="improvement-codex-response-header"><strong>Codex response</strong><span>${escapeHtml(codexStatus)}</span></div><pre data-scroll-key="improvement-response-${escapeHtml(record.run_id || "unknown")}">${escapeHtml(codexResponse)}</pre></div></article>`;
      }).join("") : "No improvement records yet.";
      restoreScrollState(improvementPanel, improvementScroll);
      const optionRecord = records.find((record) => {
        const codex = record.codex || {};
        return record.run_id && !(codex.options || []).length && !["queued", "running"].includes(codex.status) && !CODEX_ACTION_REQUESTS.has(record.run_id);
      });
      if (optionRecord) {
        CODEX_ACTION_REQUESTS.add(optionRecord.run_id);
        localPostJson("/local/improvement-loop/codex-options", { run_id: optionRecord.run_id }).then(() => refreshOverview()).catch((error) => console.error("Codex option generation failed", error));
      }
      improvementPanel.querySelectorAll("[data-improvement-action-id]").forEach((button) => button.addEventListener("click", async () => {
        const runId = button.dataset.improvementAction;
        const action = button.dataset.improvementActionId || "";
        const card = button.closest(".improvement-record");
        const status = card?.querySelector("[data-improvement-status]");
        improvementPanel.querySelectorAll(`[data-improvement-action="${CSS.escape(runId)}"]`).forEach((item) => item.classList.remove("selected"));
        button.classList.add("selected");
        if (status) status.textContent = "Sending selection to Codex…";
        card?.querySelectorAll(".improvement-action-button").forEach((item) => { item.disabled = true; });
        try {
          const saved = await localPostJson("/local/improvement-loop/review", { run_id: runId, status: "approved", selected_action: action });
          if (status) status.textContent = saved.codex_received ? `Codex turn queued: ${action}` : `Selection saved; Codex bridge unavailable`;
          await refreshOverview();
        } catch (error) {
          if (error.status === 409 || error.payload?.code === "stale_codex_option") {
            if (status) status.textContent = "That Codex menu was outdated; loading the current options…";
            try {
              await refreshOverview();
              const refreshedStatus = improvementPanel.querySelector(`[data-improvement-status="${CSS.escape(runId)}"]`);
              if (refreshedStatus) refreshedStatus.textContent = "Current Codex options loaded. Choose the next action.";
            } catch (refreshError) {
              if (status) status.textContent = `Menu refresh failed: ${refreshError.message}`;
              console.error(refreshError);
            }
          } else if (status) {
            status.textContent = `Send failed: ${error.message}`;
          }
          card?.querySelectorAll(".improvement-action-button").forEach((item) => { item.disabled = false; });
          console.error(error);
        }
      }));
    } catch (error) { improvementPanel.textContent = `Improvement loop unavailable: ${error.message}`; }
  }
  const activeRows = items.filter(([, job]) => job).map(([label, job]) => `<tr><td>${escapeHtml(label)}</td><td>${escapeHtml(job.id || job.run_id || "—")}</td><td>${overviewStatus(job.status || "running")}</td><td>${escapeHtml(job.stage || job.current_stage || job.progress || "—")}</td></tr>`);
  const runsScroll = captureScrollState(runs);
  runs.innerHTML = activeRows.length ? `<table><thead><tr><th>Workspace</th><th>Run</th><th>Status</th><th>Stage / progress</th></tr></thead><tbody>${activeRows.join("")}</tbody></table>` : `<div class="empty-state">No active processes.</div>`;
  restoreScrollState(runs, runsScroll);
  const events = (activityLog?.events || []).slice(0, 30);
  const logScroll = captureScrollState(log);
  log.innerHTML = events.length ? `<ol>${events.map((event) => {
    const activity = event.run_activity || {};
    const liveness = activity.active ? "active" : activity.reconciled ? "historical" : (activity.current_status || "inactive");
    return `<li><time>${escapeHtml(event.timestamp || event.created_at || "")}</time><strong>${escapeHtml(event.workflow || "run")}</strong><span>${escapeHtml(event.phase || "update")} · ${escapeHtml(liveness)}</span><small>${escapeHtml(event.run_id || "")}</small></li>`;
  }).join("")}</ol>` : `<div class="empty-state">No durable activity events yet.</div>`;
  restoreScrollState(log, logScroll);
  restoreScrollState($("overview"), overviewScroll);
  $("overview-updated").textContent = `Updated ${new Date().toLocaleTimeString()}`;
}

function parseOverviewStructuredValue(value) {
  if (value == null || value === "") return null;
  if (typeof value === "object") return value;
  if (typeof value !== "string") return value;
  const text = value.trim();
  if (!text || !["{", "["].includes(text[0])) return value;
  try {
    return JSON.parse(text);
  } catch (_error) {
    return value;
  }
}

function redactOverviewStructuredValue(value, key = "") {
  if (/(token|secret|password|authorization|cookie|api[_-]?key)/i.test(key) && !/_present$/i.test(key)) {
    return "[redacted]";
  }
  if (Array.isArray(value)) return value.map((item) => redactOverviewStructuredValue(item));
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([childKey, childValue]) => [childKey, redactOverviewStructuredValue(childValue, childKey)]));
  }
  return value;
}

function overviewField(label, value) {
  if (value == null || value === "") return "";
  const display = typeof value === "object" ? JSON.stringify(value) : String(value);
  return `<div class="model-output-field"><dt>${escapeHtml(label)}</dt><dd>${escapeHtml(display)}</dd></div>`;
}

function renderOverviewModelPreview(event) {
  const raw = event.output_preview ?? event.payload ?? event.output ?? event.status ?? null;
  const parsed = redactOverviewStructuredValue(parseOverviewStructuredValue(raw));
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return `<div class="model-output-body">${escapeHtml(String(parsed ?? "No output preview available").trim())}</div>`;
  }
  const eventName = String(parsed.event || event.event || event.kind || "");
  if (eventName === "connection_state_snapshot") {
    const config = parsed.config || {};
    const registration = parsed.registration || {};
    const response = parsed.response || {};
    return `<div class="model-output-structured connection-snapshot">
      <div class="model-output-summary"><strong>Connection state snapshot</strong><span>${escapeHtml(parsed.process_role || "process status")}</span></div>
      <dl class="model-output-fields">
        ${overviewField("Application version", parsed.app_version || "unknown")}
        ${overviewField("Launch mode", config.launch_mode)}
        ${overviewField("Configuration load", config.load_status)}
        ${overviewField("Configuration selection", config.selection)}
        ${overviewField("Profile relation", config.profile_relation)}
        ${overviewField("Registration", registration.branch)}
        ${overviewField("Node ID present", registration.node_id_present)}
        ${overviewField("Shared secret present", registration.shared_secret_present)}
        ${overviewField("Response", response.reason_code)}
        ${overviewField("HTTP status", response.http_status ?? "not returned")}
        ${overviewField("Correlation", response.correlation_status)}
        ${overviewField("Process ID", parsed.process_id)}
        ${overviewField("Operation", parsed.operation_id)}
        ${overviewField("Elapsed", parsed.elapsed_ms != null ? `${Number(parsed.elapsed_ms).toFixed(1)} ms` : null)}
        ${overviewField("Recorded at", parsed.time_utc)}
      </dl>
      <details class="model-output-raw"><summary>Structured payload</summary><pre>${escapeHtml(JSON.stringify(parsed, null, 2))}</pre></details>
    </div>`;
  }
  return `<div class="model-output-structured"><details open><summary>Structured output</summary><pre>${escapeHtml(JSON.stringify(parsed, null, 2))}</pre></details></div>`;
}

function startOverviewPolling() {
  if (document.querySelector(".tab.active")?.dataset.tab !== "overview") return;
  refreshOverview().catch(console.error);
  if (!overviewTimer) overviewTimer = setInterval(() => refreshOverview().catch(console.error), OVERVIEW_POLL_MS);
}

function stopOverviewPolling() {
  if (!overviewTimer) return;
  clearInterval(overviewTimer);
  overviewTimer = null;
}

function setupEvaluationSubtabs() {
  const views = [
    "pipeline-component-suite",
    "question-matrix-workspace",
  ];
  const activate = (target) => {
    views.forEach((id) => {
      const node = $(id);
      if (node) node.hidden = id !== target;
    });
    document.querySelectorAll(".evaluation-subtab").forEach((button) => {
      button.classList.toggle("active", button.dataset.evalView === target);
    });
  };
  document.querySelectorAll(".evaluation-subtab").forEach((button) => {
    button.addEventListener("click", () => {
      activate(button.dataset.evalView);
      localStorage.setItem(AGENT_EVAL_SELECTIONS_KEY, JSON.stringify({ view: button.dataset.evalView }));
      if (button.dataset.evalView === "question-matrix-workspace") loadQuestionMatrix().catch(console.error);
    });
  });
  let savedView = "pipeline-component-suite";
  try { savedView = JSON.parse(localStorage.getItem(AGENT_EVAL_SELECTIONS_KEY) || "{}").view || savedView; } catch {}
  const selectedView = views.includes(savedView) ? savedView : "pipeline-component-suite";
  activate(selectedView);
  if (selectedView === "question-matrix-workspace") loadQuestionMatrix().catch(console.error);
}

function setupEvalScopeControls() {
  $("eval-document").addEventListener("change", () => {
    if ($("eval-document").value) {
      $("eval-scope").value = "document";
    }
  });
  $("eval-scope").addEventListener("change", () => {
    if ($("eval-scope").value === "corpus") {
      $("eval-document").value = "";
    }
  });
}

function setupProgressInteractions() {
  $("progress-list").addEventListener("click", (event) => {
    const button = event.target.closest("[data-progress-step]");
    if (!button) return;
    toggleProgressStep(button.dataset.progressStep);
  });
}

async function startApplication() {
  if (state.applicationStarted) {
    if (document.querySelector(".tab.active")?.dataset.tab === "overview") startOverviewPolling();
    startRoutingMonitor();
    await recoverAfterPageReturn();
    return;
  }
  state.applicationStarted = true;
  const evaluationFixtureMode = new URLSearchParams(window.location.search).get("evaluationFixture");
  setupEvaluationWorkspace();
  setupEvaluationSubtabs();
  document.body.classList.toggle(
    "fixture-agent-matrix-focus",
    Boolean(evaluationFixtureMode) && new URLSearchParams(window.location.search).get("focus") === "agent-matrix",
  );
  setupTabs();
  startRoutingMonitor();
  setupGlobalCorpusScope();
  await loadCorpusScope();
  if (document.querySelector(".tab.active")?.dataset.tab === "overview") startOverviewPolling();
  setupMatrixControls();
  $("run-query").addEventListener("click", runQuery);
  $("agent-chat-form").addEventListener("submit", (event) => {
    event.preventDefault();
    sendAgentChatMessage();
  });
  $("agent-chat-query").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      $("agent-chat-form").requestSubmit();
    }
  });
  $("agent-chat-new").addEventListener("click", () => resetAgentChat().catch(console.error));
  $("agent-chat-exit-fullscreen")?.addEventListener("click", () => document.querySelector('.tab[data-tab="overview"]')?.click());
  $("agent-chat-clear-memory").addEventListener("click", () => clearAgentChatMemory().catch(console.error));
  restoreAgentChatSettings();
  [$("agent-chat-max-hops"), $("agent-chat-max-tools"), $("agent-chat-max-seconds")]
    .filter(Boolean)
    .forEach((field) => field.addEventListener("input", persistAgentChatSettings));
  setupWorkbenchResizers();
  setupAgentWorkbenchDivider();
  setupAgentQuestionDrawer();
  // Build the initial welcome state from the same renderer used after reset.
  // This keeps the inline question list and the drawer list in sync.
  renderAgentChat();
  setupAgentChatSuggestions();
  loadAgentChatQuestionPresets().catch(console.error);
  $("run-agent-test").addEventListener("click", () => runAgentTest().catch((error) => {
    $("run-agent-test").disabled = false;
    $("agent-lab-status").textContent = error.message;
    $("agent-lab-status").className = "status-pill fail";
  }));
  $("run-pipeline-component-suite")?.addEventListener("click", () => runPipelineComponentSuite().catch((error) => {
    setConnectionStatus(`Component suite failed to start: ${error.message}`, "fail");
  }));
  $("run-full-agent-evaluation")?.addEventListener("click", () => runFullAgentEvaluation().catch((error) => {
    setConnectionStatus(`Full agent evaluation failed to start: ${error.message}`, "fail");
  }));
  $("pipeline-question-selector")?.addEventListener("change", (event) => {
    state.pipelineSuite.questionSelection = event.target.value || "all";
    loadPipelineComponentSuite({ showActivity: true, label: "Loading selected question view…" }).catch((error) => {
      setConnectionStatus(`Question view failed to load: ${error.message}`, "fail");
    });
  });
  $("refresh-pipeline-component-suite")?.addEventListener("click", () => loadPipelineComponentSuite({ showActivity: true, label: "Refreshing component suite…" }).catch(console.error));
  $("run-onsite-agent-eval")?.addEventListener("click", runOnsiteAgentEval);
  $("refresh-onsite-agent-eval")?.addEventListener("click", () => loadOnsiteAgentEval().catch(console.error));
  if (["replay", "provisional"].includes(evaluationFixtureMode)) {
    replayAgentMatrixFixture();
  }
  $("refresh-history").addEventListener("click", loadHistory);
  $("refresh-ingestion").addEventListener("click", maybePollIngestion);
  $("ingestion-upload").addEventListener("click", uploadIngestionDocuments);
  $("ingestion-ingest-selected").addEventListener("click", ingestSelectedDocuments);
  ["ingestion-filter-document", "ingestion-filter-text", "ingestion-filter-status"].forEach((id) => {
    $(id).addEventListener(id === "ingestion-filter-text" ? "input" : "change", renderIngestion);
  });
  $("ingestion-clear-filters").addEventListener("click", () => {
    $("ingestion-filter-document").value = "";
    $("ingestion-filter-text").value = "";
    $("ingestion-filter-status").value = "";
    renderIngestion();
  });
  $("ingestion-select-visible").addEventListener("click", () => {
    const visibleIds = filteredIngestionDocuments().map((row) => String(row.document_id));
    const allSelected = visibleIds.length && visibleIds.every((id) => state.ingestion.selectedDocumentIds.has(id));
    visibleIds.forEach((id) => (allSelected ? state.ingestion.selectedDocumentIds.delete(id) : state.ingestion.selectedDocumentIds.add(id)));
    renderIngestion();
  });
  setConnectionStatus("UI ready · synchronizing active views");
  if (!state.agentChat.traceTimer) {
    state.agentChat.traceTimer = setInterval(updateAgentTraceClocks, 1000);
  }
  const activeTab = document.querySelector(".tab.active")?.dataset.tab;
  const initialLoads = evaluationFixtureMode ? [] : [loadProductionReadiness()];
  if (activeTab === "evaluation") {
    initialLoads.push(loadPipelineComponentSuite({ showActivity: true, label: "Loading component suite…" }));
    initialLoads.push(loadAgentMatrix());
  } else if (activeTab === "agent-chat") {
    initialLoads.push(loadAgentChatJob());
  } else if (activeTab === "pipeline") {
    initialLoads.push(loadHaystackPipeline());
  } else if (activeTab === "ingestion") {
    initialLoads.push(maybePollIngestion());
  } else if (activeTab === "history") {
    initialLoads.push(loadHistory());
  }
  Promise.allSettled(initialLoads).then((results) => {
    const failure = results.find((result) => result.status === "rejected");
    if (failure) {
      setConnectionStatus(`View sync pending: ${failure.reason?.message || failure.reason}`, "idle");
      return;
    }
    setConnectionStatus("UI synchronized");
  });
}

async function init() {
  // The RAG console is a development/debug surface. Start it directly;
  // debug-mode server access does not require a browser JWT prompt.
  await startApplication();
}

window.addEventListener("online", () => recoverAfterPageReturn());
window.addEventListener("pagehide", () => {
  pageLifecycle = "hidden";
  stopEvaluationRealtimeWatchers();
  stopAuthenticatedActivity();
  localGetQueue.length = 0;
  activeReadControllers.forEach((controller) => controller.abort());
  activeReadControllers.clear();
});
window.addEventListener("pageshow", (event) => {
  pageLifecycle = "active";
  if (event.persisted) recoverAfterPageReturn();
});
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") {
    pageLifecycle = "hidden";
    stopEvaluationRealtimeWatchers();
    return;
  }
  pageLifecycle = "active";
  pumpLocalGetQueue();
  recoverAfterPageReturn();
  if (document.querySelector(".tab.active")?.dataset.tab === "evaluation") {
    loadPipelineComponentSuite({ showActivity: true, label: "Refreshing component suite…" }).catch(console.error);
  }
});

document.querySelector('link[href^="/styles.css"]').href = `/styles.css?v=${ASSET_VERSION}`;

init();
