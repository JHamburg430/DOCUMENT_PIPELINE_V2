const API_BASE = "/api";
const AUTH = "Bearer admin-token";
const DEFAULT_CORPUS = "manuals_vendor_keyence";
const STORAGE_KEY = "manuals-rag-last-eval-result";
const ASSET_VERSION = "20261106-prompt-values-wrap-2";
const EVALUATION_REALTIME_FIXTURE = "/fixtures/evaluation-realtime.json";
const MATRIX_GENERATION_DEFAULTS_KEY = "manuals-rag-matrix-generation-defaults";
const AGENT_EVAL_SELECTIONS_KEY = "manuals-rag-agent-evaluation-selections";
const MATRIX_GENERATION_DEFAULT_NUM_CTX = "4096";
const MATRIX_GENERATION_LEGACY_DEFAULT_NUM_CTX = new Set(["32768"]);
const MATRIX_GENERATION_DEFAULT_PROMPT = "Generate realistic engineer, technician, sales, support, or manager questions that are specific to the supplied source content. First use the document context to identify the product/device, parent article, feature area, and source-backed answer. Prefer concrete procedures, specs, limits, warnings, settings, table row subjects, units, symptoms, and user-visible product anchors when the source supports them. Optimize for useful retrieval questions, not exhaustive coverage of every parseable cell. Avoid vague questions, filename/document artifacts, and questions about storage format, display precision, parser coordinates, or internal representation unless clearly user-facing. If the source window cannot support a specific non-duplicative user-style question, return NONE.";
const MATRIX_GENERATION_LEGACY_DEFAULT_PROMPTS = new Set([
  "Generate realistic engineer, technician, sales, support, or manager questions that are specific to the supplied source content. First use the document context to identify the product/device, parent article, feature area, and source-backed answer. Prefer concrete procedures, specs, limits, warnings, settings, table row subjects, units, symptoms, and user-visible product anchors when the source supports them. Avoid vague questions that could match many places or nothing, and avoid filename/document artifacts. If the source window cannot support a specific non-duplicative user-style question, return NONE.",
  "Generate realistic engineer, technician, sales, support, or manager questions that are specific to the supplied source content. Avoid vague prompts that could match many places or nothing. Prefer concrete models, symptoms, procedures, specs, limits, warnings, table row subjects, and user-visible product anchors when the source supports them. If the source window cannot support a specific user-style question, return NONE.",
]);
const FETCH_RETRY_DELAYS_MS = [500, 1500, 3000];
const MATRIX_JOB_POLL_MS = 1000;
const INGESTION_FALLBACK_POLL_MS = 1000;
const INGESTION_DISCOVERY_POLL_MS = 5000;

const state = {
  documents: [],
  corpora: [],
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
  questionMatrixLoadVersion: 0,
  externalEvalTimer: null,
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
    timer: null,
  },
  agentChat: {
    turns: [],
    job: null,
    timer: null,
    sessionId: null,
    memoryCount: 0,
    repairRequests: {},
  },
  agentMatrix: {
    payload: null,
    job: null,
    timer: null,
    replayVersion: 0,
    selectedCaseId: null,
  },
  realtimeStreams: {},
  evalRuntime: null,
  productionReadiness: null,
  promptAnalysis: {
    prompts: [],
    flow: [],
  },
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

function splitList(value) {
  return String(value || "")
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

function readinessStatusLabel(status) {
  return ({ complete: "Complete", running: "Live", blocked: "Blocked", pending: "Pending" })[status] || "Pending";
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
    const progressText = total > 1 ? `${completed}/${total}` : readinessStatusLabel(milestone.status);
    return `
      <button class="readiness-step ${escapeHtml(milestone.status || "pending")}" type="button"
        data-readiness-target="${escapeHtml(milestone.target || "evaluation")}" aria-label="Step ${index + 1}: ${escapeHtml(milestone.label)}. ${escapeHtml(readinessStatusLabel(milestone.status))}">
        <span class="readiness-node" aria-hidden="true">${milestone.status === "complete" ? "✓" : index + 1}</span>
        <span class="readiness-copy">
          <span class="readiness-step-meta"><span>${escapeHtml(readinessStatusLabel(milestone.status))}</span><strong>${escapeHtml(progressText)}</strong></span>
          <strong>${escapeHtml(milestone.label)}</strong>
          <small>${escapeHtml(milestone.detail || "")}</small>
          <span class="readiness-progress" aria-hidden="true"><span style="width:${percent}%"></span></span>
        </span>
      </button>`;
  }).join("");
  const agentReleaseStatus = $("agent-chat-release-status");
  if (agentReleaseStatus) {
    const validation = milestones.find((item) => item.id === "agent-validation");
    const enablement = milestones.find((item) => item.id === "production-enable");
    const releaseGates = milestones.find((item) => item.id === "release-gates");
    const validationText = validation?.status === "complete"
      ? `Accepted ${validation.completed}/${validation.total} on LangGraph and LlamaIndex`
      : validation?.detail || "Agent validation pending";
    const enablementText = enablement?.status === "complete" ? "Agentic retrieval enabled" : "Agentic retrieval disabled";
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
  const payload = await localJson("/local/production-readiness");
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
  node.textContent = message;
  node.className = mode === "error" ? "error-text" : "";
}

async function fetchWithRetry(url, options = {}, { retry = true } = {}) {
  let lastError = null;
  const delays = retry ? FETCH_RETRY_DELAYS_MS : [];
  for (let attempt = 0; attempt <= delays.length; attempt += 1) {
    try {
      const response = await fetch(url, options);
      if (attempt > 0) setConnectionStatus(`API connected at ${API_BASE}`);
      return response;
    } catch (error) {
      lastError = error;
      if (!retry || !isTransientFetchError(error) || attempt >= delays.length) {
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
  const response = await fetchWithRetry(`${API_BASE}${path}`, {
    ...fetchOptions,
    method,
    cache: fetchOptions.cache || (shouldRetryRequest(method) ? "no-store" : undefined),
    headers: {
      Authorization: AUTH,
      ...(shouldRetryRequest(method) ? { "Cache-Control": "no-cache" } : {}),
      ...(fetchOptions.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(options.headers || {}),
    },
  }, { retry: retry ?? shouldRetryRequest(method) });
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

function formatCorpusTimestamp(value) {
  if (!value) return "unknown";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function corpusOptionLabel(corpus) {
  return `${corpus.name || corpus.id} · created ${formatCorpusTimestamp(corpus.created_at)} · updated ${formatCorpusTimestamp(corpus.last_updated_at || corpus.updated_at)}`;
}

async function loadCorpora() {
  try {
    const payload = await apiJson("/corpora");
    const corpora = Array.isArray(payload) ? payload : payload.corpora;
    state.corpora = (Array.isArray(corpora) ? corpora : [])
      .filter((corpus) => corpus && String(corpus.id || "").trim())
      .sort((left, right) => {
        const leftTime = Date.parse(left.last_updated_at || left.updated_at || left.created_at || "") || 0;
        const rightTime = Date.parse(right.last_updated_at || right.updated_at || right.created_at || "") || 0;
        return rightTime - leftTime || String(left.name || left.id).localeCompare(String(right.name || right.id));
      });
    document.querySelectorAll("[data-corpus-selector]").forEach((select) => {
      const previous = select.value || DEFAULT_CORPUS;
      select.innerHTML = "";
      state.corpora.forEach((corpus) => {
        const option = document.createElement("option");
        option.value = String(corpus.id);
        option.textContent = corpusOptionLabel(corpus);
        option.title = `${corpus.name || corpus.id} (${corpus.id})`;
        select.appendChild(option);
      });
      if (!state.corpora.length) {
        const option = document.createElement("option");
        option.value = DEFAULT_CORPUS;
        option.textContent = "No corpora available";
        select.appendChild(option);
      }
      select.value = state.corpora.some((corpus) => String(corpus.id) === previous)
        ? previous
        : String(state.corpora[0]?.id || DEFAULT_CORPUS);
    });
  } catch (error) {
    console.error("Unable to load corpora", error);
  }
}

async function localJson(path) {
  const response = await fetchWithRetry(path, { headers: { "Cache-Control": "no-cache" } }, { retry: true });
  if (!response.ok) {
    const body = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${body}`);
  }
  return response.json();
}

async function localPostJson(path, payload = {}) {
  const response = await fetchWithRetry(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "Cache-Control": "no-cache" },
    body: JSON.stringify(payload),
  }, { retry: false });
  if (!response.ok) {
    const body = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${body}`);
  }
  return response.json();
}

function closeRunEventStream(streamKey) {
  const active = state.realtimeStreams[streamKey];
  if (!active) return;
  active.source.close();
  delete state.realtimeStreams[streamKey];
}

function isTerminalRunEnvelope(envelope) {
  return Boolean(envelope?.completed) && [
    "eval_completed",
    "eval_failed",
    "job_completed",
    "job_failed",
    "job_cancelled",
    "job_stopped_on_answer_failure",
  ].includes(envelope.phase);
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
  return candidates.map((question, index) => ({
    key: `live-generated-question-${index + 1}-${question.chunk_id || "chunk"}`,
    dataset: "live question generation",
    dataset_status: "live",
    question_number: index + 1,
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
  const totalQuestions = Number(job?.total_questions || currentRun?.total_questions || questionRows.length || 0);
  const datasetTotal = Number(job?.dataset_count ?? currentRun?.total ?? 0);
  const total = totalQuestions || datasetTotal;
  const completedQuestions = Number(job?.completed_questions ?? 0);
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
    <span class="status-pill ${active ? "running" : status === "failed" ? "fail" : "pass"}">${escapeHtml(status)}</span>
  `;
}

function renderQuestionMatrix(payload) {
  const baseItems = payload?.rows || [];
  const liveItems = liveGeneratedQuestionRows();
  const items = [...baseItems, ...liveItems];
  const loaded = Number(payload?.loaded_questions || baseItems.length || 0) + liveItems.length;
  const official = Number(payload?.official_total_questions || 0);
  const currentRun = payload?.current_run;
  applyMatrixDefaultColumnVisibility(items);
  renderMatrixRunOverview(state.matrixJob, currentRun);
  const countText = currentRun?.status === "running"
    ? `${Number(currentRun.completed || 0)} / ${Number(currentRun.total || loaded || 0)} current-run questions`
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
      loadQuestionMatrix().catch(console.error);
    }, 3000);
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
    const preview = Array.isArray(event.preview) ? event.preview.join(" | ") : String(event.preview || "");
    return [
      event.matrix_key || event.step,
      event.label || event.status,
      event.question_number ? `q${event.question_number}` : "",
      event.generated_count != null ? `${event.generated_count} generated` : "",
      event.accepted_count != null ? `${event.accepted_count} accepted` : "",
      event.approved != null ? `approved: ${Boolean(event.approved)}` : "",
      event.done ? "done" : "",
      event.question || preview || event.feedback || event.reason,
      event.source_filename,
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
}

async function pollMatrixJob(jobId) {
  try {
    const job = await localJson(`/local/question-matrix/jobs/${encodeURIComponent(jobId)}`);
    state.matrixJob = job;
    renderMatrixJobStatus(job);
    if (state.questionMatrix) updateQuestionMatrixLiveState();
    if (["queued", "running", "stopping"].includes(job.status)) {
      state.matrixJobTimer = setTimeout(() => pollMatrixJob(jobId), MATRIX_JOB_POLL_MS);
      return;
    }
    if (job.current_row_key) state.selectedMatrixKey = job.current_row_key;
    await loadQuestionMatrix();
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
  }
  renderMatrixJobStatus(job);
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
      if (state.matrixJob.current_row_key) state.selectedMatrixKey = state.matrixJob.current_row_key;
      await loadQuestionMatrix();
    },
    fallback: async () => pollMatrixJob(jobId),
  });
}

async function startMatrixJob({ mode, column = "retrieval" }) {
  if (state.matrixJob && ["queued", "running", "stopping"].includes(state.matrixJob.status)) {
    renderMatrixJobStatus(state.matrixJob);
    return;
  }
  if (state.matrixJobTimer) clearTimeout(state.matrixJobTimer);
  const useModelJudge = Boolean($("matrix-use-model-judge")?.checked);
  const stopOnAnswerFailure = Boolean($("matrix-stop-on-answer-failure")?.checked);
  renderMatrixJobStatus({ status: "queued", mode, column: mode === "column" ? column : "all", use_model_judge: useModelJudge, stop_on_answer_failure: stopOnAnswerFailure, dataset_count: 0, completed_datasets: 0 });
  try {
    const job = await localPostJson("/local/question-matrix/run", { mode, column, use_model_judge: useModelJudge, stop_on_answer_failure: stopOnAnswerFailure });
    state.matrixJob = job;
    renderMatrixJobStatus(job);
    watchMatrixJob(job.id).catch((error) => renderMatrixJobStatus({ ...job, status: "failed", error: error.message }));
  } catch (error) {
    renderMatrixJobStatus({ status: "failed", mode, column, use_model_judge: useModelJudge, stop_on_answer_failure: stopOnAnswerFailure, error: error.message, dataset_count: 0, completed_datasets: 0 });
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
          return `<div class="matrix-cell-detail ${escapeHtml(cell.status)}"><span>${escapeHtml(stage.label)}</span><strong>${escapeHtml(cell.status === "blank" ? "blank" : cell.status)}</strong><small>${escapeHtml(cell.detail || stage.description)}</small></div>`;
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
        ${Array.isArray(generatedAnswer.warnings) && generatedAnswer.warnings.length ? `<div class="empty-state">${escapeHtml(generatedAnswer.warnings.join(" "))}</div>` : ""}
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
  const payload = await localJson("/local/question-matrix");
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
  const loadVersion = ++state.questionMatrixLoadVersion;
  // Keep the currently rendered cards visible while a background refresh is
  // in flight. Replacing them with a loading label every few seconds made
  // live status cards visibly flicker.
  if (!state.questionMatrix) {
    $("matrix-summary").className = "matrix-summary empty-state";
    $("matrix-summary").textContent = "Loading question bank matrix...";
  }
  try {
    const payload = await localJson("/local/question-matrix");
    if (loadVersion !== state.questionMatrixLoadVersion) return;
    state.questionMatrix = payload;
    if (payload.active_job) {
      const wasDifferentJob = state.matrixJob?.id !== payload.active_job.id;
      state.matrixJob = payload.active_job;
      renderMatrixJobStatus(payload.active_job);
      if (["queued", "running", "stopping"].includes(payload.active_job.status) && (wasDifferentJob || !state.realtimeStreams["question-matrix"])) {
        if (state.matrixJobTimer) clearTimeout(state.matrixJobTimer);
        watchMatrixJob(payload.active_job.id).catch(console.error);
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
  node.scrollTop = node.scrollHeight;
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
    corpus_ids: splitList($("eval-corpus").value),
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
  state.documents = await apiJson("/debug/documents?limit=200");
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
        corpus_ids: splitList($("query-corpus").value || DEFAULT_CORPUS),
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
      <section>
        <h3>Live hops</h3>
        <div class="agent-hop-list">
          ${hops.length ? hops.map((hop) => `
            <details class="agent-hop" ${hop.status === "running" || !hop.renderedOnce ? "open" : ""}>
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
          ${renderCitations(run.answer.citations || [])}
          ${run.answer.warnings?.length ? `<div class="warning-box">${renderList(run.answer.warnings)}</div>` : ""}
        ` : '<div class="empty-state">Answer generation has not completed.</div>'}
      </section>
      <details class="agent-event-log">
        <summary>Event log (${run.events.length})</summary>
        <ol>${run.events.map((event) => `<li><span class="model-meta">+${((event.receivedAt - run.startedAt) / 1000).toFixed(1)}s</span> ${escapeHtml(agentEventLabel(event.event))}${event.error ? ` · <span class="error-text">${escapeHtml(event.error)}</span>` : ""}</li>`).join("")}</ol>
      </details>
    </article>
  `;
}

function renderAgentLab() {
  const runs = Object.values(state.agentLab.runs);
  const node = $("agent-results");
  if (!runs.length) {
    node.innerHTML = '<div class="empty-state">Run a question to compare the agent backends and inspect every retrieval hop.</div>';
    return;
  }
  node.className = `agent-results ${runs.length > 1 ? "compare" : ""}`;
  node.innerHTML = runs.map(renderAgentRun).join("");
  runs.forEach((run) => Object.values(run.hops || {}).forEach((hop) => { hop.renderedOnce = true; }));
  const running = runs.filter((run) => run.status === "running").length;
  const failed = runs.filter((run) => run.status === "failed").length;
  const status = $("agent-lab-status");
  status.textContent = running ? `${running} backend${running === 1 ? "" : "s"} running` : failed ? `${failed} failed` : "Complete";
  status.className = `status-pill ${running ? "running" : failed ? "fail" : "pass"}`;
  renderVerificationLedger();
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
  if (event.event === "plan_completed") run.plan = event.plan;
  if (event.event === "hop_started") {
    run.hops[event.hop_id] = { ...event, status: "running", results: [] };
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
  }
  if (event.event === "recovery_scheduled") {
    run.hops[event.hop_id] = { ...event, status: "scheduled", results: [] };
  }
  if (event.event === "retrieval_completed") run.trace = event.trace || {};
  if (event.event === "answer_completed") run.answer = event.answer;
  if (event.event === "run_completed") {
    run.answer = event.result || run.answer;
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

function renderAgentChatTrace(run) {
  if (!$('agent-chat-show-trace').checked) return "";
  const plan = run.plan || {};
  const hops = Object.values(run.hops || {});
  const toolCalls = run.toolCalls || [];
  return `
    <details class="agent-chat-trace" ${run.status === "running" ? "open" : ""}>
      <summary>${run.status === "running" ? "Live retrieval trace" : "Retrieval trace"} · ${escapeHtml(agentBackendLabel(run.backend))}</summary>
      ${plan.hops?.length ? `
        <div class="agent-chat-plan">
          <strong>${escapeHtml(plan.mode || "retrieval plan")}</strong>
          <ol>${plan.hops.map((hop) => `<li>${escapeHtml(hop.objective || hop.query || hop.hop_id)} <span class="model-meta">${escapeHtml(hop.strategy || "")}</span></li>`).join("")}</ol>
        </div>
      ` : '<p class="muted">Waiting for the retrieval plan…</p>'}
      <div class="agent-chat-tool-list">
        ${toolCalls.map((call) => `
          <div class="agent-chat-tool ${call.status === "failed" ? "fail" : call.status === "completed" ? "pass" : ""}">
            <strong>${escapeHtml(call.tool === "manuals_rag" ? "Manuals RAG" : "Calculator")}</strong>
            <span>Call ${escapeHtml(call.step || "")}</span>
            <small>${escapeHtml(call.input || call.observation || call.status || "")}</small>
          </div>
        `).join("") || '<div class="agent-chat-tool"><span>Preparing first Manuals RAG call…</span></div>'}
      </div>
      <div class="agent-chat-hop-strip">
        ${hops.map((hop) => `
          <div class="agent-chat-hop ${hop.sufficient === true ? "pass" : hop.sufficient === false ? "fail" : ""}">
            <strong>${escapeHtml(hop.hop_id || "hop")}</strong>
            <span>${escapeHtml(hop.strategy || hop.status || "pending")}</span>
            <small>${escapeHtml(hop.executed_query || hop.query || hop.objective || "")}</small>
          </div>
        `).join("") || '<div class="agent-chat-hop"><span>Preparing retrieval…</span></div>'}
      </div>
      ${run.trace?.stop_reason ? `<p class="model-meta">${escapeHtml(run.trace.stop_reason)} · ${escapeHtml(run.trace.completed_hops?.length || 0)} hop(s) · ${Number(run.trace.duration_ms || 0).toFixed(0)} ms</p>` : ""}
    </details>
  `;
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

const agentRepairPollTimers = new Map();
function scheduleAgentRepairRefresh(jobId, request) {
  clearTimeout(agentRepairPollTimers.get(jobId));
  agentRepairPollTimers.delete(jobId);
  if (request?.gateway_handoff_status === "pending") {
    agentRepairPollTimers.set(jobId, setTimeout(() => loadAgentRepairRequest(jobId), 2000));
  }
}

function renderAgentChat() {
  const node = $("agent-chat-messages");
  const turns = state.agentChat.turns;
  if (!turns.length) {
    node.innerHTML = `
      <div class="agent-chat-welcome">
        <h3>What do you need to find?</h3>
        <p>Ask about setup, wiring, specifications, troubleshooting, compatibility, or procedures in the indexed manuals.</p>
        <div class="agent-chat-suggestions">
          <button type="button" data-agent-suggestion="What input voltage range does the CA-U5 power supply accept?">Check a power specification</button>
          <button type="button" data-agent-suggestion="Compare the key commissioning requirements for the SV2 and LJ-S8000 systems.">Compare two products</button>
          <button type="button" data-agent-suggestion="What should I check when a trigger signal error occurs?">Troubleshoot an error</button>
        </div>
      </div>`;
    setupAgentChatSuggestions();
    return;
  }
  node.innerHTML = turns.map((turn) => {
    const run = turn.run;
    const answer = run?.answer;
    const running = !run || run.status === "running" || turn.status === "queued";
    const error = run?.error || turn.error;
    return `
      <article class="agent-chat-turn">
        <div class="agent-chat-message user-message">
          <span class="agent-chat-role">You</span>
          <p>${escapeHtml(turn.query)}</p>
        </div>
        <div class="agent-chat-message assistant-message ${error ? "message-error" : ""}">
          <span class="agent-chat-role">Manuals Agent</span>
          ${running ? '<div class="agent-chat-thinking"><span class="activity-dot"></span> Searching and verifying evidence…</div>' : ""}
          ${error ? `<div class="error-box">${escapeHtml(agentUserError(error))}</div>` : ""}
          ${answer ? `
            <div class="model-meta">${answer.insufficient_evidence ? "Incomplete answer / abstained" : "Answer returned"}</div>
            <p class="answer-text">${escapeHtml(answer.answer || "No grounded answer was produced.")}</p>
            ${answer.citations?.length ? `<section class="agent-chat-sources"><h4>Sources</h4>${renderCitations(answer.citations)}</section>` : ""}
            ${answer.warnings?.length ? `<div class="warning-box">${renderList(answer.warnings)}</div>` : ""}
          ` : (!running && !error ? '<div class="warning-box">The agent completed without a grounded answer.</div>' : "")}
          ${run ? renderAgentChatTrace(run) : ""}
          ${!running && run && !String(turn.jobId).startsWith("pending-") ? `
            <div class="agent-repair-handoff">
              <button type="button" class="secondary-button" data-send-agent-repair="${escapeHtml(turn.jobId)}" ${state.agentChat.repairRequests[turn.jobId]?.pending || ["pending", "sent"].includes(state.agentChat.repairRequests[turn.jobId]?.request?.gateway_handoff_status) ? "disabled" : ""}>${state.agentChat.repairRequests[turn.jobId]?.pending ? "Saving…" : state.agentChat.repairRequests[turn.jobId]?.request?.gateway_handoff_status === "failed" ? "Retry Gateway handoff" : state.agentChat.repairRequests[turn.jobId]?.request?.gateway_handoff_status === "pending" ? "Opening Gateway session…" : state.agentChat.repairRequests[turn.jobId]?.request?.gateway_handoff_status === "sent" ? "Sent for repair" : "Send for repair"}</button>
              <small role="status">${state.agentChat.repairRequests[turn.jobId]?.error ? escapeHtml(state.agentChat.repairRequests[turn.jobId].error) : state.agentChat.repairRequests[turn.jobId]?.request ? `${escapeHtml(agentRepairStatusLabel(state.agentChat.repairRequests[turn.jobId].request))} · ${escapeHtml(state.agentChat.repairRequests[turn.jobId].request.request_id)}${state.agentChat.repairRequests[turn.jobId].request.gateway_handoff_error ? ` · ${escapeHtml(state.agentChat.repairRequests[turn.jobId].request.gateway_handoff_error)}` : ""}${state.agentChat.repairRequests[turn.jobId].request.gateway_session_key ? ` · <a href="https://${escapeHtml(window.location.hostname)}/chat/main/manuals-repair/${escapeHtml(turn.jobId)}" target="_blank" rel="noopener noreferrer">Open Gateway session</a>` : ""}` : "Send this run and its trace to a visible Gateway repair session."}</small>
            </div>` : ""}
        </div>
      </article>`;
  }).join("");
  node.querySelectorAll("[data-send-agent-repair]").forEach((button) => button.addEventListener("click", () => sendAgentRunForRepair(button.dataset.sendAgentRepair)));
  node.scrollTop = node.scrollHeight;
}

async function loadAgentRepairRequest(jobId) {
  try {
    const request = await localJson(`/local/agent-runs/repair-requests/${encodeURIComponent(jobId)}`);
    state.agentChat.repairRequests[jobId] = { request };
    scheduleAgentRepairRefresh(jobId, request);
    renderAgentChat();
  } catch (error) {
    if (!/404/.test(String(error.message || ""))) console.error(error);
  }
}

async function sendAgentRunForRepair(jobId) {
  state.agentChat.repairRequests[jobId] = { pending: true };
  renderAgentChat();
  try {
    const request = await localPostJson("/local/agent-runs/repair-requests", { run_id: jobId });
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
  state.agentChat.sessionId = job.session_id || state.agentChat.sessionId;
  state.agentChat.memoryCount = Number(job.session_memory_count || 0);
  $("agent-chat-memory-status").textContent = state.agentChat.memoryCount
    ? `${state.agentChat.memoryCount} session memor${state.agentChat.memoryCount === 1 ? "y" : "ies"}`
    : "Session memory empty";
  const run = agentRunFromJob(job);
  let turn = state.agentChat.turns.find((item) => item.jobId === job.id);
  if (!turn) {
    turn = { jobId: job.id, query: job.query || "Agent question", status: job.status, run };
    state.agentChat.turns.push(turn);
  } else {
    turn.status = job.status;
    turn.run = run;
  }
  const active = ["queued", "running"].includes(job.status);
  $("agent-chat-send").disabled = active;
  const status = $("agent-chat-status");
  status.textContent = active ? "Working" : run.status === "failed" ? "Failed" : "Ready";
  status.className = `status-pill ${active ? "running" : run.status === "failed" ? "fail" : "pass"}`;
  renderAgentChat();
}

async function pollAgentChatJob(jobId) {
  if (state.agentChat.timer) clearTimeout(state.agentChat.timer);
  const job = await localJson(`/local/agent-runs/jobs/${encodeURIComponent(jobId)}`);
  hydrateAgentChatJob(job);
  if (["queued", "running"].includes(job.status)) {
    state.agentChat.timer = setTimeout(() => pollAgentChatJob(jobId).catch((error) => {
      $("agent-chat-status").textContent = "Reconnect pending";
      $("agent-chat-status").className = "status-pill running";
      const turn = state.agentChat.turns.find((item) => item.jobId === jobId);
      if (turn) turn.error = error.message;
      renderAgentChat();
    }), MATRIX_JOB_POLL_MS);
    return;
  }
  state.agentChat.timer = null;
  $("agent-chat-send").disabled = false;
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
  if (!payload.job) {
    if (!state.agentChat.sessionId) {
      const sessionPayload = await localPostJson("/local/agent-chat/session", { action: "new" });
      state.agentChat.sessionId = sessionPayload.session.id;
    }
    return;
  }
  hydrateAgentChatJob(payload.job);
  if (!["queued", "running"].includes(payload.job.status)) loadAgentRepairRequest(payload.job.id).catch(console.error);
  if (["queued", "running"].includes(payload.job.status)) watchAgentChatJob(payload.job.id).catch(console.error);
}

async function sendAgentChatMessage() {
  const query = $("agent-chat-query").value.trim();
  if (!query) return;
  $("agent-chat-query").value = "";
  $("agent-chat-send").disabled = true;
  $("agent-chat-status").textContent = "Starting";
  $("agent-chat-status").className = "status-pill running";
  const pendingId = `pending-${Date.now()}`;
  state.agentChat.turns.push({ jobId: pendingId, query, status: "queued", run: null });
  renderAgentChat();
  try {
    const job = await localPostJson("/local/agent-chat/run", {
      query,
      corpus_ids: splitList($("agent-chat-corpus").value || DEFAULT_CORPUS),
      backends: [$("agent-chat-backend").value],
      max_retrieval_hops: Math.max(1, Math.min(8, Number($("agent-chat-max-hops").value || 6))),
      max_tool_calls: Math.max(1, Math.min(6, Number($("agent-chat-max-tools").value || 4))),
      session_id: state.agentChat.sessionId,
      memory_enabled: $("agent-chat-memory-enabled").checked,
    });
    const pending = state.agentChat.turns.find((item) => item.jobId === pendingId);
    if (pending) pending.jobId = job.id;
    hydrateAgentChatJob(job);
    await watchAgentChatJob(job.id);
  } catch (error) {
    const pending = state.agentChat.turns.find((item) => item.jobId === pendingId);
    if (pending) {
      pending.status = "failed";
      pending.error = error.message;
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
      $("agent-chat-query").value = button.dataset.agentSuggestion;
      $("agent-chat-query").focus();
    });
  });
}

async function resetAgentChat() {
  if (state.agentChat.timer) clearTimeout(state.agentChat.timer);
  state.agentChat.timer = null;
  state.agentChat.turns = [];
  state.agentChat.job = null;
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
  if (["queued", "running"].includes(job.status) && $("agent-results-disclosure")) {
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
  $("agent-corpus").value = String((job.corpus_ids || [])[0] || $("agent-corpus").value);
  $("agent-max-hops").value = job.max_retrieval_hops || $("agent-max-hops").value;
  $("run-agent-test").disabled = ["queued", "running"].includes(job.status);
  renderAgentLab();
}

async function pollAgentLiveJob(jobId) {
  if (state.agentLab.timer) clearTimeout(state.agentLab.timer);
  const job = await localJson(`/local/agent-runs/jobs/${encodeURIComponent(jobId)}`);
  hydrateAgentLiveJob(job);
  if (["queued", "running"].includes(job.status)) {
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
  const payload = await localJson("/local/agent-runs/current");
  if (!payload.job) return;
  hydrateAgentLiveJob(payload.job);
  if (["queued", "running"].includes(payload.job.status)) {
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
    corpus_ids: splitList($("agent-corpus").value || DEFAULT_CORPUS),
    backends,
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
  if (!["queued", "running"].includes(job.status)) return;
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
  $("agent-matrix-summary").className = "matrix-summary";
  $("agent-matrix-summary").innerHTML = `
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
    const payload = await localJson("/local/agent-matrix");
    renderAgentMatrix(payload);
    updateProductionReadinessAgentProgress(payload.active_job || payload.latest_job, payload);
    if (payload.active_job && ["queued", "running"].includes(payload.active_job.status)) {
      $("agent-matrix-workspace").open = true;
      state.agentMatrix.job = payload.active_job;
      mergeAgentMatrixJobSnapshot(payload.active_job);
      renderAgentMatrix(state.agentMatrix.payload);
      $("agent-matrix-status").textContent = [
        payload.active_job.status,
        `${Number(payload.active_job.completed_questions || 0)}/${Number(payload.active_job.limit || 0)}`,
        payload.active_job.current_case_id,
      ].filter(Boolean).join(" · ");
      $("agent-matrix-status").className = "status-pill running";
      if (!state.realtimeStreams["agent-matrix"]) watchAgentMatrixJob(payload.active_job.id).catch(console.error);
    }
  } catch (error) {
    $("agent-matrix-summary").className = "matrix-summary empty-state";
    $("agent-matrix-summary").innerHTML = `<div class="error-box">${escapeHtml(error.message)}</div>`;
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
  status.textContent = [job.status, `${job.completed_questions}/${job.limit}`, job.current_case_id].filter(Boolean).join(" · ");
  status.className = `status-pill ${job.status === "completed" ? "pass" : job.status === "failed" ? "fail" : "running"}`;
  if (["queued", "running"].includes(job.status)) {
    state.agentMatrix.timer = setTimeout(() => pollAgentMatrixJob(jobId).catch(console.error), MATRIX_JOB_POLL_MS);
    return;
  }
  $("run-agent-matrix").disabled = false;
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
  status.textContent = [job.status, `${job.completed_questions}/${job.limit}`, activeStage, job.current_case_id, "live"].filter(Boolean).join(" · ");
  status.className = "status-pill running";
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
      $("run-agent-matrix").disabled = false;
      await loadAgentMatrix();
      $("agent-matrix-status").textContent = state.agentMatrix.job.status;
      $("agent-matrix-status").className = `status-pill ${state.agentMatrix.job.status === "completed" ? "pass" : "fail"}`;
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
    corpus_id: $("agent-matrix-corpus").value.trim() || DEFAULT_CORPUS,
    no_llm: $("agent-matrix-no-llm").checked,
  });
  state.agentMatrix.job = job;
  await watchAgentMatrixJob(job.id);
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
  if (payload.active_job && ["queued", "running"].includes(payload.active_job.status)) {
    $("research-agent-matrix-status").textContent = payload.active_job.status;
    $("research-agent-matrix-status").className = "status-pill running";
    setTimeout(() => loadResearchAgentMatrix().catch(console.error), MATRIX_JOB_POLL_MS);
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
      if (["queued", "running"].includes(current.status)) {
        setTimeout(() => poll().catch(console.error), MATRIX_JOB_POLL_MS);
        return;
      }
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
  try {
    await loadProductionReadiness();
    const activeTab = document.querySelector(".tab.active")?.dataset.tab;
    if (activeTab === "evaluation") {
      await Promise.all([loadQuestionMatrix(), loadAgentMatrix(), loadAgentLiveJob()]);
    }
    if (activeTab === "agent-chat") await loadAgentChatJob();
    if (activeTab === "ingestion") {
      await maybePollIngestion();
    }
    if (activeTab === "history") {
      await loadHistory();
    }
    setConnectionStatus("UI synchronized");
  } catch (error) {
    setConnectionStatus(`API reconnect pending: ${error.message}`, isTransientFetchError(error) ? "idle" : "error");
  }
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
            <td data-label="File"><strong>${escapeHtml(row.source_filename)}</strong><small>${escapeHtml(documentId)}</small></td>
            <td data-label="Pages">${escapeHtml(row.page_count ?? "")}</td>
            <td data-label="Chunks">${escapeHtml(row.chunk_count ?? 0)}</td>
          </tr>`;
        })
        .join("")}</tbody>
    </table>`;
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
    </dl>`;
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
            <td><button class="secondary-button" type="button" data-ingestion-run="${escapeHtml(row.run_id)}">${selected ? "Selected" : "View steps"}</button></td>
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
  document.querySelectorAll("[data-ingestion-step]").forEach((button) => {
    button.addEventListener("click", () => {
      state.ingestion.selectedStepKey = button.dataset.ingestionStep;
      state.ingestion.followProgress = false;
      renderIngestion();
    });
  });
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
    form.append("corpus_id", $("ingestion-corpus").value.trim() || DEFAULT_CORPUS);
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
    const result = await localPostJson("/local/ingestion-runs/run", { document_ids: documentIds });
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
  const payload = await apiJson("/debug/ingestion-status?limit=200");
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
    documentRow.ingest_status = snapshot.ingest_status;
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
    if (["completed", "failed", "cancelled"].includes(String(snapshot.status).toLowerCase())) {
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
  if (!workspace || !agentLab || agentLab.parentElement === workspace) return;
  const questionMatrix = $("question-matrix-workspace");
  const agentMatrix = $("agent-matrix-workspace");
  const researchAgentMatrix = $("research-agent-matrix-workspace");
  const onsiteAgentEval = $("onsite-agent-eval");
  const verificationLedger = $("verification-ledger");
  agentLab.classList.remove("tab-panel");
  agentLab.classList.add("evaluation-agent-lab");
  if (verificationLedger) {
    verificationLedger.classList.remove("tab-panel");
    verificationLedger.classList.add("evaluation-section", "verification-ledger-inline");
    agentLab.insertBefore(verificationLedger, agentMatrix || null);
  }
  if (questionMatrix) {
    if (researchAgentMatrix) {
      researchAgentMatrix.open = true;
      workspace.insertBefore(researchAgentMatrix, questionMatrix);
    }
    if (onsiteAgentEval) workspace.insertBefore(onsiteAgentEval, questionMatrix);
    if (agentMatrix) {
      agentMatrix.open = true;
      workspace.insertBefore(agentMatrix, questionMatrix);
    }
  }
  workspace.appendChild(agentLab);
}

function promptAnalysisStatus(text, mode = "") {
  const node = $("prompt-analysis-status");
  if (!node) return;
  node.textContent = text;
  node.className = `status-pill ${mode}`.trim();
}

function formatPromptRuntimeValue(value) {
  if (typeof value !== "string") {
    return {
      kind: "JSON",
      text: JSON.stringify(value, null, 2),
    };
  }
  const trimmed = value.trim();
  if (trimmed) {
    try {
      const parsed = JSON.parse(trimmed);
      if (parsed !== null && typeof parsed === "object") {
        return {
          kind: "JSON",
          text: JSON.stringify(parsed, null, 2),
        };
      }
    } catch (_error) {
      // Runtime text is often ordinary prose; only JSON-shaped values are parsed.
    }
  }
  return {
    kind: "Text",
    text: value.replaceAll("\\n", "\n").replaceAll("\\t", "\t"),
  };
}

function promptVariableHtml(variable) {
  const options = Array.isArray(variable.options) && variable.options.length
    ? `<details class="prompt-variable-options"><summary>Options (${variable.options.length})</summary><div>${variable.options.map((option) => `<code>${escapeHtml(option)}</code>`).join("")}</div></details>`
    : "";
  let runtime = "";
  if (variable.runtime_value !== undefined && variable.runtime_value !== null && String(variable.runtime_value) !== "") {
    const formatted = formatPromptRuntimeValue(variable.runtime_value);
    runtime = `<div class="prompt-runtime-data"><span class="prompt-runtime-format">Latest run · ${formatted.kind}</span><pre class="prompt-runtime-value">${escapeHtml(formatted.text)}</pre></div>`;
  }
  return `<li><span class="prompt-variable-name">{{${escapeHtml(variable.name || "value")}}}</span><span class="prompt-variable-label">${escapeHtml(variable.label || "Runtime value")} · ${escapeHtml(variable.type || "structured")}</span>${options}${runtime}</li>`;
}

function promptDetailsHtml(prompt) {
  const variables = Array.isArray(prompt.variables) ? prompt.variables : [];
  const system = String(prompt.system_prompt || "").trim();
  const runtimeValues = prompt.runtime_values || {};
  const knownVariableNames = new Set(variables.map((variable) => variable.name));
  const variablesWithRuntime = variables.map((variable) => ({ ...variable, runtime_value: runtimeValues[variable.name] }));
  const unmappedRuntimeValues = Object.entries(runtimeValues)
    .filter(([name]) => !knownVariableNames.has(name))
    .map(([name, value]) => ({ name, label: "Captured runtime input", type: "structured", runtime_value: value }));
  const displayedVariables = [...variablesWithRuntime, ...unmappedRuntimeValues];
  const runtimeLabel = Object.keys(runtimeValues).length ? " · latest run populated" : "";
  return `<pre class="prompt-template">${escapeHtml(String(prompt.template || "Runtime input: {{runtime_input}}").replaceAll("\\n", "\n"))}</pre>
    <div class="prompt-card-meta"><span>${escapeHtml(prompt.chain || "other")} chain</span><span>${escapeHtml((Array.isArray(prompt.models) && prompt.models.length ? prompt.models : (prompt.model ? [prompt.model] : [])).join(", ") || "model resolved at runtime")}</span><span>${prompt.json_mode ? "JSON output" : "Text output"}</span>${runtimeLabel ? `<span class="prompt-runtime-badge">${runtimeLabel}</span>` : ""}</div>
    <div class="prompt-details-body">${displayedVariables.length ? `<ul class="prompt-variables">${displayedVariables.map(promptVariableHtml).join("")}</ul>` : "<p class=\"muted\">No runtime variables.</p>"}${system ? `<details class="prompt-system"><summary>System instructions</summary><pre>${escapeHtml(system)}</pre></details>` : ""}</div>`;
}

function promptCardHtml(prompt) {
  const observed = Number(prompt.observed_count || 0);
  const variables = Array.isArray(prompt.variables) ? prompt.variables : [];
  return `<article class="prompt-card" data-prompt-search="${escapeHtml([prompt.label, prompt.purpose, prompt.category, prompt.chain, ...variables.map((item) => item.name)].join(" ").toLowerCase())}">
    <div class="prompt-card-header"><div><span class="prompt-category">${escapeHtml(prompt.category || "Inference")}</span><h3>${escapeHtml(prompt.label || prompt.purpose)}</h3><code>${escapeHtml(prompt.purpose || "unspecified")}</code></div><span class="prompt-observed ${observed ? "observed" : "unobserved"}">${observed ? `${observed} call${observed === 1 ? "" : "s"}` : "not observed yet"}</span></div>
    <details class="prompt-card-details" open><summary>View template and variables (${variables.length})</summary>${promptDetailsHtml(prompt)}</details>
  </article>`;
}

function promptFlowNodeHtml(node, depth = 0) {
  const children = Array.isArray(node.children) ? node.children : [];
  const observed = Number(node.observed_count || 0);
  return `<li class="prompt-flow-node depth-${Math.min(depth, 5)}"><details class="prompt-flow-node-details" open><summary class="prompt-flow-node-card"><span class="prompt-flow-marker ${observed ? "observed" : ""}"></span><span><strong>${escapeHtml(node.label || node.purpose)}</strong><code>${escapeHtml(node.purpose || "")}</code></span><span class="prompt-flow-count">${observed ? `${observed}×` : "—"}</span></summary><div class="prompt-flow-node-body">${promptDetailsHtml(node)}</div>${children.length ? `<ul>${children.map((child) => promptFlowNodeHtml(child, depth + 1)).join("")}</ul>` : ""}</details></li>`;
}

function renderPromptAnalysis() {
  const prompts = state.promptAnalysis.prompts || [];
  const filter = String($("prompt-analysis-filter")?.value || "").trim().toLowerCase();
  const visible = prompts.filter((prompt) => !filter || String(prompt.label || "").toLowerCase().includes(filter) || String(prompt.purpose || "").toLowerCase().includes(filter) || String(prompt.category || "").toLowerCase().includes(filter) || (prompt.variables || []).some((variable) => String(variable.name || "").toLowerCase().includes(filter)));
  const list = $("prompt-analysis-list");
  if (list) list.innerHTML = visible.length ? visible.map(promptCardHtml).join("") : `<div class="empty-state">No prompt definitions match this filter.</div>`;
  const flow = $("prompt-analysis-flow");
  if (flow) flow.innerHTML = (state.promptAnalysis.flow || []).length ? `<ul class="prompt-flow-tree">${state.promptAnalysis.flow.map((node) => promptFlowNodeHtml(node)).join("")}</ul>` : `<div class="empty-state">No prompt flow recorded yet.</div>`;
  const chains = new Set(prompts.map((prompt) => prompt.chain).filter(Boolean));
  const observed = prompts.filter((prompt) => Number(prompt.observed_count || 0) > 0).length;
  if ($("prompt-analysis-total")) $("prompt-analysis-total").textContent = String(prompts.length);
  if ($("prompt-analysis-observed")) $("prompt-analysis-observed").textContent = String(observed);
  if ($("prompt-analysis-chains")) $("prompt-analysis-chains").textContent = String(chains.size);
}

async function loadPromptAnalysis() {
  try {
    const includeValues = Boolean($("prompt-analysis-values")?.checked);
    const payload = await apiJson(`/debug/prompts?limit=200&include_unobserved=true&include_values=${includeValues ? "true" : "false"}`);
    state.promptAnalysis.prompts = payload.prompts || [];
    // The API sends the flat catalog; build the tree client-side so the
    // display remains useful even when a new purpose is added at runtime.
    const byPurpose = new Map(state.promptAnalysis.prompts.map((prompt) => [prompt.purpose, { ...prompt, children: [] }]));
    const roots = [];
    byPurpose.forEach((prompt) => {
      const parent = byPurpose.get(prompt.parent);
      if (parent) parent.children.push(prompt);
      else roots.push(prompt);
    });
    state.promptAnalysis.flow = roots;
    renderPromptAnalysis();
    promptAnalysisStatus(`${payload.observed_count || 0} observed · ${payload.total_count || 0} unique${payload.values_included ? " · latest values loaded" : ""}`, payload.observed_count ? "pass" : "");
  } catch (error) {
    promptAnalysisStatus("Catalog unavailable", "fail");
    const list = $("prompt-analysis-list");
    if (list) list.innerHTML = `<div class="empty-state">Prompt catalog unavailable: ${escapeHtml(error.message)}</div>`;
  }
}

function setupTabs() {
  const initialTab = "overview";
  document.querySelectorAll(".tab").forEach((item) => item.classList.toggle("active", item.dataset.tab === initialTab));
  document.querySelectorAll(".tab-panel").forEach((item) => item.classList.toggle("active", item.id === initialTab));
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((item) => item.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((item) => item.classList.remove("active"));
      tab.classList.add("active");
      $(tab.dataset.tab).classList.add("active");
      if (tab.dataset.tab === "evaluation") {
        loadQuestionMatrix();
        loadAgentMatrix();
        loadOnsiteAgentEval().catch(console.error);
        loadAgentLiveJob().catch(console.error);
        if (tab.dataset.scrollTarget) {
          requestAnimationFrame(() => $(tab.dataset.scrollTarget)?.scrollIntoView({ behavior: "smooth", block: "start" }));
        }
      }
      if (tab.dataset.tab === "agent-chat") loadAgentChatJob().catch(console.error);
      if (tab.dataset.tab === "ingestion") maybePollIngestion();
      if (tab.dataset.tab === "prompt-analysis") loadPromptAnalysis().catch(console.error);
      if (tab.dataset.tab === "history") loadHistory();
      if (tab.dataset.tab === "overview") startOverviewPolling();
    });
  });
}

let overviewTimer = null;
let overviewModelEvents = [];
function overviewStatus(value) {
  const status = String(value || "unknown").toLowerCase();
  return `<span class="status-pill ${status === "completed" || status === "complete" ? "pass" : status === "failed" || status === "error" ? "fail" : "running"}">${escapeHtml(status)}</span>`;
}
async function refreshOverview() {
  const activity = $("overview-activity");
  const runs = $("overview-runs");
  const log = $("overview-log");
  if (!activity || !runs) return;
  const sources = await Promise.allSettled([
    localJson("/local/question-matrix?summary=1"),
    localJson("/local/agent-matrix"),
    localJson("/local/agent-runs/current"),
    localJson("/local/ingestion-runs"),
    localJson("/local/activity-log"),
    localJson("/local/model-output"),
  ]);
  const [matrix, agentMatrix, agent, ingestion, activityLog, modelOutput] = sources.map((item) => item.status === "fulfilled" ? item.value : null);
  overviewModelEvents = modelOutput?.events || [];
  const items = [
    ["Ingestion / metadata", ingestion?.active_run || ingestion?.latest_run || ingestion?.active || null, "ingestion"],
    ["Full evaluation matrix", matrix?.active_job || matrix?.job || null, "evaluation"],
    ["Agent batch tests", agentMatrix?.active_job || agentMatrix?.job || null, "agent-matrix"],
    ["Agent retrieval", agent?.active_job || agent?.job || null, "agent"],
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
  activity.innerHTML = items.map(([label, job]) => `<article class="metric-card overview-card"><div class="overview-card-summary"><span class="muted">${escapeHtml(label)}</span><strong>${job ? escapeHtml(job.stage || job.current_stage || job.status || "active") : "Idle"}</strong><small>${job ? overviewStatus(job.status || "running") : "No active run"}</small></div><pre class="overview-card-output" data-overview-output>${escapeHtml(outputFor(job))}</pre></article>`).join("");
  activity.querySelectorAll("[data-overview-output]").forEach((node) => { node.scrollTop = node.scrollHeight; });
  const modelLines = overviewModelEvents.slice(-12).map((event) => `[${event.model || "model"}] ${event.purpose || event.kind}: ${event.output_preview || event.status || ""}`);
  const modelPanel = $("overview-model-output");
  if (modelPanel) { modelPanel.textContent = modelLines.join("\n") || "Waiting for structured model output…"; modelPanel.scrollTop = modelPanel.scrollHeight; }
  const improvementPanel = $("overview-improvement-loop");
  if (improvementPanel) {
    try {
      const improvement = await localJson("/local/improvement-loop");
      const records = improvement.records || [];
      improvementPanel.innerHTML = records.length ? records.map((record) => {
        const summary = record.summary || {};
        const clusters = Object.entries(summary.failure_classes || {}).map(([key, value]) => `${key}: ${value}`).join(" · ") || "no failures";
        const handoff = record.handoff || {};
        const actions = handoff.available_actions || [];
        const selectedAction = (record.review || {}).selected_action || "";
        const actionButtons = actions.map((action) => `<div class="improvement-action-choice"><button type="button" class="improvement-action-button ${selectedAction === action.id ? "selected" : ""}" data-improvement-action="${escapeHtml(record.run_id || "")}" data-improvement-action-id="${escapeHtml(action.id)}">${escapeHtml(action.label)}</button><small>${escapeHtml(action.description || "")}</small></div>`).join("");
        return `<article class="improvement-record"><div class="improvement-record-header"><div><strong>${escapeHtml(record.run_id || "unknown run")}</strong><small>${escapeHtml(record.dataset || "")}</small></div><span class="improvement-status">${escapeHtml(handoff.status || "pending_review")}</span></div><div class="improvement-summary"><div><span>Result</span><strong>${summary.passed_cases || 0} / ${summary.total_cases || 0} passed</strong></div><div><span>Failures</span><strong>${summary.failed_cases || 0}</strong></div></div><div class="improvement-clusters"><span>Failure clusters</span><strong>${escapeHtml(clusters)}</strong></div><div class="improvement-next"><span>Next step</span><p>${escapeHtml(handoff.next_action || handoff.recommended_next_step || "Review the failure evidence before proceeding.")}</p></div><div class="improvement-actions"><strong>Choose the next Codex action</strong>${actionButtons}</div><div class="improvement-confirmation" data-improvement-confirmation="${escapeHtml(record.run_id || "")}">${selectedAction ? `Selected: ${escapeHtml(selectedAction)} · ready to return to Codex` : "No action selected"}</div><button type="button" data-improvement-save="${escapeHtml(record.run_id || "")}">Confirm and return selection to Codex</button></article>`;
      }).join("") : "No improvement records yet.";
      improvementPanel.querySelectorAll("[data-improvement-action-id]").forEach((button) => button.addEventListener("click", () => {
        const runId = button.dataset.improvementAction;
        improvementPanel.querySelectorAll(`[data-improvement-action="${CSS.escape(runId)}"]`).forEach((item) => item.classList.remove("selected"));
        button.classList.add("selected");
        const confirmation = button.closest(".overview-list-item")?.querySelector("[data-improvement-confirmation]");
        if (confirmation) confirmation.textContent = `Selected: ${button.dataset.improvementActionId} · ready to return to Codex`;
      }));
      improvementPanel.querySelectorAll("[data-improvement-save]").forEach((button) => button.addEventListener("click", async () => {
        const runId = button.dataset.improvementSave;
        const action = button.closest(".overview-list-item")?.querySelector(".improvement-action-button.selected")?.dataset.improvementActionId || "";
        button.disabled = true;
        try {
          if (!action) throw new Error("Choose a next Codex action first");
          const saved = await localPostJson("/local/improvement-loop/review", { run_id: runId, status: "approved", selected_action: action });
          button.textContent = saved.codex_received ? "Selection received by Codex" : "Selection saved";
          if (action === "target_retrieval") {
            const current = await localJson("/local/question-matrix");
            if (!current.active_job) await localPostJson("/local/question-matrix/run", { mode: "all_bank", column: "retrieval", use_model_judge: true, stop_on_answer_failure: false });
          }
          await refreshOverview();
        }
        catch (error) { button.textContent = "Save failed"; console.error(error); }
        finally { button.disabled = false; }
      }));
    } catch (error) { improvementPanel.textContent = `Improvement loop unavailable: ${error.message}`; }
  }
  const activeRows = items.filter(([, job]) => job).map(([label, job]) => `<tr><td>${escapeHtml(label)}</td><td>${escapeHtml(job.id || job.run_id || "—")}</td><td>${overviewStatus(job.status || "running")}</td><td>${escapeHtml(job.stage || job.current_stage || job.progress || "—")}</td></tr>`);
  runs.innerHTML = activeRows.length ? `<table><thead><tr><th>Workspace</th><th>Run</th><th>Status</th><th>Stage / progress</th></tr></thead><tbody>${activeRows.join("")}</tbody></table>` : `<div class="empty-state">No active processes.</div>`;
  const events = (activityLog?.events || []).slice(0, 30);
  log.innerHTML = events.length ? `<ol>${events.map((event) => `<li><time>${escapeHtml(event.timestamp || event.created_at || "")}</time><strong>${escapeHtml(event.workflow || "run")}</strong><span>${escapeHtml(event.phase || "update")}</span><small>${escapeHtml(event.run_id || "")}</small></li>`).join("")}</ol>` : `<div class="empty-state">No durable activity events yet.</div>`;
  $("overview-updated").textContent = `Updated ${new Date().toLocaleTimeString()}`;
}
function startOverviewPolling() {
  refreshOverview().catch(console.error);
  if (!overviewTimer) overviewTimer = setInterval(() => refreshOverview().catch(console.error), 2000);
}

function setupEvaluationSubtabs() {
  const views = [
    "question-matrix-workspace",
    "agent-matrix-workspace",
    "research-agent-matrix-workspace",
    "agent-lab",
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
    });
  });
  let savedView = "question-matrix-workspace";
  try { savedView = JSON.parse(localStorage.getItem(AGENT_EVAL_SELECTIONS_KEY) || "{}").view || savedView; } catch {}
  activate(views.includes(savedView) ? savedView : "question-matrix-workspace");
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

async function init() {
  startOverviewPolling();
  const evaluationFixtureMode = new URLSearchParams(window.location.search).get("evaluationFixture");
  setupEvaluationWorkspace();
  setupEvaluationSubtabs();
  document.body.classList.toggle(
    "fixture-agent-matrix-focus",
    Boolean(evaluationFixtureMode) && new URLSearchParams(window.location.search).get("focus") === "agent-matrix",
  );
  setupTabs();
  $("prompt-analysis-refresh")?.addEventListener("click", () => loadPromptAnalysis().catch(console.error));
  $("prompt-analysis-filter")?.addEventListener("input", renderPromptAnalysis);
  $("prompt-analysis-values")?.addEventListener("change", () => loadPromptAnalysis().catch(console.error));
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
  $("agent-chat-clear-memory").addEventListener("click", () => clearAgentChatMemory().catch(console.error));
  $("agent-chat-show-trace").addEventListener("change", renderAgentChat);
  setupAgentChatSuggestions();
  $("run-agent-test").addEventListener("click", () => runAgentTest().catch((error) => {
    $("run-agent-test").disabled = false;
    $("agent-lab-status").textContent = error.message;
    $("agent-lab-status").className = "status-pill fail";
  }));
  $("run-agent-matrix").addEventListener("click", () => runAgentMatrix().catch((error) => {
    $("run-agent-matrix").disabled = false;
    $("agent-matrix-status").textContent = error.message;
    $("agent-matrix-status").className = "status-pill fail";
  }));
  $("refresh-agent-matrix").addEventListener("click", loadAgentMatrix);
  $("replay-agent-matrix-fixture").addEventListener("click", replayAgentMatrixFixture);
  $("run-research-agent-matrix").addEventListener("click", runResearchAgentMatrix);
  $("refresh-research-agent-matrix").addEventListener("click", () => loadResearchAgentMatrix().catch(console.error));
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
  const initialLoads = [
    loadCorpora(),
    ...(evaluationFixtureMode ? [] : [loadProductionReadiness(), loadQuestionMatrix(), loadAgentMatrix(), loadResearchAgentMatrix(), loadAgentLiveJob(), loadAgentChatJob(), loadPromptAnalysis()]),
  ];
  Promise.allSettled(initialLoads).then((results) => {
    const failure = results.find((result) => result.status === "rejected");
    if (failure) {
      setConnectionStatus(`View sync pending: ${failure.reason?.message || failure.reason}`, "idle");
      return;
    }
    setConnectionStatus("UI synchronized");
  });
}

window.addEventListener("online", recoverAfterPageReturn);
window.addEventListener("pageshow", (event) => {
  if (event.persisted) recoverAfterPageReturn();
});
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") recoverAfterPageReturn();
});

document.querySelector('link[href^="/styles.css"]').href = `/styles.css?v=${ASSET_VERSION}`;

init();
