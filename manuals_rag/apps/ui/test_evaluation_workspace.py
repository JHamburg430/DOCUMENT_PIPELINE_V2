import json
import unittest
from pathlib import Path


UI_DIR = Path(__file__).resolve().parent


class EvaluationWorkspaceContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (UI_DIR / "index.html").read_text(encoding="utf-8")
        cls.js = (UI_DIR / "app.js").read_text(encoding="utf-8")
        cls.css = (UI_DIR / "styles.css").read_text(encoding="utf-8")
        cls.server = (UI_DIR / "server.py").read_text(encoding="utf-8")
        cls.fixture = json.loads(
            (UI_DIR / "fixtures" / "evaluation-realtime.json").read_text(encoding="utf-8")
        )

    def test_unified_workspace_retains_all_agent_lab_controls(self):
        self.assertIn('data-tab="evaluation"', self.html)
        self.assertNotIn('data-tab="agent-lab"', self.html)
        for element_id in (
            "pipeline-component-suite",
            "question-matrix-workspace",
            "agent-lab",
            "run-agent-test",
            "agent-results",
        ):
            self.assertIn(f'id="{element_id}"', self.html)
        for removed_id in ("agent-matrix-workspace", "research-agent-matrix-workspace", "retrieval-policy-learning-workspace"):
            self.assertNotIn(f'id="{removed_id}"', self.html)
        self.assertIn("function setupEvaluationWorkspace()", self.js)
        self.assertNotIn("workspace.insertBefore(agentMatrix, questionMatrix)", self.js)
        self.assertIn("agentLab.hidden = true", self.js)
        self.assertIn("verificationLedger.hidden = true", self.js)

    def test_optional_onsite_eval_loader_cannot_break_unified_workspace(self):
        self.assertIn('if (!$("onsite-agent-eval")) return;', self.js)
        self.assertIn('if (!button) return;', self.js)

    def test_complete_pipeline_evaluation_is_the_primary_evaluation_surface(self):
        self.assertIn("Complete pipeline evaluation", self.html)
        self.assertIn('id="pipeline-component-suite"', self.html)
        self.assertIn('data-eval-view="pipeline-component-suite"', self.html)
        self.assertIn('data-eval-view="question-matrix-workspace"', self.html)
        self.assertIn("Component evaluations", self.html)
        self.assertIn("Full agent evaluation", self.html)
        self.assertIn('id="run-pipeline-component-suite"', self.html)
        self.assertIn('id="run-full-agent-evaluation"', self.html)
        self.assertNotIn("pipeline-lexical-verification", self.html)
        self.assertNotIn("matrix-generation-controls", self.html)
        self.assertNotIn('id="matrix-run-all-bank"', self.html)
        self.assertNotIn("Agent Backend Comparison", self.html)
        self.assertNotIn("Research-Agent Acceptance", self.html)
        self.assertIn("terminalRows === rows.length", self.js)
        self.assertIn("Question-pipeline diagnostics", self.html)
        self.assertIn("Unscored stages stay hidden", self.html)

    def test_pipeline_loading_and_run_feedback_are_visible_and_duplicate_safe(self):
        self.assertIn('id="ui-activity-indicator"', self.html)
        self.assertIn('id="pipeline-suite-load-status"', self.html)
        self.assertIn('id="pipeline-suite-run-feedback"', self.html)
        self.assertIn('class="ui-loading-mark"', self.html)
        self.assertIn("component checks can run independently", self.js)
        self.assertIn("a duplicate matrix run will not be started", self.js)
        self.assertIn("runRequested", self.js)
        self.assertIn("beginUiActivity", self.js)

    def test_pipeline_component_cards_expose_scored_blank_total_and_evidence_provenance(self):
        self.assertIn("function pipelineComponentDisplay", self.js)
        self.assertIn("summary.readiness", self.js)
        self.assertIn("scored · ${blank} not applicable · ${total} total", self.js)
        self.assertIn("mean_duration_ms", self.js)
        self.assertIn("Authority:", self.js)
        self.assertIn("formatPipelineTimestamp", self.js)
        self.assertIn("Updated ${formatPipelineTimestamp", self.js)

    def test_pipeline_component_controls_expose_real_category_evaluations(self):
        self.assertIn('component.runMode || component.run_mode || "full"', self.js)
        self.assertIn("Run category eval", self.js)
        self.assertIn("function runPipelineEvaluation(column)", self.js)
        self.assertIn('startMatrixJob({ mode: "column", column: stage })', self.js)
        self.assertNotIn("focus unavailable", self.js)

    def test_pipeline_evaluation_has_expandable_component_and_agent_categories(self):
        for element_id in (
            "run-full-agent-evaluation",
            "pipeline-agent-evaluations",
            "pipeline-agent-evaluation-categories",
        ):
            self.assertIn(f'id="{element_id}"', self.html)
        self.assertIn('class="pipeline-component-card', self.js)
        self.assertIn('class="pipeline-eval-row', self.js)
        self.assertIn("PIPELINE_AGENT_CATEGORIES", self.js)
        self.assertIn("function runAgentDiagnosticCategory(categoryId)", self.js)
        self.assertIn("data-run-agent-category", self.js)
        self.assertIn("function runFullAgentEvaluation()", self.js)
        self.assertIn('evaluation_engine: "react_controller"', self.js)

    def test_pipeline_watchers_reset_on_view_lifecycle_and_corpus_changes(self):
        self.assertIn('"pipeline-component-suite"].forEach(closeRunEventStream)', self.js)
        self.assertIn('state.pipelineSuite.watchedJobId = ""', self.js)
        self.assertIn('window.addEventListener("pagehide"', self.js)
        self.assertIn("stopEvaluationRealtimeWatchers();\n  stopAuthenticatedActivity();", self.js)
        self.assertIn("state.pipelineSuite.scopeVersion += 1", self.js)
        self.assertIn("requestScopeVersion !== state.pipelineSuite.scopeVersion", self.js)
        self.assertIn("String(payload?.corpus_id || \"\") !== requestCorpusId", self.js)

    def test_pipeline_starts_with_one_top_level_view(self):
        self.assertNotIn('<section id="evaluation" class="tab-panel active">', self.html)
        self.assertIn('<section id="overview" class="tab-panel active">', self.html)

    def test_workbench_answer_cards_have_explicit_contrast(self):
        self.assertIn(".agent-chat-shell .agent-chat-message.assistant-message", self.css)
        self.assertIn("background: #f8fafc", self.css)
        self.assertIn(".agent-chat-shell .agent-chat-message.assistant-message .answer-text", self.css)
        self.assertIn("background: #ffffff", self.css)
        self.assertIn("color: #0f172a", self.css)
        self.assertIn(".agent-chat-shell .agent-chat-message.assistant-message .warning-box", self.css)

    def test_workbench_ready_badge_has_dark_header_contrast(self):
        self.assertIn('id="agent-chat-status" class="status-pill">Ready</span>', self.html)
        self.assertIn("#agent-chat-status.status-pill:not(.running):not(.pass):not(.fail)", self.css)
        self.assertIn("background: #123c46;", self.css)
        self.assertIn("border-color: var(--wb-accent", self.css)

    def test_repair_feedback_options_are_aligned_selectable_cards(self):
        self.assertIn('class="agent-repair-feedback-option"', self.js)
        self.assertIn("grid-template-columns: repeat(2, minmax(0, 1fr));", self.css)
        self.assertIn("grid-template-columns: 1.15rem minmax(0, 1fr);", self.css)
        self.assertIn(".agent-repair-feedback-option:has(input:checked)", self.css)
        self.assertIn("accent-color: #0b7285;", self.css)

    def test_workbench_run_all_questions_has_live_output_and_global_numbering(self):
        self.assertIn('id="agent-chat-question-run-output"', self.html)
        messages_start = self.html.index('id="agent-chat-messages"')
        output_start = self.html.index('id="agent-chat-question-run-output"')
        drawer_start = self.html.index('id="agent-question-drawer-panel"')
        composer_start = self.html.index('id="agent-chat-form"')
        self.assertGreater(output_start, messages_start)
        self.assertGreater(output_start, drawer_start)
        self.assertLess(output_start, composer_start)
        self.assertIn("function renderAgentQuestionRunOutput", self.js)
        self.assertIn("function renderAgentQuestionMatrixDiagnostics", self.js)
        self.assertIn("renderAgentQuestionMatrixDiagnostics(job)", self.js)
        self.assertIn('"step_started", "step_completed"', self.js)
        self.assertIn("async function adoptExistingQuestionMatrixJob", self.js)
        self.assertIn("Matrix job\\s+", self.js)
        self.assertIn("const isBatchRun", self.js)
        self.assertIn("Evaluation ${job.status}", self.js)
        self.assertIn('"case_completed"', self.js)
        self.assertIn("const existingQuestionCount", self.js)
        self.assertIn('"total_questions": total_questions', self.server)
        self.assertIn('"completed_questions": 0', self.server)
        self.assertIn('"question_number": global_question_number', self.server)
        self.assertIn('"question_number": len(rows) + 1', self.server)
        self.assertIn('evaluation_engine', self.server)
        self.assertIn('"react_controller"', self.server)
        self.assertIn('def _run_react_controller_stream', self.server)
        self.assertIn('f"{API_BASE}/agent/stream"', self.server)
        self.assertIn('controller_source": "react_agent"', self.server)
        self.assertIn('Current ReAct evidence controller', self.js)
        self.assertIn('const displayEvent =', self.js)

    def test_live_question_output_uses_the_conversation_as_its_scroll_surface(self):
        self.assertIn('const questionRunOutput = `', self.js)
        self.assertIn('renderAgentQuestionRunOutput(state.matrixJob);', self.js)
        self.assertIn('.agent-chat-messages > .agent-chat-question-run-output', self.css)
        self.assertIn('.agent-chat-question-run-list { display: grid; gap: 0.3rem; margin: 0;', self.css)

    def test_live_question_progress_uses_terminal_events_when_snapshot_lags(self):
        self.assertIn("function questionMatrixProgress", self.js)
        self.assertIn('event?.event !== "case_completed"', self.js)
        self.assertIn("const completed = Math.max", self.js)
        self.assertIn("const progress = questionMatrixProgress", self.js)
        self.assertIn("${progress.completed}", self.js)

    def test_connection_status_is_visible_and_time_bounded(self):
        self.assertIn('id="connection-status" class="connection-status running"', self.html)
        self.assertIn('data-connection-message', self.html)
        self.assertIn('data-connection-elapsed', self.html)
        self.assertIn("FETCH_REQUEST_TIMEOUT_MS = 30000", self.js)
        self.assertIn("connectionStatusTimer", self.js)
        self.assertIn("Connection interrupted; retrying", self.js)
        self.assertIn(".connection-spinner", self.css)
        self.assertIn("@keyframes connection-spin", self.css)
        self.assertIn("connection-status.ready", self.css)
        self.assertIn("API temporarily unavailable (", self.js)
        self.assertIn('if (document.querySelector(".tab.active")?.dataset.tab !== "evaluation") return;', self.js)
        self.assertIn('function stopOverviewPolling()', self.js)

    def test_ui_overload_returns_retryable_http_response_instead_of_empty_socket(self):
        server = (UI_DIR / "server.py").read_text(encoding="utf-8")
        self.assertIn("HTTP/1.0 503 Service Unavailable", server)
        self.assertIn('b"Retry-After: 2\\r\\n"', server)
        self.assertIn("UI request capacity is temporarily busy", server)
        self.assertIn("self.shutdown_request(request)", server)

    def test_haystack_studio_yaml_bridge_is_exposed_as_inspection_only(self):
        for element_id in (
            "haystack-open-studio",
            "haystack-download-yaml",
            "haystack-studio-yaml",
            "haystack-pipeline-selector",
            "haystack-pipeline-import-status",
        ):
            self.assertIn(f'id="{element_id}"', self.html)
        self.assertIn('const HAYSTACK_STUDIO_URL = "https://studio.deepset.ai/"', self.js)
        self.assertIn("/local/haystack-pipelines/import", self.js)
        self.assertIn("/local/haystack-pipelines", self.js)
        self.assertIn('window.open(HAYSTACK_STUDIO_URL, "_blank", "noopener,noreferrer")', self.js)
        self.assertIn("imported_pipeline_metadata", self.server)
        self.assertIn('parsed.path == "/local/haystack-pipelines/import"', self.server)
        self.assertIn("Imported pipelines are not activated", self.html)

    def test_short_polling_requests_are_explicitly_closed(self):
        server = (UI_DIR / "server.py").read_text(encoding="utf-8")
        self.assertIn("def parse_request(self) -> bool:", server)
        self.assertIn("self.close_connection = True", server)

    def test_evaluation_refreshes_are_single_flight_and_streams_stop_off_view(self):
        self.assertIn("questionMatrixLoadPromise", self.js)
        self.assertIn("async function loadQuestionMatrixOnce()", self.js)
        self.assertIn("const LOCAL_GET_MAX_CONCURRENCY = 8", self.js)
        self.assertIn("const localGetInFlight = new Map()", self.js)
        self.assertIn("function pumpLocalGetQueue()", self.js)
        self.assertIn("const retryAfterSeconds = Number(response.headers.get(\"Retry-After\"))", self.js)
        self.assertIn("const OVERVIEW_POLL_MS = 5000", self.js)
        self.assertIn("const QUESTION_MATRIX_REFRESH_MS = 5000", self.js)
        self.assertIn("const AGENT_CHAT_LIVE_POLL_MS = 2000", self.js)
        self.assertIn("function stopEvaluationRealtimeWatchers()", self.js)
        self.assertIn('if (tab.dataset.tab !== "evaluation") stopEvaluationRealtimeWatchers();', self.js)
        self.assertIn('document.addEventListener("visibilitychange"', self.js)

    def test_diagnostics_column_fills_workbench_without_pushing_stage_rail(self):
        self.assertIn("grid-template-rows: minmax(0, 1fr) 58px !important;", self.css)
        self.assertIn("gap: 0 !important;", self.css)
        self.assertIn(".agent-diagnostics-column > .agent-diagnostics-fixed", self.css)
        self.assertIn(".agent-chat-live-diagnostics", self.css)
        self.assertIn("max-height: none !important;", self.css)
        self.assertIn("border-radius: 0 0 10px 10px !important;", self.css)
        self.assertIn('data-agent-diagnostics-divider', self.js)
        self.assertIn('function setupAgentDiagnosticsDivider()', self.js)
        self.assertIn('AGENT_DIAGNOSTICS_SPLIT_KEY', self.js)
        self.assertIn('grid-template-rows: minmax(0, var(--rag-diagnostics-notebook-fr, 44fr)) 10px minmax(0, var(--rag-diagnostics-controller-fr, 56fr)) !important;', self.css)
        self.assertIn('.agent-diagnostics-divider.is-dragging', self.css)

    def test_diagnostics_split_has_definite_flex_height_and_touch_hit_area(self):
        self.assertIn('display: flex !important;', self.css)
        self.assertIn('flex: var(--rag-diagnostics-notebook-fr, 44) 1 0 !important;', self.css)
        self.assertIn('flex: var(--rag-diagnostics-controller-fr, 56) 1 0 !important;', self.css)
        self.assertIn('min-height: 16px !important;', self.css)
        self.assertIn('pointer-events: auto !important;', self.css)
        self.assertIn('panel.style.setProperty("--rag-diagnostics-notebook-fr", String(safe))', self.js)
        self.assertIn('panel.style.setProperty("--rag-diagnostics-controller-fr", String(100 - safe))', self.js)
        self.assertIn('panels.classList.add("is-resizing")', self.js)
        self.assertIn('panels.classList.remove("is-resizing")', self.js)

    def test_answer_cards_distinguish_validator_rejection_from_accepted_fallback(self):
        self.assertIn("function renderAnswerValidationOutcome", self.js)
        self.assertIn("Grounded fallback accepted", self.js)
        self.assertIn("fallback_accepted", self.js)
        self.assertIn("answer_evidence_overlap", self.js)
        self.assertIn(".answer-validation-outcome.accepted", self.css)

    def test_workbench_conversation_expands_without_composer_overlap(self):
        self.assertIn("display: flex;", self.css)
        self.assertIn("min-height: calc(100vh - 150px);", self.css)
        self.assertIn(".agent-workbench-grid .agent-chat-column .agent-chat-messages", self.css)
        self.assertIn("max-height: none;", self.css)

    def test_expanded_trace_has_notebook_and_combined_controller_state_with_inner_scroll_only(self):
        self.assertIn('aria-label="Live notebook and controller state"', self.js)
        self.assertIn("function renderLiveControllerState(run)", self.js)
        self.assertIn('class="live-controller-state"', self.js)
        self.assertIn('data-controller-state', self.js)
        self.assertIn('Controller state', self.js)
        self.assertIn("renderLiveCompletionLedger(run, { embedded: true })", self.js)
        self.assertIn("renderLiveControllerLog(run, { embedded: true })", self.js)
        self.assertIn('class="live-completion-ledger"', self.js)
        self.assertIn('class="live-controller-log"', self.js)
        self.assertIn("grid-template-rows: minmax(0, 1fr) minmax(0, 1.25fr) !important;", self.css)
        self.assertIn(".controller-state-body", self.css)
        self.assertIn(".completion-ledger-scroll", self.css)
        self.assertIn(".controller-log-scroll", self.css)
        self.assertIn("overflow-y: auto !important;", self.css)
        self.assertIn("overflow: hidden !important;", self.css)

    def test_controller_log_is_structured_and_does_not_expose_hidden_reasoning(self):
        self.assertIn("Structured decisions, tool calls, and gate transitions", self.js)
        self.assertIn("controller-log-payload", self.js)
        self.assertIn("Hidden chain-of-thought is not exposed", self.js)

    def test_completion_ledger_details_use_compact_action_rail(self):
        self.assertIn('class="completion-ledger-summary-row"', self.js)
        self.assertIn('class="completion-ledger-details"', self.js)
        self.assertIn('<summary>Retained context ·', self.js)
        self.assertIn('<summary>Structured state</summary>', self.js)
        self.assertIn(".completion-ledger-details", self.css)
        self.assertIn("margin-left: auto;", self.css)
        self.assertIn(".completion-ledger-details details[open] > :not(summary)", self.css)

    def test_expanded_phone_diagnostics_preserve_answer_glance_without_outer_scroll(self):
        self.assertIn('class="trace-answer-glance"', self.js)
        self.assertIn("grid-template-rows: minmax(0, 1fr) !important;", self.css)
        self.assertIn(".agent-chat-message.assistant-message:has(.agent-chat-trace[open]) .agent-chat-trace[open]", self.css)
        self.assertIn("overflow: hidden !important;", self.css)
        self.assertIn("flex: 0 0 min(280px, 34dvh) !important;", self.css)
        self.assertIn(".completion-ledger-scroll", self.css)
        self.assertIn(".controller-log-scroll", self.css)
        self.assertIn("overflow-y: auto;", self.css)
        self.assertIn("position: sticky;", self.css)
        self.assertIn("bottom: 0;", self.css)

    def test_live_notebook_and_controller_have_bounded_independent_scroll(self):
        self.assertIn('data-agent-notebook-list', self.js)
        self.assertIn('data-live-controller', self.js)
        self.assertIn('function pinLiveTracePanelsToLatest()', self.js)
        self.assertIn('pinLiveTracePanelsToLatest();', self.js)
        self.assertIn('.agent-chat-message.assistant-message .agent-notebook-list', self.css)
        self.assertIn('.agent-chat-message.assistant-message .live-controller', self.css)
        self.assertIn('max-height: min(66vh, 600px);', self.css)
        self.assertIn('overflow-y: auto;', self.css)

    def test_expanded_trace_shares_conversation_viewport_between_notebook_and_controller(self):
        self.assertIn('.agent-chat-message.assistant-message .agent-chat-trace[open]', self.css)
        self.assertIn('height: min(70vh, 680px);', self.css)
        self.assertIn('.agent-chat-trace[open] > .agent-notebook', self.css)
        self.assertIn('.agent-chat-trace[open] > .live-controller', self.css)
        self.assertIn('flex: 1 1 0;', self.css)

    def test_workbench_uses_full_viewport_shell_with_compact_composer(self):
        self.assertIn('#agent-chat.tab-panel.active {', self.css)
        self.assertIn('height: calc(100dvh - 172px);', self.css)
        self.assertIn('#agent-chat.tab-panel.active .agent-chat-column {', self.css)
        self.assertIn('flex-direction: column;', self.css)
        self.assertIn('#agent-chat.tab-panel.active .agent-chat-column > .agent-chat-messages {', self.css)
        self.assertIn('flex: 1 1 auto;', self.css)
        self.assertIn('overflow-y: auto;', self.css)
        self.assertIn('#agent-chat.tab-panel.active .agent-chat-column > .agent-chat-composer {', self.css)
        self.assertIn('max-height: 54px;', self.css)
        self.assertIn(':has(.agent-chat-trace[open])', self.css)

    def test_live_notebook_and_completion_ledger_use_a_fixed_two_row_split(self):
        self.assertIn('class="agent-trace-live-panels"', self.js)
        self.assertIn('.agent-trace-live-panels', self.css)
        self.assertIn('grid-template-rows: minmax(0, 1fr) minmax(0, 1fr);', self.css)
        self.assertIn('.agent-trace-live-panels > .agent-notebook', self.css)
        self.assertIn('.agent-trace-live-panels > .live-controller', self.css)
        self.assertIn('max-height: none;', self.css)

    def test_phone_workbench_can_use_the_full_device_viewport(self):
        self.assertIn('id="agent-chat-exit-fullscreen"', self.html)
        self.assertIn('agent-workbench-fullscreen', self.js)
        self.assertIn('.agent-workbench-fullscreen .topbar', self.css)
        self.assertIn('.agent-workbench-fullscreen .production-readiness', self.css)
        self.assertIn('height: 100dvh;', self.css)
        self.assertIn('position: fixed;', self.css)

    def test_phone_trace_grid_keeps_completion_ledger_mounted(self):
        self.assertIn('grid-template-rows: auto auto minmax(110px, 1fr) auto minmax(40px, auto);', self.css)
        self.assertIn('> .agent-trace-live-panels {', self.css)
        self.assertIn('grid-row: 5;', self.css)
        self.assertIn('.agent-trace-live-panels > .live-controller', self.css)

    def test_phone_assistant_card_bounds_trace_before_answer_and_sources(self):
        self.assertIn('grid-template-rows: minmax(260px, 1fr) auto auto auto auto auto;', self.css)
        self.assertIn('assistant-message:has(.agent-chat-trace[open])', self.css)
        self.assertIn('grid-row: 1;', self.css)
        self.assertIn('height: auto !important;', self.css)

    def test_outer_conversation_owns_viewport_and_pins_composer(self):
        self.assertIn('> .agent-workbench-grid > .agent-chat-column {', self.css)
        self.assertIn('height: 100% !important;', self.css)
        self.assertIn('max-height: 100% !important;', self.css)
        self.assertIn('> .agent-workbench-grid > .agent-chat-column > .agent-chat-messages {', self.css)
        self.assertIn('flex: 1 1 auto !important;', self.css)
        self.assertIn('> .agent-workbench-grid > .agent-chat-column > .agent-chat-composer {', self.css)
        self.assertIn('position: sticky !important;', self.css)
        self.assertIn('inset-block-end: 0 !important;', self.css)
        self.assertIn('max-height: 96px !important;', self.css)

    def test_workbench_uses_visible_persistent_drag_resizers(self):
        for key in ("readiness", "hero", "composer"):
            self.assertIn(f'data-layout-resizer="{key}"', self.html)
            self.assertIn('class="workbench-resizer', self.html)
            self.assertIn('aria-valuemin=', self.html)
            self.assertIn('aria-valuemax=', self.html)
        self.assertNotIn('class="agent-chat-layout-controls"', self.html)
        self.assertNotIn('type="range"', self.html)
        self.assertIn('const AGENT_CHAT_SPLIT_KEY = "manuals-rag-agent-chat-splits-v1";', self.js)
        self.assertIn("function applyAgentChatSplits", self.js)
        self.assertIn("function persistAgentChatSplits", self.js)
        self.assertIn("function setupWorkbenchResizers", self.js)
        self.assertIn("setPointerCapture", self.js)
        self.assertIn("localStorage.setItem(AGENT_CHAT_SPLIT_KEY", self.js)
        self.assertIn("--rag-hero-split", self.css)
        self.assertIn("--rag-composer-split", self.css)
        self.assertIn("cursor: row-resize", self.css)

    def test_workbench_has_persistent_draggable_conversation_diagnostics_divider(self):
        self.assertIn('data-agent-workbench-divider', self.html)
        self.assertIn('role="separator"', self.html)
        self.assertIn('aria-orientation="vertical"', self.html)
        self.assertIn('const AGENT_WORKBENCH_WIDTH_KEY = "manuals-rag-agent-workbench-width-v1";', self.js)
        self.assertIn("function setupAgentWorkbenchDivider()", self.js)
        self.assertIn("setPointerCapture", self.js)
        self.assertIn("localStorage.setItem(AGENT_WORKBENCH_WIDTH_KEY", self.js)
        self.assertIn("grid-template-columns: minmax(0, var(--rag-workbench-chat-fr", self.css)
        self.assertIn("cursor: col-resize", self.css)

    def test_notebook_and_controller_items_are_concise_with_expandable_details(self):
        self.assertIn('class="agent-notebook-entry-details"', self.js)
        self.assertIn('<summary>Full details</summary>', self.js)
        self.assertIn('class="controller-log-summary"', self.js)
        self.assertIn('class="controller-log-payload"', self.js)
        self.assertIn('"coverage_followup_skipped"', self.js)
        self.assertIn('"tool_budget_assigned"', self.js)
        self.assertIn('.agent-notebook-entry-details .agent-debug-json', self.css)

    def test_notebook_prefers_source_linked_working_notes_over_controller_history(self):
        self.assertIn("structuredEvidenceNotes", self.js)
        self.assertIn("controller.evidence_notebook", self.js)
        self.assertIn("notebookDecisionEvents", self.js)
        self.assertIn("if (!notebookDecisionEvents.has(name)) continue;", self.js)
        self.assertIn("Completion counts and event history are shown in Controller state.", self.js)

    def test_workbench_chrome_is_compact_on_desktop(self):
        self.assertIn("body.agent-workbench-fullscreen .app-shell", self.css)
        self.assertIn("body.agent-workbench-fullscreen .global-corpus-scope", self.css)
        self.assertIn("body.agent-workbench-fullscreen .production-readiness", self.css)
        self.assertIn("body.agent-workbench-fullscreen #agent-chat.tab-panel.active .agent-chat-column > .workbench-hero", self.css)
        self.assertIn("padding: 8px 12px;", self.css)

    def test_workbench_shell_consumes_desktop_viewport_without_bottom_gap(self):
        self.assertIn("body.agent-workbench-fullscreen .app-shell", self.css)
        self.assertIn("height: 100dvh !important;", self.css)
        self.assertIn("padding-bottom: 0 !important;", self.css)
        self.assertIn("body.agent-workbench-fullscreen #agent-chat.tab-panel.active", self.css)
        self.assertIn("position: static !important;", self.css)
        self.assertIn("body.agent-workbench-fullscreen .console-resizer", self.css)
        self.assertIn("display: flex !important;", self.css)
        self.assertIn("height: var(--rag-composer-split) !important;", self.css)

    def test_phone_workbench_keeps_compact_navigation_and_readiness_chrome_visible(self):
        self.assertIn("body.agent-workbench-fullscreen .topbar", self.css)
        self.assertIn("body.agent-workbench-fullscreen .production-readiness", self.css)
        self.assertIn("display: flex !important;", self.css)
        self.assertIn("body.agent-workbench-fullscreen .tabs", self.css)
        self.assertIn("flex-wrap: nowrap !important;", self.css)
        self.assertIn("flex: 0 0 72px !important;", self.css)
        self.assertIn("max-height: 72px !important;", self.css)
        self.assertIn("display: block !important;", self.css)
        self.assertIn("position: static !important;", self.css)
        self.assertIn("flex: 1 1 auto !important;", self.css)

    def test_phone_bounds_latest_conversation_turn(self):
        self.assertIn('.agent-chat-messages > .agent-chat-turn:last-child', self.css)
        self.assertIn('grid-template-rows: auto minmax(0, 1fr);', self.css)
        self.assertIn('height: 100%;', self.css)

    def test_phone_trace_uses_flex_overflow_guard(self):
        self.assertIn('Final overflow guard', self.css)
        self.assertIn('display: flex;', self.css)
        self.assertIn('flex: 0 0 min(210px, 26dvh) !important;', self.css)
        self.assertIn('max-height: min(210px, 26dvh) !important;', self.css)
        self.assertIn('grid-row: auto !important;', self.css)

    def test_workbench_trace_shows_plan_queries_and_evidence_verdicts(self):
        self.assertIn("Agent notebook", self.js)
        self.assertIn("Plan recorded", self.js)
        self.assertIn("Search terms:", self.js)
        self.assertIn("Search results and evidence evaluation", self.js)
        self.assertIn("Selected as answer evidence", self.js)
        self.assertIn("not selected by verifier", self.js)
        self.assertIn("agent-search-result", self.css)
        self.assertIn("agent-evidence-verdict", self.css)

    def test_workbench_shows_bounded_retrieval_activity_clock(self):
        self.assertIn("Retrieval call active", self.js)
        self.assertIn("data-trace-clock", self.js)
        self.assertIn("updateAgentTraceClocks", self.js)
        self.assertIn("agent-trace-live-status", self.css)

    def test_workbench_question_presets_fallback_after_transient_agent_matrix_error(self):
        self.assertIn('for (const endpoint of [corpusScopedPath("/local/question-matrix"), corpusScopedPath("/local/agent-matrix")])', self.js)
        self.assertIn("errors.push(`${endpoint}: ${error.message}`)", self.js)
        self.assertIn("if (questions.length || selectedPayload)", self.js)

    def test_workbench_live_output_includes_notebook_ledger_and_controller_log(self):
        for marker in (
            'class="agent-trace-live-panels"',
            'class="live-controller-state"',
            'data-controller-state',
            'class="live-completion-ledger"',
            'class="live-controller-log"',
            'data-agent-notebook-list',
            'data-live-controller',
            "renderLiveControllerState(run)",
        ):
            self.assertIn(marker, self.js)

    def test_workbench_diagnostics_are_external_selected_run_surface(self):
        self.assertIn('class="agent-diagnostics-column"', self.html)
        self.assertNotIn('class="agent-diagnostics-column" aria-label="Live controller and evidence diagnostics" hidden', self.html)
        self.assertIn('id="agent-chat-live-diagnostics"', self.html)
        self.assertIn('selectedTurnId', self.js)
        self.assertIn('data-agent-diagnostics-turn', self.js)
        self.assertIn('data-agent-diagnostics-message', self.js)
        self.assertIn('function selectedAgentChatTurn()', self.js)
        self.assertIn('function renderAgentChatDiagnostics(turnOrRun = null)', self.js)
        self.assertNotIn('Diagnostics shown beside chat', self.js)

    def test_workbench_external_diagnostics_have_fixed_three_pane_layout(self):
        self.assertIn('grid-template-columns: minmax(0, 1fr) minmax(360px, .78fr) !important;', self.css)
        self.assertIn('agent-chat-live-diagnostics > .agent-trace-live-panels', self.css)
        self.assertIn('grid-template-rows: repeat(3, minmax(0, 1fr)) !important;', self.css)
        self.assertIn('agent-chat-live-diagnostics .agent-notebook-list', self.css)
        self.assertIn('agent-chat-live-diagnostics .completion-ledger-scroll', self.css)
        self.assertIn('agent-chat-live-diagnostics .controller-log-scroll', self.css)
        self.assertIn('The notebook, completion ledger, and controller log are shown in the diagnostics panel', self.js)

    def test_chat_keeps_only_current_step_and_live_reasoning(self):
        self.assertIn("function renderAgentChatLiveReasoning(run)", self.js)
        self.assertIn('class="agent-chat-current-step"', self.js)
        self.assertIn('class="agent-chat-live-reasoning"', self.js)
        self.assertIn('The notebook, completion ledger, and controller log live in the external diagnostics panel', self.js)
        self.assertNotIn('renderAgentChatTrace(run, { id: traceId, open: traceOpen })', self.js)
        self.assertNotIn('id="agent-chat-show-trace"', self.html)
        self.assertIn('isRunning ? " open" : ""', self.js)

    def test_chat_only_shows_multi_manual_choices_and_replaces_the_selected_turn(self):
        self.assertIn("function agentSelectableCorpusOptions(answer)", self.js)
        self.assertIn("corpusOptions.length > 1", self.js)
        self.assertNotIn("answer.corpus_options?.length ?", self.js)
        self.assertIn('data-agent-corpus-turn="${escapeHtml(turn.jobId)}"', self.js)
        self.assertIn("sendAgentChatMessage(query, corpusId, turnId)", self.js)
        self.assertIn("existingTurn.jobId = job.id", self.js)
        self.assertIn("existingTurn.run = null", self.js)
        self.assertNotIn("jobId: pendingId, query, status: queued", self.js)

    def test_new_chat_session_cannot_hydrate_an_older_chat_job(self):
        self.assertIn('const currentSessionId = String(state.agentChat.sessionId || "").trim();', self.js)
        self.assertIn('const returnedSessionId = String(payload.job?.session_id || "").trim();', self.js)
        self.assertIn('currentSessionId !== returnedSessionId', self.js)
        self.assertIn('if (payload.job && currentSessionId && returnedSessionId && currentSessionId !== returnedSessionId)', self.js)

    def test_chat_duplicate_start_reconciles_existing_run_without_duplicate_bubble(self):
        self.assertIn("async function reconcileActiveAgentChatJob", self.js)
        self.assertIn("The API permits only one live Agent-page run", self.js)
        self.assertIn("if (state.agentChat.job && isActiveJobStatus(state.agentChat.job.status))", self.js)
        self.assertIn("if (current.job && isActiveJobStatus(current.job.status))", self.js)
        self.assertIn('error.payload?.detail', self.js)
        self.assertIn('if (/already active/i.test(detail) && await reconcileActiveAgentChatJob())', self.js)
        self.assertIn('jobId: "agent-error-" + Date.now()', self.js)
        self.assertNotIn('jobId: pendingId, query, status: "queued"', self.js)

    def test_opening_inline_trace_cannot_push_chat_layout_out_of_viewport(self):
        self.assertIn('agent-chat-message.assistant-message:has(.agent-chat-trace[open])', self.css)
        self.assertIn('flex: 0 0 auto !important;', self.css)
        self.assertIn('min-height: 0 !important;', self.css)
        self.assertIn('Opening the old inline trace must never reclaim the conversation viewport', self.css)

    def test_external_diagnostics_reserve_stage_rail_before_long_output(self):
        self.assertIn('Final viewport budget for the external diagnostics layout', self.css)
        self.assertIn('flex: 1 1 0 !important;', self.css)
        self.assertIn('flex: 0 0 58px !important;', self.css)
        self.assertIn('height: 58px !important;', self.css)
        self.assertIn('max-height: 58px !important;', self.css)
        self.assertIn('agent-chat-live-diagnostics > .agent-trace-live-panels', self.css)
        self.assertIn('height: 100% !important;', self.css)

    def test_diagnostics_live_panes_fill_remaining_right_column_height(self):
        self.assertIn('The selected-response banner is the', self.css)
        self.assertIn('.agent-diagnostics-column .agent-chat-live-diagnostics', self.css)
        self.assertIn('align-self: stretch !important;', self.css)
        self.assertIn('width: 100% !important;', self.css)

    def test_failed_external_matrix_is_not_presented_as_stale_results(self):
        self.assertIn('latestJob?.status === "failed"', self.js)
        self.assertIn('`exit ${latestJob.exit_code}`', self.js)
        self.assertIn('status.className = "status-pill fail"', self.js)

    def test_overview_distinguishes_unavailable_endpoints_from_idle(self):
        self.assertIn('state: "unavailable"', self.js)
        self.assertIn("overview-unavailable", self.js)
        self.assertIn('status-pill fail">unavailable', self.js)

    def test_terminal_job_statuses_are_not_rendered_as_live(self):
        self.assertIn("function isActiveJobStatus(status)", self.js)
        self.assertIn("function jobStatusMode(status)", self.js)
        self.assertIn('["queued", "running", "stopping"].includes', self.js)
        self.assertIn('["completed", "succeeded", "failed", "cancelled", "canceled", "stopped"].includes(status)', self.js)
        self.assertIn('isActiveJobStatus(overviewJobStatus(job))', self.js)

    def test_server_clears_agent_matrix_controller_state_on_terminal_exit(self):
        server = (UI_DIR / "server.py").read_text(encoding="utf-8")
        self.assertIn('job["current_case_id"] = None', server)
        self.assertIn('job["current_stage"] = None', server)
        self.assertIn('job["returncode"] = process.returncode if "process" in locals() else None', server)

    def test_agent_matrix_lifecycle_has_persisted_recovery_and_artifact_fallback(self):
        server = (UI_DIR / "server.py").read_text(encoding="utf-8")
        self.assertIn("_persist_agent_matrix_jobs_locked()", server)
        self.assertIn("_load_agent_matrix_jobs_if_needed()", server)
        self.assertIn('"recovered_from_artifact": True', server)
        self.assertIn("_refresh_recovered_component_jobs_locked", server)

    def test_research_matrix_lifecycle_has_persisted_recovery(self):
        server = (UI_DIR / "server.py").read_text(encoding="utf-8")
        self.assertIn("_persist_research_agent_matrix_jobs_locked()", server)
        self.assertIn("_load_research_agent_matrix_jobs_if_needed()", server)

    def test_question_matrix_hides_unscored_stage_columns_by_default(self):
        self.assertIn("function scoredMatrixStageKeys(items = [])", self.js)
        self.assertIn("function applyMatrixDefaultColumnVisibility(items = [])", self.js)
        self.assertIn("function isMatrixStageScored(key)", self.js)
        self.assertIn('["pass", "fail", "provisional"].includes', self.js)
        self.assertIn("!column.stage || isMatrixStageScored(column.key)", self.js)
        self.assertIn('isMatrixStageScored(stage.key) ? "" : " disabled"', self.js)
        self.assertIn("state.matrixVisibleColumnsCustomized = true", self.js)
        self.assertIn("Scored columns only", self.html)

    def test_top_matrix_progress_bars_are_preserved(self):
        self.assertIn("function renderMatrixSummary(totals = {}, totalRows = 0)", self.js)
        self.assertIn('class="matrix-bar"', self.js)
        self.assertIn("renderMatrixSummary(totals, rows.length)", self.js)

    def test_mobile_matrix_has_collapsible_sections_and_live_position(self):
        for element_id in (
            "matrix-run-overview",
            "matrix-action-status",
            "matrix-summary",
            "matrix-table",
            "matrix-detail",
        ):
            self.assertIn(f'id="{element_id}"', self.html)
        self.assertIn("function renderMatrixRunOverview", self.js)
        self.assertIn("Stage ${stageIndex + 1} of ${MATRIX_STAGES.length}", self.js)
        self.assertIn('role="progressbar"', self.js)
        self.assertIn(".evaluation-disclosure", self.css)
        self.assertIn(".matrix-table-shell", self.css)
        self.assertIn(".matrix-summary .matrix-stat", self.css)
        self.assertIn("scroll-snap-type: inline proximity", self.css)

    def test_fixture_drives_every_backend_layer_from_provisional_to_final(self):
        layers = {
            "tool_selection",
            "candidate_recall",
            "document_retention",
            "hop_dependencies",
            "evidence_sufficiency",
            "grounded_answer",
            "latency_token_cost",
        }
        events = self.fixture["events"]
        for backend in ("langgraph", "llamaindex"):
            for layer in layers:
                statuses = [
                    event["cell"]["status"]
                    for event in events
                    if event["backend"] == backend and event["layer"] == layer
                ]
                self.assertEqual(["provisional", "pass"], statuses)
        self.assertIn("applyAgentMatrixLiveCell(event)", self.js)
        self.assertIn(".matrix-cell.provisional", self.css)

    def test_live_job_snapshots_reuse_the_same_provisional_cell_contract(self):
        self.assertIn("mergeAgentMatrixJobSnapshot(job)", self.js)
        self.assertIn('status: "provisional"', self.js)
        self.assertIn('label: layer === activeLayer ? labels[stage] || "LIVE" : "WAIT"', self.js)

    def test_completed_live_cells_show_provisional_pass_fail_immediately(self):
        self.assertIn("function matrixCellClass(cell = {})", self.js)
        self.assertIn("provisional-${cell.final_status}", self.js)
        self.assertIn("`${cell.status.toUpperCase()}*`", self.js)
        self.assertIn(".matrix-cell.provisional.provisional-pass", self.css)
        self.assertIn(".matrix-cell.provisional.provisional-fail", self.css)

    def test_mobile_navigation_keeps_all_primary_views_visible(self):
        self.assertIn("grid-template-columns: repeat(3, minmax(0, 1fr))", self.css)
        self.assertIn('data-tab="ingestion"', self.html)
        self.assertIn('data-tab="history"', self.html)

    def test_agent_workbench_is_dedicated_dark_live_surface(self):
        self.assertIn('data-tab="agent-chat">Workbench', self.html)
        self.assertIn('LIVE AGENT WORKBENCH', self.html)
        for stage in ("planning", "retrieval", "verification", "recovery", "answer"):
            self.assertIn(f'data-workbench-stage="{stage}"', self.html)
        self.assertIn("function updateWorkbenchStage(stage)", self.js)
        self.assertIn("const traceValue = (value)", self.js)
        self.assertIn('stage: "retrieval"', self.js)
        self.assertIn(".workbench-stage-rail", self.css)
        self.assertIn("background: #111827", self.css)
        self.assertIn("Every visible note is controller state", self.html)

    def test_expanded_agent_stage_details_have_isolated_responsive_layout(self):
        self.assertIn('class="agent-matrix-stage-details"', self.js)
        self.assertIn(".agent-matrix-stage-details > div", self.css)
        self.assertIn("grid-template-columns: minmax(150px, 190px) minmax(0, 1fr)", self.css)
        self.assertIn("overflow-wrap: normal", self.css)
        self.assertIn("word-break: normal", self.css)


if __name__ == "__main__":
    unittest.main()
