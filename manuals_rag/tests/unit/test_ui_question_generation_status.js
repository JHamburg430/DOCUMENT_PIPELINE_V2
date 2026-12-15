const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const app = fs.readFileSync("apps/ui/app.js", "utf8");
const start = app.indexOf("function questionGenerationStatusText");
const end = app.indexOf("\nfunction renderAgentQuestionDrawerStatus", start);
assert.ok(start >= 0 && end > start, "status helper must be present");
const helper = `${app.slice(start, end)}\nthis.questionGenerationStatusText = questionGenerationStatusText;`;
const context = {};
vm.runInNewContext(helper, context, { filename: "apps/ui/app.js" });
const status = context.questionGenerationStatusText;

assert.equal(
  status({
    status: "completed",
    generation_outcome: "full_target",
    generated_question_count: 20,
    generation: { max_questions: 20 },
    corpus_id: "corpus-a",
  }),
  "Generation complete · 20/20 target questions accepted · corpus-a",
);

assert.equal(
  status({
    status: "completed",
    generation_outcome: "bounded_partial",
    generation_stop_reason: "total_failure_budget_exhausted",
    generated_question_count: 10,
    generation: { max_questions: 20 },
    corpus_id: "corpus-a",
  }),
  "Generation stopped · 10/20 accepted · finite generation-failure budget exhausted (total failure budget exhausted) · corpus-a",
);

assert.equal(
  status({
    status: "failed",
    generated_question_count: 0,
    generation: { max_questions: 20 },
    error: "no accepted questions after failure budget",
  }),
  "Generation failed · 0/20 accepted · no accepted questions after failure budget",
);

assert.equal(
  status({
    status: "completed",
    generated_question_count: 10,
    corpus_id: "legacy-corpus",
  }),
  "Generation complete · 10 reviewed questions accepted · legacy-corpus",
);

const partial = {
  status: "completed",
  generation_outcome: "bounded_partial",
  generation_stop_reason: "consecutive_failure_budget_exhausted",
  generated_question_count: 10,
  generation: { max_questions: 20 },
  corpus_id: "corpus-a",
};
assert.equal(status(partial), status({ ...partial }), "repeat status updates remain stable");
assert.notEqual(status(partial), status({ ...partial, generation_outcome: "full_target" }));

console.log("ui question-generation status regression: 5 assertions passed");
