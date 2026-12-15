# Production acceptance v118 candidate review packet

This packet is deliberately **not** marked production-accepted. It turns the
frozen 200-case v117 bank into a source-anchored 218-case candidate with all
eight agent evaluation categories, all four graph modes, explicit per-case
latency/token budgets, and a byte-pinned tuning inventory. No human decision is
inferred from prior model or database checks.

## Pinned inputs and outputs

- Candidate bank: `tests/fixtures/heldout_retrieval_eval_production_v118_candidate.jsonl`
- Candidate manifest: `tests/fixtures/heldout_retrieval_eval_production_v118_candidate_manifest.json`
- Coverage policy: `tests/fixtures/production_acceptance_coverage_policy_v1.json`
- Tuning manifest: `tests/fixtures/production_tuning_manifest_v1.json`
- Review worksheet: `docs/benchmarks/production_acceptance_v118_human_review_worksheet.jsonl`
- Structural/readiness audit: `test_reports/production_acceptance_v118_candidate_audit.json`

Run the reproducible builder and structural validator from `manuals_rag/`:

```bash
python3 scripts/benchmark/prepare_production_acceptance_candidate.py
python3 scripts/benchmark/validate_production_acceptance_candidate.py
```

The second command must pass before review. The stricter command must fail until
the reviewed bank, worksheet, and manifest have been updated and re-frozen:

```bash
python3 scripts/benchmark/validate_production_acceptance_candidate.py --require-reviewed
```

## Human review protocol

Reviewers must open the named source pages/chunks rather than approving the
serialized snippets alone. For every worksheet row they must decide query
validity, expected outcome, evidence graph, and source-snippet anchoring. Record
the reviewer identity, timestamp, decision, and notes. A case is not approved
while any field is undecided.

The 18 composed cases require extra scrutiny:

- Four parallel cases: confirm both requested facets are independently useful.
- Four dependent cases and two entity-resolution cases: confirm that the
  dependency edge is real, not merely two questions joined together.
- Four cross-document cases: confirm both documents are authoritative and the
  comparison does not hide version or model differences.
- Two ambiguity controls and two invented-model controls: verify the requested
  information is genuinely insufficient within the frozen corpus. This is a
  corpus-absence decision and cannot be inferred from one retrieved chunk.

After approval, copy the candidate to a new immutable final-bank version;
update each approved case's adjudication explicitly; set manifest-level review
and reanchor flags only when every row is approved; recompute every byte hash;
and rerun the strict validator. Do not edit this candidate in place and continue
calling it the same version.

## Post-review acceptance runs

Only after strict validation passes:

1. Run the full 218-case matrix through the UI-visible job workflow on a clean,
   immutable release revision with both LangGraph and LlamaIndex backends.
2. Run it a second time with identical frozen inputs and configuration.
3. Supply both artifacts, the final dataset manifest, this coverage policy, all
   tuning datasets, and the tuning manifest to
   `scripts/benchmark/check_production_acceptance.py`.
4. Require every cell and category gate to pass, zero invalid citations,
   correct abstention for all insufficient cases, p95 latency within policy,
   and reproducibility within the frozen tolerances.

The candidate remains blocked from production until those steps are complete.
