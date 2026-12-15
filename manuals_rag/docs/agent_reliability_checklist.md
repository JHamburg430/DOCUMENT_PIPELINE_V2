# Agent Retrieval Reliability Checklist

Status legend: `[ ]` pending, `[~]` in progress, `[x]` verified complete, `[!]` blocked.

## Evidence-contract foundation

- [~] Create a deterministic `QueryContract` before model planning.
  - [ ] Classify exact lookup, single-hop, multi-part, cross-document, and unanswerable requests.
  - [ ] Extract immutable anchors: identifiers, quoted phrases, error codes, parameter names, and uncommon terms.
  - [ ] Derive required facets from the user request only.
- [ ] Make the contract authoritative for completion and verification.
  - [ ] Model-suggested investigative facets remain optional unless supported by the original request.
  - [ ] A missing required facet blocks completion; an optional facet does not.

## Retrieval and planning

- [x] Route one-facet exact lookups through one lossless primary hop.
- [ ] Route multi-part requests through one independent hop per required facet.
- [ ] Route cross-document requests through one evidence slot per document/facet.
- [ ] Add metadata-filtered retrieval followed by dense/hybrid retrieval.
- [x] Add exact-anchor full-text rescue before generic recovery hops.
- [ ] Add page/section expansion around the best exact hit.
- [ ] Make recovery gap-directed instead of cycling generic strategies.

## Evidence ledger

- [~] Preserve candidate, verified, rejected, and contradictory evidence per facet.
- [x] Never discard a retained candidate unless the replacement is demonstrably stronger.
- [ ] Preserve document, page, section, and source filename provenance for every chunk.
- [x] Keep unresolved required-facet candidates available to final assembly.
- [ ] Prevent later exploratory hops from replacing required evidence slots.

## Verification and answer assembly

- [ ] Verify each required facet against the original contract.
- [ ] Require complete evidence slots before declaring sufficiency.
- [ ] Assemble a compact slot-based context for answer generation.
- [ ] Require citations for every populated required slot.
- [ ] Require explicit incomplete/abstain output for missing slots.
- [ ] Prevent unsupported inference or cross-document substitution.

## Evaluation gates

- [ ] Keep document selection, candidate recall, facet coverage, evidence retention, citation validity, answer correctness, unsupported claims, and latency as separate gates.
- [~] Add focused regressions for exact lookup and missing-candidate retention; cross-document, optional-facet, and unanswerable regressions remain.
- [ ] Run the focused suite after each implementation step.
- [ ] Run the UI-visible 5-question regression evaluation.
- [ ] Run the full UI-visible evaluation only after focused gates pass.
- [ ] Manually review every remaining failure before changing scoring rules.

## Verification record

- Current source revision: `codex/manuals-agent-evidence-gate-20261002`
- UI endpoint: `http://100.76.133.101:8601`
- Last diagnostic run: `agent-matrix-b7af3d7a6a5f`
- Last diagnostic result: retrieval passed; agent evidence retention and grounded answer failed.
