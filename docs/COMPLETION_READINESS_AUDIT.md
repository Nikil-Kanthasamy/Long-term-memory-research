# Completion-readiness audit

**Repository:** `Nikil-Kanthasamy/Long-term-memory-research`  
**Default branch inspected:** `main`  
**Audit date:** 2026-12-05

## Executive assessment

The inspected default-branch tree contains eight tracked files: a minimal README, one eight-row JSONL fixture, two scripts, and one test module. It does not contain the model/store implementation imported by the evaluator. No dependency manifest, CI workflow, checkpoint, training entry point, or experiment protocol was found in the inspected tree.

**Conclusion: not release-ready and not independently runnable from this checkout.** Restore the core implementation and establish its provenance before expanding research claims.

## Verified inventory

| Component | Present | Notes |
|---|---:|---|
| Example memory-QA cases | Yes | 8 JSONL rows |
| Memory-QA evaluator | Yes | Imports PyTorch and `src.ltm` |
| Joint-span error analyzer | Yes | Reads per-seed JSON output |
| Analyzer unit tests | Yes | 7 test methods |
| `src/ltm/store.py` | No | Required by evaluator |
| `src/ltm/tiny_lm.py` | No | Required by evaluator |
| Dependency manifest | No | No pyproject or requirements file |
| CI workflow | No | No workflow files in inspected tree |
| Training/checkpoint procedure | No | No reproducible artifact or instructions |
| Research protocol/results | No | No protocol or checked-in results |

## Code-level observations

### Memory-QA evaluator

- Loads a checkpoint and constructs a `TinyLanguageModel` and `ByteTokenizer`.
- Uses greedy decoding (`top_k=1`) for paired memory/no-memory comparisons.
- Reports retrieval hit rate and lexical token F1. The script correctly notes that lexical overlap does not establish semantic correctness.
- Clears active memories for a fixed evaluation user before loading fixture memories. This is safe only when the database is dedicated to this evaluation namespace; do not point it at a real user database.
- Does not currently emit paired confidence intervals or human/semantic judgements.
- Does not validate positive `max_new_tokens` or checkpoint compatibility before evaluation.

### Joint-span analyzer

- Uses UTF-8 byte offsets and answer-independent memory truncation.
- Rejects duplicate case IDs, unknown predictions, duplicate predictions, non-integer offsets, out-of-range spans, and missing eligible predictions.
- Pools results across seeds and warns that pooled rows are not independent samples.
- Hardening opportunities: validate positive `block_size`; validate required case/result fields and JSON types with contextual errors; reject duplicate seed-result basenames (which currently overwrite a summary key); define behavior for an empty result list; test multibyte answers, exact boundaries, empty memories, and malformed JSON.
- Test fixture offsets should be checked against computed gold offsets to prove the intended exact/non-exact cases.

## Blocking work before reproducible release

1. **Restore core source:** add or recover `src/ltm/store.py`, `src/ltm/tiny_lm.py`, package initializers, and supporting modules. Confirm the source matches checkpoint architecture and historical experiments.
2. **Declare environment:** specify supported Python/PyTorch versions, dependencies, and installation steps.
3. **Add tests:** cover memory-store isolation/search/delete, tokenizer round trips, checkpoint loading, deterministic generation, and end-to-end evaluation.
4. **Add CI:** run lint/format checks and unit tests on pull requests; add a small CPU smoke test that needs no private checkpoint.
5. **Document experiments:** record data provenance/splits, training configuration, seeds, context length, retrieval settings, checkpoint provenance, commands, and limitations.
6. **Strengthen evaluation:** validate schemas and CLI arguments; report paired per-example outputs and uncertainty across seeds; add human or independently validated semantic assessment.
7. **Release hygiene:** add a license and contribution guidance; tag a release only after tests pass.

## Acceptance criteria

- A clean clone installs declared dependencies without undocumented steps.
- Every imported project module is present.
- Unit and integration tests pass in CI on a clean environment.
- A documented CPU smoke run completes from a supplied or reproducibly generated checkpoint.
- Evaluation data and split rules are documented and leakage risks addressed.
- Results can be regenerated from recorded commands, configurations, seeds, and checkpoint identifiers.
- Metrics are described accurately; lexical overlap is not presented as semantic correctness.
- Reviewers can distinguish measured results, smoke-test fixtures, and future work.

## Validation status

This is a static inspection of the GitHub default-branch tree and checked-in source. No test execution is claimed: the required core modules are absent from that tree, and no runnable environment or checkpoint is supplied in the repository. Repeat full validation after restoring the implementation.
