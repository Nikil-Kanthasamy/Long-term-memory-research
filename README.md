# Long-term-memory-research

Research prototype for evaluating memory-augmented question answering and answer-span prediction in a small byte-level language model.

## Repository status

This checkout contains evaluation utilities and a small example dataset, but it is **not yet a self-contained runnable project**. The evaluator imports `src.ltm.store` and `src.ltm.tiny_lm`; those modules are absent from the current tracked tree. A dependency manifest, model/checkpoint instructions, and continuous-integration workflow are also absent.

See [the completion-readiness audit](docs/COMPLETION_READINESS_AUDIT.md) for verified findings and the work required before calling the project reproducible.

## Current components

- `examples/tiny_lm_memory_qa_eval.jsonl`: eight small memory-QA examples.
- `scripts/evaluate_tiny_lm_memory_qa.py`: compares greedy model generations with retrieval enabled and disabled; reports lexical token F1 and retrieval hit rate.
- `scripts/analyze_tiny_lm_joint_span_errors.py`: analyzes per-case joint-span predictions using UTF-8 byte offsets.
- `tests/test_tiny_lm_joint_span_error_analysis.py`: tests span construction, summary metrics, and malformed predictions.

## Execution interfaces

Python 3.10+ is recommended. The evaluator imports PyTorch and project modules that must be restored before it can run.

After restoring the missing implementation and declaring dependencies, run:

```bash
python -m unittest discover -s tests -v
```

Memory-QA evaluation (requires a compatible trained checkpoint):

```bash
python scripts/evaluate_tiny_lm_memory_qa.py --checkpoint PATH_TO_CHECKPOINT --cases examples/tiny_lm_memory_qa_eval.jsonl
```

Span-error analysis (requires result JSON files containing `after_joint_span_supervision.per_case`):

```bash
python scripts/analyze_tiny_lm_joint_span_errors.py --cases PATH_TO_UNSEEN_FACTS_JSONL --seed-results PATH_TO_SEED_RESULT_JSON [MORE_RESULT_JSON ...]
```

These commands document the checked-in script interfaces; they are not a claim that the current repository can execute them end-to-end.

## Research interpretation

The memory-QA evaluator uses lexical token overlap, not semantic judging. Its small example set is a smoke-test fixture, not sufficient evidence for a research claim. Report retrieval quality, answer quality, paired per-example differences, seed variation, and human/semantic evaluation separately. Do not treat repeated cases across random seeds as independent samples.
