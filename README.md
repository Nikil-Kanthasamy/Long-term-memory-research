# Long-term-memory-research

Research repository for a local-first persistent-memory application, memory-aware content workflows, retrieval benchmarks, and a separate from-scratch language-model experiment.

## Branch status matters

The default `main` branch is currently a small snapshot containing only the latest TinyLM evaluation additions. It does **not** contain the complete application source.

The full research implementation is preserved on `research/long-term-memory-starter` and in the curated `integration/research-audit-2026-12-05` snapshot. The latter contains `src/ltm`, tests, package metadata, workflows, benchmark tooling, experiment reports, privacy/security documentation, and the project completion plan.

A draft integration review is open: [PR #3](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/pull/3). Do not treat the research implementation as merged into `main` until that review is approved and merged.

## Validation evidence

The latest standard CI on the integration branch at the time of this audit is [run 47553371087](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47553371087). It passed on Python 3.11, 3.12, and 3.13; each job built and installed the wheel, invoked the installed CLI outside the repository, and ran the unit tests.

## Project status

Passing standard CI establishes code and packaging checks, not research success or production readiness. Open release gates include human content-quality ratings, independent evidence annotations, a budget-approved full MemoryAgentBench answer evaluation, software and dataset licensing decisions, and external installation/security review. The from-scratch TinyLM remains experimental and has not met the memory-grounded generated-answer quality gate.

See [the completion-readiness audit](docs/COMPLETION_READINESS_AUDIT.md) for the corrected branch-specific inventory and [the integration PR](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/pull/3) for the proposed path to `main`.
