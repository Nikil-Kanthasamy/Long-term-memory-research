# CI workflow review — 2026-12-19

## Scope

Reviewed the repository's GitHub Actions workflow definitions on the remediation branch, including the standard Python matrix, optional PyTorch runtime suite, dataset retrieval/evaluation workflows, MemoryAgentBench audit/preflight, environment smoke, and TinyLM training pilot.

## Confirmed improvement

The TinyLM WikiText-2 training pilot previously used `workflow_dispatch` without an explicit confirmation input and without a concurrency group. Although it was not automatic on push, a manual dispatch could start a training run without a second explicit authorization step, and multiple dispatches could overlap.

The workflow now:
- Requires the operator to select `confirm_training=yes`; the default is `no`.
- Fails before checkout, dependency installation, or dataset download when confirmation is absent or set to no.
- Uses a single concurrency group and does not cancel an already-running pilot.
- Retains read-only repository permissions and does not upload model checkpoints or generated chat output.

This change adds a workflow-level safety gate. It does not authorize or execute training by itself.

## Other controls observed

- The reviewed workflows declare read-only `contents: read` permissions.
- Third-party GitHub Actions are pinned to full commit SHAs in the reviewed files.
- Dataset benchmark workflows use pinned or recorded dataset revisions and publish aggregate/sanitized reports rather than raw dialogue exports.
- MemoryAgentBench preflight explicitly uses a one-request cap and asserts that full-scope generation is not within that cap; it does not call the provider.
- TinyLM optional runtime tests install CPU PyTorch and execute focused test suites; they are separate from the manually triggered training pilot.

## CI infrastructure incident and resolution

The test run for commit `de25f90` had successful Python 3.11 and 3.13 jobs. Python 3.12 initially failed during checkout because the runner could not connect to github.com over port 443. The checkout step retried and failed; the build and test steps were skipped. This was an infrastructure failure, not a Python 3.12 test regression.

The failed Python 3.12 job was re-run and succeeded. At the workflow-review head `841b22e`, the following all completed successfully:
- Push test matrix: run [50377654722](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50377654722), Python 3.11, 3.12, and 3.13.
- Pull-request test matrix: run [50377663760](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50377663760), Python 3.11, 3.12, and 3.13.
- TinyLM CPU-PyTorch runtime tests: run [50377663747](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/50377663747).

## Remaining workflow governance

- Branch protection/rulesets and required review/status checks remain disabled on the repository branches.
- The training workflow confirmation is not a substitute for repository access control; anyone with sufficient Actions write permission may still dispatch it and choose yes.
- Artifact retention and dataset licence compliance still require project-owner review.
- No provider-backed generation or paid benchmark run was initiated in this pass.

## Status

The workflow change is committed only to `fix/repository-assessment-remediation`. Keep PR #3 and PR #4 unmerged and `main` unchanged pending the previously documented human, licensing, evaluation, and deployment gates.
