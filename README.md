# Long-term Memory Research

This repository contains a research implementation of a persistent, user-scoped
long-term memory system, content-generation workflows, and reproducible memory
benchmark tooling. It is an evolving research project, not a production-ready
multi-tenant service.

## Setup and development

Use Python 3.11–3.13 (all three versions are exercised by the standard GitHub Actions workflow).
The core memory store, CLI, scorer, and standard unit tests use the Python
standard library:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -e .
    python -m unittest discover -s tests -v

The project is installable as a lightweight wheel with the `ltm` CLI and `ltm-web` local web entry points.

### Local web interface (development only)

A loopback-only, single-operator browser interface is available for local memory
browsing, lexical search, manual memory creation, and individual memory deletion.
It is not a production multi-user website and must not be exposed to a LAN,
public internet, reverse proxy, tunnel, or hosting platform.

Run it from the repository checkout:

    export LTM_WEB_USER_ID='your-existing-local-user-id'
    ltm-web

Then open http://127.0.0.1:8765. The server binds only to a numeric loopback
address and takes its user partition from the server environment, never from
browser input. Memory browsing, lexical search, and manual notes do not call an
external provider. Optional Ask requests require both LTM_WEB_ENABLE_GEMINI=1
and an explicit per-request browser confirmation; the question and retrieved
memories are sent to the configured Gemini provider. See
[Local Web Interface](docs/LOCAL_WEB_INTERFACE.md) for security limitations
and production requirements.
The unit-test workflow builds the wheel, installs it without optional research
dependencies, checks the installed CLI from outside the repository, and then
runs the full test suite. Tests that require unavailable optional model libraries
are reported as skips.

### Embedding model compatibility

Stored vectors are tagged with the configured `GEMINI_EMBEDDING_MODEL` identity.
Semantic and hybrid retrieval compare vectors only when the stored and query
model identifiers match. Changing the configured embedding model therefore
causes older untagged or differently tagged vectors to be ignored for semantic
scoring until their memories are re-embedded; lexical matching remains available.
The store validates vectors as non-empty finite numeric arrays. Existing vectors
from databases created before model-identity tracking are left untagged rather
than being guessed to belong to the current model.

### Local API secrets

If you use a local `.env` file for provider credentials, keep it owned by your
user and restrict it to owner-only permissions before running the CLI:

    chmod 600 .env

On POSIX systems the configuration loader refuses to read a `.env` file that
is owned by another user or readable/writable by group or other users. Prefer
environment variables or a dedicated secret manager in deployed environments.

### Optional research dependencies

- MemoryAgentBench export, preparation, and token estimation:
  `python -m pip install -e '.[memoryagentbench]'`
  (or install `requirements-memoryagentbench.txt` in a standalone environment)
- WikiText dataset download:
  `python -m pip install -r requirements-tiny-lm-data.txt`
- From-scratch TinyLM training:
  `python -m pip install -r requirements-tiny-lm.txt`
  Choose a PyTorch build appropriate to the host CPU/CUDA platform.

The optional files declare supported version ranges, not a fully resolved lock.
MemoryAgentBench export/preparation/run manifests record the actual dataset
revision, runtime versions, tokenizer encoding, Punkt resource hashes, and
source-script fingerprints. Preserve those manifests with the private local
artifacts when reproducing a run.

### MemoryAgentBench workflow

Keep all benchmark text, prepared JSONL, predictions, extraction state, and
checkpoints local under the ignored `data/` tree. From the repository root:

    python scripts/export_memoryagentbench.py --output-dir data/memoryagentbench-local
    python scripts/prepare_memoryagentbench.py data/memoryagentbench-local/Accurate_Retrieval.jsonl --split Accurate_Retrieval --output data/memoryagentbench-local/Accurate_Retrieval.prepared.jsonl
    python scripts/run_memoryagentbench_reader.py --prepared data/memoryagentbench-local/Accurate_Retrieval.prepared.jsonl --output data/memoryagentbench-local/Accurate_Retrieval.predictions.jsonl --conditions oracle bm25 ltm_lexical_store ltm_extracted_memory --max-contexts 15 --limit-per-context 100 --max-total-requests 1 --preflight-only
    python scripts/run_memoryagentbench_reader.py --prepared data/memoryagentbench-local/Conflict_Resolution.prepared.jsonl --output data/memoryagentbench-local/Conflict_Resolution.predictions.jsonl --conditions oracle bm25 ltm_lexical_store ltm_extracted_memory --max-contexts 8 --limit-per-context 100 --max-total-requests 1 --preflight-only

Review the preflight scope and request budget before any generation. A real
reader run uses the configured Gemini API and can incur provider charges; it
requires `GEMINI_API_KEY`. Do not launch the full benchmark without an approved
budget and a frozen experiment protocol. Score only completed predictions:

    python scripts/score_memoryagentbench.py --help

See the [Interim Research Report](docs/INTERIM_RESEARCH_REPORT.md) for research findings and the dated engineering addendum, [MemoryAgentBench Preflight Results](docs/MEMORYAGENTBENCH_PREFLIGHT_RESULTS.md) for the full-scope no-call request/token envelope, [Project Completion Plan](docs/PROJECT_COMPLETION_PLAN.md) for release gates, [Repository Assessment Follow-up](docs/REPOSITORY_ASSESSMENT_FOLLOWUP_2026-12-15.md) for the latest benchmark-integrity remediation and exact-head CI, [Retrieval Evaluation Results](docs/RETRIEVAL_EVALUATION_RESULTS.md) for retrieval findings, [TinyLM Experiment Results](docs/TINY_LM_EXPERIMENT_RESULTS.md) for the from-scratch model's limits, and [MemoryAgentBench reproducibility notes](docs/MEMORYAGENTBENCH_REPRODUCIBILITY.md) for provenance details.

## Privacy and data lifecycle

See [Privacy and Security Threat Model](docs/PRIVACY_SECURITY_THREAT_MODEL.md) and [Data Retention Inventory](docs/DATA_RETENTION_INVENTORY.md)
for trust boundaries, regression coverage, data-flow risks, and known limitations. Review [Third-party Dataset Notices](docs/THIRD_PARTY_DATASET_NOTICES.md) before redistributing benchmark-derived material or using these datasets commercially.

The local SQLite database and covered generated/benchmark artifacts are written
with owner-only POSIX permissions where supported. Atomic replacement is used
for private output files and benchmark checkpoints. SQLite connections enable
secure_delete and a 5-second busy timeout. These are defense-in-depth controls,
not encryption or guaranteed physical erasure.

### Deletion

- ltm forget --user USER --memory-id ID removes one memory but retains its
  source conversation turn.
- ltm forget-turn --user USER --turn-id ID removes a turn and its connected
  derived-memory lineage.
- ltm forget-user --user USER --confirm-user USER removes all turns and
  memories for that user ID from the live database. The confirmation value must
  exactly match the user ID.

**Deletion scope:** these commands do not erase database backups, exported files,
generated drafts, benchmark inputs/predictions/checkpoints, filesystem snapshots,
sync-service copies, or provider-side data. Handle those copies under their own
retention policies. Do not interpret live-database deletion as complete erasure
from every system.

### Inventory local research artifacts

The read-only inventory reports file paths, categories, sizes, modification
times, POSIX modes, and symlink status. It never reads file contents, hashes
files, or deletes anything. Supply only the local roots you want inspected:

    python scripts/inventory_local_artifacts.py --root data --root results --root content

To save a private JSON inventory:

    python scripts/inventory_local_artifacts.py \
      --root data --root results --root content \
      --output results/local-artifact-inventory.json

The inventory covers only the paths supplied. It cannot discover provider-side
copies, cloud snapshots, unmounted backups, deleted-file remnants, or files
outside those roots. Review the inventory before any manual retention or
deletion action; the command itself is deliberately non-destructive.
