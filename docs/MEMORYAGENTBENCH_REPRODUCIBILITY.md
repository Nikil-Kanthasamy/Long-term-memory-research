# MemoryAgentBench reproducibility and environment

## Runtime boundaries

The installable `long-term-memory-research` wheel and core memory application,
Gemini REST transport, JSONL scoring, and ordinary unit-test suite use only the
Python standard library at runtime. CI exercises Python 3.11, 3.12, and 3.13,
building/installing the wheel before running the standard unit-test suite. The benchmark data pipeline adds optional dependencies declared in
`requirements-memoryagentbench.txt`:

- `datasets`: fetch the pinned Hugging Face dataset revision.
- `nltk>=3.10.3,<4`: sentence-boundary splitting using the non-pickle `punkt_tab` resource.
- `tiktoken`: count tokens using the `gpt-4o-mini` encoding as a proxy.

The reader calls Gemini through Python's `urllib`; no Gemini SDK is required.
Actual generation requires `GEMINI_API_KEY` and the configured model. The
preflight-only path estimates work without making provider calls.

## Reproduction sequence

1. Create a Python 3.11 environment, install the project with
   `python -m pip install -e .`, then install the optional benchmark extra with
   `python -m pip install -e '.[memoryagentbench]'` (or use the standalone
   `requirements-memoryagentbench.txt` file).
2. Export only the required split(s) using
   `scripts/export_memoryagentbench.py`. The exporter pins dataset ID and
   revision and writes a text-free sidecar manifest containing row count,
   exporter fingerprint, and JSONL SHA-256.
3. Prepare each split using `scripts/prepare_memoryagentbench.py`. Preparation
   verifies the source export sidecar and writes a prepared sidecar containing
   the source fingerprints, preparation script fingerprint, chunk size, and
   chunking provenance.
4. Preserve both sidecars and their corresponding private JSONL artifacts.
   The reader fails closed if the prepared sidecar is missing or does not match
   the prepared input.
5. Run `--preflight-only`, inspect the scope and request/token estimates, then
   obtain explicit budget approval before generation.
6. Run the frozen experiment and preserve its reader manifest, predictions,
   and extraction checkpoint directory. The scorer verifies prepared-input,
   reader-manifest, and prediction hashes before scoring.
7. Compare score reports only when the protocol signatures match. Runtime,
   tokenizer, chunking, reader, and scorer differences are incompatibilities.

## What the manifests capture

- Pinned dataset ID/revision, split, export/prepared JSONL hashes, and script
  SHA-256 fingerprints.
- Python version string and implementation, tiktoken package version, model
  alias, and resolved encoding name.
- NLTK version, the English `punkt_tab` resource SHA-256, chunking algorithm
  ID, token cap, sentence join behavior, and oversize-sentence policy.
- Gemini model ID, API path, request timeout, temperature, and output-token
  limit.
- Reader prompt hashes, retrieval settings, code revision, and exact reader
  script hash.

The tokenizer estimator is intentionally a GPT-4o-mini/tiktoken proxy; it is
not Gemini's exact tokenizer and does not represent provider-billed tokens.
Preflight token estimates for extracted-memory replay use an empty active
memory list and are lower bounds as memory accumulates.

## Limits

SHA-256 fingerprints detect accidental or deliberate content changes when the
sidecar itself is trusted. They are not digital signatures and do not prove
that the upstream dataset publisher authored a file. The `punkt_tab` resource is downloaded by NLTK during preparation; the
manifest records its hash but does not vendor or automatically restore it. Reproduction therefore requires
retaining the exact resource files or obtaining files with matching hashes.
Dependency ranges are compatibility declarations, not a resolved lockfile;
the actual package versions are captured in the manifests.

Benchmark inputs, prepared contexts, predictions, and extraction stores contain
benchmark text and must remain local. Do not commit them, upload them as public
CI artifacts, or include them in public reports.

## Retrieval diagnostic caveat

The optional lexical coverage script is a low-cost diagnostic, not a benchmark score. EventQA is a temporal multiple-choice task: the question contains the candidate events, so using the entire question as a BM25 query leaks candidate wording into retrieval. The diagnostic therefore uses the aligned `previous_event` metadata as a candidate-blind retrieval query for EventQA; other source families use the question text. The report records this protocol per source. Its literal answer-alias match still misses paraphrased or inferential evidence, so low EventQA alias containment must not be interpreted as retrieval failure. Pooled values combine heterogeneous tasks and must not be used as a cross-task retrieval score. Actual retrieval quality requires the frozen answer-generation evaluation and, for evidence-level claims, blinded human evidence annotations.

The pinned-dataset audit workflow completed its full-scope preflight in [run 47467013049](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47467013049) across all four reader conditions and the 15 EventQA / 8 FactConsolidation context groups. It estimates 10,309 total QA/extraction requests and 995,809,655 GPT-4o-mini proxy input tokens. The preflight cap is deliberately set to one request, so this plan is not authorized for generation; no Gemini key or provider call is needed. Extracted-memory token estimates are lower bounds because active memories accumulate during replay, and the report does not estimate Gemini price. See [MemoryAgentBench Preflight Results](MEMORYAGENTBENCH_PREFLIGHT_RESULTS.md) for the complete breakdown and candidate-blind lexical diagnostic.

The preflight reports an output-token cap of 128 tokens per planned request, not a predicted completion length. Because extraction is not run during preflight, the `ltm_extracted_memory` QA prompt estimate uses a full-context fallback; its actual prompt size may differ. This is a request/token envelope, not a price quote.
