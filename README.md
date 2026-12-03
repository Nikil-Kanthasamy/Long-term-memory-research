# Long-Term Memory Research

A Python research sandbox for persistent memory in language-model applications. It runs alongside a separate ML training pipeline and does not modify model weights.

## Baseline
- One content-generation model: Google Gemini API (gemini-2.5-flash by default) for generation, memory extraction, and consolidation.
- SQLite persistence for conversation turns and extracted memory records.
- Optional Gemini embeddings (gemini-embedding-001) with cosine similarity; keyword fallback works without an API key.
- Memory lifecycle: extract, retrieve, deduplicate, supersede, version, inspect history, and delete.
- Research notes, experiments, and evaluation metrics.

This is a working baseline, not a newly trained neural memory model. It combines a pretrained API model with an external memory store. Train a dedicated memory model only after measuring this baseline.

## Quick start
Python 3.10+ recommended.

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add GEMINI_API_KEY from https://aistudio.google.com/apikey to .env
python -m src.ltm.cli add --user demo --text "I am training a vision model with PyTorch."
python -m src.ltm.cli ask --user demo --question "What framework am I using?"
python -m src.ltm.cli generate --user demo --prompt "Suggest a memory-aware experiment plan."
~~~

Without an API key, add and keyword search still work; extraction and generation require the key.

## Configuration
| Variable | Default | Purpose |
|---|---|---|
| GEMINI_API_KEY | unset | Google AI Studio API key |
| GEMINI_MODEL | gemini-2.5-flash | Generation and extraction model |
| GEMINI_EMBEDDING_MODEL | gemini-embedding-001 | Semantic embedding model |
| LTM_DB_PATH | data/memory.sqlite3 | SQLite database |
| LTM_TOP_K | 5 | Retrieved memories |

Content briefs are sent to the hosted Gemini API. With memory enabled, the retrieval query is also sent to the configured Gemini embedding endpoint and selected memory snippets are included in the generation prompt. The content command's `--no-memory` option skips retrieval and the embedding request, but the brief is still sent to Gemini; `--review` sends the generated draft in a separate request, and `content revise` sends the source draft. Review current Gemini API terms, privacy notices, and account/region data-handling settings before sending private content. The application cannot determine provider-specific retention or model-improvement settings. Never commit API keys or real memory data.

## Architecture
~~~text
Conversation -> raw turn log (SQLite)
                    |
                    v
             Gemini fact extraction
                    |
                    v
           deduplicate / consolidate
                    |
                    v
           memory records + vectors
                    |
Question -> semantic / keyword retrieval
                    |
                    v
            prompt with evidence
                    |
                    v
             Gemini generation
~~~

See [the end-to-end project completion plan](docs/PROJECT_COMPLETION_PLAN.md), docs/architecture.md, docs/research-plan.md, and docs/reading-list.md.

## CLI
- add --user ID --text TEXT: persist a turn and extract memories.
- search --user ID --query TEXT: inspect relevant memories.
- ask --user ID --question TEXT: answer using retrieved context.
- generate --user ID --prompt TEXT: generate content using memory context.
- forget --user ID --memory-id ID: permanently delete one memory.

## Tests
~~~
python -m unittest discover -s tests -v
~~~

Memory is distinct from fine-tuning: it stores task-specific information outside model weights and retrieves it at inference time. Keep these pipelines separate initially. Only export curated, consented examples to training after data-governance review.

## Phase 2: temporal and versioned memory

The advanced engine adds additive database migrations, explicit supersession of outdated facts, validity windows, raw conversation search, and timeline inspection. Existing Phase 1 SQLite databases are migrated automatically when the store initializes.

~~~
python -m src.ltm.cli history --user demo --query PyTorch
python -m src.ltm.cli timeline --user demo --memory-id 1
~~~

A correction can supersede a prior fact only when the extractor identifies its active memory ID and the application verifies that it belongs to the same user. Old versions remain available for audit, but active retrieval excludes superseded facts. See [Phase 2 design](docs/phase-2-advanced-memory.md).

## Phase 3: retrieval evaluation

Compare lexical, semantic, and hybrid retrieval against annotated query-to-memory relevance sets. Reports include Precision@K, Recall@K, MRR, and per-query retrieved IDs. Semantic/hybrid modes use embeddings when available and hybrid falls back to lexical retrieval.

~~~
python -m src.ltm.cli evaluate --user demo --dataset data/retrieval_eval.json --mode lexical --k 5
python -m src.ltm.cli evaluate --user demo --dataset data/retrieval_eval.json --mode hybrid --k 5 --output results/hybrid.json
~~~

See [Phase 3 evaluation guide](docs/phase-3-evaluation.md). GitHub Actions runs the unit test suite on pushes and pull requests.

## Phase 4: LongMemEval benchmark

Download the official benchmark (kept local and git-ignored):

~~~
python scripts/download_longmemeval.py --variant s
~~~

Run session-level retrieval metrics:

~~~
python -m src.ltm.cli longmemeval --dataset data/longmemeval_s_cleaned.json --k 5 --limit 50
~~~

Optionally generate QA hypotheses with Gemini (one generation request per question):

~~~
python -m src.ltm.cli longmemeval --dataset data/longmemeval_s_cleaned.json --k 5 --limit 10 --generate-answers
~~~

The adapter reports Precision@K, Recall@K, MRR, Hit@1, and per-question-type results. No-gold-evidence/abstention questions are counted separately and excluded from retrieval averages. Use the official LongMemEval GPT-4o judge script to score generated hypotheses; see [Phase 4 guide](docs/phase-4-longmemeval.md). Retrieval metrics and end-to-end answer accuracy must be reported separately. The full 500-question LongMemEval-S retrieval comparison found BM25 Recall@5 91.44% and MRR 90.75% on 470 answerable questions, versus 32.09% and 20.98% for the lexical baseline. See the [full results, question-type breakdown, and paired bootstrap intervals](docs/results-longmemeval-s-bm25-retrieval-run-45924175926.md). A separate full-session run evaluated all 500 questions and reported BM25 Recall@5 96.8% and MRR 0.906 versus lexical Jaccard 34.6% and 0.230; this uses a different denominator/protocol and should not be conflated with the 470-question report. Its oracle-evidence span experiment achieved only 3.33% mean exact-span accuracy on 20 highly filtered cases. See [full-session retrieval and oracle-span results with limitations](docs/results-longmemeval-full-session-bm25-and-oracle-span-run-45924078547.md). The completed turn-level benchmark indexed 231,595 turns and covered all 470 answerable questions (30 abstentions excluded). Turn BM25 reached Recall@5 67.15%, Hit@5 79.36%, and MRR 66.30%, versus Jaccard 41.72%, 52.55%, and 40.01%. These are turn-evidence retrieval scores, not QA accuracy; multi-session and preference questions remain weak. See [full turn-level results and limitations](docs/results-longmemeval-turn-retrieval-run-45925646437.md) and the [benchmark protocol](docs/phase-4-longmemeval.md#turn-level-evidence-retrieval-new-benchmark). See the [follow-up failure analysis](docs/results-longmemeval-turn-failure-analysis-run-45926510628.md) for difficult examples and the next retrieval ablation plan. The stopword ablation is now implemented and reproduced in the full workflow: Recall@5 rose from 67.15% to 69.19% and Hit@5 from 79.36% to 81.28%, while MRR was essentially flat (66.30% to 66.17%). This remains exploratory because the fixed list was selected after inspecting the same test split; see the [reproducible ablation report and paired intervals](docs/results-longmemeval-stopword-ablation-run-45928603603.md). The same frozen list was then tested without retuning on the independent LoCoMo benchmark: Recall@5 improved from 41.20% to 44.79%, Hit@5 from 45.72% to 49.44%, and MRR from 34.96% to 38.32%; conversation-cluster bootstrap intervals were positive for all three. See the [LoCoMo protocol, per-type results, cluster-aware intervals, and limitations](docs/results-locomo-independent-stopword-validation-run-45929766151.md). A third benchmark, PRAGMA (100 users, 400 guidance queries, 4,167 sessions), produced the opposite result: the frozen list reduced Recall@5 from 62.95% to 61.90% and MRR from 84.16% to 82.99%, with user-cluster intervals below zero for both. This demonstrates task dependence; the default BM25 remains unchanged. See the [PRAGMA temporal protocol, subgroup regressions, bootstrap intervals, and research decision](docs/results-pragma-session-stopword-ablation-run-45930242216.md). A narrower, separately frozen policy that removes only `a`, `an`, `the`, `and`, and `or` was then tested on all three benchmarks. It produced small LongMemEval-S gains, near-zero LoCoMo changes, and near-zero PRAGMA changes; uncertainty intervals mostly include zero. Neither stopword variant is promoted. See the [selective stopword ablation report](docs/results-selective-stopword-retrieval-ablation-run-46050459925.md).

## Phase 5: memory-aware multi-format content creation

Create blogs, articles, social posts, emails, newsletters, reports, scripts, and product descriptions using a structured brief plus relevant user-scoped long-term memories. The feature uses the configured Gemini model; it does not train a new model.

Generate a blog post:

~~~
python -m src.ltm.cli content create --user demo --topic "Why long-term memory matters for AI assistants" --type blog --audience "technology students" --tone "clear and educational" --length medium --keywords memory RAG retrieval --output results/ai-memory-blog.md
~~~

By default, content creation retrieves user-scoped memories. To skip retrieval and keep stored memories out of the generation prompt:

~~~
python -m src.ltm.cli content create --user demo --topic "A private announcement" --type email --length short --no-memory
~~~

`--no-memory` does not make generation local: the brief is still sent to Gemini. See [the content-creation guide](docs/content-creation.md) for the full request/data-flow explanation and limitations.

Generate a report and request a separate editorial review:

~~~
python -m src.ltm.cli content create --user demo --topic "Evaluation of a conversational memory prototype" --type report --audience "research supervisors" --tone formal --length long --review --output results/memory-report.md
~~~

Revise a draft without overwriting the source:

~~~
python -m src.ltm.cli content revise --input results/ai-memory-blog.md --instructions "Shorten the introduction and add a practical example." --output results/ai-memory-blog-revised.md
~~~

See [Memory-aware content creation guide](docs/content-creation.md) for architecture, supported formats, design decisions, limitations, and a research evaluation plan. Generated drafts are not automatically stored as factual memories. Human review is required before publication.

## Phase 5.1: content quality evaluation

Compare drafts generated without memory, with retrieved memory, and with memory plus an advisory editorial review:

~~~
python -m src.ltm.cli content evaluate --user demo --dataset data/content_eval.json --output-dir results/content-eval
~~~

The harness saves blind draft files, a private provenance manifest, a shuffled human-rating CSV template, and an experiment summary. It does not invent quality scores or claim that memory improves quality; reviewers complete the rubric. Keep the manifest away from reviewers.

### Reproducible synthetic pilot

A small, synthetic eight-brief pilot and analysis tools are provided:

~~~
python scripts/seed_content_eval_pilot.py --user content-eval-pilot
python -m src.ltm.cli content evaluate --user content-eval-pilot --dataset examples/content_eval_pilot.json --output-dir results/content-eval-pilot
python scripts/analyze_content_eval.py --ratings results/content-eval-pilot/ratings_template.csv --manifest results/content-eval-pilot/manifest.jsonl --output results/content-eval-pilot/analysis.json
~~~

The default three-condition run makes 24 draft-generation requests plus 8 editorial-review requests. Add `--no-review` to use two conditions (16 draft requests). Complete ratings with independent reviewers before running the analysis script. The pilot is exploratory and does not establish quality improvement or statistical significance. See [pilot protocol and rubric](docs/content-evaluation-pilot.md).


## Phase 6: from-scratch neural language model with long-term memory

An optional research path now defines a small decoder-only Transformer trained from random initialization. It supports both a fixed 256-token UTF-8 byte tokenizer and a learned byte-level BPE tokenizer trained only on the WikiText-2 training split. It uses local next-token training and the existing SQLite memory store for retrieval-augmented prompting. It does not download pretrained weights or call a hosted generation API. The latest full CPU experiment ([workflow 43943240352](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/43943240352)) adds a held-out evaluation on eight fact values absent from instruction tuning, each asked in two ways. Retrieval surfaced the answer text in 16/16 cases for both tokenizers, but generated QA remained 0/16 with and without memory. More importantly, relevant memory increased teacher-forced gold-answer NLL on the unseen-fact set (byte: 5.9945 to 6.1474; BPE: 7.4471 to 7.6646), so this test provides no evidence that the model can use retrieved context to generalize to new facts. This contrasts with the earlier paraphrase benchmark, where relevant memory lowered NLL. The result is a small synthetic diagnostic, not broad statistical evidence or successful QA. The completed follow-up CPU run ([workflow 43945536520](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/43945536520)) used 112 memory-grounding SFT examples and added token-F1 diagnostics. On familiar paraphrases, relevant memory lowered teacher-forced answer NLL for byte (3.5668 to 3.0149) and BPE (3.0969 to 2.2382); BPE generated 2/16 exact answers (byte 0/16). On unseen fact values, both remained 0/16 exact; relevant memory changed NLL from 4.9473 to 4.8309 for byte and 5.7391 to 5.7526 for BPE. Retrieval still exposed answer-containing text in 16/16 cases, which is not model comprehension. The new SFT data improves some familiar-set signals but does not demonstrate general memory QA. See [completed follow-up results and limitations](docs/from-scratch-memory-lm.md#completed-memory-grounding-sft-follow-up-17-november-2026). See [unseen-fact results and limitations](docs/from-scratch-memory-lm.md#unseen-fact-memory-generalization-evaluation-17-november-2026) and [curated memory-control results](docs/from-scratch-memory-lm.md#curated-irrelevant-memory-control-16-november-2026).

Install the optional PyTorch dependency and train on a UTF-8 corpus you have permission to use:

~~~bash
python -m pip install -r requirements-tiny-lm.txt
python -m pip install -r requirements-tiny-lm-data.txt
python scripts/prepare_wikitext.py --output-dir data/wikitext-2
python scripts/train_tiny_lm.py --input data/wikitext-2/train.txt --validation-input data/wikitext-2/validation.txt --output-dir models/tiny-memory-lm --steps 3000
~~~

Then run the locally trained model with user-scoped memory retrieval:

~~~bash
python scripts/chat_tiny_lm.py --checkpoint models/tiny-memory-lm/best.pt --user demo --question "What am I working on?"
~~~

This first model is a small research prototype, not a frontier-quality chat model. It needs a suitable training corpus and instruction tuning before it can answer reliably. Model checkpoints and corpora are git-ignored/not to be committed. See [From-scratch memory LLM plan](docs/from-scratch-memory-lm.md) for architecture, limitations, data governance, and milestones.


## MemoryAgentBench cross-run report comparison

Compare two complete, manifest-backed aggregate reports only when their dataset revision, prepared input, declared scope, split/source coverage, conditions, scoring protocol, and (by default) bootstrap settings match:

```bash
python scripts/compare_memoryagentbench_reports.py --left results/run-a.json --right results/run-b.json --output results/comparison.json
```

The tool reports descriptive differences, not cross-run statistical significance. See the [MemoryAgentBench protocol](docs/next-benchmark-memoryagentbench-protocol-20261129.md#cross-run-report-comparability-contract) for the compatibility contract and the explicit point-estimate-only override.


For paired cross-run uncertainty analysis, the scorer can optionally export a private hashed-ID/correctness sidecar with `--paired-scores-output`. The comparison utility accepts both sidecars and performs a context-cluster bootstrap on paired per-question score differences. Keep these files local and private; the output reports confidence intervals, not p-values or significance claims. See the [paired comparison protocol](docs/next-benchmark-memoryagentbench-protocol-20261129.md#optional-paired-cross-run-inference-with-private-score-sidecars).
