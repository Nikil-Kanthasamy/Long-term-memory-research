# TinyLM experiment results and limits

**Reviewed:** 5 December 2026  
**Workflow:** [Corrected TinyLM full training/evaluation run 47463286623](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463286623) (successful; aggregate-only artifact uploaded)

This is a small from-scratch byte/BPE Transformer research track. It is separate
from the persistent SQLite memory application and is not a replacement for the
hosted Gemini generator.

## Generated-answer evaluation

The run evaluated byte, BPE, and causal-copy variants on manually authored
synthetic memory QA cases:

| Variant | Familiar cases | Unseen-fact cases | Paraphrase-alias cases |
|---|---:|---:|---:|
| Byte | 0/16 exact | 0/64 exact | 0/16 exact |
| BPE | 0/16 exact | 0/64 exact | 0/16 exact |
| Byte + causal copy | 0/16 exact | 0/64 exact | 0/16 exact |

Retrieval did expose the literal gold answer in 16/16 familiar cases, 59/64
unseen cases (92.2%), and 16/16 paraphrase-alias cases for all three variants. Despite this evidence exposure, generated-answer exact-match accuracy
remained zero. Token F1 was also low. This isolates the primary failure:
retrieval often finds the evidence, but the tiny generator does not reliably
turn it into the required answer.

Teacher-forced gold-answer NLL often decreased with relevant memory, including
cluster-bootstrap intervals below zero on the byte/BPE familiar and unseen
sets. That is a likelihood diagnostic, not free-generation accuracy. Irrelevant
memory sometimes also reduced NLL, so it does not prove the model selectively
uses relevant facts.

## Extractive span experiments

- Joint span selection on 57 synthetic evaluation examples improved from 0%
  before supervision to 49.1% after one training run. Across three seeds the
  mean was 48.0% (range 42.1%–52.6%).
- A paraphrased-question set of 14 examples reached a three-seed mean of 69.0%
  (range 64.3%–71.4%).
- An independent paraphrase-fact set of 40 examples reached only 28.3%
  (range 25%–35%).
- On a 20-example LongMemEval oracle-evidence extractive subset, the three-seed
  mean exact-span accuracy was 3.3% (range 0%–10%).

### Full LongMemEval session retrieval and oracle-evidence check

The uploaded 43-file ZIP artifact (32,812 bytes compressed; 75,843 bytes uncompressed) was downloaded and checked: no per-case/question/prompt/answer fields, raw example records, checkpoints, or generated chats were present. The two example JSON files in the archive were count-only redaction placeholders. Artifact SHA-256: `f7ac5e344ab88255dfa721e4dc59a7612d2343baa31abef7171c9656ed940194`.

The corrected full workflow [run 47463286623](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463286623) also built a separate full-session retrieval baseline over 500 LongMemEval S questions:

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.862 | 0.944 | 0.968 | 0.982 | 0.906 |
| Lexical Jaccard | 0.090 | 0.232 | 0.346 | 0.608 | 0.230 |

This is session retrieval against the benchmark's evidence-session labels, not answer accuracy or evidence-span localization. BM25 clearly outperformed this simple Jaccard baseline; the result supports retaining BM25 for this protocol, not claiming a semantic retriever.

The same run attempted extractive span localization only where an answer was explicitly marked present and the exact reference answer remained in the truncated evidence turn. Just 20/500 questions met this strict eligibility rule; 480 were excluded (342 answer not literal in retained evidence, 76 question exceeded context, 32 invalid question/answer, 30 abstentions). On those 20 eligible examples, the three seed exact-span scores were 0%, 0%, and 10% (mean 3.3%). This small, heavily filtered subset is a diagnostic, not a representative LongMemEval answer-quality estimate.

The synthetic in-distribution span result does not transfer to independent
paraphrase facts or real LongMemEval evidence. The contextual-versus-token-
embedding key ablation favored contextual keys in all three paired seeds, with
a mean exact-span difference of +17.0 percentage points; three seeds are too
few to establish a robust architectural conclusion.

## Conclusion

The from-scratch TinyLM does **not** pass the memory-grounded answer-quality
gate. Keep it experimental and do not make it the default content generator.
The SQLite memory application and retrieval evaluation should be assessed
separately from this small generator. Larger held-out real-user-safe datasets,
more independent clusters, and stronger free-generation evaluation are needed
before revisiting integration.

## CI artifact note

All model training and evaluation steps in run 47461096990 completed, but the
final artifact-sanitization step failed because one generated JSON file was a
top-level array rather than an object. The artifact upload was skipped, so this
run published no checkpoint or report artifact. The sanitizer now replaces
top-level record arrays with count-only redaction records and removes per-case
payloads. Corrected full workflow [run 47463286623](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47463286623)
passed all steps and uploaded the aggregate-only artifact. The uploaded 43-file
archive was inspected: no question or answer text, context, dialogue, or per-case/per-question rows remained; aggregate metric names such as gold-answer NLL were retained. No checkpoint or generated chat was included.

## Observed training environment

The first full run used Python 3.11 and CPU PyTorch 2.15.0+cpu; the installed Hugging Face `datasets` package was 4.8.5 and NumPy was 2.4.6. These are observed CI versions from the run log, not a fully pinned TinyLM environment lock. The training workflow's CPU PyTorch dependency is currently range-based, so exact environment recreation still requires retaining the workflow log or introducing a resolved lock in a future reproducibility pass.


## Repeat execution and artifact verification (5 Dec 2026)

A later execution of the full CPU training/evaluation workflow, [run 47552708754](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47552708754), also completed successfully. Its aggregate-only artifact was downloaded and inspected: 43 JSON files, 32,808 bytes compressed, with aggregate metrics/protocol metadata only; no checkpoint files, raw question/answer text, dialogue, generated chats, or per-case records were present. Artifact SHA-256: `5df2fbaa5545fb6991cbef88abbb79491d24d0f9f3ebae443fabb3d8f10a61f0`. The run also completed 329 tests with 0 failures and no optional PyTorch skips.

The repeated full-session BM25 result was unchanged across 500 LongMemEval S questions (recall@1 0.862, recall@5 0.968, recall@10 0.982, MRR 0.906). The strict oracle-evidence span subset again contained only 20 eligible questions; three-seed exact-span accuracy was 0%, 0%, and 10% (mean 3.3%). This repeat execution strengthens confidence that the reported pipeline behavior is reproducible, but it does not change the TinyLM no-go decision: retrieval success is not generated-answer quality, and real-benchmark span localization remains poor.



## Artifact sanitizer correction — 5 December 2026

Review of the 47552708754 artifact found that the sanitizer treated the `memory` evaluation-condition key as private memory content and removed its aggregate metrics. This was over-redaction, not a data leak. The sanitizer now renames a structured condition object to `relevant_memory` and preserves only allowlisted numeric aggregate fields; raw strings, lists, and arbitrary nested values are dropped. Regression tests cover both metric retention and text/identity-like redaction.

The original artifact remains safe but incomplete. The corrected sanitizer passed the standard CI suite (330 tests on Python 3.11, 3.12, and 3.13; 56 optional PyTorch skips). The corrected full CPU rerun, [run 47554701086](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701086), completed successfully with 329 tests and no optional PyTorch skips. Its replacement artifact contains 43 JSON files (33,210 bytes compressed; 78,581 bytes uncompressed), SHA-256 `416738c205149ccf97cc0790743b7fa6f4ef196e7617fbc06b3f4c6d1c21a34e`. I downloaded and inspected it: all relevant-memory condition summaries are present under `relevant_memory`, with only allowlisted numeric aggregate fields (`correct`, `total`, `exact_contains_accuracy`, `mean_token_f1)); no raw question/answer text, dialogue, per-case records, checkpoints, or generated chats were present. This closes the sanitizer over-redaction issue for the artifact pipeline, but does not change the TinyLM no-go decision.


## Follow-up sanitizer regression review — 5 December 2026

After verifying the corrected aggregate artifact from [run 47554701086](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47554701086), a defense-in-depth review identified that direct input fields named `relevant_memory`, `relevant_memories`, `irrelevant_memory`, or `irrelevant_memories` were not explicitly included in the private-key denylist. The sanitizer now drops these aliases, with regression tests covering text, nested records, and identity-like values. This does not affect the safe `relevant_memory` output label produced internally when the structured `memory` condition is converted after the input-key check. Standard CI passed on both branches after the change. The previously inspected artifact remains the evidence for the corrected numeric aggregate retention; the alias hardening is a subsequent defense-in-depth source change.


## Full sanitizer-hardened CPU/PyTorch rerun — 5 December 2026

The full TinyLM workflow [run 47557251696](https://github.com/Nikil-Kanthasamy/Long-term-memory-research/actions/runs/47557251696) completed successfully on the sanitizer-hardened research head. All 40 workflow steps passed, including the LongMemEval full-session retrieval build, oracle-evidence span experiment, report sanitization, and aggregate-only artifact upload.

Artifact 15948956160 (`tiny-memory-lm-aggregate-evaluations-47557251696.zip`) was downloaded and inspected. It contains 43 JSON files, no model checkpoints/weights, no logs, and no raw question, answer, memory, conversation, or per-question rank records. Relevant-memory aggregate metric objects are preserved only through the explicit numeric allowlist. ZIP SHA-256: `c356d0307a98b75a9ad4d4f080233277b2c7b0534451f097c3efd5804806b026`.

Updated results:
- Synthetic memory QA (16 cases): retrieval/evidence exposure contains the gold answer in 16/16 cases, but free-generation exact match remains 0/16 with and without relevant memory; mean token F1 is also 0. Relevant-memory teacher-forced gold-answer NLL improves by 0.4889 nats on average (95% fact-cluster bootstrap CI [-0.6739, -0.2915]), but teacher-forced likelihood is not generated-answer accuracy.
- Unseen synthetic memory QA (64 cases): retrieved evidence contains the gold answer in 59/64 cases (0.9219), while free-generation exact match remains 0/64 with or without memory. Relevant-memory token F1 is 0.03125 versus 0.0 without memory; this small exploratory difference does not establish useful answer generation. Teacher-forced NLL improves by 0.3419 nats (95% cluster-bootstrap CI [-0.5293, -0.1700]).
- Paraphrase-alias QA (16 cases): retrieval contains the gold answer in 16/16, but exact generated-answer match remains 0/16. Token F1 is 0.0324 with relevant memory versus 0.0114 without; the eight independent fact clusters make this only exploratory. The NLL interval includes zero.
- LongMemEval S full-session retrieval (500 questions): BM25 MRR 0.90635, recall@1 0.862, recall@3 0.944, recall@5 0.968, recall@10 0.982. This is a full-session lexical retrieval result, distinct from earlier turn-level results and not an answer-accuracy score. Transparent Jaccard baseline MRR 0.22992 and recall@10 0.608.
- LongMemEval oracle-evidence joint-span seed sweep (20 examples, seeds 13/29/47): mean exact-span accuracy 0.0333, range 0.0–0.1; no gold answer length was supplied. This remains a weak span-localization result, not a generator.

**Conclusion:** the small model remains research-only and is not suitable as the default memory-grounded answer generator. Retrieval and teacher-forced likelihood improvements do not compensate for zero exact free-generation accuracy. Do not claim production readiness.
