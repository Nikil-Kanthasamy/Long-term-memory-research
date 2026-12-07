# MemoryAgentBench evidence annotation protocol

**Status:** protocol only; no evidence labels or benchmark scores are claimed by this document.

## Why a second measure is needed

The current lexical diagnostic checks whether a normalized accepted-answer alias occurs literally in a retrieved chunk. On the primary EventQA subset, that proxy covers fewer than 1% of questions even when the full context is searched. This is not a valid estimate of semantic evidence recall: an answer can be supported by a passage without the answer string appearing in it.

The next evaluation should use human-annotated supporting spans in the prepared context. Keep this measure separate from the official answer-generation metric and from the existing lexical diagnostic.

## Annotation unit and scope

- Annotate only the primary-source questions: EventQA for Accurate Retrieval and FactConsolidation for Conflict Resolution.
- Preserve the pinned dataset revision, source identifier, context index, and QA-pair identifier. Do not combine contexts or split questions randomly across contexts.
- Annotators inspect the complete source context and question, not retriever output. Hide retrieval rankings and system identity during annotation.
- A supporting span is the smallest contiguous passage that contains the fact(s) needed to justify an answer. Include multiple spans when the answer requires evidence from multiple passages.
- Record alternative sufficient evidence sets separately. A question may have more than one valid way to support its answer.
- Do not mark an answer string alone as evidence unless the surrounding context establishes the relevant fact and its relation to the question.

## Label schema

Store one JSON object per QA pair in a local, git-ignored JSONL file. Example schema (illustrative only; contains no benchmark text):

~~~json
{
  "dataset_revision": "00d1946269e29b41eed74511997afa8171b91e08",
  "split": "Accurate_Retrieval",
  "source": "eventqa_example",
  "context_index": 0,
  "qa_pair_id": "source-provided-id",
  "annotation_status": "answerable",
  "evidence_sets": [
    {
      "set_id": "primary",
      "spans": [
        {
          "chunk_index": 2,
          "start_char": 14,
          "end_char": 96,
          "role": "supporting"
        },
        {
          "chunk_index": 5,
          "start_char": 0,
          "end_char": 48,
          "role": "supporting"
        }
      ]
    }
  ],
  "annotator_id": "A",
  "guideline_version": "1"
}
~~~

Offsets are zero-based, half-open character offsets into the exact prepared chunk string. The span text is intentionally not duplicated into the annotation file; this avoids another copy of benchmark text and makes offsets auditable against the pinned local prepared file. chunk_index is zero-based and refers to the unchanged ordered chunk list. Do not normalize, trim, or rewrite chunk text after annotation.

Allowed annotation_status values:

- answerable: at least one sufficient evidence set is identified.
- insufficient_context: the supplied context does not contain enough information to answer.
- ambiguous: materially different interpretations remain after applying the question and context.
- needs_adjudication: annotators disagree or cannot apply the guideline consistently.

For non-answerable statuses, use an empty evidence_sets array and record a short categorical reason in a separate reason_code field (for example, missing_fact, ambiguous_entity, or temporal_scope_unclear). Do not write explanatory benchmark passages into aggregate reports.

## Annotation and adjudication procedure

1. Two annotators independently label every question in a pilot spanning each primary source and context-size variant.
2. Compare answerability labels, evidence-set completeness, and span boundaries. Resolve disagreements by discussion; a third adjudicator decides unresolved cases.
3. Revise the guideline only on the pilot, then freeze its version before annotating the remaining evaluation questions.
4. Keep one annotation JSONL file per annotator. Each row must include that annotator's stable `annotator_id` and the frozen `guideline_version`. Validate each file independently with `scripts/evaluate_memoryagentbench_evidence.py`, then compare the two files with `scripts/analyze_memoryagentbench_annotation_agreement.py`. The agreement tool requires distinct annotator IDs, one shared guideline version, valid labels, and identical QA-key coverage. It reports binary answerability agreement and Cohen's kappa, full status agreement, exact span-set agreement, exact evidence-set-structure agreement, and mean character-interval intersection-over-union (IoU). Character IoU is a boundary-overlap diagnostic, not token-level agreement. Pairs where either annotator selects `needs_adjudication` are counted and excluded from resolved answerability/status agreement; they still require adjudication before final labels are frozen.
5. Keep annotator identities out of published reports. Retain local annotation files and adjudication notes outside Git.

## Retrieval metrics

Let each question have one or more alternative sufficient evidence sets. Each set contains one or more required gold spans.

For a retrieved top-K chunk set:

- Evidence-set hit@K: 1 if at least one complete sufficient evidence set has every required span's chunk retrieved; otherwise 0.
- Gold-chunk recall@K: fraction of distinct gold span chunks retrieved. When alternative evidence sets overlap, deduplicate by chunk index for this metric and report the evidence-set hit alongside it.
- Evidence-set MRR: reciprocal rank of the first K at which any complete sufficient evidence set is present; zero if no set is complete within the evaluated depth.
- Full-context ceiling: apply the same evidence-set test to all chunks. If a gold set is not covered by the full context, flag the annotation/context inconsistency rather than scoring a retriever failure.

Report answerable questions as the denominator for evidence retrieval. Report insufficient-context and ambiguous questions separately; never silently drop them. Also report counts by source and context-size variant. Use context-grouped uncertainty estimates because questions from the same context are not independent.

For multi-hop questions, partial retrieval of one required span must not count as a successful evidence-set hit. This prevents a retriever from receiving full credit for finding only one side of a multi-fact answer.

## Conflict-resolution extension

For FactConsolidation, annotate which evidence spans establish the current value and which establish superseded values. Add a span-level temporal_role from current, superseded, or context_only; the validator requires this field on every Conflict_Resolution span and rejects it on other splits. An optional normalized attribute_key may group facts about the same attribute. Evaluate current-state and history questions separately. A retrieved old value must not count as support for a present-state answer merely because it mentions the same entity and attribute.

**Implementation limitation:** the current evidence scorer validates temporal_role values but does not yet consume them in scoring, classify questions as current-state versus history, or report temporal-role-stratified metrics. Its aggregate evidence-set hit, gold-chunk recall, and MRR must not be interpreted as temporal correctness. The scorer now marks this limitation in every Conflict_Resolution report (temporal_role_analysis.status = not_implemented). A future implementation needs an explicit, validated question-scope label and metrics that respect the annotated temporal roles; this protocol requirement is not yet satisfied by the current scorer.

Keep stale-answer rate, unsupported-answer rate, and official answer correctness separate from evidence retrieval metrics.

## Leakage, quality, and reporting checks

Before scoring, validate locally that:

- every annotation key maps to exactly one prepared QA pair;
- the dataset revision, source, context index, and QA-pair ID match;
- every span has integer offsets satisfying 0 <= start_char < end_char <= len(chunk);
- each evidence set contains at least one span and references valid chunk indices;
- duplicate annotation keys and duplicate span records are rejected;
- no annotation references a chunk from another context;
- all retriever conditions use the same frozen chunks, tokenization, and ranking depth;
- annotators did not see system rankings and no future context was exposed during incremental replay.

Publish aggregate counts, agreement statistics, and retrieval metrics only. Do not upload prepared JSONL, annotation JSONL, raw benchmark text, span text, or per-question predictions as workflow artifacts.

## Interpretation guardrails

Evidence retrieval is not answer generation. A system can retrieve the right evidence and still answer incorrectly, or answer correctly without retrieving a labeled span. Report at least three independent outcomes:

1. evidence retrieval (this protocol);
2. official benchmark answer score from generated predictions;
3. unsupported/stale answer diagnostics, especially for conflict resolution.

Do not tune on the final held-out questions. Freeze retriever settings on context-grouped development data and preserve a separately reported held-out result.


## Local agreement analysis command

Keep both annotator files, prepared benchmark JSONL, and adjudication records in ignored local storage. After independently validating each annotator file, run:

~~~bash
python scripts/analyze_memoryagentbench_annotation_agreement.py \
  --prepared data/memoryagentbench/prepared.jsonl \
  --annotator-a data/memoryagentbench/annotations/reviewer-a.jsonl \
  --annotator-b data/memoryagentbench/annotations/reviewer-b.jsonl \
  --output data/memoryagentbench/reports/annotation-agreement.json
~~~

The command writes an owner-only aggregate report. It does not emit QA IDs, annotator IDs, evidence text, or per-question labels; it does not adjudicate disagreements or alter either original annotation file. The report's character-interval IoU compares the union of annotated character ranges per chunk for questions both annotators mark answerable. Exact evidence-set-structure agreement is reported separately so alternative sufficient sets are not silently flattened into a single success metric. Cohen's kappa is null when chance agreement is mathematically undefined (for example, when both reviewers use only one answerability class).


## Question-type metadata audit (local, aggregate-only)

Prepared QA records preserve the upstream `question_type` metadata when present. Before using it for subgroup metrics, inspect its actual values and coverage on the pinned local prepared data:

~~~bash
python scripts/audit_memoryagentbench_question_types.py \
  --prepared data/memoryagentbench/Conflict_Resolution.jsonl \
  --output data/memoryagentbench/reports/question-type-audit.json
~~~

The command verifies the prepared manifest, pinned dataset revision, and prepared JSONL hash. Its output contains counts grouped by split and source, including missing or malformed labels, plus provenance hashes. It does not emit questions, answers, QA IDs, or raw benchmark text. It deliberately does not infer that any upstream label means current-state or history. A reviewer must establish the label semantics from the pinned source implementation/data before mapping values to temporal scopes. If labels do not unambiguously encode that distinction, add a separate human-validated scope annotation rather than guessing from question wording.


### Upstream source-code cross-check — 7 December 2026

A source inspection of the upstream MemoryAgentBench implementation found that `ConversationCreator` carries `question_types` into per-question template metadata, but the FactConsolidation query template in `utils/templates.py` does not interpolate that field. Instead, the FactConsolidation prompt instructs the system to resolve conflicts by selecting the fact with the newest/largest serial number. This supports treating FactConsolidation's intended target as latest-fact resolution; it does **not** establish a current-state/history taxonomy for individual questions, nor does it validate the exact values present in the pinned prepared dataset. See the upstream [conversation creator](https://github.com/HUST-AI-HYZ/MemoryAgentBench/blob/main/conversation_creator.py) and [template definitions](https://github.com/HUST-AI-HYZ/MemoryAgentBench/blob/main/utils/templates.py).

Accordingly, do not map `question_type` values to temporal scope. Run the local aggregate audit against the pinned prepared file, record its actual value distribution, and compare the pinned dataset revision with the upstream source revision used for interpretation. If a genuine history-question subgroup is required, it needs a separate human-validated per-question scope annotation and an adjudicated guideline. If the benchmark contains only latest-fact questions, report temporal roles as supporting latest-state evidence rather than inventing a historical subgroup.
