# Third-party dataset notices and licensing review

**Reviewed:** 5 December 2026  
**Purpose:** identify upstream terms that constrain local evaluation, artifact publication, and any future commercial use. This is a research checklist, not legal advice.

## Dataset inventory

| Dataset | Upstream source / pinned identity | Declared terms | Project handling |
|---|---|---|---|
| MemoryAgentBench | Hugging Face `ai-hyz/MemoryAgentBench`, revision `00d1946269e29b41eed74511997afa8171b91e08` | Dataset card declares MIT | Download only into ignored local `data/`; no raw dataset or per-case text in CI artifacts. The card does not enumerate licenses for every underlying source passage, so the MIT tag alone is not a complete chain-of-title review. |
| LongMemEval S | Official [LongMemEval repository](https://github.com/xiaowu0162/LongMemEval) and [cleaned Hugging Face dataset](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) | Upstream repository provides MIT license | Keep source data local and pinned; publish aggregate metrics only. Preserve copyright/license notice when redistributing any covered material. |
| LoCoMo | Official [Snap Research LoCoMo repository](https://github.com/snap-research/locomo) | CC BY-NC 4.0 | Non-commercial use only. If sharing covered material or adaptations, provide attribution, identify changes, and link the license. Do not use this dataset or covered derived materials for commercial use without separate permission. |
| PRAGMA | [Hugging Face PRAGMA dataset](https://huggingface.co/datasets/stellahj/PRAGMA), based on sampled NVIDIA Privasis-Zero records | Dataset card states NVIDIA License; non-commercial research and evaluation use | Restrict use to non-commercial research/evaluation. Review the current LICENSE file and NVIDIA upstream terms before any distribution or commercial use. Keep raw histories and query/evidence rows local. |

## Practical restrictions for this repository

1. Raw benchmark exports, prepared JSONL, question/answer text, conversation histories, per-case predictions, and checkpoints are excluded from source control and public CI artifacts.
2. CI uploads aggregate-only JSON reports. This is a privacy and licensing minimization measure; it is not a legal determination that every possible aggregate or derivative is freely redistributable.
3. LoCoMo and PRAGMA are explicitly non-commercial. Do not use their data or potentially covered derivatives to support commercial product claims, demonstrations, or services without permission and legal review.
4. MemoryAgentBench's MIT metadata does not resolve rights in any third-party source passages embedded in the benchmark. Keep the data private and do not redistribute it until the underlying source rights are independently checked.
5. LongMemEval's MIT license applies to the licensed dataset/repository material; preserve attribution and the upstream notice for any redistribution.
6. The benchmark papers and repositories should be cited when reporting results. Dataset citations are not substitutes for license compliance.

## Repository software license

No project-level `LICENSE` file was present on the research branch at this review. Do not assume the repository's own source code is MIT, Apache-2.0, or otherwise open-source licensed merely because some dependencies or datasets use those licenses. The project owner must choose and add a software license before a public release. Dataset terms remain separate regardless of the chosen software license.

## Sources checked

- [MemoryAgentBench dataset card at the pinned revision](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/blob/00d1946269e29b41eed74511997afa8171b91e08/README.md) — card metadata declares MIT; its dataset description also describes adapted source materials.
- [LongMemEval upstream repository](https://github.com/xiaowu0162/LongMemEval) and [LICENSE](https://github.com/xiaowu0162/LongMemEval/blob/main/LICENSE) — MIT.
- [LoCoMo upstream repository](https://github.com/snap-research/locomo) and [LICENSE.txt](https://github.com/snap-research/locomo/blob/main/LICENSE.txt) — CC BY-NC 4.0.
- [PRAGMA dataset card](https://huggingface.co/datasets/stellahj/PRAGMA) — states NVIDIA License and non-commercial research/evaluation use; see its linked `LICENSE` for operative terms.

## Release gate

Before any public or commercial release:
- choose and add the repository's software license;
- verify the exact pinned dataset revisions and operative license files again;
- identify and review upstream source rights for MemoryAgentBench's embedded text;
- retain required notices and attribution in any allowed redistribution;
- exclude LoCoMo and PRAGMA from commercial evaluation unless separate permission is obtained;
- have counsel review any uncertain use of benchmark-derived materials.
