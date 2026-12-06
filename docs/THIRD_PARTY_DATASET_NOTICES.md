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


## Exact upstream license text check — 5 December 2026

The following primary-source license files and dataset cards were rechecked. This is a factual inventory, not legal advice or a determination that every embedded source item is cleared.

- **LoCoMo:** the official `snap-research/locomo/LICENSE.txt` is the Creative Commons Attribution-NonCommercial 4.0 International license. It is not a commercial-use license. CC BY-NC 4.0 also requires attribution, indication of changes when applicable, and no additional restrictions. The license text cautions that licensors should secure necessary rights and that other rights in the material may still restrict use. Source: https://github.com/snap-research/locomo/blob/main/LICENSE.txt
- **LongMemEval:** the official `xiaowu0162/LongMemEval/LICENSE` is MIT, with copyright notice for Di Wu (2024). Preserve the notice and permission text when redistributing covered material. Source: https://github.com/xiaowu0162/LongMemEval/blob/main/LICENSE
- **PRAGMA:** the current Hugging Face dataset card identifies the license as `nvidia-license` and says the dataset is constructed from sampled NVIDIA Privasis-Zero records. The linked `LICENSE` file is the NVIDIA License. Section 3.3 limits the Work and derivative works to non-commercial research or evaluation; section 3.1 requires a complete license copy and retention of existing copyright/attribution notices for redistribution. Sources: https://huggingface.co/datasets/stellahj/PRAGMA and https://huggingface.co/datasets/stellahj/PRAGMA/blob/main/LICENSE. Do not substitute terms from a different NVIDIA Evaluation Dataset License; this is the exact license file attached to PRAGMA. The chain of title for sampled source records still warrants review.
- **MemoryAgentBench:** the pinned dataset card metadata declares `mit`, but the pinned repository listing showed no top-level LICENSE file. The dataset card describes adapted source material; therefore the MIT metadata tag alone does not establish that every embedded source passage is independently cleared for redistribution. Sources: https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/blob/00d1946269e29b41eed74511997afa8171b91e08/README.md and https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/tree/00d1946269e29b41eed74511997afa8171b91e08

### Practical consequences

1. Keep LoCoMo and PRAGMA out of commercial use unless separate rights are obtained.
2. Do not redistribute PRAGMA data or derivatives unless the NVIDIA License's non-commercial restriction, full-license-copy requirement, and notice-retention conditions are met.
3. Do not redistribute MemoryAgentBench source passages until the embedded source-rights chain is checked; a dataset-card MIT tag is not sufficient evidence by itself.
4. Keep LongMemEval attribution and MIT notices with any covered redistribution.
5. Do not treat any dataset license as the repository's software license. The project owner still needs to select a separate license for the source code.
