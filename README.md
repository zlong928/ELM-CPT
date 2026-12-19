# ELM-CPT

Domain-adaptive continual pretraining for engineered living materials. [中文说明](README_zh.md) · [Reproduction guide](docs/reproduce.md) · [V2 data card](data/README.md)

This research package compares a corrected paper-level baseline with a section-level approach on Qwen3.5-9B-Base. V2 uses 33 task cards, quotation checks and TF-IDF packing. ELM-QA-693 measures reading comprehension on held-out paper excerpts.

```mermaid
flowchart LR
 A[Clean documents] --> B[V1 paper QA]
 A --> C[V2 section QA]
 B --> D[Corrected random packs]
 C --> E[Evidence checks and TF-IDF packs]
 D --> F[9B LoRA CPT]
 E --> F
 F --> G[ELM-QA-693]
 H[Base] --> G
```

## Inspect the evidence

[Training curves as step and loss pairs](results/training.json) · [All metric counts and confidence intervals](results/metrics.json)

| Model | Short /162 | Compare /141 | Explicit claim /390 | Accept lone zero /390 |
|---|---:|---:|---:|---:|
| Base | 91 | 85 | 252 | 293 |
| V1 first epoch | 75 | 60 | 264 | 271 |
| V1 second epoch | 77 | 60 | 271 | 274 |
| V2 first epoch | 80 | 62 | 289 | 290 |

V2 improved claim labeling over V1. Its ranking against Base depends on how the evaluator interprets a bare zero. Base led on both extractive tasks. No model reliably used the requested pipe separator. These results do not establish improved open-ended reasoning or a causal advantage of semantic packing.

## Start here

With the separately supplied benchmark and prediction files, rescore using only Python 3.10+ from the repository root.

```sh
python evaluation/score.py results/base.jsonl results/v1.jsonl results/r2.jsonl results/v2.jsonl
```

JSONL assets are held locally pending distribution review. The public checkout supports code inspection and use with your own inputs. The historical scoring and integrity checks require separate data files. No weights or V1 corpus are bundled. Rebuilding uses your own cleaned articles, split information and model service. No license for redistribution of third-party text is implied.
