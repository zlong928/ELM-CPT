# ELM-CPT

Domain-adaptive continual pretraining for engineered living materials. [中文说明](README_zh.md) · [Reproduction guide](docs/reproduce.md) · [V2 data card](data/README.md)

[Download V2 data](https://github.com/zlong928/ELM-CPT/releases/download/v2.0/ELM-CPT-Dataset-v2.0.zip) · [Benchmark](evaluation/blind.jsonl) · [Predictions](results/)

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

## Repository map

| Directory | Contents |
|---|---|
| [src](src/) | Corrected V1 baseline, V2 chunking, 33 task cards, QA verification, repair and packing |
| [training](training/) | Two-GPU LoRA launcher and chunked loss plugin |
| [data](data/) | Manifest, validation report and checksums. Download the four JSONL files below |
| [evaluation](evaluation/) | 693 prompts in blind.jsonl and reference answers with evidence in gold.jsonl, plus generation, inference and scoring |
| [results](results/) | Per-question responses in base.jsonl, v1.jsonl, r2.jsonl and v2.jsonl, training loss and metrics |
| [docs](docs/) | [Setup, training and evaluation commands](docs/reproduce.md) |

## Recompute the scores

Run from the repository root with Python 3.10+. No GPU or training download is needed. Match predictions and answers by id. The final argument is the target model.

```sh
python evaluation/score.py results/base.jsonl results/v1.jsonl results/r2.jsonl results/v2.jsonl
```

## Download and verify V2

Extract the [release ZIP](https://github.com/zlong928/ELM-CPT/releases/download/v2.0/ELM-CPT-Dataset-v2.0.zip) at the repository root. Alternatively use GitHub CLI from a clone.

```sh
gh release download v2.0 -p ELM-CPT-Dataset-v2.0.zip
unzip -n ELM-CPT-Dataset-v2.0.zip
python check.py
```

The archive places train_packed_4096_v2.jsonl and val_ppl_9b.jsonl in data/ alongside qa_accepted.jsonl and lineage.jsonl. Only the first file goes into training. QA is already included. Each lineage row describes the corresponding packed row. No model weights or V1 corpus are bundled. See [reuse notes](NOTICE.md).
