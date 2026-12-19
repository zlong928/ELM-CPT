# ELM-CPT V2 data card

Training uses train_packed_4096_v2.jsonl with a single text field. The 14,886 sequences contain 57,807,916 tokens from 5,823 papers, 51,628 chunks and 22,410 QA pairs. The pinned tokenizer gives a maximum of 4,080 tokens. The manifest records the pre-audit status. The subsequent validation report confirms structural checks only. Semantic review remains pending.

The 630 validation rows in val_ppl_9b.jsonl reproduce training-time validation. Earlier overlap analysis flagged 19 rows against V1. Use a separately audited split for generalization. The 611-row diagnostic is not bundled. V1 corpus and intermediate caches are excluded. Do not use the benchmark for fitting.

Run sha256sum -c SHA256SUMS here on Linux, or shasum -a 256 -c SHA256SUMS on macOS. Source papers and benchmark excerpts have separate rights. Check the applicable source terms before reuse. The release ZIP extracts into data/ from the repository root.

| File | Records | Purpose |
|---|---:|---|
| train_packed_4096_v2.jsonl | 14,886 | Packed training text |
| val_ppl_9b.jsonl | 630 | Validation text |
| qa_accepted.jsonl | 22,410 | Accepted questions, answers, evidence, task cards and DOI |
| lineage.jsonl | 14,886 | One row per training sequence in the same order, with unit IDs and token count |

Use only the packed training file as training input. The QA file documents examples already incorporated in the packs. The validation file is for evaluation only.
