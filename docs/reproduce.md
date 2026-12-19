# Reproduction guide

Run from the repository root. Use Python 3.10–3.12 without optimization flags. Scoring uses only the standard library. For CPU corpus processing install tokenizers==0.23.3 and a C compiler. For the GPU path use a Linux CUDA environment with the packages pinned in requirements.txt. The training plugin patches the exact Transformers forward implementation and should be rechecked on upgrades.

## Evaluation

Place blind.jsonl and gold.jsonl in evaluation/. The inference program reads only the blind data. Start each run in a fresh process. Supply the original Qwen3.5-9B-Base directory and the trained LoRA paths. The model checkpoints correspond to V1 step 1169, its second epoch step 1169, and independent V2 step 931.

```bash
set -eu
python evaluation/inference.py "$MODEL_DIR" <evaluation/blind.jsonl >results/base.jsonl
python evaluation/inference.py "$MODEL_DIR" "$V1" <evaluation/blind.jsonl >results/v1.jsonl
python evaluation/inference.py "$MODEL_DIR" "$R2" <evaluation/blind.jsonl >results/r2.jsonl
python evaluation/inference.py "$MODEL_DIR" "$V2" <evaluation/blind.jsonl >results/v2.jsonl
python evaluation/score.py results/{base,v1,r2,v2}.jsonl
```

Greedy BF16 decoding uses left padding, batches of 20, a 128-token ceiling, blocked opening think marker and first nonempty line stopping. Exact normalizes case, spacing and a final period. Format requires pipe-delimited sentence IDs. Joint also requires the correct answer and evidence set. Label extracts an initial verdict. Zero also accepts a lone 0 as unknown. Flex_joint accepts a comma or colon too. Only read claim metrics within claim groups. Intervals use 5,000 paired resamples of DOI clusters with seed 81 reset per contrast. This differs slightly from the exploratory run that advanced one random stream across contrasts.

For a separate benchmark, supply a fresh directory containing sources.jsonl with doi, title, domain and sentences. Screen for overlap with your own training and validation sets first. Historical screening excluded pilot, validation and training DOIs and checked normalized 12-word windows against training rows at stride four. It does not establish absence from base pretraining. Run evaluation/generate.py DIR, then repeat with DIR verify to catch late completions. Run evaluation/freeze.py DIR release. Never regenerate into the frozen benchmark. Nine workers independently draft and solve each item on different worker indices. Models may be shared.

## Training

Set MODEL_DIR to the local base directory. Run bash training/train.sh with two free GPUs. The launcher checks data hashes and tokenizer, refuses an existing output directory and trains one new LoRA. DATA_DIR and OUTPUT_DIR override defaults. To train on an adapted baseline put its file under the expected train filename in a separate DATA_DIR with matching checksums and validation file. The launcher covers first epochs only. No automatic continuation.

## Rebuild from cleaned documents

Use an empty work directory per corpus. Provide your own authorized model service via exported variables from .env.example. QWEN_ENDPOINT is the full chat completions URL. Optional suffixes _0 to _8 override credentials, model or endpoint per worker. Documents will be transmitted to the configured service. Keep keys outside Git.

Input papers.jsonl needs normalized DOI, domain, title and cleaned English text. Optional fields are doc_id, source, is_review, elm_tier and review_weight. blocked.txt contains validation, sealed and other excluded identifiers, one normalized DOI per line. Never use benchmark papers for training.

```bash
set -eu
export TOKENIZER_JSON="$MODEL_DIR/tokenizer.json"
cc -O3 -fPIC -shared src/chain.c -o src/chain.so
python src/chunk.py papers.jsonl blocked.txt work/build
python src/synthesize.py work/build
python src/verify.py work/build
swift src/language.swift <work/build/chunks.jsonl >work/build/language.tsv
python src/repair.py work/build blocked.txt data/val_ppl_9b.jsonl
python src/pack.py --chunks work/build/filtered/chunks.jsonl --synth-cache work/build/filtered/fresh.jsonl --out-dir work/packs
python src/validate.py work/packs work/build/filtered/chunks.jsonl
```

The language command uses Apple NaturalLanguage on macOS and is unrelated to the ms-swift training CLI. On Linux provide language.tsv with chunk_id and ISO language code separated by a tab. Optional work/build/titles.jsonl supplies reviewed DOI corrections with doi, title and source. The historical editorial decisions, source papers and service responses are not bundled. Fresh generations can differ. For cached reconstruction use the final two commands with matching filtered inputs.

## Corrected V1 reference

Use the historical Qwen3 4B tokenizer for the original packing pass. Supply full_cleaned.jsonl (doc_id, doi, domain, title, format, text) and optional qwen_judge_flagged.jsonl in a separate directory. Digests have doc_id, doi, domain and digest. Run the following from the root.

```bash
python src/v1_synthesis.py <digests.jsonl >work/v1/raw_lmops_cache.jsonl
python src/v1_units.py work/v1 "$OLD_TOKENIZER" blocked.txt
python src/v1_finalize.py work/v1 work/final "$OLD_TOKENIZER"
python src/adapt.py <work/final/train_packed_4096.jsonl >work/train_packed_4096_9b.jsonl
```

The historical correction removes four excluded DOIs before seeded random packing. The 9B pass splits rows at or above 4,096 tokens by character midpoint to leave room for a boundary token. Both halves are retained.

## Offline verification

With all local review assets present, run python check.py from the root before changing files. This verifies SHA256 and recomputes metric counts and intervals. Keep new predictions in a separate directory for comparison. For the historical V1 rebuild, create work/v1 before redirecting synthesis output. The private API pool configuration and historical caches are intentionally absent.
