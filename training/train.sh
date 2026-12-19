#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
D="${DATA_DIR:-$PWD/data}"
M="${MODEL_DIR:?Set MODEL_DIR to Qwen3.5-9B-Base}"
out="${OUTPUT_DIR:-$PWD/ckpts/v2}"
test ! -e "$out" || exit 1
(cd "$D"; sha256sum -c SHA256SUMS)
echo "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927  $M/tokenizer.json" | sha256sum -c -
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 MASTER_PORT=29673 NCCL_P2P_DISABLE=1 TOKENIZERS_PARALLELISM=false
swift pt --external_plugins "$PWD/training/elm_chunk_loss.py" --model "$M" --dataset "$D/train_packed_4096_v2.jsonl" --val_dataset "$D/val_ppl_9b.jsonl" --tuner_type lora --torch_dtype bfloat16 --freeze_vit true --freeze_aligner true --lora_rank 32 --lora_alpha 64 --use_rslora true --lora_dropout 0.05 --target_modules all-linear --gradient_checkpointing true --attn_impl sdpa --dataset_num_proc 1 --dataloader_num_workers 0 --save_total_limit 2 --logging_steps 1 --max_length 4096 --num_train_epochs 1 --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps 8 --learning_rate 3e-5 --lr_scheduler_type cosine --warmup_ratio 0.06 --weight_decay 0.01 --eval_strategy steps --eval_steps 200 --save_strategy steps --save_steps 100 --output_dir "$out" --report_to none --ddp_find_unused_parameters false --prediction_loss_only true
echo CPT_FINISHED
