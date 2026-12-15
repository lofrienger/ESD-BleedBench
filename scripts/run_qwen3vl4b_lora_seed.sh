#!/usr/bin/env bash
# LoRA SFT for Qwen3-VL-4B (protocol v2, swift_qwen3_v42 env).
set -euo pipefail

SEED="${1:-42}"
shift || true

export SERVER_BENCHMARK_ROOT="${SERVER_BENCHMARK_ROOT:-/mnt/data1/wa/esd_bleed/ESD_MLLM}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MAX_PIXELS="${MAX_PIXELS:-501760}"
export CONDA_ENV="${CONDA_ENV:-swift_qwen3_v42}"

MODEL="${MODEL:-/home/user/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17}"
TRAIN_DATA="${TRAIN_DATA:-swift_jsonl/train_mixed.point_normalized.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/sft/qwen3vl4b_lora/seed_${SEED}}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-1}"

cd "$SERVER_BENCHMARK_ROOT"

TOTAL_STEPS="$(
  conda run -n "$CONDA_ENV" python scripts/compute_lora_total_steps.py \
    --train-jsonl "$TRAIN_DATA" \
    --grad-accum "$GRAD_ACCUM" \
    --nproc "$NPROC_PER_NODE" \
    --epochs "$NUM_TRAIN_EPOCHS"
)"
SAVE_STEPS="${SAVE_STEPS:-$TOTAL_STEPS}"

echo "Qwen3-VL-4B LoRA (env=${CONDA_ENV}): no val_dataset, save once at step ${SAVE_STEPS} (total_steps=${TOTAL_STEPS})"

conda run -n "$CONDA_ENV" swift sft \
  --model "$MODEL" \
  --dataset "$TRAIN_DATA" \
  --load_from_cache_file true \
  --tuner_type lora \
  --torch_dtype bfloat16 \
  --attn_impl flash_attn \
  --seed "$SEED" \
  --data_seed "$SEED" \
  --num_train_epochs "$NUM_TRAIN_EPOCHS" \
  --per_device_train_batch_size 1 \
  --learning_rate 1e-4 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner true \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit "$SAVE_TOTAL_LIMIT" \
  --logging_steps 5 \
  --max_length 8192 \
  --output_dir "$OUTPUT_DIR" \
  --warmup_ratio 0.05 \
  --dataloader_num_workers 4 \
  --dataset_num_proc 4 \
  --save_only_model true \
  "$@"
