# Qwen2.5-VL-7B LoRA Template (protocol v2)

## Default Model

- model: `Qwen2.5-VL-7B-Instruct`
- finetune mode: `BF16 LoRA`
- seeds: `42, 43, 44`

## Required Inputs

- benchmark root: `[SERVER_BENCHMARK_ROOT]`
- images root: `[SERVER_IMAGE_ROOT]`
- ms-swift environment: `[SERVER_SWIFT_ENV]`
- model cache: `[SERVER_MODEL_CACHE]`
- output root: `[SERVER_OUTPUT_ROOT]`

## Default Data Sources

- train:
  - `[SERVER_BENCHMARK_ROOT]/swift_jsonl/train_mixed.point_normalized.jsonl`
- test (post-hoc inference only):
  - task files under `[SERVER_BENCHMARK_ROOT]/swift_jsonl/eval/test/`

There is **no** `eval/val/` split in protocol v2.

## Locked Defaults

- training export: capped official export
- checkpoint: **final** step only (no val macro selection)
- official metrics: **test split only**

## Suggested Output Layout

```text
[SERVER_OUTPUT_ROOT]/sft/qwen25vl7b_lora/
  seed_42/
  seed_43/
  seed_44/
  aggregated_summary.md
```

## Run Sequence

1. Validate image paths (`scripts/validate_image_paths.py`).
2. Preflight (`scripts/preflight_finetune_checks.py`).
3. Optional smoke train (`scripts/run_qwen25vl7b_lora_smoke.sh`, no val).
4. Full training per seed (`scripts/run_qwen25vl7b_lora_seed_4gpu.sh`).
5. Test inference per seed (`scripts/run_lora_val_gpu6.sh`).
6. Aggregate mean/std across seeds.

## GPU Plan

Local A6000 GPUs: `0,1,6,7`.

- Smoke: `CUDA_VISIBLE_DEVICES=0 scripts/run_qwen25vl7b_lora_smoke.sh`
- Full DDP: `scripts/run_qwen25vl7b_lora_seed_4gpu.sh <seed>`

## Notes

- Uncapped `swift_jsonl_full/` runs are supplementary only.
- Legacy val checkpoint scripts are archived workflow only.
