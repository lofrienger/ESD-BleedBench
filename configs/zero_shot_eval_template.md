# Zero-Shot Evaluation Template (protocol v2)

## Goal

Run zero-shot evaluation on the official capped **test** split before finetuning.

## Required Inputs

- benchmark root: `[SERVER_BENCHMARK_ROOT]`
- images root: `[SERVER_IMAGE_ROOT]`
- ms-swift environment: `[SERVER_SWIFT_ENV]`
- model identifier: `[MODEL_ID]`
- output root: `[SERVER_OUTPUT_ROOT]`

## Default Data Sources

- test only:
  - `[SERVER_BENCHMARK_ROOT]/swift_jsonl/eval/test/`

## Expected Outputs

- raw predictions per task
- parsed metrics per task
- merged test summary

Suggested output layout:

```text
[SERVER_OUTPUT_ROOT]/zero_shot/qwen25vl7b/test/
```

## Runner

- `scripts/run_zero_shot_val.py` (defaults: `eval/test`, `--split-name test`)
- GPU wrapper: `scripts/run_zero_shot_val_gpu6.sh`
