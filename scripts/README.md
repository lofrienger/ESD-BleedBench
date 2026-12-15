# Core Scripts

- **Schema & deterministic prompts**: `esd_schema.py`, `prompt_templates.py`, `diversify_train_questions.py`
- **Dataset construction & patient split**: `build_patient_splits.py`, `build_frame_manifest.py`, `build_point_manifest.py`, `normalize_point_coordinates.py`, `extract_temporal_subsets.py`, `convert_to_swift_jsonl.py`
- **Inference & controlled LoRA fine-tuning**: `run_zero_shot_val.py`, `internvl_transformers_compat.py`, `run_qwen25vl7b_lora_seed.sh`, `run_qwen3vl4b_lora_seed.sh`, `compute_lora_total_steps.py`
- **Locked 16-task evaluation & statistics**: `evaluate_predictions.py`, `run_trivial_baselines.py`, `bootstrap_patient_metrics.py`, `generate_zero_shot_benchmark.py`, `generate_paper_results.py`, `reevaluate_zero_shot_outputs.py`
- **Matched surgeon evaluation (ESD-H200)**: `build_human_eval_package.py`, `analyze_human_eval.py`
