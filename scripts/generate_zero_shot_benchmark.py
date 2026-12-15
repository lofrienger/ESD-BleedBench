#!/usr/bin/env python3
"""Generate the complete eight-model zero-shot benchmark result package.

No inference is performed. The script strictly aligns all saved zero-shot
predictions to the frozen Qwen2.5-VL-7B reference mapping and recomputes every
task with the locked protocol used by the core ZS/LoRA analysis.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import bootstrap_patient_metrics as protocol  # noqa: E402
from generate_paper_results import (  # noqa: E402
    TASK_IDS,
    markdown_table,
    parsed_prediction,
    safe_number,
    sha256_file,
    write_csv,
    write_json,
)


@dataclass(frozen=True)
class ZeroShotSpec:
    run_id: str
    label: str
    relative_dir: str
    model_repo: str
    revision: str
    parameter_scale: str
    selected_for_lora: bool

    def as_protocol_spec(self) -> protocol.RunSpec:
        return protocol.RunSpec(
            run_id=self.run_id,
            label=self.label,
            relative_dir=self.relative_dir,
            model_family=self.label,
            adaptation="zero-shot",
        )


ZERO_SHOT_SPECS = (
    ZeroShotSpec(
        "qwen25vl3b",
        "Qwen2.5-VL-3B-Instruct",
        "outputs/zero_shot/qwen25vl3b/test",
        "Qwen/Qwen2.5-VL-3B-Instruct",
        "66285546d2b821cf421d4f5eb2576359d3770cd3",
        "3B",
        False,
    ),
    ZeroShotSpec(
        "qwen25vl7b",
        "Qwen2.5-VL-7B-Instruct",
        "outputs/zero_shot/qwen25vl7b/test",
        "Qwen/Qwen2.5-VL-7B-Instruct",
        "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "7B",
        True,
    ),
    ZeroShotSpec(
        "qwen3vl4b",
        "Qwen3-VL-4B-Instruct",
        "outputs/zero_shot/qwen3vl4b/test",
        "Qwen/Qwen3-VL-4B-Instruct",
        "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "4B",
        True,
    ),
    ZeroShotSpec(
        "qwen3vl8b",
        "Qwen3-VL-8B-Instruct",
        "outputs/zero_shot/qwen3vl8b/test",
        "Qwen/Qwen3-VL-8B-Instruct",
        "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        "8B",
        False,
    ),
    ZeroShotSpec(
        "glm41v9b",
        "GLM-4.1V-9B-Base",
        "outputs/zero_shot/glm41v9b/test",
        "THUDM/GLM-4.1V-9B-Base",
        "5e8d1942554a9277eabcf9e83211bbf9c86136ee",
        "9B",
        False,
    ),
    ZeroShotSpec(
        "internvl3_8b",
        "InternVL3-8B-Instruct",
        "outputs/zero_shot/internvl3_8b/test",
        "OpenGVLab/InternVL3-8B-Instruct",
        "ddb3a169d5582e5c76e0809a128e55ab63686ada",
        "8B",
        False,
    ),
    ZeroShotSpec(
        "llava_onevision7b",
        "LLaVA-OneVision-Qwen2-7B",
        "outputs/zero_shot/llava_onevision7b/test",
        "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        "0d50680527681998e456c7b78950205bedd8a068",
        "7B",
        False,
    ),
    ZeroShotSpec(
        "medgemma4b",
        "MedGemma-4B-IT",
        "outputs/zero_shot/medgemma4b/test",
        "google/medgemma-4b-it",
        "290cda5eeccbee130f987c4ad74a59ae6f196408",
        "4B",
        False,
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/paper_analysis/zero_shot_benchmark_v1"),
    )
    return parser.parse_args()


def audit_alignment(
    run_data: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    reference_id = "qwen25vl7b"
    reference = run_data[reference_id]
    compared_fields = (
        "patient_id",
        "gold",
        "prompt_variant",
        "question_variant",
        "images",
    )
    totals = {
        spec.run_id: sum(len(rows) for rows in run_data[spec.run_id].values())
        for spec in ZERO_SHOT_SPECS
    }
    task_audit: dict[str, Any] = {}

    for task in protocol.EXPECTED_TASKS:
        ref_index = protocol.index_task_rows(reference[task], reference_id, task)
        ref_ids = set(ref_index)
        patient_counts = Counter(str(row["patient_id"]) for row in reference[task])
        task_result: dict[str, Any] = {
            "n": len(ref_index),
            "patient_counts": dict(sorted(patient_counts.items())),
            "runs": {},
        }
        for spec in ZERO_SHOT_SPECS:
            other = protocol.index_task_rows(run_data[spec.run_id][task], spec.run_id, task)
            other_ids = set(other)
            missing = sorted(ref_ids - other_ids)
            extra = sorted(other_ids - ref_ids)
            mismatches: Counter[str] = Counter()
            examples: dict[str, str] = {}
            for sample_id in sorted(ref_ids & other_ids):
                ref_row = ref_index[sample_id]
                other_row = other[sample_id]
                for field in compared_fields:
                    if ref_row.get(field) != other_row.get(field):
                        mismatches[field] += 1
                        examples.setdefault(field, sample_id)
                if protocol.user_prompt_payload(ref_row) != protocol.user_prompt_payload(other_row):
                    mismatches["user_messages"] += 1
                    examples.setdefault("user_messages", sample_id)
            task_result["runs"][spec.run_id] = {
                "n": len(other),
                "missing_sample_ids": len(missing),
                "extra_sample_ids": len(extra),
                "mismatch_counts": dict(sorted(mismatches.items())),
                "mismatch_examples": examples,
            }
            if missing or extra or mismatches:
                raise ValueError(
                    f"Alignment failed for {spec.run_id}/{task}: "
                    f"missing={len(missing)} extra={len(extra)} mismatches={dict(mismatches)}"
                )
        task_audit[task] = task_result

    if set(totals.values()) != {9475}:
        raise ValueError(f"Expected 9,475 rows for every zero-shot run: {totals}")
    return {
        "status": "passed",
        "reference_run": reference_id,
        "total_rows_by_run": totals,
        "tasks": task_audit,
    }


def validate_model_identity(
    spec: ZeroShotSpec,
    rows_by_task: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    model_values = {
        str(row.get("model", ""))
        for rows in rows_by_task.values()
        for row in rows
    }
    adapter_values = {
        row.get("adapter")
        for rows in rows_by_task.values()
        for row in rows
    }
    if len(model_values) != 1:
        raise ValueError(f"Multiple model identities in {spec.run_id}: {sorted(model_values)}")
    stored_model = next(iter(model_values))
    if spec.revision not in stored_model:
        raise ValueError(
            f"Expected revision {spec.revision} not found in stored model path for {spec.run_id}: "
            f"{stored_model}"
        )
    if adapter_values not in ({None}, {""}, {None, ""}):
        raise ValueError(f"Unexpected adapters in zero-shot run {spec.run_id}: {adapter_values}")
    return {
        "run_id": spec.run_id,
        "model_label": spec.label,
        "model_repo": spec.model_repo,
        "revision": spec.revision,
        "parameter_scale": spec.parameter_scale,
        "selected_for_lora": spec.selected_for_lora,
        "stored_model_path": stored_model,
        "adapter_values": sorted("None" if value is None else str(value) for value in adapter_values),
    }


def crosscheck_core_results(
    root: Path,
    main_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    core_path = root / "outputs/paper_analysis/final_core_results_v1/main_16_task_table.csv"
    with core_path.open("r", encoding="utf-8", newline="") as handle:
        core_rows = {row["run_id"]: row for row in csv.DictReader(handle)}
    zero_shot_rows = {row["run_id"]: row for row in main_rows}
    mapping = {"qwen25vl7b": "qwen25_zs", "qwen3vl4b": "qwen3_zs"}
    result: dict[str, Any] = {"status": "passed", "comparisons": {}}
    for zs_id, core_id in mapping.items():
        fields = [TASK_IDS[task] for task in protocol.EXPECTED_TASKS] + ["stable_macro"]
        differences = {
            field: float(zero_shot_rows[zs_id][field]) - float(core_rows[core_id][field])
            for field in fields
        }
        max_abs = max(abs(value) for value in differences.values())
        result["comparisons"][zs_id] = {
            "core_run_id": core_id,
            "maximum_absolute_difference": max_abs,
            "passed": max_abs <= 1e-12,
        }
        if max_abs > 1e-12:
            raise ValueError(f"Core cross-check failed for {zs_id}: max_abs={max_abs}")
    return result


def main() -> None:
    args = parse_args()
    root = args.benchmark_root.expanduser().resolve()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    run_data: dict[str, dict[str, list[dict[str, Any]]]] = {}
    input_hashes: dict[str, dict[str, str]] = {}
    model_metadata: list[dict[str, Any]] = []
    for spec in ZERO_SHOT_SPECS:
        rows_by_task, hashes = protocol.load_run(root, spec.as_protocol_spec())
        run_data[spec.run_id] = rows_by_task
        input_hashes[spec.run_id] = hashes
        model_metadata.append(validate_model_identity(spec, rows_by_task))

    alignment = audit_alignment(run_data)
    write_json(output_dir / "preflight_alignment.json", alignment)
    write_json(output_dir / "input_sha256.json", input_hashes)
    write_csv(output_dir / "model_metadata.csv", model_metadata, model_metadata[0].keys())

    main_rows: list[dict[str, Any]] = []
    task_metric_rows: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []
    all_metrics: dict[str, dict[str, dict[str, Any]]] = {}
    variant_performance_rows: list[dict[str, Any]] = []
    stable_variant_values: defaultdict[tuple[str, str], list[float]] = defaultdict(list)

    for spec in ZERO_SHOT_SPECS:
        row: dict[str, Any] = {
            "run_id": spec.run_id,
            "model": spec.label,
            "model_repo": spec.model_repo,
            "revision": spec.revision,
            "parameter_scale": spec.parameter_scale,
            "selected_for_lora": spec.selected_for_lora,
        }
        all_metrics[spec.run_id] = {}
        stable_values: list[float] = []
        for task in protocol.EXPECTED_TASKS:
            task_rows = run_data[spec.run_id][task]
            metrics = protocol.task_metrics(task, task_rows)
            all_metrics[spec.run_id][task] = {
                key: safe_number(value) for key, value in metrics.items()
            }
            metric_name = protocol.PRIMARY_METRIC[task]
            value = float(metrics[metric_name])
            row[TASK_IDS[task]] = value
            if task in protocol.STABLE_TASKS:
                stable_values.append(value)
            parsed = sum(parsed_prediction(task, item) is not None for item in task_rows)
            invalid = len(task_rows) - parsed
            task_metric_rows.append(
                {
                    "run_id": spec.run_id,
                    "model": spec.label,
                    "task_id": TASK_IDS[task],
                    "task": task,
                    "n": len(task_rows),
                    "primary_metric": metric_name,
                    "primary_value": value,
                    "parsed": parsed,
                    "invalid": invalid,
                    "invalid_rate": invalid / len(task_rows) if task_rows else 0.0,
                }
            )
            invalid_rows.append(
                {
                    "run_id": spec.run_id,
                    "model": spec.label,
                    "task_id": TASK_IDS[task],
                    "task": task,
                    "n": len(task_rows),
                    "parsed": parsed,
                    "invalid": invalid,
                    "invalid_rate": invalid / len(task_rows) if task_rows else 0.0,
                }
            )
            by_variant: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
            for item in task_rows:
                by_variant[str(item["question_variant"])].append(item)
            for variant, variant_rows in sorted(by_variant.items()):
                variant_metrics = protocol.task_metrics(task, variant_rows)
                variant_value = float(variant_metrics[metric_name])
                if task in protocol.STABLE_TASKS:
                    stable_variant_values[(spec.run_id, variant)].append(variant_value)
                variant_parsed = sum(
                    parsed_prediction(task, item) is not None for item in variant_rows
                )
                variant_performance_rows.append(
                    {
                        "run_id": spec.run_id,
                        "model": spec.label,
                        "task_id": TASK_IDS[task],
                        "task": task,
                        "question_variant": variant,
                        "n": len(variant_rows),
                        "primary_metric": metric_name,
                        "primary_value": variant_value,
                        "parsed": variant_parsed,
                        "invalid": len(variant_rows) - variant_parsed,
                    }
                )
        row["stable_macro"] = sum(stable_values) / len(stable_values)
        row["total_invalid"] = sum(
            item["invalid"] for item in invalid_rows if item["run_id"] == spec.run_id
        )
        main_rows.append(row)

    core_crosscheck = crosscheck_core_results(root, main_rows)
    write_json(output_dir / "core_result_crosscheck.json", core_crosscheck)
    write_json(output_dir / "all_metrics.json", all_metrics)
    write_csv(output_dir / "zero_shot_16_task_table.csv", main_rows, main_rows[0].keys())
    write_csv(output_dir / "zero_shot_run_task_metrics.csv", task_metric_rows, task_metric_rows[0].keys())
    write_csv(output_dir / "zero_shot_invalid_summary.csv", invalid_rows, invalid_rows[0].keys())
    write_csv(
        output_dir / "zero_shot_question_variant_performance.csv",
        variant_performance_rows,
        variant_performance_rows[0].keys(),
    )
    stable_variant_rows = [
        {
            "run_id": spec.run_id,
            "model": spec.label,
            "question_variant": variant,
            "stable_tasks": len(stable_variant_values[(spec.run_id, variant)]),
            "stable_macro": sum(stable_variant_values[(spec.run_id, variant)])
            / len(stable_variant_values[(spec.run_id, variant)]),
        }
        for spec in ZERO_SHOT_SPECS
        for variant in sorted(
            {key_variant for key_run, key_variant in stable_variant_values if key_run == spec.run_id}
        )
    ]
    write_csv(
        output_dir / "zero_shot_question_variant_stable_macro.csv",
        stable_variant_rows,
        stable_variant_rows[0].keys(),
    )

    grouped_runs = {
        spec.run_id: protocol.group_rows_by_patient(run_data[spec.run_id])
        for spec in ZERO_SHOT_SPECS
    }
    outcomes = list(protocol.EXPECTED_TASKS) + ["stable_macro"]
    bootstrap_values: defaultdict[tuple[str, str], list[float]] = defaultdict(list)
    draws = list(itertools.product(protocol.PATIENTS, repeat=len(protocol.PATIENTS)))
    if len(draws) != 256:
        raise AssertionError(f"Expected 256 exhaustive patient draws, found {len(draws)}")
    for draw in draws:
        for spec in ZERO_SHOT_SPECS:
            resampled = protocol.resample_run(grouped_runs[spec.run_id], draw)
            scores = protocol.score_run(resampled)
            for outcome in outcomes:
                bootstrap_values[(spec.run_id, outcome)].append(
                    float(scores[outcome]["value"])
                )

    observed_by_run = {row["run_id"]: row for row in main_rows}
    ci_rows: list[dict[str, Any]] = []
    for spec in ZERO_SHOT_SPECS:
        for outcome in outcomes:
            if outcome == "stable_macro":
                estimate = float(observed_by_run[spec.run_id]["stable_macro"])
                metric_name = "protocol_aligned_stable_macro"
                n = sum(len(run_data[spec.run_id][task]) for task in protocol.STABLE_TASKS)
            else:
                estimate = float(observed_by_run[spec.run_id][TASK_IDS[outcome]])
                metric_name = protocol.PRIMARY_METRIC[outcome]
                n = len(run_data[spec.run_id][outcome])
            lower, upper = protocol.quantile_interval(
                bootstrap_values[(spec.run_id, outcome)]
            )
            ci_rows.append(
                {
                    "run_id": spec.run_id,
                    "model": spec.label,
                    "outcome": outcome,
                    "metric": metric_name,
                    "n": n,
                    "estimate": estimate,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "bootstrap_draws": len(draws),
                    "interval_type": "descriptive exhaustive patient-cluster percentile",
                }
            )
    write_csv(output_dir / "zero_shot_task_ci.csv", ci_rows, ci_rows[0].keys())

    ranking_rows = [
        {
            "rank": rank,
            "run_id": row["run_id"],
            "model": row["model"],
            "stable_macro": row["stable_macro"],
            "total_invalid": row["total_invalid"],
        }
        for rank, row in enumerate(
            sorted(main_rows, key=lambda item: (-float(item["stable_macro"]), str(item["model"]))),
            start=1,
        )
    ]
    write_csv(output_dir / "zero_shot_stable_macro_ranking.csv", ranking_rows, ranking_rows[0].keys())

    best_rows: list[dict[str, Any]] = []
    for task in protocol.EXPECTED_TASKS:
        field = TASK_IDS[task]
        best_value = max(float(row[field]) for row in main_rows)
        winners = [str(row["model"]) for row in main_rows if abs(float(row[field]) - best_value) <= 1e-12]
        best_rows.append(
            {
                "task_id": field,
                "task": task,
                "primary_metric": protocol.PRIMARY_METRIC[task],
                "best_value": best_value,
                "best_models": " | ".join(winners),
                "tie_count": len(winners),
            }
        )
    write_csv(output_dir / "zero_shot_best_by_task.csv", best_rows, best_rows[0].keys())

    headers = ["Model"] + [TASK_IDS[task] for task in protocol.EXPECTED_TASKS] + ["Stable macro", "Invalid"]
    body = [
        [str(row["model"])]
        + [f"{float(row[TASK_IDS[task]]):.3f}" for task in protocol.EXPECTED_TASKS]
        + [f"{float(row['stable_macro']):.3f}", str(row["total_invalid"])]
        for row in main_rows
    ]
    (output_dir / "zero_shot_16_task_table.md").write_text(
        "# Complete zero-shot benchmark\n\n"
        "All eight models use the identical frozen 9,475-row sample–prompt mapping and locked task-specific metrics.\n\n"
        + markdown_table(headers, body)
        + "\n\n"
        + markdown_table(
            ["ID", "Task", "Primary metric", "Stable macro"],
            [
                [
                    TASK_IDS[task],
                    f"`{task}`",
                    f"`{protocol.PRIMARY_METRIC[task]}`",
                    "yes" if task in protocol.STABLE_TASKS else "no",
                ]
                for task in protocol.EXPECTED_TASKS
            ],
        )
        + "\n",
        encoding="utf-8",
    )

    provenance = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "benchmark_root": str(root),
        "output_dir": str(output_dir),
        "protocol": "locked_task_specific_metrics_v1",
        "prompt_protocol": "frozen deterministic multi-variant closed-set prompt protocol",
        "inference_performed": False,
        "zero_shot_models": len(ZERO_SHOT_SPECS),
        "rows_per_model": 9475,
        "scripts": {
            str(path.relative_to(root)): sha256_file(path)
            for path in (
                root / "scripts/evaluate_predictions.py",
                root / "scripts/bootstrap_patient_metrics.py",
                root / "scripts/generate_paper_results.py",
                root / "scripts/generate_zero_shot_benchmark.py",
            )
        },
    }
    write_json(output_dir / "provenance.json", provenance)

    (output_dir / "README.md").write_text(
        "# Zero-shot benchmark result package v1\n\n"
        "This package expands the paper benchmark to all eight completed zero-shot models while preserving the two-family ZS/LoRA analysis as the controlled adaptation experiment.\n\n"
        "## Validated scope\n\n"
        "- 8 models × 16 tasks × 9,475 aligned samples per model.\n"
        "- Identical sample IDs, patients, gold labels, images, prompt metadata, question variants, and serialized user messages.\n"
        "- Locked task-specific primary metrics and the predefined seven-task stable macro.\n"
        "- Qwen2.5-VL-7B and Qwen3-VL-4B zero-shot scores exactly match the core four-condition package.\n"
        "- Descriptive exhaustive patient-cluster intervals use all 256 ordered four-patient draws.\n"
        "- Variant-stratified task and stable-macro diagnostics cover all eight models.\n"
        "- No inference or label changes were performed.\n\n"
        "## Paper use\n\n"
        "Use all eight models for the broad zero-shot benchmark table/heatmap. Use only Qwen2.5-VL-7B and Qwen3-VL-4B for the paired zero-shot-to-LoRA adaptation comparison. Treat task-wise best values and stable-macro rankings descriptively; no patient-level superiority testing was prespecified for all cross-model comparisons.\n",
        encoding="utf-8",
    )

    checksum_lines = []
    for path in sorted(output_dir.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS.txt":
            checksum_lines.append(f"{sha256_file(path)}  {path.name}")
    (output_dir / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print(f"Wrote zero-shot benchmark package to {output_dir}")


if __name__ == "__main__":
    main()
