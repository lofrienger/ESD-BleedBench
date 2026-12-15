#!/usr/bin/env python3
"""Generate the frozen paper-facing result package for the ESD benchmark.

This script performs no inference. It strictly aligns the four core prediction
runs, recomputes all 16 task metrics with the locked task-specific protocol,
and writes aggregate tables plus audit diagnostics suitable for versioning.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import bootstrap_patient_metrics as protocol  # noqa: E402
from evaluate_predictions import (  # noqa: E402
    get_gold,
    get_prediction,
    multi_label_prediction_is_valid,
    parse_multi_labels,
)
from esd_schema import INSTRUMENT_LABELS, POINT_TASK  # noqa: E402


TASK_IDS = {task: f"T{index:02d}" for index, task in enumerate(protocol.EXPECTED_TASKS, 1)}
INVALID_LABEL = "[INVALID]"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=PROJECT_ROOT,
        help="ESD_MLLM project root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/paper_analysis/final_core_results_v1"),
        help="Output directory, relative to benchmark root unless absolute.",
    )
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_number(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def flatten_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: safe_number(value)
        for key, value in metrics.items()
        if not isinstance(value, (dict, list, tuple))
    }


def variant_value(row: dict[str, Any]) -> str:
    value = row.get("question_variant")
    if value is None:
        raise ValueError(f"Missing question_variant: {row.get('sample_id')}")
    return str(value)


def strict_instrument_prediction(row: dict[str, Any]) -> set[str] | None:
    value = get_prediction(row)
    if not multi_label_prediction_is_valid(value):
        return None
    return parse_multi_labels(value)


def parsed_prediction(task: str, row: dict[str, Any]) -> Any | None:
    if task in protocol.FIXED_LABELS:
        return protocol.parsed_single_prediction(task, row)
    if task == "frame_instrument_recognition":
        return strict_instrument_prediction(row)
    if task in protocol.TEMPORAL_GROUNDING_TASKS:
        return protocol.parse_second_protocol(get_prediction(row))
    if task == POINT_TASK:
        return protocol.parse_point_protocol(get_prediction(row))
    raise KeyError(task)


def gold_category(task: str, row: dict[str, Any]) -> str:
    if task in protocol.FIXED_LABELS:
        label = protocol.canonical_fixed_label(get_gold(row), protocol.FIXED_LABELS[task])
        if label is None:
            raise ValueError(f"Invalid gold in {task}/{row.get('sample_id')}: {get_gold(row)!r}")
        return label
    if task == "frame_instrument_recognition":
        return "; ".join(sorted(parse_multi_labels(get_gold(row)))) or "[NONE]"
    if task in protocol.TEMPORAL_GROUNDING_TASKS:
        value = protocol.parse_second_protocol(get_gold(row))
        if value is None:
            raise ValueError(f"Invalid temporal gold in {task}/{row.get('sample_id')}")
        return str(value)
    if task == POINT_TASK:
        return "point"
    raise KeyError(task)


def prediction_category(task: str, row: dict[str, Any]) -> str:
    parsed = parsed_prediction(task, row)
    if parsed is None:
        return INVALID_LABEL
    if isinstance(parsed, set):
        return "; ".join(sorted(parsed)) or "[NONE]"
    if isinstance(parsed, tuple):
        return f"[{parsed[0]:g}, {parsed[1]:g}]"
    return str(parsed)


def is_exactly_correct(task: str, row: dict[str, Any]) -> bool:
    parsed = parsed_prediction(task, row)
    if parsed is None:
        return False
    if task in protocol.FIXED_LABELS:
        return parsed == gold_category(task, row)
    if task == "frame_instrument_recognition":
        return parsed == parse_multi_labels(get_gold(row))
    if task in protocol.TEMPORAL_GROUNDING_TASKS:
        return parsed == protocol.parse_second_protocol(get_gold(row))
    if task == POINT_TASK:
        if "point_x_norm_1000" in row and "point_y_norm_1000" in row:
            gold = (float(row["point_x_norm_1000"]), float(row["point_y_norm_1000"]))
        else:
            gold = protocol.parse_point_protocol(get_gold(row))
        return gold is not None and math.dist(parsed, gold) <= 50
    raise KeyError(task)


def single_label_diagnostics(
    run_id: str,
    task: str,
    rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    labels = protocol.FIXED_LABELS[task]
    matrix: Counter[tuple[str, str]] = Counter()
    for row in rows:
        matrix[(gold_category(task, row), prediction_category(task, row))] += 1

    per_class: list[dict[str, Any]] = []
    for label in labels:
        tp = matrix[(label, label)]
        support = sum(count for (gold, _), count in matrix.items() if gold == label)
        predicted = sum(count for (_, pred), count in matrix.items() if pred == label)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append(
            {
                "run_id": run_id,
                "task_id": TASK_IDS[task],
                "task": task,
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
                "predicted_count": predicted,
            }
        )

    confusion = [
        {
            "run_id": run_id,
            "task_id": TASK_IDS[task],
            "task": task,
            "gold": gold,
            "prediction": pred,
            "count": count,
        }
        for (gold, pred), count in sorted(matrix.items())
    ]
    return per_class, confusion


def instrument_diagnostics(
    run_id: str,
    task: str,
    rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    counts = {label: Counter() for label in INSTRUMENT_LABELS}
    set_matrix: Counter[tuple[str, str]] = Counter()
    for row in rows:
        gold = parse_multi_labels(get_gold(row))
        pred = strict_instrument_prediction(row)
        pred_for_score = pred if pred is not None else set()
        set_matrix[(
            "; ".join(sorted(gold)) or "[NONE]",
            INVALID_LABEL if pred is None else ("; ".join(sorted(pred)) or "[NONE]"),
        )] += 1
        for label in INSTRUMENT_LABELS:
            if label in gold and label in pred_for_score:
                counts[label]["tp"] += 1
            elif label not in gold and label in pred_for_score:
                counts[label]["fp"] += 1
            elif label in gold and label not in pred_for_score:
                counts[label]["fn"] += 1

    per_class: list[dict[str, Any]] = []
    for label in INSTRUMENT_LABELS:
        tp, fp, fn = counts[label]["tp"], counts[label]["fp"], counts[label]["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append(
            {
                "run_id": run_id,
                "task_id": TASK_IDS[task],
                "task": task,
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": tp + fn,
                "predicted_count": tp + fp,
            }
        )
    confusion = [
        {
            "run_id": run_id,
            "task_id": TASK_IDS[task],
            "task": task,
            "gold": gold,
            "prediction": pred,
            "count": count,
        }
        for (gold, pred), count in sorted(set_matrix.items())
    ]
    return per_class, confusion


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    root = args.benchmark_root.expanduser().resolve()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    run_data: dict[str, dict[str, list[dict[str, Any]]]] = {}
    input_hashes: dict[str, dict[str, str]] = {}
    for spec in protocol.RUN_SPECS:
        rows_by_task, hashes = protocol.load_run(root, spec)
        run_data[spec.run_id] = rows_by_task
        input_hashes[spec.run_id] = hashes

    audit = protocol.audit_alignment(run_data)
    write_json(output_dir / "preflight_alignment.json", audit)

    full_metrics: dict[str, dict[str, dict[str, Any]]] = {}
    task_metric_rows: list[dict[str, Any]] = []
    metric_long_rows: list[dict[str, Any]] = []
    main_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    invalid_summary_rows: list[dict[str, Any]] = []
    invalid_detail_rows: list[dict[str, Any]] = []
    error_slice_counter: Counter[tuple[str, str, str, str]] = Counter()
    error_slice_correct: Counter[tuple[str, str, str, str]] = Counter()

    spec_by_id = {spec.run_id: spec for spec in protocol.RUN_SPECS}
    for spec in protocol.RUN_SPECS:
        run_id = spec.run_id
        full_metrics[run_id] = {}
        main_row: dict[str, Any] = {
            "run_id": run_id,
            "condition": spec.label,
            "model_family": spec.model_family,
            "adaptation": spec.adaptation,
        }
        stable_values: list[float] = []

        for task in protocol.EXPECTED_TASKS:
            rows = run_data[run_id][task]
            metrics = protocol.task_metrics(task, rows)
            full_metrics[run_id][task] = {key: safe_number(value) for key, value in metrics.items()}
            primary_name = protocol.PRIMARY_METRIC[task]
            primary_value = float(metrics[primary_name])
            if task in protocol.STABLE_TASKS:
                stable_values.append(primary_value)
            main_row[TASK_IDS[task]] = primary_value
            parsed_count = sum(parsed_prediction(task, row) is not None for row in rows)
            invalid_count = len(rows) - parsed_count

            task_metric_rows.append(
                {
                    "run_id": run_id,
                    "condition": spec.label,
                    "task_id": TASK_IDS[task],
                    "task": task,
                    "n": len(rows),
                    "primary_metric": primary_name,
                    "primary_value": primary_value,
                    "parsed": parsed_count,
                    "invalid": invalid_count,
                    "invalid_rate": invalid_count / len(rows) if rows else 0.0,
                }
            )
            for metric_name, value in flatten_metrics(metrics).items():
                metric_long_rows.append(
                    {
                        "run_id": run_id,
                        "task_id": TASK_IDS[task],
                        "task": task,
                        "metric": metric_name,
                        "value": value,
                    }
                )

            invalid_summary_rows.append(
                {
                    "run_id": run_id,
                    "task_id": TASK_IDS[task],
                    "task": task,
                    "n": len(rows),
                    "parsed": parsed_count,
                    "invalid": invalid_count,
                    "invalid_rate": invalid_count / len(rows) if rows else 0.0,
                }
            )
            for row in rows:
                patient = str(row.get("patient_id", ""))
                variant = variant_value(row)
                key = (run_id, task, patient, variant)
                error_slice_counter[key] += 1
                if is_exactly_correct(task, row):
                    error_slice_correct[key] += 1
                if parsed_prediction(task, row) is None:
                    invalid_detail_rows.append(
                        {
                            "run_id": run_id,
                            "task_id": TASK_IDS[task],
                            "task": task,
                            "sample_id": row.get("sample_id", ""),
                            "patient_id": patient,
                            "question_variant": variant,
                            "gold": get_gold(row),
                            "prediction": get_prediction(row).replace("\n", " "),
                        }
                    )

            if task in protocol.FIXED_LABELS:
                classes, matrix = single_label_diagnostics(run_id, task, rows)
                per_class_rows.extend(classes)
                confusion_rows.extend(matrix)
            elif task == "frame_instrument_recognition":
                classes, matrix = instrument_diagnostics(run_id, task, rows)
                per_class_rows.extend(classes)
                confusion_rows.extend(matrix)
            elif task in protocol.TEMPORAL_GROUNDING_TASKS:
                matrix = Counter(
                    (gold_category(task, row), prediction_category(task, row)) for row in rows
                )
                confusion_rows.extend(
                    {
                        "run_id": run_id,
                        "task_id": TASK_IDS[task],
                        "task": task,
                        "gold": gold,
                        "prediction": pred,
                        "count": count,
                    }
                    for (gold, pred), count in sorted(matrix.items())
                )

        main_row["stable_macro"] = sum(stable_values) / len(stable_values)
        main_rows.append(main_row)

    expected = protocol.EXPECTED_STABLE_MACRO_ROUNDED
    stable_check = {
        row["run_id"]: {
            "computed": row["stable_macro"],
            "expected_rounded": expected[row["run_id"]],
            "passed": abs(row["stable_macro"] - expected[row["run_id"]]) <= 0.0015,
        }
        for row in main_rows
    }
    if not all(item["passed"] for item in stable_check.values()):
        raise ValueError(f"Stable macro validation failed: {stable_check}")

    reference = run_data[protocol.RUN_SPECS[0].run_id]
    variant_counts: Counter[tuple[str, str]] = Counter()
    variant_patient_counts: Counter[tuple[str, str, str]] = Counter()
    variant_gold_counts: Counter[tuple[str, str, str]] = Counter()
    for task in protocol.EXPECTED_TASKS:
        for row in reference[task]:
            variant = variant_value(row)
            variant_counts[(task, variant)] += 1
            variant_patient_counts[(task, variant, str(row.get("patient_id", "")))] += 1
            variant_gold_counts[(task, variant, gold_category(task, row))] += 1

    variant_distribution_rows = []
    for (task, variant), count in sorted(variant_counts.items()):
        task_total = len(reference[task])
        variant_distribution_rows.append(
            {
                "task_id": TASK_IDS[task],
                "task": task,
                "question_variant": variant,
                "n": count,
                "task_n": task_total,
                "fraction": count / task_total,
            }
        )

    variant_performance_rows: list[dict[str, Any]] = []
    stable_variant_values: defaultdict[tuple[str, str], list[float]] = defaultdict(list)
    for spec in protocol.RUN_SPECS:
        for task in protocol.EXPECTED_TASKS:
            grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in run_data[spec.run_id][task]:
                grouped[variant_value(row)].append(row)
            for variant, rows in sorted(grouped.items()):
                metrics = protocol.task_metrics(task, rows)
                metric_name = protocol.PRIMARY_METRIC[task]
                value = float(metrics[metric_name])
                if task in protocol.STABLE_TASKS:
                    stable_variant_values[(spec.run_id, variant)].append(value)
                parsed_count = sum(parsed_prediction(task, row) is not None for row in rows)
                variant_performance_rows.append(
                    {
                        "run_id": spec.run_id,
                        "condition": spec.label,
                        "task_id": TASK_IDS[task],
                        "task": task,
                        "question_variant": variant,
                        "n": len(rows),
                        "primary_metric": metric_name,
                        "primary_value": value,
                        "parsed": parsed_count,
                        "invalid": len(rows) - parsed_count,
                    }
                )

    stable_variant_rows = [
        {
            "run_id": run_id,
            "condition": spec_by_id[run_id].label,
            "question_variant": variant,
            "stable_tasks": len(values),
            "stable_macro": sum(values) / len(values),
        }
        for (run_id, variant), values in sorted(stable_variant_values.items())
    ]

    global_variant_counts: Counter[str] = Counter()
    for (_, variant), count in variant_counts.items():
        global_variant_counts[variant] += count
    global_variant_total = sum(global_variant_counts.values())
    task_variant_ranges = []
    for task in protocol.EXPECTED_TASKS:
        counts = [variant_counts[(task, str(index))] for index in range(5)]
        total = sum(counts)
        fractions = [count / total for count in counts]
        task_variant_ranges.append(
            (
                max(abs(fraction - 0.2) for fraction in fractions),
                task,
                min(fractions),
                max(fractions),
                total,
            )
        )
    zero_patient_cells = sum(
        variant_patient_counts[(task, str(index), patient)] == 0
        for task in protocol.EXPECTED_TASKS
        for index in range(5)
        for patient in protocol.PATIENTS
    )
    variant_diag_lines = [
        "# Question-variant diagnostics",
        "",
        "## Overall allocation",
        "",
        markdown_table(
            ["Variant", "n", "Fraction"],
            [
                [
                    variant,
                    f"{global_variant_counts[variant]:,}",
                    f"{global_variant_counts[variant] / global_variant_total:.4f}",
                ]
                for variant in sorted(global_variant_counts)
            ],
        ),
        "",
        "The full 9,475-row test mapping is globally close to 20% per variant. Deterministic hashing does not enforce balance within every task, patient, or class, especially for sparse tasks.",
        "",
        "## Largest task-level allocation deviations",
        "",
        markdown_table(
            ["Task", "n", "Minimum variant fraction", "Maximum variant fraction"],
            [
                [f"`{task}`", str(total), f"{minimum:.3f}", f"{maximum:.3f}"]
                for _, task, minimum, maximum, total in sorted(task_variant_ranges, reverse=True)[:8]
            ],
        ),
        "",
        f"There are {zero_patient_cells} empty task–patient–variant cells out of "
        f"{len(protocol.EXPECTED_TASKS) * len(protocol.PATIENTS) * 5}; these are concentrated in sparse tasks.",
        "",
        "## Stable-macro range across variants",
        "",
        markdown_table(
            ["Condition", "Minimum", "Maximum", "Range"],
            [
                [
                    spec.label,
                    f"{min(row['stable_macro'] for row in stable_variant_rows if row['run_id'] == spec.run_id):.3f}",
                    f"{max(row['stable_macro'] for row in stable_variant_rows if row['run_id'] == spec.run_id):.3f}",
                    f"{max(row['stable_macro'] for row in stable_variant_rows if row['run_id'] == spec.run_id) - min(row['stable_macro'] for row in stable_variant_rows if row['run_id'] == spec.run_id):.3f}",
                ]
                for spec in protocol.RUN_SPECS
            ],
        ),
        "",
        "## Interpretation",
        "",
        "- Use variant-stratified scores as a descriptive audit of the frozen multi-wording protocol.",
        "- Do not interpret between-variant score differences as causal prompt effects because patient and class composition are not exactly balanced within each task/variant cell.",
        "- Do not claim robustness to unseen paraphrases because training and test share the same template library.",
        "- For exact counts and composition, use `question_variant_distribution.csv`, `question_variant_by_patient.csv`, and `question_variant_by_gold.csv`.",
    ]
    (output_dir / "question_variant_diagnostics.md").write_text(
        "\n".join(variant_diag_lines) + "\n", encoding="utf-8"
    )

    error_slice_rows = []
    for (run_id, task, patient, variant), n in sorted(error_slice_counter.items()):
        correct = error_slice_correct[(run_id, task, patient, variant)]
        error_slice_rows.append(
            {
                "run_id": run_id,
                "task_id": TASK_IDS[task],
                "task": task,
                "patient_id": patient,
                "question_variant": variant,
                "n": n,
                "exact_or_threshold_correct": correct,
                "exact_or_threshold_rate": correct / n if n else 0.0,
            }
        )

    task_index_rows = [
        {
            "task_id": TASK_IDS[task],
            "task": task,
            "primary_metric": protocol.PRIMARY_METRIC[task],
            "stable_macro_member": task in protocol.STABLE_TASKS,
        }
        for task in protocol.EXPECTED_TASKS
    ]

    write_json(output_dir / "all_metrics.json", full_metrics)
    write_json(output_dir / "input_sha256.json", input_hashes)
    write_json(output_dir / "stable_macro_validation.json", stable_check)
    write_csv(output_dir / "task_index.csv", task_index_rows, task_index_rows[0].keys())
    write_csv(output_dir / "run_task_metrics.csv", task_metric_rows, task_metric_rows[0].keys())
    write_csv(output_dir / "metrics_long.csv", metric_long_rows, metric_long_rows[0].keys())
    write_csv(output_dir / "main_16_task_table.csv", main_rows, main_rows[0].keys())
    write_csv(output_dir / "per_class_metrics.csv", per_class_rows, per_class_rows[0].keys())
    write_csv(output_dir / "confusion_matrices_long.csv", confusion_rows, confusion_rows[0].keys())
    write_csv(output_dir / "invalid_answers_summary.csv", invalid_summary_rows, invalid_summary_rows[0].keys())
    write_csv(output_dir / "invalid_answers_detailed.csv", invalid_detail_rows, invalid_detail_rows[0].keys())
    write_csv(
        output_dir / "question_variant_distribution.csv",
        variant_distribution_rows,
        variant_distribution_rows[0].keys(),
    )
    patient_distribution_rows = [
        {
            "task_id": TASK_IDS[task],
            "task": task,
            "question_variant": variant,
            "patient_id": patient,
            "n": count,
        }
        for (task, variant, patient), count in sorted(variant_patient_counts.items())
    ]
    write_csv(
        output_dir / "question_variant_by_patient.csv",
        patient_distribution_rows,
        patient_distribution_rows[0].keys(),
    )
    gold_distribution_rows = [
        {
            "task_id": TASK_IDS[task],
            "task": task,
            "question_variant": variant,
            "gold": gold,
            "n": count,
        }
        for (task, variant, gold), count in sorted(variant_gold_counts.items())
    ]
    write_csv(
        output_dir / "question_variant_by_gold.csv",
        gold_distribution_rows,
        gold_distribution_rows[0].keys(),
    )
    write_csv(
        output_dir / "question_variant_performance.csv",
        variant_performance_rows,
        variant_performance_rows[0].keys(),
    )
    write_csv(
        output_dir / "question_variant_stable_macro.csv",
        stable_variant_rows,
        stable_variant_rows[0].keys(),
    )
    write_csv(output_dir / "patient_variant_error_slices.csv", error_slice_rows, error_slice_rows[0].keys())

    table_headers = ["Condition"] + [TASK_IDS[task] for task in protocol.EXPECTED_TASKS] + ["Stable macro"]
    table_body = [
        [str(row["condition"])]
        + [f"{float(row[TASK_IDS[task]]):.3f}" for task in protocol.EXPECTED_TASKS]
        + [f"{float(row['stable_macro']):.3f}"]
        for row in main_rows
    ]
    (output_dir / "main_16_task_table.md").write_text(
        "# Core 16-task results\n\n"
        + "Each task uses its locked primary metric; values are not directly interchangeable across task types.\n\n"
        + markdown_table(table_headers, table_body)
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
        "rows_per_run": audit["total_rows_by_run"],
        "stable_tasks": list(protocol.STABLE_TASKS),
        "scripts": {
            str(path.relative_to(root)): sha256_file(path)
            for path in (
                root / "scripts" / "evaluate_predictions.py",
                root / "scripts" / "bootstrap_patient_metrics.py",
                root / "scripts" / "generate_paper_results.py",
            )
        },
    }
    write_json(output_dir / "provenance.json", provenance)

    report_lines = [
        "# Final core result package v1",
        "",
        "## Validation",
        "",
        f"- Four core runs strictly aligned over {next(iter(audit['total_rows_by_run'].values())):,} rows each.",
        "- All 16 tasks use the locked task-specific primary metric.",
        "- Stable macro validation passed against the previously frozen rounded values.",
        "- Prompt analysis uses the stored deterministic `question_variant` assignment; no prompts were regenerated.",
        "",
        "## Stable macro",
        "",
        markdown_table(
            ["Condition", "Stable macro", "Invalid outputs / total"],
            [
                [
                    row["condition"],
                    f"{row['stable_macro']:.3f}",
                    f"{sum(item['invalid'] for item in invalid_summary_rows if item['run_id'] == row['run_id'])} / 9,475",
                ]
                for row in main_rows
            ],
        ),
        "",
        "## Interpretation guardrails",
        "",
        "- The four test patients make interval estimates descriptive; do not make significance claims.",
        "- The five prompt variants come from the same template library used in training. Variant-stratified results describe performance under the frozen multi-wording protocol, not generalization to unseen paraphrases.",
        "- The 16 primary metrics differ by task. Use `stable_macro` only for the seven predefined stable recognition/assessment tasks.",
        "- Detailed invalid rows are retained for audit; paper tables should report aggregate invalid counts/rates.",
        "",
        "## Files",
        "",
        "- `main_16_task_table.*`: paper-facing core task table.",
        "- `run_task_metrics.csv` and `metrics_long.csv`: metric-level source tables.",
        "- `per_class_metrics.csv` and `confusion_matrices_long.csv`: class/error diagnostics.",
        "- `invalid_answers_*`: invalid-output audit.",
        "- `question_variant_*`: variant balance, patient/gold distributions, and performance.",
        "- `preflight_alignment.json`, `input_sha256.json`, and `provenance.json`: reproducibility evidence.",
    ]
    (output_dir / "README.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    hash_rows = []
    for path in sorted(output_dir.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS.txt":
            hash_rows.append(f"{sha256_file(path)}  {path.name}")
    (output_dir / "SHA256SUMS.txt").write_text("\n".join(hash_rows) + "\n", encoding="utf-8")
    print(f"Wrote final core result package to {output_dir}")


if __name__ == "__main__":
    main()
