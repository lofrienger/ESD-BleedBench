#!/usr/bin/env python3
"""Patient-cluster bootstrap analysis for the ESD MLLM paper benchmark.

The script:
1. strictly aligns the four core prediction sets by task and sample_id;
2. recomputes protocol-aligned task metrics with fixed label universes;
3. exhaustively enumerates all 4^4 patient-cluster bootstrap draws;
4. calculates descriptive 95% percentile intervals and paired contrasts;
5. writes patient-level and leave-one-patient-out sensitivity analyses.

No model inference is performed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


SCRIPT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_ROOT / "scripts"))

from esd_schema import (  # noqa: E402
    BLEEDING_RISK_LABELS,
    HEMOSTASIS_COARSE_LABELS,
    INSTRUMENT_LABELS,
    NO_HEMOSTASIS_ACTIVITY,
    PHASE_COARSE_LABELS,
    POINT_TASK,
)
from evaluate_predictions import (  # noqa: E402
    extract_canonical_label,
    get_gold,
    get_prediction,
    multi_label_metrics,
    normalize_text,
    parse_yes_no,
)


PATIENTS = ("P12", "P16", "P18", "P20")


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    label: str
    relative_dir: str
    model_family: str
    adaptation: str


@dataclass(frozen=True)
class ContrastSpec:
    contrast_id: str
    label: str
    minuend: str
    subtrahend: str


RUN_SPECS = (
    RunSpec(
        "qwen25_zs",
        "Qwen2.5-VL-7B zero-shot",
        "outputs/zero_shot/qwen25vl7b/test",
        "Qwen2.5-VL-7B",
        "zero-shot",
    ),
    RunSpec(
        "qwen25_lora",
        "Qwen2.5-VL-7B LoRA",
        "outputs/lora_eval/qwen25vl7b_lora/seed_42_checkpoint-2710_test",
        "Qwen2.5-VL-7B",
        "LoRA seed 42",
    ),
    RunSpec(
        "qwen3_zs",
        "Qwen3-VL-4B zero-shot",
        "outputs/zero_shot/qwen3vl4b/test",
        "Qwen3-VL-4B",
        "zero-shot",
    ),
    RunSpec(
        "qwen3_lora",
        "Qwen3-VL-4B LoRA",
        "outputs/lora_eval/qwen3vl4b_lora/seed_42_checkpoint-2711_test",
        "Qwen3-VL-4B",
        "LoRA seed 42",
    ),
)


CONTRAST_SPECS = (
    ContrastSpec(
        "qwen25_lora_minus_zs",
        "Qwen2.5-VL-7B LoRA minus zero-shot",
        "qwen25_lora",
        "qwen25_zs",
    ),
    ContrastSpec(
        "qwen3_lora_minus_zs",
        "Qwen3-VL-4B LoRA minus zero-shot",
        "qwen3_lora",
        "qwen3_zs",
    ),
    ContrastSpec(
        "qwen3_minus_qwen25_zs",
        "Qwen3-VL-4B minus Qwen2.5-VL-7B, zero-shot",
        "qwen3_zs",
        "qwen25_zs",
    ),
    ContrastSpec(
        "qwen3_minus_qwen25_lora",
        "Qwen3-VL-4B minus Qwen2.5-VL-7B, LoRA",
        "qwen3_lora",
        "qwen25_lora",
    ),
)


EXPECTED_TASKS = (
    "frame_bleeding_risk_recognition",
    "frame_phase_recognition",
    "frame_hemostasis_management_recognition",
    "frame_instrument_recognition",
    "frame_bleeding_source_point_localization",
    "clip_bleeding_risk_assessment",
    "clip_current_phase_recognition",
    "clip_bleeding_management_recognition",
    "bleeding_risk_temporal_grounding",
    "bleeding_management_temporal_grounding",
    "instrument_temporal_grounding",
    "phase_transition_temporal_grounding",
    "bleeding_risk_escalation_prediction",
    "bleeding_management_event_onset_prediction",
    "instrument_appearance_prediction",
    "phase_next_prediction",
)


STABLE_TASKS = (
    "frame_bleeding_risk_recognition",
    "frame_phase_recognition",
    "frame_hemostasis_management_recognition",
    "frame_instrument_recognition",
    "clip_bleeding_risk_assessment",
    "clip_current_phase_recognition",
    "clip_bleeding_management_recognition",
)


BINARY_TASKS = {
    "bleeding_risk_escalation_prediction",
    "bleeding_management_event_onset_prediction",
    "instrument_appearance_prediction",
}


TEMPORAL_GROUNDING_TASKS = {
    "bleeding_risk_temporal_grounding",
    "bleeding_management_temporal_grounding",
    "instrument_temporal_grounding",
    "phase_transition_temporal_grounding",
}


FIXED_LABELS: dict[str, tuple[str, ...]] = {
    "frame_bleeding_risk_recognition": tuple(BLEEDING_RISK_LABELS),
    "clip_bleeding_risk_assessment": tuple(BLEEDING_RISK_LABELS),
    "frame_phase_recognition": tuple(PHASE_COARSE_LABELS),
    "clip_current_phase_recognition": tuple(PHASE_COARSE_LABELS),
    "phase_next_prediction": tuple(PHASE_COARSE_LABELS),
    "frame_hemostasis_management_recognition": tuple(HEMOSTASIS_COARSE_LABELS),
    "clip_bleeding_management_recognition": tuple(
        list(HEMOSTASIS_COARSE_LABELS) + [NO_HEMOSTASIS_ACTIVITY]
    ),
    **{task: ("No", "Yes") for task in BINARY_TASKS},
}


PRIMARY_METRIC: dict[str, str] = {
    "frame_bleeding_risk_recognition": "accuracy",
    "frame_phase_recognition": "macro_f1",
    "frame_hemostasis_management_recognition": "macro_f1",
    "frame_instrument_recognition": "micro_f1",
    "frame_bleeding_source_point_localization": "patient_macro_pck50_norm",
    "clip_bleeding_risk_assessment": "accuracy",
    "clip_current_phase_recognition": "macro_f1",
    "clip_bleeding_management_recognition": "macro_f1",
    "bleeding_risk_temporal_grounding": "exact_second_accuracy",
    "bleeding_management_temporal_grounding": "exact_second_accuracy",
    "instrument_temporal_grounding": "exact_second_accuracy",
    "phase_transition_temporal_grounding": "exact_second_accuracy",
    "bleeding_risk_escalation_prediction": "balanced_accuracy",
    "bleeding_management_event_onset_prediction": "balanced_accuracy",
    "instrument_appearance_prediction": "balanced_accuracy",
    "phase_next_prediction": "macro_f1",
}


EXPECTED_STABLE_MACRO_ROUNDED = {
    "qwen25_zs": 0.283,
    "qwen25_lora": 0.583,
    "qwen3_zs": 0.329,
    "qwen3_lora": 0.577,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=SCRIPT_ROOT,
        help="ESD_MLLM project root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/paper_analysis/patient_cluster_bootstrap"),
        help="Output directory, relative to benchmark root unless absolute.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {path}:{line_no}: {exc}") from exc
            rows.append(row)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_run(root: Path, spec: RunSpec) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    prediction_dir = root / spec.relative_dir / "predictions"
    if not prediction_dir.is_dir():
        raise FileNotFoundError(f"Missing prediction directory: {prediction_dir}")

    rows_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    file_hashes: dict[str, str] = {}
    paths = sorted(prediction_dir.glob("*.predictions.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No prediction JSONL files under {prediction_dir}")

    for path in paths:
        file_hashes[str(path.relative_to(root))] = sha256_file(path)
        file_rows = read_jsonl(path)
        file_tasks = {str(row.get("task", "")) for row in file_rows}
        if len(file_tasks) != 1:
            raise ValueError(f"Expected one task in {path}, found {sorted(file_tasks)}")
        task = next(iter(file_tasks))
        rows_by_task[task].extend(file_rows)

    actual_tasks = set(rows_by_task)
    expected_tasks = set(EXPECTED_TASKS)
    if actual_tasks != expected_tasks:
        raise ValueError(
            f"Task mismatch for {spec.run_id}: missing={sorted(expected_tasks - actual_tasks)}, "
            f"extra={sorted(actual_tasks - expected_tasks)}"
        )
    return dict(rows_by_task), file_hashes


def user_prompt_payload(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [message for message in row.get("messages", []) if message.get("role") != "assistant"]


def index_task_rows(rows: list[dict[str, Any]], run_id: str, task: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"Missing sample_id in {run_id}/{task}")
        if sample_id in indexed:
            raise ValueError(f"Duplicate sample_id in {run_id}/{task}: {sample_id}")
        patient_id = row.get("patient_id")
        if patient_id not in PATIENTS:
            raise ValueError(
                f"Unexpected patient_id in {run_id}/{task}/{sample_id}: {patient_id!r}"
            )
        indexed[sample_id] = row
    return indexed


def audit_alignment(
    runs: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    reference_id = RUN_SPECS[0].run_id
    reference = runs[reference_id]
    compared_fields = ("patient_id", "gold", "prompt_variant", "question_variant", "images")
    totals: dict[str, int] = {}
    task_audit: dict[str, Any] = {}

    for spec in RUN_SPECS:
        totals[spec.run_id] = sum(len(rows) for rows in runs[spec.run_id].values())

    for task in EXPECTED_TASKS:
        ref_index = index_task_rows(reference[task], reference_id, task)
        patient_counts = Counter(str(row["patient_id"]) for row in reference[task])
        if set(patient_counts) != set(PATIENTS):
            raise ValueError(
                f"Task {task} does not cover all four test patients: {dict(patient_counts)}"
            )
        task_row = {
            "n": len(ref_index),
            "patient_counts": dict(sorted(patient_counts.items())),
            "runs": {},
        }
        ref_ids = set(ref_index)

        for spec in RUN_SPECS:
            other_index = index_task_rows(runs[spec.run_id][task], spec.run_id, task)
            other_ids = set(other_index)
            missing = sorted(ref_ids - other_ids)
            extra = sorted(other_ids - ref_ids)
            mismatch_counts = Counter()
            examples: dict[str, list[str]] = defaultdict(list)

            if not missing and not extra:
                for sample_id in sorted(ref_ids):
                    ref_row = ref_index[sample_id]
                    other_row = other_index[sample_id]
                    for field in compared_fields:
                        ref_value = ref_row.get(field)
                        other_value = other_row.get(field)
                        if field == "gold":
                            ref_value = get_gold(ref_row)
                            other_value = get_gold(other_row)
                        if ref_value != other_value:
                            mismatch_counts[field] += 1
                            if len(examples[field]) < 5:
                                examples[field].append(sample_id)
                    if user_prompt_payload(ref_row) != user_prompt_payload(other_row):
                        mismatch_counts["prompt_messages"] += 1
                        if len(examples["prompt_messages"]) < 5:
                            examples["prompt_messages"].append(sample_id)

            task_row["runs"][spec.run_id] = {
                "n": len(other_index),
                "missing_sample_ids": len(missing),
                "extra_sample_ids": len(extra),
                "mismatch_counts": dict(sorted(mismatch_counts.items())),
                "mismatch_examples": dict(examples),
            }
            if missing or extra or mismatch_counts:
                raise ValueError(
                    f"Alignment failure for {spec.run_id}/{task}: "
                    f"missing={len(missing)}, extra={len(extra)}, "
                    f"mismatches={dict(mismatch_counts)}"
                )
        task_audit[task] = task_row

    if len(set(totals.values())) != 1:
        raise ValueError(f"Run total row counts differ: {totals}")
    if next(iter(totals.values())) != 9475:
        raise ValueError(f"Expected 9,475 rows per run, found: {totals}")

    return {
        "status": "passed",
        "reference_run": reference_id,
        "total_rows_by_run": totals,
        "tasks": task_audit,
    }


def canonical_fixed_label(value: str, labels: Sequence[str]) -> str | None:
    normalized = normalize_text(value)
    for label in labels:
        if normalize_text(label) == normalized:
            return label
    return None


def parsed_single_prediction(task: str, row: dict[str, Any]) -> str | None:
    raw = get_prediction(row).strip()
    labels = list(FIXED_LABELS[task])
    if task in BINARY_TASKS:
        parsed = parse_yes_no(raw)
        return canonical_fixed_label(parsed, labels) if parsed is not None else None
    parsed = extract_canonical_label(raw, labels)
    return canonical_fixed_label(parsed, labels) if parsed is not None else None


def fixed_single_class_metrics(task: str, rows: list[dict[str, Any]]) -> dict[str, float | int]:
    labels = FIXED_LABELS[task]
    tp = Counter()
    fp = Counter()
    fn = Counter()
    correct = 0
    parsed = 0

    for row in rows:
        gold = canonical_fixed_label(get_gold(row).strip(), labels)
        if gold is None:
            raise ValueError(
                f"Gold label outside fixed label set for {task}/{row.get('sample_id')}: "
                f"{get_gold(row)!r}"
            )
        pred = parsed_single_prediction(task, row)
        if pred is not None:
            parsed += 1
        if pred == gold:
            correct += 1
            tp[gold] += 1
        else:
            fn[gold] += 1
            if pred is not None:
                fp[pred] += 1

    recalls: list[float] = []
    f1s: list[float] = []
    for label in labels:
        recall = tp[label] / (tp[label] + fn[label]) if tp[label] + fn[label] else 0.0
        precision = tp[label] / (tp[label] + fp[label]) if tp[label] + fp[label] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1s.append(f1)

    n = len(rows)
    return {
        "n": n,
        "parsed": parsed,
        "accuracy": correct / n if n else 0.0,
        "balanced_accuracy": sum(recalls) / len(recalls) if recalls else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
    }


def parse_second_protocol(value: str) -> int | None:
    text = normalize_text(value)
    if "between" in text:
        return None
    if re.fullmatch(r"[1-5]", text):
        return int(text)
    match = re.search(r"\b([1-5])(?:st|nd|rd|th)\s+second\b", text)
    if match:
        return int(match.group(1))
    match = re.search(r"\bsecond\s*([1-5])\b", text)
    if match:
        return int(match.group(1))
    match = re.search(r"\b(first|second|third|fourth|fifth)\s+second\b", text)
    if match:
        return {
            "first": 1,
            "second": 2,
            "third": 3,
            "fourth": 4,
            "fifth": 5,
        }[match.group(1)]
    match = re.search(
        r"\b(?:at|around|approximately|about|near)\s+(?:the\s+)?"
        r"([1-5])(?:st|nd|rd|th)?(?:[-\s]second|\s+seconds?)\b",
        text,
    )
    if match:
        return int(match.group(1))
    return None


def temporal_grounding_metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    exact = 0
    parsed = 0
    within_one = 0
    distances: list[int] = []
    for row in rows:
        gold = parse_second_protocol(get_gold(row))
        pred = parse_second_protocol(get_prediction(row))
        if gold is None:
            raise ValueError(
                f"Unparseable temporal gold for {row.get('task')}/{row.get('sample_id')}: "
                f"{get_gold(row)!r}"
            )
        if pred is None:
            continue
        parsed += 1
        distance = abs(pred - gold)
        distances.append(distance)
        exact += int(distance == 0)
        within_one += int(distance <= 1)
    n = len(rows)
    return {
        "n": n,
        "parsed": parsed,
        "exact_second_accuracy": exact / n if n else 0.0,
        "within_1s_accuracy": within_one / n if n else 0.0,
        "mae_seconds": sum(distances) / len(distances) if distances else math.nan,
    }


STRICT_POINT_PATTERN = re.compile(
    r"^\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]\s*$"
)


def parse_point_protocol(value: str) -> tuple[float, float] | None:
    match = STRICT_POINT_PATTERN.fullmatch(value)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def point_metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    total_by_patient = Counter()
    hits_by_patient = Counter()
    parsed = 0

    for row in rows:
        patient_id = str(row.get("patient_id", "unknown"))
        total_by_patient[patient_id] += 1
        pred = parse_point_protocol(get_prediction(row))
        if pred is None:
            continue
        parsed += 1
        if "point_x_norm_1000" in row and "point_y_norm_1000" in row:
            gold = (float(row["point_x_norm_1000"]), float(row["point_y_norm_1000"]))
        else:
            gold = parse_point_protocol(get_gold(row))
            if gold is None:
                raise ValueError(
                    f"Missing normalized point gold for {row.get('sample_id')}"
                )
        if math.dist(pred, gold) <= 50:
            hits_by_patient[patient_id] += 1

    patient_values = [
        hits_by_patient[patient_id] / total
        for patient_id, total in sorted(total_by_patient.items())
        if total
    ]
    return {
        "n": len(rows),
        "parsed": parsed,
        "patient_clusters": len(patient_values),
        "patient_macro_pck50_norm": (
            sum(patient_values) / len(patient_values) if patient_values else 0.0
        ),
    }


def task_metrics(task: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError(f"Cannot compute metric for empty task: {task}")
    if task == "frame_instrument_recognition":
        return multi_label_metrics(rows)
    if task == POINT_TASK:
        return point_metrics(rows)
    if task in TEMPORAL_GROUNDING_TASKS:
        return temporal_grounding_metrics(rows)
    if task in FIXED_LABELS:
        return fixed_single_class_metrics(task, rows)
    raise KeyError(f"No metric implementation for task: {task}")


def score_run(rows_by_task: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    scores: dict[str, dict[str, Any]] = {}
    for task in EXPECTED_TASKS:
        metrics = task_metrics(task, rows_by_task[task])
        metric_name = PRIMARY_METRIC[task]
        if metric_name not in metrics:
            raise KeyError(f"Metric {metric_name} missing for {task}: {sorted(metrics)}")
        scores[task] = {
            "metric": metric_name,
            "n": len(rows_by_task[task]),
            "value": float(metrics[metric_name]),
        }

    stable_values = [float(scores[task]["value"]) for task in STABLE_TASKS]
    scores["stable_macro"] = {
        "metric": "protocol_aligned_stable_macro",
        "n": sum(int(scores[task]["n"]) for task in STABLE_TASKS),
        "value": sum(stable_values) / len(stable_values),
    }
    return scores


def group_rows_by_patient(
    rows_by_task: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for task, rows in rows_by_task.items():
        by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_patient[str(row["patient_id"])].append(row)
        grouped[task] = dict(by_patient)
    return grouped


def resample_run(
    grouped: dict[str, dict[str, list[dict[str, Any]]]],
    draw: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    resampled: dict[str, list[dict[str, Any]]] = {}
    for task in EXPECTED_TASKS:
        task_rows: list[dict[str, Any]] = []
        occurrence = Counter()
        for position, patient_id in enumerate(draw):
            occurrence[patient_id] += 1
            bootstrap_patient_id = f"{patient_id}#copy{occurrence[patient_id]}#slot{position}"
            source_rows = grouped[task].get(patient_id, [])
            if not source_rows:
                raise ValueError(f"No rows for patient {patient_id} in task {task}")
            for row in source_rows:
                copied = dict(row)
                copied["patient_id"] = bootstrap_patient_id
                task_rows.append(copied)
        resampled[task] = task_rows
    return resampled


def subset_run(
    grouped: dict[str, dict[str, list[dict[str, Any]]]],
    selected_patients: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    subset: dict[str, list[dict[str, Any]]] = {}
    for task in EXPECTED_TASKS:
        subset[task] = [
            row
            for patient_id in selected_patients
            for row in grouped[task].get(patient_id, [])
        ]
    return subset


def quantile_interval(values: Sequence[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    lower, upper = np.quantile(array, [0.025, 0.975], method="linear")
    return float(lower), float(upper)


def fmt(value: float) -> str:
    return f"{value:.3f}"


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def build_report(
    audit: dict[str, Any],
    observed: dict[str, dict[str, dict[str, Any]]],
    task_ci_rows: list[dict[str, Any]],
    delta_rows: list[dict[str, Any]],
    patient_rows: list[dict[str, Any]],
    lopo_rows: list[dict[str, Any]],
) -> str:
    run_by_id = {spec.run_id: spec for spec in RUN_SPECS}
    ci_index = {
        (str(row["run_id"]), str(row["outcome"])): row for row in task_ci_rows
    }
    delta_index = {
        (str(row["contrast_id"]), str(row["outcome"])): row for row in delta_rows
    }

    lines = [
        "# Patient-cluster bootstrap analysis",
        "",
        "## Analysis design",
        "",
        "- Test patients: P12, P16, P18, P20.",
        "- Resampling unit: patient cluster; every selected patient contributes all task rows.",
        "- Bootstrap distribution: exhaustive enumeration of all 4^4 = 256 ordered draws with replacement.",
        "- Interval: descriptive 2.5th and 97.5th percentiles using NumPy `method=linear`.",
        "- Pairing: every contrast uses the identical patient draw for both runs.",
        "- Interpretation: descriptive uncertainty only; no p-values or significance claims.",
        "",
        "## Preflight alignment",
        "",
        f"All four runs passed strict alignment across {len(EXPECTED_TASKS)} tasks and "
        f"{next(iter(audit['total_rows_by_run'].values())):,} rows per run. Patient IDs, "
        "gold labels, images, prompt metadata, question variants, and serialized user messages matched by sample ID.",
        "",
        "## Stable macro",
        "",
    ]

    stable_rows = []
    for spec in RUN_SPECS:
        row = ci_index[(spec.run_id, "stable_macro")]
        stable_rows.append(
            [
                spec.label,
                fmt(float(row["estimate"])),
                f"{fmt(float(row['ci_lower']))} to {fmt(float(row['ci_upper']))}",
            ]
        )
    lines.extend(markdown_table(["Condition", "Estimate", "Descriptive 95% interval"], stable_rows))

    lines.extend(["", "## Paired stable-macro differences", ""])
    stable_delta_rows = []
    for contrast in CONTRAST_SPECS:
        row = delta_index[(contrast.contrast_id, "stable_macro")]
        stable_delta_rows.append(
            [
                contrast.label,
                fmt(float(row["delta"])),
                f"{fmt(float(row['ci_lower']))} to {fmt(float(row['ci_upper']))}",
            ]
        )
    lines.extend(markdown_table(["Contrast", "Paired difference", "Descriptive 95% interval"], stable_delta_rows))

    lines.extend(["", "## Task-level estimates", ""])
    task_headers = ["Task / outcome", "Metric"] + [spec.label for spec in RUN_SPECS]
    task_table_rows: list[list[str]] = []
    for outcome in list(EXPECTED_TASKS) + ["stable_macro"]:
        first = ci_index[(RUN_SPECS[0].run_id, outcome)]
        row = [outcome, str(first["metric"])]
        for spec in RUN_SPECS:
            item = ci_index[(spec.run_id, outcome)]
            row.append(
                f"{fmt(float(item['estimate']))} "
                f"[{fmt(float(item['ci_lower']))}, {fmt(float(item['ci_upper']))}]"
            )
        task_table_rows.append(row)
    lines.extend(markdown_table(task_headers, task_table_rows))

    lines.extend(["", "## Per-patient stable macro", ""])
    patient_index = {
        (str(row["patient_id"]), str(row["run_or_contrast"]), str(row["outcome"])): row
        for row in patient_rows
    }
    patient_table_rows = []
    for patient_id in PATIENTS:
        row = [patient_id]
        for spec in RUN_SPECS:
            item = patient_index[(patient_id, spec.run_id, "stable_macro")]
            row.append(fmt(float(item["estimate"])))
        patient_table_rows.append(row)
    lines.extend(markdown_table(["Patient"] + [spec.label for spec in RUN_SPECS], patient_table_rows))

    lines.extend(["", "## Leave-one-patient-out stable macro", ""])
    lopo_index = {
        (str(row["omitted_patient"]), str(row["run_or_contrast"]), str(row["outcome"])): row
        for row in lopo_rows
    }
    lopo_table_rows = []
    for patient_id in PATIENTS:
        row = [patient_id]
        for spec in RUN_SPECS:
            item = lopo_index[(patient_id, spec.run_id, "stable_macro")]
            row.append(fmt(float(item["estimate"])))
        lopo_table_rows.append(row)
    lines.extend(markdown_table(["Omitted patient"] + [spec.label for spec in RUN_SPECS], lopo_table_rows))

    phase_counts = audit["tasks"]["phase_next_prediction"]["patient_counts"]
    lines.extend(
        [
            "",
            "## Interpretation constraints",
            "",
            "- Four clusters yield only 256 ordered draws and 35 unique patient-count compositions; the intervals are discrete and unstable.",
            "- Task-level sample counts are highly unequal across patients. For phase-next prediction, the patient counts are "
            + ", ".join(f"{patient}={count}" for patient, count in phase_counts.items())
            + "; this task is exploratory.",
            "- Macro-F1 and balanced accuracy use fixed prespecified class universes in every draw, including when a resample omits a class.",
            "- Temporal parsing follows the written protocol and accepts standalone integers 1-5. Point parsing requires exactly one `[x, y]` pair; bounding boxes and other malformed strings are invalid.",
            "- The intervals describe sensitivity to the four observed patient clusters. They do not establish population-level statistical superiority, external generalization, or training-seed stability.",
            "",
            "Full task-level paired differences are in `paired_deltas.csv`; all 256 draws are in `bootstrap_replicates.jsonl`.",
            "",
        ]
    )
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
    for spec in RUN_SPECS:
        rows_by_task, hashes = load_run(root, spec)
        run_data[spec.run_id] = rows_by_task
        input_hashes[spec.run_id] = hashes

    audit = audit_alignment(run_data)
    write_json(output_dir / "preflight_audit.json", audit)

    observed = {run_id: score_run(rows) for run_id, rows in run_data.items()}
    stable_validation: dict[str, Any] = {}
    for run_id, expected in EXPECTED_STABLE_MACRO_ROUNDED.items():
        value = float(observed[run_id]["stable_macro"]["value"])
        difference = value - expected
        passed = abs(difference) <= 0.0015
        stable_validation[run_id] = {
            "computed": value,
            "expected_rounded": expected,
            "difference": difference,
            "passed": passed,
        }
        if not passed:
            raise ValueError(
                f"Stable macro validation failed for {run_id}: computed={value:.6f}, "
                f"expected≈{expected:.3f}"
            )

    grouped_runs = {
        run_id: group_rows_by_patient(rows_by_task)
        for run_id, rows_by_task in run_data.items()
    }

    outcomes = list(EXPECTED_TASKS) + ["stable_macro"]
    bootstrap_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    bootstrap_delta_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    replicate_rows: list[dict[str, Any]] = []

    draws = list(itertools.product(PATIENTS, repeat=len(PATIENTS)))
    if len(draws) != 256:
        raise AssertionError(f"Expected 256 exhaustive draws, found {len(draws)}")

    for draw_id, draw in enumerate(draws):
        draw_scores: dict[str, dict[str, float]] = {}
        for spec in RUN_SPECS:
            resampled = resample_run(grouped_runs[spec.run_id], draw)
            scores = score_run(resampled)
            draw_scores[spec.run_id] = {
                outcome: float(scores[outcome]["value"]) for outcome in outcomes
            }
            for outcome in outcomes:
                bootstrap_values[(spec.run_id, outcome)].append(
                    float(scores[outcome]["value"])
                )

        draw_deltas: dict[str, dict[str, float]] = {}
        for contrast in CONTRAST_SPECS:
            draw_deltas[contrast.contrast_id] = {}
            for outcome in outcomes:
                delta = (
                    draw_scores[contrast.minuend][outcome]
                    - draw_scores[contrast.subtrahend][outcome]
                )
                draw_deltas[contrast.contrast_id][outcome] = delta
                bootstrap_delta_values[(contrast.contrast_id, outcome)].append(delta)

        replicate_rows.append(
            {
                "draw_id": draw_id,
                "patients": list(draw),
                "patient_counts": dict(sorted(Counter(draw).items())),
                "scores": draw_scores,
                "paired_deltas": draw_deltas,
            }
        )

    point_rows: list[dict[str, Any]] = []
    task_ci_rows: list[dict[str, Any]] = []
    for spec in RUN_SPECS:
        for outcome in outcomes:
            score = observed[spec.run_id][outcome]
            estimate = float(score["value"])
            lower, upper = quantile_interval(bootstrap_values[(spec.run_id, outcome)])
            base_row = {
                "run_id": spec.run_id,
                "condition": spec.label,
                "model_family": spec.model_family,
                "adaptation": spec.adaptation,
                "outcome": outcome,
                "metric": score["metric"],
                "n": score["n"],
                "estimate": estimate,
            }
            point_rows.append(dict(base_row))
            task_ci_rows.append(
                {
                    **base_row,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "bootstrap_draws": len(draws),
                    "interval_type": "descriptive exhaustive patient-cluster percentile",
                }
            )

    delta_rows: list[dict[str, Any]] = []
    for contrast in CONTRAST_SPECS:
        for outcome in outcomes:
            a = float(observed[contrast.minuend][outcome]["value"])
            b = float(observed[contrast.subtrahend][outcome]["value"])
            delta = a - b
            lower, upper = quantile_interval(
                bootstrap_delta_values[(contrast.contrast_id, outcome)]
            )
            delta_rows.append(
                {
                    "contrast_id": contrast.contrast_id,
                    "contrast": contrast.label,
                    "minuend_run": contrast.minuend,
                    "subtrahend_run": contrast.subtrahend,
                    "outcome": outcome,
                    "metric": observed[contrast.minuend][outcome]["metric"],
                    "minuend_estimate": a,
                    "subtrahend_estimate": b,
                    "delta": delta,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "bootstrap_draws": len(draws),
                    "interval_type": "descriptive exhaustive paired patient-cluster percentile",
                }
            )

    patient_rows: list[dict[str, Any]] = []
    patient_scores_cache: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for patient_id in PATIENTS:
        patient_scores_cache[patient_id] = {}
        for spec in RUN_SPECS:
            scores = score_run(subset_run(grouped_runs[spec.run_id], [patient_id]))
            patient_scores_cache[patient_id][spec.run_id] = scores
            for outcome in outcomes:
                patient_rows.append(
                    {
                        "record_type": "run_score",
                        "patient_id": patient_id,
                        "run_or_contrast": spec.run_id,
                        "label": spec.label,
                        "outcome": outcome,
                        "metric": scores[outcome]["metric"],
                        "n": scores[outcome]["n"],
                        "estimate": scores[outcome]["value"],
                    }
                )
        for contrast in CONTRAST_SPECS:
            for outcome in outcomes:
                a = float(patient_scores_cache[patient_id][contrast.minuend][outcome]["value"])
                b = float(patient_scores_cache[patient_id][contrast.subtrahend][outcome]["value"])
                patient_rows.append(
                    {
                        "record_type": "paired_delta",
                        "patient_id": patient_id,
                        "run_or_contrast": contrast.contrast_id,
                        "label": contrast.label,
                        "outcome": outcome,
                        "metric": patient_scores_cache[patient_id][contrast.minuend][outcome]["metric"],
                        "n": patient_scores_cache[patient_id][contrast.minuend][outcome]["n"],
                        "estimate": a - b,
                    }
                )

    lopo_rows: list[dict[str, Any]] = []
    for omitted_patient in PATIENTS:
        selected = [patient for patient in PATIENTS if patient != omitted_patient]
        lopo_scores: dict[str, dict[str, dict[str, Any]]] = {}
        for spec in RUN_SPECS:
            scores = score_run(subset_run(grouped_runs[spec.run_id], selected))
            lopo_scores[spec.run_id] = scores
            for outcome in outcomes:
                lopo_rows.append(
                    {
                        "record_type": "run_score",
                        "omitted_patient": omitted_patient,
                        "included_patients": "|".join(selected),
                        "run_or_contrast": spec.run_id,
                        "label": spec.label,
                        "outcome": outcome,
                        "metric": scores[outcome]["metric"],
                        "n": scores[outcome]["n"],
                        "estimate": scores[outcome]["value"],
                    }
                )
        for contrast in CONTRAST_SPECS:
            for outcome in outcomes:
                a = float(lopo_scores[contrast.minuend][outcome]["value"])
                b = float(lopo_scores[contrast.subtrahend][outcome]["value"])
                lopo_rows.append(
                    {
                        "record_type": "paired_delta",
                        "omitted_patient": omitted_patient,
                        "included_patients": "|".join(selected),
                        "run_or_contrast": contrast.contrast_id,
                        "label": contrast.label,
                        "outcome": outcome,
                        "metric": lopo_scores[contrast.minuend][outcome]["metric"],
                        "n": lopo_scores[contrast.minuend][outcome]["n"],
                        "estimate": a - b,
                    }
                )

    config = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_root": str(root),
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "patients": list(PATIENTS),
        "resampling": {
            "unit": "patient cluster",
            "draw_size": len(PATIENTS),
            "with_replacement": True,
            "enumeration": "all ordered draws",
            "draw_count": len(draws),
            "unique_patient_count_compositions": len(
                {tuple(sorted(Counter(draw).items())) for draw in draws}
            ),
        },
        "interval": {
            "type": "descriptive percentile interval",
            "quantiles": [0.025, 0.975],
            "numpy_method": "linear",
        },
        "runs": [spec.__dict__ for spec in RUN_SPECS],
        "contrasts": [spec.__dict__ for spec in CONTRAST_SPECS],
        "tasks": list(EXPECTED_TASKS),
        "stable_tasks": list(STABLE_TASKS),
        "primary_metric": PRIMARY_METRIC,
        "fixed_label_sets": {task: list(labels) for task, labels in FIXED_LABELS.items()},
        "input_sha256": input_hashes,
        "stable_macro_validation": stable_validation,
        "parser_policy": {
            "temporal_grounding": "Accept canonical second expressions and standalone integers 1-5, as specified in metrics_protocol.md.",
            "point": "Accept exactly one bracketed [x, y] coordinate pair; malformed strings and bounding boxes are invalid.",
        },
        "interpretation": "Descriptive patient-cluster uncertainty only; no p-values or significance claims.",
    }

    write_json(output_dir / "bootstrap_config.json", config)
    write_csv(
        output_dir / "point_estimates.csv",
        point_rows,
        [
            "run_id",
            "condition",
            "model_family",
            "adaptation",
            "outcome",
            "metric",
            "n",
            "estimate",
        ],
    )
    write_csv(
        output_dir / "task_ci.csv",
        task_ci_rows,
        [
            "run_id",
            "condition",
            "model_family",
            "adaptation",
            "outcome",
            "metric",
            "n",
            "estimate",
            "ci_lower",
            "ci_upper",
            "bootstrap_draws",
            "interval_type",
        ],
    )
    write_csv(
        output_dir / "paired_deltas.csv",
        delta_rows,
        [
            "contrast_id",
            "contrast",
            "minuend_run",
            "subtrahend_run",
            "outcome",
            "metric",
            "minuend_estimate",
            "subtrahend_estimate",
            "delta",
            "ci_lower",
            "ci_upper",
            "bootstrap_draws",
            "interval_type",
        ],
    )
    write_csv(
        output_dir / "patient_scores.csv",
        patient_rows,
        [
            "record_type",
            "patient_id",
            "run_or_contrast",
            "label",
            "outcome",
            "metric",
            "n",
            "estimate",
        ],
    )
    write_csv(
        output_dir / "leave_one_patient_out.csv",
        lopo_rows,
        [
            "record_type",
            "omitted_patient",
            "included_patients",
            "run_or_contrast",
            "label",
            "outcome",
            "metric",
            "n",
            "estimate",
        ],
    )
    write_jsonl(output_dir / "bootstrap_replicates.jsonl", replicate_rows)

    report = build_report(
        audit,
        observed,
        task_ci_rows,
        delta_rows,
        patient_rows,
        lopo_rows,
    )
    (output_dir / "report.md").write_text(report, encoding="utf-8")

    manifest = {
        path.name: sha256_file(path)
        for path in sorted(output_dir.iterdir())
        if path.is_file() and path.name != "SHA256SUMS"
    }
    (output_dir / "SHA256SUMS").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(manifest.items())),
        encoding="utf-8",
    )

    print(f"Preflight: {audit['status']}")
    print(f"Rows per run: {next(iter(audit['total_rows_by_run'].values()))}")
    print(f"Bootstrap draws: {len(draws)}")
    for spec in RUN_SPECS:
        row = next(
            item
            for item in task_ci_rows
            if item["run_id"] == spec.run_id and item["outcome"] == "stable_macro"
        )
        print(
            f"{spec.run_id}: stable_macro={float(row['estimate']):.6f} "
            f"[{float(row['ci_lower']):.6f}, {float(row['ci_upper']):.6f}]"
        )
    print(f"Wrote results to {output_dir}")


if __name__ == "__main__":
    main()
