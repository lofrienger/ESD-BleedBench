#!/usr/bin/env python3
"""Generate CPU-only trivial baselines for the protocol-v2 ESD benchmark.

The script creates:
1. A deterministic task-wise majority/constant baseline for all 16 tasks.
2. A deterministic training-coordinate-centroid baseline for point localization.
3. A uniform-random baseline for the 15 non-point tasks, including a full
   representative seed and Monte Carlo summaries over many reproducible seeds.

All predictions are evaluated with scripts/evaluate_predictions.py, but the
official primary metric is selected from the locked task-aware metric map rather
than the legacy key-priority rule in run_zero_shot_val.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


POINT_TASK = "frame_bleeding_source_point_localization"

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
    "bleeding_management_event_onset_prediction",
    "bleeding_risk_escalation_prediction",
    "instrument_appearance_prediction",
}

TEMPORAL_GROUNDING_TASKS = {
    "bleeding_management_temporal_grounding",
    "bleeding_risk_temporal_grounding",
    "instrument_temporal_grounding",
    "phase_transition_temporal_grounding",
}

PRIMARY_METRIC_BY_TASK = {
    "frame_bleeding_risk_recognition": "accuracy",
    "frame_phase_recognition": "macro_f1",
    "frame_hemostasis_management_recognition": "macro_f1",
    "frame_instrument_recognition": "micro_f1",
    "clip_bleeding_risk_assessment": "accuracy",
    "clip_current_phase_recognition": "macro_f1",
    "clip_bleeding_management_recognition": "macro_f1",
    "bleeding_risk_escalation_prediction": "balanced_accuracy",
    "bleeding_management_event_onset_prediction": "balanced_accuracy",
    "instrument_appearance_prediction": "balanced_accuracy",
    "phase_next_prediction": "macro_f1",
    "bleeding_risk_temporal_grounding": "exact_second_accuracy",
    "bleeding_management_temporal_grounding": "exact_second_accuracy",
    "instrument_temporal_grounding": "exact_second_accuracy",
    "phase_transition_temporal_grounding": "exact_second_accuracy",
    POINT_TASK: "patient_macro_pck50_norm",
}

COUNT_METRIC_KEYS = {"n", "parsed", "parsed_from_raw", "pixel_metric_rows"}

RANDOM_TEST_ROWS: dict[str, list[dict[str, Any]]] = {}
RANDOM_CANDIDATES: dict[str, list[str]] = {}
METRIC_FOR_TASK: Any = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=Path(os.environ.get("SERVER_BENCHMARK_ROOT", ".")),
    )
    parser.add_argument(
        "--train-jsonl",
        default="swift_jsonl/train_mixed.point_normalized.jsonl",
        help="Training JSONL used only to estimate majority labels and point centroid.",
    )
    parser.add_argument("--eval-dir", default="swift_jsonl/eval/test")
    parser.add_argument("--output-root", default="outputs/baselines")
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="CPU worker processes for random replicates; default caps at 8.",
    )
    parser.add_argument("--expected-test-rows", type=int, default=9475)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], probability: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def gold_answer(row: dict[str, Any]) -> str:
    if row.get("gold") is not None:
        return str(row["gold"])
    for message in reversed(row.get("messages", [])):
        if message.get("role") == "assistant":
            return str(message.get("content", ""))
    return ""


def is_closed_train_row(row: dict[str, Any]) -> bool:
    prompt_variant = str(row.get("prompt_variant", "")).lower()
    sample_id = str(row.get("sample_id", "")).lower()
    return prompt_variant != "open" and "|open|" not in sample_id


def select_test_files(eval_dir: Path) -> list[Path]:
    files = sorted(eval_dir.glob("*.jsonl"))
    normalized_point = eval_dir / f"{POINT_TASK}.normalized.jsonl"
    selected: list[Path] = []
    for path in files:
        if path.stem.endswith("__open"):
            continue
        if normalized_point.exists() and path.name == f"{POINT_TASK}.jsonl":
            continue
        selected.append(path)
    return selected


def load_test_rows(eval_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    by_task: dict[str, list[dict[str, Any]]] = {}
    filenames: dict[str, str] = {}
    for path in select_test_files(eval_dir):
        rows = load_jsonl(path)
        tasks = {str(row.get("task", "")) for row in rows}
        if len(tasks) != 1:
            raise ValueError(f"Expected exactly one task in {path}, found {sorted(tasks)}")
        task = next(iter(tasks))
        if task in by_task:
            raise ValueError(f"Duplicate official test task {task}: {path}")
        by_task[task] = rows
        filenames[task] = path.stem
    missing = sorted(set(PRIMARY_METRIC_BY_TASK) - set(by_task))
    extra = sorted(set(by_task) - set(PRIMARY_METRIC_BY_TASK))
    if missing or extra:
        raise ValueError(f"Official task mismatch: missing={missing}, extra={extra}")
    return by_task, filenames


def canonical_instrument_answer(labels: set[str], instrument_labels: list[str]) -> str:
    ordered = [label for label in instrument_labels if label in labels]
    return ", ".join(ordered) if ordered else "None"


def training_statistics(
    train_rows: list[dict[str, Any]],
    instrument_labels: list[str],
    parse_multi_labels: Any,
    parse_point: Any,
) -> tuple[dict[str, str], dict[str, Any], tuple[float, float]]:
    label_counts: dict[str, Counter[str]] = defaultdict(Counter)
    point_coordinates: list[tuple[float, float]] = []
    closed_counts: Counter[str] = Counter()

    for row in train_rows:
        if not is_closed_train_row(row):
            continue
        task = str(row.get("task", ""))
        if task not in PRIMARY_METRIC_BY_TASK:
            continue
        closed_counts[task] += 1
        answer = gold_answer(row).strip()
        if task == "frame_instrument_recognition":
            answer = canonical_instrument_answer(parse_multi_labels(answer), instrument_labels)
            label_counts[task][answer] += 1
        elif task == POINT_TASK:
            if "point_x_norm_1000" in row and "point_y_norm_1000" in row:
                point_coordinates.append(
                    (float(row["point_x_norm_1000"]), float(row["point_y_norm_1000"]))
                )
            else:
                parsed = parse_point(answer)
                if parsed is not None:
                    point_coordinates.append(parsed)
        elif task not in TEMPORAL_GROUNDING_TASKS:
            label_counts[task][answer] += 1

    majority: dict[str, str] = {}
    for task in sorted(set(PRIMARY_METRIC_BY_TASK) - TEMPORAL_GROUNDING_TASKS - {POINT_TASK}):
        if not label_counts[task]:
            raise ValueError(f"No closed training labels found for {task}")
        majority[task] = sorted(
            label_counts[task].items(), key=lambda item: (-item[1], item[0])
        )[0][0]

    if not point_coordinates:
        raise ValueError("No normalized training point coordinates found")
    centroid = (
        statistics.fmean(point[0] for point in point_coordinates),
        statistics.fmean(point[1] for point in point_coordinates),
    )
    report = {
        "closed_training_rows_by_task": dict(sorted(closed_counts.items())),
        "label_counts_by_task": {
            task: dict(counter.most_common()) for task, counter in sorted(label_counts.items())
        },
        "majority_prediction_by_task": dict(sorted(majority.items())),
        "point_coordinate_rows": len(point_coordinates),
        "point_training_centroid_norm_1000": [centroid[0], centroid[1]],
    }
    return majority, report, centroid


def make_prediction_row(
    row: dict[str, Any], prediction: str, baseline: str, seed: int | None = None
) -> dict[str, Any]:
    output = {
        **row,
        "gold": gold_answer(row),
        "prediction": prediction,
        "model": f"trivial_baseline:{baseline}",
        "adapter": None,
        "load_seconds": 0.0,
        "infer_seconds": 0.0,
        "baseline": baseline,
    }
    if seed is not None:
        output["baseline_seed"] = seed
    return output


def primary_score(task: str, metrics: dict[str, Any]) -> tuple[str, float]:
    metric_name = PRIMARY_METRIC_BY_TASK[task]
    if metric_name not in metrics:
        raise KeyError(f"Missing official metric {metric_name!r} for {task}: {sorted(metrics)}")
    return metric_name, float(metrics[metric_name])


def stable_macro(primary_values: dict[str, float]) -> float:
    missing = [task for task in STABLE_TASKS if task not in primary_values]
    if missing:
        raise ValueError(f"Missing stable tasks: {missing}")
    return statistics.fmean(primary_values[task] for task in STABLE_TASKS)


def write_summary_markdown(path: Path, title: str, summary: dict[str, Any]) -> None:
    lines = [f"# {title}", "", f"Stable macro: **{summary['stable_macro']:.6f}**", ""]
    lines.extend(["| Task | n | Official metric | Value |", "|---|---:|---|---:|"])
    for row in summary["tasks"]:
        lines.append(
            f"| {row['task']} | {row['rows']} | {row['primary_metric_name']} | "
            f"{row['primary_metric_value']:.6f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_and_save_baseline(
    *,
    root: Path,
    output_dir: Path,
    baseline: str,
    predictions_by_task: dict[str, list[dict[str, Any]]],
    filenames: dict[str, str],
    metric_for_task: Any,
    write_markdown: Any,
    include_stable_macro: bool = True,
) -> dict[str, Any]:
    task_summaries: list[dict[str, Any]] = []
    primary_values: dict[str, float] = {}
    for task in sorted(predictions_by_task):
        rows = predictions_by_task[task]
        stem = filenames[task]
        prediction_path = output_dir / "predictions" / f"{stem}.predictions.jsonl"
        metrics_json_path = output_dir / "metrics" / f"{stem}.metrics.json"
        metrics_md_path = output_dir / "metrics" / f"{stem}.metrics.md"
        write_jsonl(prediction_path, rows)
        metrics = metric_for_task(task, rows)
        write_json(metrics_json_path, {task: metrics})
        write_markdown(metrics_md_path, {task: metrics})
        metric_name, metric_value = primary_score(task, metrics)
        primary_values[task] = metric_value
        task_summaries.append(
            {
                "task": task,
                "rows": len(rows),
                "status": "completed",
                "predictions": str(prediction_path.resolve()),
                "metrics_json": str(metrics_json_path.resolve()),
                "metrics_md": str(metrics_md_path.resolve()),
                "primary_metric_name": metric_name,
                "primary_metric_value": metric_value,
                "avg_infer_seconds": 0.0,
            }
        )
    summary = {
        "baseline": baseline,
        "created_at": now_iso(),
        "tasks": task_summaries,
        "stable_macro": stable_macro(primary_values) if include_stable_macro else None,
    }
    write_json(output_dir / "summary.json", summary)
    if include_stable_macro:
        write_summary_markdown(
            output_dir / "summary.md", f"ESD trivial baseline: {baseline}", summary
        )
    return summary


def deterministic_predictions(
    test_rows: dict[str, list[dict[str, Any]]], majority: dict[str, str]
) -> dict[str, list[dict[str, Any]]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    for task, rows in sorted(test_rows.items()):
        if task in TEMPORAL_GROUNDING_TASKS:
            answer = "second 3"
        elif task == POINT_TASK:
            answer = "[500, 500]"
        else:
            answer = majority[task]
        predictions[task] = [
            make_prediction_row(row, answer, "majority_constant") for row in rows
        ]
    return predictions


def centroid_predictions(
    rows: list[dict[str, Any]], centroid: tuple[float, float]
) -> dict[str, list[dict[str, Any]]]:
    answer = f"[{centroid[0]:.4f}, {centroid[1]:.4f}]"
    return {
        POINT_TASK: [make_prediction_row(row, answer, "train_centroid") for row in rows]
    }


def random_candidates(
    *,
    bleeding_labels: list[str],
    phase_labels: list[str],
    hemostasis_labels: list[str],
    no_hemostasis: str,
    instrument_labels: list[str],
) -> dict[str, list[str]]:
    instrument_sets = []
    for mask in range(2 ** len(instrument_labels)):
        selected = {
            label for index, label in enumerate(instrument_labels) if mask & (1 << index)
        }
        instrument_sets.append(canonical_instrument_answer(selected, instrument_labels))
    return {
        "frame_bleeding_risk_recognition": list(bleeding_labels),
        "frame_phase_recognition": list(phase_labels),
        "frame_hemostasis_management_recognition": list(hemostasis_labels),
        "frame_instrument_recognition": instrument_sets,
        "clip_bleeding_risk_assessment": list(bleeding_labels),
        "clip_current_phase_recognition": list(phase_labels),
        "clip_bleeding_management_recognition": list(hemostasis_labels) + [no_hemostasis],
        "bleeding_risk_escalation_prediction": ["Yes", "No"],
        "bleeding_management_event_onset_prediction": ["Yes", "No"],
        "instrument_appearance_prediction": ["Yes", "No"],
        "phase_next_prediction": list(phase_labels),
        "bleeding_risk_temporal_grounding": [f"second {value}" for value in range(1, 6)],
        "bleeding_management_temporal_grounding": [f"second {value}" for value in range(1, 6)],
        "instrument_temporal_grounding": [f"second {value}" for value in range(1, 6)],
        "phase_transition_temporal_grounding": [f"second {value}" for value in range(1, 6)],
    }


def random_predictions_by_task(seed: int) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    predictions: dict[str, list[dict[str, Any]]] = {}
    for task in sorted(RANDOM_CANDIDATES):
        candidates = RANDOM_CANDIDATES[task]
        predictions[task] = [
            make_prediction_row(row, rng.choice(candidates), "uniform_random", seed)
            for row in RANDOM_TEST_ROWS[task]
        ]
    return predictions


def scalar_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in metrics.items()
        if key not in COUNT_METRIC_KEYS
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    }


def evaluate_random_seed(seed: int) -> dict[str, Any]:
    predictions = random_predictions_by_task(seed)
    task_results: dict[str, Any] = {}
    primary_values: dict[str, float] = {}
    for task in sorted(predictions):
        metrics = METRIC_FOR_TASK(task, predictions[task])
        metric_name, metric_value = primary_score(task, metrics)
        primary_values[task] = metric_value
        task_results[task] = {
            "primary_metric_name": metric_name,
            "primary_metric_value": metric_value,
            "metrics": scalar_metrics(metrics),
        }
    return {
        "seed": seed,
        "stable_macro": stable_macro(primary_values),
        "tasks": task_results,
    }


def aggregate_random_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    stable_values = [float(result["stable_macro"]) for result in results]
    aggregate: dict[str, Any] = {
        "replicates": len(results),
        "seed_min": min(int(result["seed"]) for result in results),
        "seed_max": max(int(result["seed"]) for result in results),
        "stable_macro": summarize_distribution(stable_values),
        "tasks": {},
    }
    tasks = sorted(results[0]["tasks"])
    for task in tasks:
        metric_names = sorted(results[0]["tasks"][task]["metrics"])
        aggregate["tasks"][task] = {
            "primary_metric_name": results[0]["tasks"][task]["primary_metric_name"],
            "primary_metric": summarize_distribution(
                [float(result["tasks"][task]["primary_metric_value"]) for result in results]
            ),
            "metrics": {
                metric_name: summarize_distribution(
                    [float(result["tasks"][task]["metrics"][metric_name]) for result in results]
                )
                for metric_name in metric_names
            },
        }
    return aggregate


def summarize_distribution(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values),
        "p2_5": percentile(values, 0.025),
        "median": percentile(values, 0.5),
        "p97_5": percentile(values, 0.975),
        "min": min(values),
        "max": max(values),
    }


def write_random_markdown(path: Path, aggregate: dict[str, Any]) -> None:
    stable = aggregate["stable_macro"]
    lines = [
        "# Uniform-random baseline Monte Carlo summary",
        "",
        f"Replicates: **{aggregate['replicates']}**",
        "",
        (
            "Stable macro: "
            f"**{stable['mean']:.6f}** "
            f"(Monte Carlo 2.5–97.5 percentile {stable['p2_5']:.6f}–{stable['p97_5']:.6f})"
        ),
        "",
        "| Task | Official metric | Mean | 2.5% | 97.5% |",
        "|---|---|---:|---:|---:|",
    ]
    for task, task_data in sorted(aggregate["tasks"].items()):
        values = task_data["primary_metric"]
        lines.append(
            f"| {task} | {task_data['primary_metric_name']} | {values['mean']:.6f} | "
            f"{values['p2_5']:.6f} | {values['p97_5']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Point localization is intentionally excluded from uniform random sampling; ",
            "the deterministic centre-point and training-centroid baselines cover that task.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    started = time.time()
    root = args.benchmark_root.resolve()
    train_path = root / args.train_jsonl
    eval_dir = root / args.eval_dir
    output_root = root / args.output_root
    script_path = Path(__file__).resolve()

    if output_root.exists() and any(output_root.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output directory is not empty: {output_root}; pass --overwrite")
    output_root.mkdir(parents=True, exist_ok=True)

    scripts_dir = root / "scripts"
    sys.path.insert(0, str(scripts_dir))
    from esd_schema import (  # type: ignore
        BLEEDING_RISK_LABELS,
        HEMOSTASIS_COARSE_LABELS,
        INSTRUMENT_LABELS,
        NO_HEMOSTASIS_ACTIVITY,
        PHASE_COARSE_LABELS,
    )
    from evaluate_predictions import (  # type: ignore
        metric_for_task,
        parse_multi_labels,
        parse_point,
        write_markdown,
    )

    global METRIC_FOR_TASK, RANDOM_CANDIDATES, RANDOM_TEST_ROWS
    METRIC_FOR_TASK = metric_for_task

    test_rows, filenames = load_test_rows(eval_dir)
    total_test_rows = sum(len(rows) for rows in test_rows.values())
    if args.expected_test_rows and total_test_rows != args.expected_test_rows:
        raise ValueError(
            f"Expected {args.expected_test_rows} official test rows, found {total_test_rows}"
        )
    print(f"Loaded {len(test_rows)} official tasks and {total_test_rows} test rows", flush=True)

    train_rows = load_jsonl(train_path)
    majority, training_report, centroid = training_statistics(
        train_rows, INSTRUMENT_LABELS, parse_multi_labels, parse_point
    )
    write_json(output_root / "training_priors.json", training_report)
    print(
        f"Loaded {len(train_rows)} training rows; point centroid="
        f"[{centroid[0]:.4f}, {centroid[1]:.4f}]",
        flush=True,
    )

    majority_predictions = deterministic_predictions(test_rows, majority)
    majority_summary = evaluate_and_save_baseline(
        root=root,
        output_dir=output_root / "majority_constant",
        baseline="majority_constant",
        predictions_by_task=majority_predictions,
        filenames=filenames,
        metric_for_task=metric_for_task,
        write_markdown=write_markdown,
    )
    print(
        f"majority_constant stable_macro={majority_summary['stable_macro']:.6f}",
        flush=True,
    )

    centroid_summary = evaluate_and_save_baseline(
        root=root,
        output_dir=output_root / "train_centroid",
        baseline="train_centroid",
        predictions_by_task=centroid_predictions(test_rows[POINT_TASK], centroid),
        filenames=filenames,
        metric_for_task=metric_for_task,
        write_markdown=write_markdown,
        include_stable_macro=False,
    )
    print(
        "train_centroid point score="
        f"{centroid_summary['tasks'][0]['primary_metric_value']:.6f}",
        flush=True,
    )

    RANDOM_CANDIDATES = random_candidates(
        bleeding_labels=BLEEDING_RISK_LABELS,
        phase_labels=PHASE_COARSE_LABELS,
        hemostasis_labels=HEMOSTASIS_COARSE_LABELS,
        no_hemostasis=NO_HEMOSTASIS_ACTIVITY,
        instrument_labels=INSTRUMENT_LABELS,
    )
    RANDOM_TEST_ROWS = {task: test_rows[task] for task in sorted(RANDOM_CANDIDATES)}

    representative_seed = args.base_seed
    representative_predictions = random_predictions_by_task(representative_seed)
    representative_summary = evaluate_and_save_baseline(
        root=root,
        output_dir=output_root / "uniform_random" / f"seed_{representative_seed}",
        baseline=f"uniform_random_seed_{representative_seed}",
        predictions_by_task=representative_predictions,
        filenames=filenames,
        metric_for_task=metric_for_task,
        write_markdown=write_markdown,
    )
    print(
        f"uniform_random seed={representative_seed} "
        f"stable_macro={representative_summary['stable_macro']:.6f}",
        flush=True,
    )

    seeds = list(range(args.base_seed, args.base_seed + args.replicates))
    workers = max(1, min(args.workers, len(seeds)))
    replicate_path = output_root / "uniform_random" / "random_replicates.jsonl"
    replicate_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_replicates = replicate_path.with_suffix(replicate_path.suffix + ".tmp")
    random_results: list[dict[str, Any]] = []
    print(
        f"Running {len(seeds)} random replicates with {workers} CPU workers",
        flush=True,
    )
    with temporary_replicates.open("w", encoding="utf-8") as handle:
        if workers == 1:
            iterator = map(evaluate_random_seed, seeds)
            pool = None
        else:
            context = mp.get_context("fork")
            pool = context.Pool(processes=workers)
            iterator = pool.imap_unordered(evaluate_random_seed, seeds, chunksize=4)
        try:
            for index, result in enumerate(iterator, start=1):
                random_results.append(result)
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                if index % 100 == 0 or index == len(seeds):
                    print(f"Random replicates completed: {index}/{len(seeds)}", flush=True)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    temporary_replicates.replace(replicate_path)

    random_results.sort(key=lambda result: int(result["seed"]))
    random_aggregate = aggregate_random_results(random_results)
    random_aggregate["created_at"] = now_iso()
    random_aggregate["candidate_space"] = RANDOM_CANDIDATES
    random_aggregate["point_localization"] = (
        "Excluded from uniform random; use centre-point and training-centroid baselines."
    )
    write_json(output_root / "uniform_random" / "aggregate.json", random_aggregate)
    write_random_markdown(
        output_root / "uniform_random" / "aggregate.md", random_aggregate
    )

    test_sources = {
        task: {
            "path": str((eval_dir / f"{filenames[task]}.jsonl").resolve()),
            "rows": len(test_rows[task]),
            "sha256": sha256_file(eval_dir / f"{filenames[task]}.jsonl"),
        }
        for task in sorted(test_rows)
    }
    manifest = {
        "status": "completed",
        "created_at": now_iso(),
        "elapsed_seconds": time.time() - started,
        "benchmark_root": str(root),
        "script": str(script_path),
        "script_sha256": sha256_file(script_path),
        "train_jsonl": str(train_path),
        "train_rows": len(train_rows),
        "train_sha256": sha256_file(train_path),
        "test_tasks": len(test_rows),
        "test_rows": total_test_rows,
        "test_sources": test_sources,
        "primary_metric_by_task": PRIMARY_METRIC_BY_TASK,
        "stable_tasks": list(STABLE_TASKS),
        "random_replicates": args.replicates,
        "random_seed_range": [seeds[0], seeds[-1]],
        "workers": workers,
        "cpu_count": os.cpu_count(),
        "baseline_definitions": {
            "majority_constant": (
                "Train-majority category/label-set; second 3 for temporal grounding; "
                "[500, 500] for normalized point localization."
            ),
            "train_centroid": (
                "Mean normalized [x, y] coordinate from closed-set training point rows."
            ),
            "uniform_random": (
                "Uniform over the answer candidates shown by the frozen closed-set protocol; "
                "temporal grounding samples uniformly from second 1 through second 5; "
                "instrument recognition samples uniformly from all 2^3 label sets."
            ),
        },
        "notes": [
            "No images or model weights were loaded.",
            "Training labels were used only for majority and centroid baselines.",
            "Test gold labels were not used to choose predictions.",
            "Random Monte Carlo percentiles describe RNG variation, not patient-sampling uncertainty.",
        ],
    }
    write_json(output_root / "run_manifest.json", manifest)
    print(
        f"Completed all baselines in {manifest['elapsed_seconds']:.2f}s; "
        f"outputs={output_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
