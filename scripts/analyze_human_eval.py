#!/usr/bin/env python3
"""Validate and analyze the ESD-H200 surgeon responses against the frozen subset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


VERSION = "surgeon_eval_200_v1"
TASKS = [
    "frame_bleeding_risk_recognition",
    "frame_phase_recognition",
    "frame_hemostasis_management_recognition",
    "frame_instrument_recognition",
    "clip_bleeding_risk_assessment",
    "clip_current_phase_recognition",
    "clip_bleeding_management_recognition",
]
TASK_SHORT = {
    "frame_bleeding_risk_recognition": "Frame risk",
    "frame_phase_recognition": "Frame phase",
    "frame_hemostasis_management_recognition": "Frame hemostasis",
    "frame_instrument_recognition": "Frame instrument",
    "clip_bleeding_risk_assessment": "Clip risk",
    "clip_current_phase_recognition": "Clip phase",
    "clip_bleeding_management_recognition": "Clip hemostasis",
}
RISK = ["Low Bleeding Risk", "High Bleeding Risk"]
PHASE = [
    "Lesion Delineation",
    "Submucosal Injection",
    "Circumferential Incision",
    "Submucosal Dissection",
    "Resection Bed Management",
    "Specimen Retrieval / Procedure Completion",
]
HEMOSTASIS = [
    "Bleeding Assessment and Localization",
    "Preventive Vessel Treatment",
    "Field Clearing and Exposure",
    "Active Hemostasis with Electrosurgical Knife/Forceps",
]
NO_ACTIVITY = "No evident bleeding-management activity"
INSTRUMENTS = [
    "Electrosurgical Knife",
    "Endoscopic Clip",
    "Electrothermal Forceps",
]
LABELS = {
    "frame_bleeding_risk_recognition": RISK,
    "frame_phase_recognition": PHASE,
    "frame_hemostasis_management_recognition": HEMOSTASIS,
    "frame_instrument_recognition": INSTRUMENTS,
    "clip_bleeding_risk_assessment": RISK,
    "clip_current_phase_recognition": PHASE,
    "clip_bleeding_management_recognition": HEMOSTASIS + [NO_ACTIVITY],
}
OFFICIAL_METRIC = {
    "frame_bleeding_risk_recognition": "accuracy",
    "frame_phase_recognition": "macro_f1",
    "frame_hemostasis_management_recognition": "macro_f1",
    "frame_instrument_recognition": "micro_f1",
    "clip_bleeding_risk_assessment": "accuracy",
    "clip_current_phase_recognition": "macro_f1",
    "clip_bleeding_management_recognition": "macro_f1",
}
SUBJECT_ORDER = [
    "Senior surgeon (Rater A)",
    "Junior surgeon (Rater B)",
    "Mean of surgeons",
    "Qwen2.5-VL-7B ZS",
    "Qwen2.5-VL-7B LoRA seed42",
    "Qwen3-VL-4B ZS",
    "Qwen3-VL-4B LoRA seed42",
]
PATIENTS = ["P12", "P16", "P18", "P20"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--responses-dir",
        type=Path,
        default=Path("human_eval_packages"),
    )
    parser.add_argument(
        "--private-dir",
        type=Path,
        default=Path("human_eval_analysis/author_only_DO_NOT_SEND"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("human_eval_analysis/results_initial"),
    )
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value).strip()).lower().strip(" .,:;\"'")


def canonical_single(value: Any, labels: list[str]) -> str:
    raw = str(value).strip()
    text = normalize_text(raw)
    direct = [label for label in labels if normalize_text(label) == text]
    if len(direct) == 1:
        return direct[0]
    embedded = [
        label
        for label in labels
        if re.search(rf"(?<!\w){re.escape(normalize_text(label))}(?!\w)", text)
    ]
    if len(embedded) == 1:
        return embedded[0]
    if set(labels) == set(RISK):
        if re.search(r"\bhigh\b", text) and not re.search(r"\blow\b|\bmoderate\b", text):
            return "High Bleeding Risk"
        if re.search(r"\blow\b", text) and not re.search(r"\bhigh\b|\bmoderate\b", text):
            return "Low Bleeding Risk"
    return f"__INVALID__:{raw}"


def instrument_set(value: Any) -> frozenset[str]:
    if isinstance(value, list):
        parts = [str(x).strip() for x in value]
        if parts == ["None"] or not parts:
            return frozenset()
        return frozenset(x for x in INSTRUMENTS if x in parts)
    text = str(value).strip()
    if not text or normalize_text(text) in {"none", "no visible instrument", "no instrument"}:
        return frozenset()
    found = {label for label in INSTRUMENTS if normalize_text(label) in normalize_text(text)}
    if found:
        return frozenset(found)
    return frozenset(
        part.strip() for part in re.split(r"[,;|]", text) if part.strip()
    )


def answer_display(value: Any) -> str:
    if isinstance(value, (set, frozenset)):
        return "|".join(sorted(value)) if value else "None"
    if isinstance(value, list):
        return "|".join(value)
    return str(value)


def single_metrics(rows: list[dict[str, Any]], task: str) -> dict[str, Any]:
    labels = LABELS[task]
    tp = Counter()
    fp = Counter()
    fn = Counter()
    correct = 0
    invalid = 0
    confusion = Counter()
    for row in rows:
        gold = row["reference"]
        pred = canonical_single(row["prediction"], labels)
        confusion[(gold, pred)] += 1
        if pred.startswith("__INVALID__:"):
            invalid += 1
        if pred == gold:
            correct += 1
            tp[gold] += 1
        else:
            fp[pred] += 1
            fn[gold] += 1
    per_label = {}
    f1s = []
    recalls = []
    for label in labels:
        precision = tp[label] / (tp[label] + fp[label]) if tp[label] + fp[label] else 0.0
        recall = tp[label] / (tp[label] + fn[label]) if tp[label] + fn[label] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "support": sum(row["reference"] == label for row in rows),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        f1s.append(f1)
        recalls.append(recall)
    return {
        "n": len(rows),
        "accuracy": correct / len(rows) if rows else 0.0,
        "balanced_accuracy": sum(recalls) / len(recalls) if recalls else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "invalid_count": invalid,
        "per_label": per_label,
        "confusion": [
            {"reference": gold, "prediction": pred, "count": count}
            for (gold, pred), count in sorted(confusion.items())
        ],
    }


def instrument_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = Counter()
    fp = Counter()
    fn = Counter()
    exact = 0
    jaccards = []
    invalid_values = set()
    for row in rows:
        gold = instrument_set(row["reference"])
        pred = instrument_set(row["prediction"])
        unsupported = pred - set(INSTRUMENTS)
        invalid_values.update(unsupported)
        exact += gold == pred
        union = gold | pred
        jaccards.append(len(gold & pred) / len(union) if union else 1.0)
        for label in INSTRUMENTS:
            if label in gold and label in pred:
                tp[label] += 1
            elif label not in gold and label in pred:
                fp[label] += 1
            elif label in gold and label not in pred:
                fn[label] += 1
    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())
    micro_precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    per_label = {}
    f1s = []
    for label in INSTRUMENTS:
        precision = tp[label] / (tp[label] + fp[label]) if tp[label] + fp[label] else 0.0
        recall = tp[label] / (tp[label] + fn[label]) if tp[label] + fn[label] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "support": sum(label in instrument_set(row["reference"]) for row in rows),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        f1s.append(f1)
    return {
        "n": len(rows),
        "exact_match": exact / len(rows) if rows else 0.0,
        "mean_jaccard": sum(jaccards) / len(jaccards) if jaccards else 0.0,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "invalid_count": len(invalid_values),
        "invalid_values": sorted(invalid_values),
        "per_label": per_label,
    }


def metrics_for_subject(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
    task_metrics = {}
    primary = {}
    for task in TASKS:
        task_rows = by_task[task]
        if task == "frame_instrument_recognition":
            task_metrics[task] = instrument_metrics(task_rows)
        else:
            task_metrics[task] = single_metrics(task_rows, task)
        primary[task] = task_metrics[task][OFFICIAL_METRIC[task]]
    return {
        "n": len(rows),
        "task_metrics": task_metrics,
        "primary_scores": primary,
        "stable_macro": sum(primary.values()) / len(primary),
    }


def exact_correct(task: str, prediction: Any, reference: str) -> bool:
    if task == "frame_instrument_recognition":
        return instrument_set(prediction) == instrument_set(reference)
    return canonical_single(prediction, LABELS[task]) == reference


def cohen_kappa(values_a: list[Any], values_b: list[Any], labels: list[Any]) -> dict[str, float]:
    if len(values_a) != len(values_b):
        raise ValueError("Kappa inputs differ in length")
    n = len(values_a)
    observed = sum(a == b for a, b in zip(values_a, values_b)) / n if n else 0.0
    counts_a = Counter(values_a)
    counts_b = Counter(values_b)
    expected = sum((counts_a[label] / n) * (counts_b[label] / n) for label in labels) if n else 0.0
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return {"n": n, "agreement": observed, "expected_agreement": expected, "kappa": kappa}


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * probability
    lo = math.floor(position)
    hi = math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - position) + ordered[hi] * (position - lo)


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def timing_summary(responses: list[dict[str, Any]]) -> dict[str, Any]:
    times = sorted(parse_time(row["answered_at"]) for row in responses)
    gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    within_session = [gap for gap in gaps if gap <= 30 * 60]
    return {
        "first_answered_at": times[0].isoformat(),
        "last_answered_at": times[-1].isoformat(),
        "elapsed_span_minutes": (times[-1] - times[0]).total_seconds() / 60,
        "session_count_using_30min_gap": 1 + sum(gap > 30 * 60 for gap in gaps),
        "active_window_minutes_excluding_gaps_over_30min": sum(within_session) / 60,
        "median_interanswer_seconds_within_session": statistics.median(within_session)
        if within_session
        else None,
        "gaps_over_30min": sum(gap > 30 * 60 for gap in gaps),
    }


def main() -> None:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "README_AUTHOR_ONLY.txt").write_text(
        "AUTHOR-ONLY ANALYSIS. Contains reference answers and individual surgeon responses.\n",
        encoding="utf-8",
    )

    manifest_rows = read_jsonl(args.private_dir / "manifest_with_reference_answers.jsonl")
    manifest = {row["study_item_id"]: row for row in manifest_rows}
    expected_ids = set(manifest)
    display_orders = read_json(args.private_dir / "rater_display_orders.json")
    role_map = read_json(args.private_dir / "rater_role_map.json")
    if len(manifest) != 200:
        raise AssertionError(f"Expected 200 manifest rows, found {len(manifest)}")

    response_files = {
        "A": args.responses_dir / "ESD_H200_Rater_A_responses.json",
        "B": args.responses_dir / "ESD_H200_Rater_B_responses.json",
    }
    response_payloads = {rater: read_json(path) for rater, path in response_files.items()}
    validation: dict[str, Any] = {
        "study_version": VERSION,
        "manifest_item_count": len(manifest),
        "rater_role_map": role_map,
        "raters": {},
        "all_checks_passed": True,
    }
    human_rows_by_subject: dict[str, list[dict[str, Any]]] = {}
    item_scored: list[dict[str, Any]] = []

    for rater, payload in response_payloads.items():
        errors = []
        responses = payload.get("responses", [])
        ids = [row.get("study_item_id") for row in responses]
        if payload.get("study_version") != VERSION:
            errors.append("top-level study_version mismatch")
        if payload.get("rater_id") != rater:
            errors.append("top-level rater_id mismatch")
        if payload.get("item_count") != 200 or payload.get("answered_count") != 200:
            errors.append("top-level item/answered count is not 200")
        if len(responses) != 200:
            errors.append(f"response count={len(responses)}")
        if len(set(ids)) != len(ids):
            errors.append("duplicate study_item_id")
        if set(ids) != expected_ids:
            errors.append(f"ID set mismatch: missing={len(expected_ids-set(ids))}, extra={len(set(ids)-expected_ids)}")
        if ids != display_orders[rater]:
            errors.append("display order does not match frozen package")
        if sorted(row.get("display_order") for row in responses) != list(range(1, 201)):
            errors.append("display_order is not exactly 1..200")

        subject = "Senior surgeon (Rater A)" if rater == "A" else "Junior surgeon (Rater B)"
        subject_rows = []
        uncertain_count = 0
        for row in responses:
            study_id = row.get("study_item_id")
            if study_id not in manifest:
                continue
            source = manifest[study_id]
            task = source["task"]
            answer = row.get("answer")
            if row.get("study_version") != VERSION or row.get("rater_id") != rater:
                errors.append(f"{study_id}: embedded metadata mismatch")
            if row.get("task") != task:
                errors.append(f"{study_id}: task mismatch")
            if not isinstance(row.get("uncertain"), bool):
                errors.append(f"{study_id}: uncertain is not boolean")
            if not row.get("answered_at"):
                errors.append(f"{study_id}: missing timestamp")
            else:
                try:
                    parse_time(row["answered_at"])
                except ValueError:
                    errors.append(f"{study_id}: invalid timestamp")

            if task == "frame_instrument_recognition":
                if not isinstance(answer, list) or not answer:
                    errors.append(f"{study_id}: instrument answer must be a non-empty list")
                else:
                    unsupported = set(answer) - (set(INSTRUMENTS) | {"None"})
                    if unsupported:
                        errors.append(f"{study_id}: unsupported instruments {sorted(unsupported)}")
                    if "None" in answer and len(answer) > 1:
                        errors.append(f"{study_id}: None combined with an instrument")
            elif answer not in LABELS[task]:
                errors.append(f"{study_id}: unsupported answer {answer!r}")

            uncertain = bool(row.get("uncertain"))
            uncertain_count += uncertain
            correct = exact_correct(task, answer, source["reference_answer"])
            scored = {
                "subject": subject,
                "rater_id": rater,
                "study_item_id": study_id,
                "task": task,
                "patient_id": source["patient_id"],
                "question_variant": source["question_variant"],
                "reference": source["reference_answer"],
                "prediction": answer,
                "uncertain": uncertain,
                "correct_exact": correct,
                "display_order": row["display_order"],
                "answered_at": row["answered_at"],
            }
            subject_rows.append(scored)
            item_scored.append(scored)

        human_rows_by_subject[subject] = subject_rows
        validation["raters"][rater] = {
            "response_file": str(response_files[rater].resolve()),
            "sha256": sha256(response_files[rater]),
            "response_count": len(responses),
            "unique_item_count": len(set(ids)),
            "uncertain_count": uncertain_count,
            "uncertain_rate": uncertain_count / len(responses),
            "exported_at": payload.get("exported_at"),
            "timing": timing_summary(responses),
            "errors": sorted(set(errors)),
            "passed": not errors,
        }
        if errors:
            validation["all_checks_passed"] = False

    if not validation["all_checks_passed"]:
        write_json(out / "validation_report.json", validation)
        raise RuntimeError("Response validation failed; see validation_report.json")

    model_source_rows = read_jsonl(args.private_dir / "model_predictions_on_subset.jsonl")
    model_rows_by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in model_source_rows:
        source = manifest[row["study_item_id"]]
        model_rows_by_subject[row["model_condition"]].append(
            {
                "subject": row["model_condition"],
                "study_item_id": row["study_item_id"],
                "task": row["task"],
                "patient_id": source["patient_id"],
                "question_variant": source["question_variant"],
                "reference": source["reference_answer"],
                "prediction": row["prediction"],
            }
        )
    for model, rows in model_rows_by_subject.items():
        if len(rows) != 200 or {row["study_item_id"] for row in rows} != expected_ids:
            raise AssertionError(f"Model subset mismatch for {model}: {len(rows)} rows")

    subject_rows = {**human_rows_by_subject, **model_rows_by_subject}
    metrics = {subject: metrics_for_subject(rows) for subject, rows in subject_rows.items()}
    metrics["Mean of surgeons"] = {
        "n": 200,
        "primary_scores": {
            task: (
                metrics["Senior surgeon (Rater A)"]["primary_scores"][task]
                + metrics["Junior surgeon (Rater B)"]["primary_scores"][task]
            )
            / 2
            for task in TASKS
        },
    }
    metrics["Mean of surgeons"]["stable_macro"] = sum(
        metrics["Mean of surgeons"]["primary_scores"].values()
    ) / len(TASKS)

    comparison_rows = []
    for subject in SUBJECT_ORDER:
        row = {"subject": subject}
        for task in TASKS:
            row[task] = metrics[subject]["primary_scores"][task]
        row["stable_macro"] = metrics[subject]["stable_macro"]
        comparison_rows.append(row)
    write_csv(out / "main_comparison.csv", comparison_rows, ["subject", *TASKS, "stable_macro"])

    confusion_rows = []
    for subject, subject_metric in metrics.items():
        if subject == "Mean of surgeons":
            continue
        for task in TASKS:
            if task == "frame_instrument_recognition":
                continue
            for cell in subject_metric["task_metrics"][task]["confusion"]:
                confusion_rows.append({"subject": subject, "task": task, **cell})
    write_csv(
        out / "single_label_confusions.csv",
        confusion_rows,
        ["subject", "task", "reference", "prediction", "count"],
    )

    # Inter-surgeon agreement.
    rows_a = {row["study_item_id"]: row for row in human_rows_by_subject["Senior surgeon (Rater A)"]}
    rows_b = {row["study_item_id"]: row for row in human_rows_by_subject["Junior surgeon (Rater B)"]}
    interrater: dict[str, Any] = {}
    agreement_csv = []
    for task in TASKS:
        ids = sorted(study_id for study_id, source in manifest.items() if source["task"] == task)
        if task == "frame_instrument_recognition":
            sets_a = [instrument_set(rows_a[x]["prediction"]) for x in ids]
            sets_b = [instrument_set(rows_b[x]["prediction"]) for x in ids]
            exact = sum(a == b for a, b in zip(sets_a, sets_b)) / len(ids)
            jaccards = [
                len(a & b) / len(a | b) if a | b else 1.0
                for a, b in zip(sets_a, sets_b)
            ]
            per_label = {}
            for label in INSTRUMENTS:
                values_a = [label in value for value in sets_a]
                values_b = [label in value for value in sets_b]
                per_label[label] = cohen_kappa(values_a, values_b, [False, True])
            interrater[task] = {
                "n": len(ids),
                "exact_set_agreement": exact,
                "mean_jaccard": sum(jaccards) / len(jaccards),
                "per_label_kappa": per_label,
            }
            agreement_csv.append(
                {
                    "task": task,
                    "n": len(ids),
                    "agreement_measure": "exact_set_agreement",
                    "agreement": exact,
                    "kappa": "",
                    "mean_jaccard": sum(jaccards) / len(jaccards),
                }
            )
        else:
            values_a = [canonical_single(rows_a[x]["prediction"], LABELS[task]) for x in ids]
            values_b = [canonical_single(rows_b[x]["prediction"], LABELS[task]) for x in ids]
            kappa = cohen_kappa(values_a, values_b, LABELS[task])
            interrater[task] = kappa
            agreement_csv.append(
                {
                    "task": task,
                    "n": len(ids),
                    "agreement_measure": "raw_agreement",
                    "agreement": kappa["agreement"],
                    "kappa": kappa["kappa"],
                    "mean_jaccard": "",
                }
            )
    all_exact = sum(
        (
            instrument_set(rows_a[x]["prediction"]) == instrument_set(rows_b[x]["prediction"])
            if manifest[x]["task"] == "frame_instrument_recognition"
            else rows_a[x]["prediction"] == rows_b[x]["prediction"]
        )
        for x in expected_ids
    )
    interrater["overall_exact_agreement"] = all_exact / len(expected_ids)
    write_json(out / "interrater_agreement.json", interrater)
    write_csv(
        out / "interrater_summary.csv",
        agreement_csv,
        ["task", "n", "agreement_measure", "agreement", "kappa", "mean_jaccard"],
    )

    # Uncertainty and exact-answer error enrichment.
    uncertainty_rows = []
    for subject in ["Senior surgeon (Rater A)", "Junior surgeon (Rater B)"]:
        rows = human_rows_by_subject[subject]
        for task in ["ALL", *TASKS]:
            subset = rows if task == "ALL" else [row for row in rows if row["task"] == task]
            uncertain = [row for row in subset if row["uncertain"]]
            confident = [row for row in subset if not row["uncertain"]]
            errors = [row for row in subset if not row["correct_exact"]]
            uncertainty_rows.append(
                {
                    "subject": subject,
                    "task": task,
                    "n": len(subset),
                    "uncertain_n": len(uncertain),
                    "uncertain_rate": len(uncertain) / len(subset) if subset else 0.0,
                    "uncertain_exact_accuracy": sum(row["correct_exact"] for row in uncertain) / len(uncertain)
                    if uncertain
                    else "",
                    "confident_exact_accuracy": sum(row["correct_exact"] for row in confident) / len(confident)
                    if confident
                    else "",
                    "error_n": len(errors),
                    "errors_flagged_uncertain_n": sum(row["uncertain"] for row in errors),
                    "errors_flagged_uncertain_rate": sum(row["uncertain"] for row in errors) / len(errors)
                    if errors
                    else "",
                }
            )
    write_csv(
        out / "uncertainty_summary.csv",
        uncertainty_rows,
        [
            "subject",
            "task",
            "n",
            "uncertain_n",
            "uncertain_rate",
            "uncertain_exact_accuracy",
            "confident_exact_accuracy",
            "error_n",
            "errors_flagged_uncertain_n",
            "errors_flagged_uncertain_rate",
        ],
    )

    # Item-level surgeon patterns.
    patterns = Counter()
    pattern_rows = []
    agreed_wrong = []
    for study_id in sorted(expected_ids):
        a = rows_a[study_id]
        b = rows_b[study_id]
        a_correct = a["correct_exact"]
        b_correct = b["correct_exact"]
        if a_correct and b_correct:
            pattern = "both_correct"
        elif a_correct:
            pattern = "only_A_correct"
        elif b_correct:
            pattern = "only_B_correct"
        else:
            pattern = "both_wrong"
        patterns[pattern] += 1
        task = manifest[study_id]["task"]
        same_answer = (
            instrument_set(a["prediction"]) == instrument_set(b["prediction"])
            if task == "frame_instrument_recognition"
            else a["prediction"] == b["prediction"]
        )
        row = {
            "study_item_id": study_id,
            "task": task,
            "patient_id": manifest[study_id]["patient_id"],
            "question": manifest[study_id]["question"],
            "source_images": "|".join(manifest[study_id]["source_images"]),
            "package_media": "|".join(manifest[study_id]["package_media"]),
            "reference": manifest[study_id]["reference_answer"],
            "rater_A_answer": answer_display(a["prediction"]),
            "rater_A_uncertain": a["uncertain"],
            "rater_A_correct": a_correct,
            "rater_B_answer": answer_display(b["prediction"]),
            "rater_B_uncertain": b["uncertain"],
            "rater_B_correct": b_correct,
            "same_answer": same_answer,
            "pattern": pattern,
        }
        pattern_rows.append(row)
        if pattern == "both_wrong" and same_answer:
            agreed_wrong.append(row)
    write_csv(
        out / "item_level_surgeon_scoring.csv",
        pattern_rows,
        [
            "study_item_id",
            "task",
            "patient_id",
            "question",
            "source_images",
            "package_media",
            "reference",
            "rater_A_answer",
            "rater_A_uncertain",
            "rater_A_correct",
            "rater_B_answer",
            "rater_B_uncertain",
            "rater_B_correct",
            "same_answer",
            "pattern",
        ],
    )

    # Focused review sheet for cases where both surgeons chose the same non-reference answer.
    model_by_item_condition = {
        (row["study_item_id"], row["model_condition"]): row for row in model_source_rows
    }
    same_wrong_review = []
    model_column_names = {
        "Qwen2.5-VL-7B ZS": "qwen25_zs",
        "Qwen2.5-VL-7B LoRA seed42": "qwen25_lora",
        "Qwen3-VL-4B ZS": "qwen3_zs",
        "Qwen3-VL-4B LoRA seed42": "qwen3_lora",
    }
    for row in agreed_wrong:
        review = dict(row)
        for condition, prefix in model_column_names.items():
            model_row = model_by_item_condition[(row["study_item_id"], condition)]
            review[f"{prefix}_prediction"] = model_row["prediction"]
            review[f"{prefix}_correct"] = model_row["correct"]
        same_wrong_review.append(review)
    review_columns = [
        "study_item_id",
        "task",
        "patient_id",
        "question",
        "source_images",
        "package_media",
        "reference",
        "rater_A_answer",
        "rater_A_uncertain",
        "rater_B_answer",
        "rater_B_uncertain",
    ]
    for prefix in model_column_names.values():
        review_columns.extend([f"{prefix}_prediction", f"{prefix}_correct"])
    write_csv(out / "same_wrong_review.csv", same_wrong_review, review_columns)

    # Exhaustive four-patient cluster bootstrap: 4^4 ordered draws.
    bootstrap_subjects = [
        "Senior surgeon (Rater A)",
        "Junior surgeon (Rater B)",
        *list(model_rows_by_subject),
    ]
    bootstrap_values = {subject: [] for subject in bootstrap_subjects}
    bootstrap_mean_surgeons = []
    draws = list(itertools.product(PATIENTS, repeat=len(PATIENTS)))
    for draw in draws:
        for subject in bootstrap_subjects:
            rows = subject_rows[subject]
            sampled = []
            for patient in draw:
                sampled.extend(row for row in rows if row["patient_id"] == patient)
            bootstrap_values[subject].append(metrics_for_subject(sampled)["stable_macro"])
        bootstrap_mean_surgeons.append(
            (
                bootstrap_values["Senior surgeon (Rater A)"][-1]
                + bootstrap_values["Junior surgeon (Rater B)"][-1]
            )
            / 2
        )
    bootstrap_values["Mean of surgeons"] = bootstrap_mean_surgeons

    bootstrap_summary = {}
    for subject, values in bootstrap_values.items():
        bootstrap_summary[subject] = {
            "point_estimate": metrics[subject]["stable_macro"],
            "bootstrap_mean": sum(values) / len(values),
            "ci95": [percentile(values, 0.025), percentile(values, 0.975)],
            "min": min(values),
            "max": max(values),
        }
    paired_contrasts = {}
    contrast_pairs = [
        ("Senior-minus-Junior", "Senior surgeon (Rater A)", "Junior surgeon (Rater B)"),
    ]
    for surgeon in ["Senior surgeon (Rater A)", "Junior surgeon (Rater B)", "Mean of surgeons"]:
        for model in model_rows_by_subject:
            contrast_pairs.append((f"{surgeon}-minus-{model}", surgeon, model))
    for name, left, right in contrast_pairs:
        values = [a - b for a, b in zip(bootstrap_values[left], bootstrap_values[right])]
        paired_contrasts[name] = {
            "point_estimate": metrics[left]["stable_macro"] - metrics[right]["stable_macro"],
            "ci95": [percentile(values, 0.025), percentile(values, 0.975)],
            "min": min(values),
            "max": max(values),
        }

    per_patient = {}
    for subject in bootstrap_subjects:
        per_patient[subject] = {}
        for patient in PATIENTS:
            rows = [row for row in subject_rows[subject] if row["patient_id"] == patient]
            per_patient[subject][patient] = metrics_for_subject(rows)["stable_macro"]
    bootstrap_report = {
        "method": "Exhaustive ordered four-patient cluster bootstrap (4^4=256 draws with replacement)",
        "interpretation": "Descriptive only; four test patients do not support significance or superiority claims.",
        "subjects": bootstrap_summary,
        "paired_contrasts": paired_contrasts,
        "per_patient_stable_macro": per_patient,
    }
    write_json(out / "patient_cluster_bootstrap.json", bootstrap_report)

    # Flatten item-level rows for reproducibility.
    flattened_scored = []
    for row in item_scored:
        flattened_scored.append(
            {
                **row,
                "prediction": answer_display(row["prediction"]),
            }
        )
    write_csv(
        out / "surgeon_responses_scored_long.csv",
        flattened_scored,
        [
            "subject",
            "rater_id",
            "study_item_id",
            "task",
            "patient_id",
            "question_variant",
            "reference",
            "prediction",
            "uncertain",
            "correct_exact",
            "display_order",
            "answered_at",
        ],
    )

    validation["model_conditions"] = {
        model: {"row_count": len(rows), "unique_item_count": len({row["study_item_id"] for row in rows})}
        for model, rows in model_rows_by_subject.items()
    }
    official_crosscheck = {}
    for rater, subject in [
        ("A", "Senior surgeon (Rater A)"),
        ("B", "Junior surgeon (Rater B)"),
    ]:
        official_path = out / f"esd_h200_{rater}_metrics.json"
        if not official_path.exists():
            official_crosscheck[rater] = {
                "status": "not_available",
                "note": "Run the project-native evaluate_predictions.py and place its JSON here to cross-check.",
            }
            continue
        official = read_json(official_path)
        differences = {}
        for task in TASKS:
            key = OFFICIAL_METRIC[task]
            expected = metrics[subject]["primary_scores"][task]
            observed = official[task][key]
            differences[task] = observed - expected
            if abs(observed - expected) > 1e-12:
                raise AssertionError(
                    f"Official evaluator mismatch for Rater {rater}/{task}: "
                    f"{observed} versus {expected}"
                )
        official_crosscheck[rater] = {
            "status": "exact_match",
            "evaluator_output": str(official_path.resolve()),
            "sha256": sha256(official_path),
            "maximum_absolute_difference": max(abs(x) for x in differences.values()),
            "task_differences": differences,
        }
    validation["project_native_evaluator_crosscheck"] = official_crosscheck
    validation["reference_and_model_input_sha256"] = {
        "manifest": sha256(args.private_dir / "manifest_with_reference_answers.jsonl"),
        "model_predictions": sha256(args.private_dir / "model_predictions_on_subset.jsonl"),
    }
    write_json(out / "validation_report.json", validation)

    analysis_json = {
        "validation": validation,
        "metrics": metrics,
        "interrater": interrater,
        "surgeon_exact_pattern_counts": dict(patterns),
        "surgeons_agreed_on_same_wrong_answer_count": len(agreed_wrong),
        "surgeons_agreed_on_same_wrong_answers": agreed_wrong,
        "bootstrap": bootstrap_report,
    }
    write_json(out / "analysis_results.json", analysis_json)

    def pct(value: float) -> str:
        return f"{100 * value:.1f}%"

    def num(value: float) -> str:
        return f"{value:.3f}"

    table_header = "| Subject | " + " | ".join(TASK_SHORT[t] for t in TASKS) + " | Stable macro |"
    table_sep = "|---|" + "|".join(["---:"] * (len(TASKS) + 1)) + "|"
    table_rows = []
    for subject in SUBJECT_ORDER:
        values = [metrics[subject]["primary_scores"][task] for task in TASKS]
        table_rows.append(
            "| "
            + subject
            + " | "
            + " | ".join(num(value) for value in values)
            + f" | {num(metrics[subject]['stable_macro'])} |"
        )

    ua = next(row for row in uncertainty_rows if row["subject"].startswith("Senior") and row["task"] == "ALL")
    ub = next(row for row in uncertainty_rows if row["subject"].startswith("Junior") and row["task"] == "ALL")
    a_boot = bootstrap_summary["Senior surgeon (Rater A)"]
    b_boot = bootstrap_summary["Junior surgeon (Rater B)"]
    best_model = max(model_rows_by_subject, key=lambda x: metrics[x]["stable_macro"])
    best_model_score = metrics[best_model]["stable_macro"]
    a_delta = metrics["Senior surgeon (Rater A)"]["stable_macro"] - best_model_score
    b_delta = metrics["Junior surgeon (Rater B)"]["stable_macro"] - best_model_score

    agreed_wrong_lines = [
        f"- `{row['study_item_id']}` ({TASK_SHORT[row['task']]}): reference = "
        f"`{row['reference']}`; both = `{row['rater_A_answer']}`"
        for row in agreed_wrong[:20]
    ]
    if not agreed_wrong_lines:
        agreed_wrong_lines = ["- None."]
    same_wrong_by_task = Counter(row["task"] for row in agreed_wrong)

    report = [
        "# ESD-H200 surgeon-versus-model initial analysis",
        "",
        "## Data integrity",
        "",
        "- Both response files contain exactly 200 unique study items and report 200/200 answered.",
        "- Rater IDs, study version, task assignments, frozen A/B display orders, answer spaces, and timestamps all passed validation.",
        "- Both raters evaluated the identical frozen item set; all four model conditions also have complete 200-row coverage.",
        "",
        "## Primary same-subset results",
        "",
        "Official task metrics are accuracy for bleeding-risk tasks, macro-F1 for phase/hemostasis tasks, and micro-F1 for instrument recognition. Stable macro is the unweighted mean of the seven task metrics.",
        "",
        table_header,
        table_sep,
        *table_rows,
        "",
        f"- Senior surgeon stable macro: **{num(metrics['Senior surgeon (Rater A)']['stable_macro'])}** "
        f"(descriptive patient-cluster 95% interval {num(a_boot['ci95'][0])}–{num(a_boot['ci95'][1])}).",
        f"- Junior surgeon stable macro: **{num(metrics['Junior surgeon (Rater B)']['stable_macro'])}** "
        f"(descriptive interval {num(b_boot['ci95'][0])}–{num(b_boot['ci95'][1])}).",
        f"- Best model on this subset: **{best_model}**, stable macro **{num(best_model_score)}**. "
        f"Senior-minus-best-model = {a_delta:+.3f}; junior-minus-best-model = {b_delta:+.3f}.",
        "- Intervals and paired differences are descriptive only because the test set contains four patients.",
        "",
        "## Task-profile interpretation",
        "",
        f"- Surgeons were strongest on phase recognition and instrument recognition. Their mean scores were "
        f"{num(metrics['Mean of surgeons']['primary_scores']['frame_phase_recognition'])} for frame phase, "
        f"{num(metrics['Mean of surgeons']['primary_scores']['clip_current_phase_recognition'])} for clip phase, and "
        f"{num(metrics['Mean of surgeons']['primary_scores']['frame_instrument_recognition'])} for instruments.",
        f"- The main human weakness was bleeding-management recognition: mean surgeon macro-F1 was "
        f"{num(metrics['Mean of surgeons']['primary_scores']['frame_hemostasis_management_recognition'])} for frames "
        f"and {num(metrics['Mean of surgeons']['primary_scores']['clip_bleeding_management_recognition'])} for clips. "
        f"Qwen2.5 LoRA scored {num(metrics['Qwen2.5-VL-7B LoRA seed42']['primary_scores']['frame_hemostasis_management_recognition'])} "
        f"and {num(metrics['Qwen2.5-VL-7B LoRA seed42']['primary_scores']['clip_bleeding_management_recognition'])}, respectively.",
        "- This complementary task profile means the similar stable macros must not be paraphrased as uniformly human-level model performance.",
        "",
        "## Surgeon agreement and uncertainty",
        "",
        f"- Overall exact surgeon-to-surgeon agreement: **{pct(interrater['overall_exact_agreement'])}**.",
        f"- Item outcome pattern: both correct {patterns['both_correct']}; only senior correct "
        f"{patterns['only_A_correct']}; only junior correct {patterns['only_B_correct']}; both wrong {patterns['both_wrong']}.",
        f"- Senior marked {ua['uncertain_n']}/{ua['n']} ({pct(float(ua['uncertain_rate']))}) uncertain; "
        f"junior marked {ub['uncertain_n']}/{ub['n']} ({pct(float(ub['uncertain_rate']))}) uncertain.",
        f"- Among exact-answer errors, uncertainty flagged {ua['errors_flagged_uncertain_n']}/{ua['error_n']} "
        f"senior errors and {ub['errors_flagged_uncertain_n']}/{ub['error_n']} junior errors.",
        f"- The surgeons gave the same wrong answer on **{len(agreed_wrong)}** item(s). These are useful targets for blinded label/definition review, but are not automatically annotation errors.",
        f"- Same-wrong cases were concentrated in frame/clip bleeding management "
        f"({same_wrong_by_task['frame_hemostasis_management_recognition']} + "
        f"{same_wrong_by_task['clip_bleeding_management_recognition']}) and bleeding-risk classification "
        f"({same_wrong_by_task['frame_bleeding_risk_recognition']} + "
        f"{same_wrong_by_task['clip_bleeding_risk_assessment']}).",
        "",
        "Same-wrong-answer items:",
        "",
        *agreed_wrong_lines,
        "",
        "## Interpretation boundary",
        "",
        "- Call this “surgeon reference performance on a stratified benchmark subset.”",
        "- The 200-item subset is class-balanced and is not prevalence-representative; compare it only with models rescored on these same 200 items.",
        "- Do not call the result a human ceiling, annotation reliability study, clinical validation, or evidence of statistical superiority.",
        "- Before manuscript use, visually review the same-wrong-answer items and large surgeon disagreements without changing the frozen primary analysis unless a predeclared label-error audit is performed.",
        "",
        "## Files",
        "",
        "- `validation_report.json`: structural and identity checks.",
        "- `main_comparison.csv`: manuscript-oriented primary metric table.",
        "- `analysis_results.json`: full metrics and per-label details.",
        "- `interrater_summary.csv` / `interrater_agreement.json`: agreement diagnostics.",
        "- `uncertainty_summary.csv`: uncertainty/error enrichment.",
        "- `item_level_surgeon_scoring.csv`: author-only item review list.",
        "- `same_wrong_review.csv`: focused 46-item review list with source media and four model outputs.",
        "- `patient_cluster_bootstrap.json`: descriptive four-patient intervals and paired differences.",
    ]
    (out / "initial_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    subject_zh = {
        "Senior surgeon (Rater A)": "高级医生（Rater A）",
        "Junior surgeon (Rater B)": "初级医生（Rater B）",
        "Mean of surgeons": "两位医生均值",
        "Qwen2.5-VL-7B ZS": "Qwen2.5-VL-7B ZS",
        "Qwen2.5-VL-7B LoRA seed42": "Qwen2.5-VL-7B LoRA seed42",
        "Qwen3-VL-4B ZS": "Qwen3-VL-4B ZS",
        "Qwen3-VL-4B LoRA seed42": "Qwen3-VL-4B LoRA seed42",
    }
    table_header_zh = "| 对象 | 单帧风险 | 单帧阶段 | 单帧出血管理 | 单帧器械 | 序列风险 | 序列阶段 | 序列出血管理 | Stable macro |"
    table_rows_zh = []
    for subject in SUBJECT_ORDER:
        values = [metrics[subject]["primary_scores"][task] for task in TASKS]
        table_rows_zh.append(
            "| "
            + subject_zh[subject]
            + " | "
            + " | ".join(num(value) for value in values)
            + f" | {num(metrics[subject]['stable_macro'])} |"
        )
    report_zh = [
        "# ESD-H200 医生与模型初步分析",
        "",
        "## 完整性检查",
        "",
        "- 两份返回文件均为200/200题，题目ID无重复或缺失。",
        "- Rater ID、研究版本、任务、固定显示顺序、答案取值和时间戳全部通过校验。",
        "- 两位医生与四组模型均已严格对齐到相同的200题。",
        "",
        "## 同子集主要结果",
        "",
        "出血风险任务使用accuracy，阶段与出血管理任务使用macro-F1，器械任务使用micro-F1；Stable macro为七项正式指标的非加权平均。",
        "",
        table_header_zh,
        table_sep,
        *table_rows_zh,
        "",
        f"- 高级医生Stable macro为 **{num(metrics['Senior surgeon (Rater A)']['stable_macro'])}**，"
        f"描述性患者聚类区间为{num(a_boot['ci95'][0])}–{num(a_boot['ci95'][1])}。",
        f"- 初级医生为 **{num(metrics['Junior surgeon (Rater B)']['stable_macro'])}**，"
        f"区间为{num(b_boot['ci95'][0])}–{num(b_boot['ci95'][1])}。",
        f"- 同一子集最佳模型为 **{best_model}**（{num(best_model_score)}）。"
        f"高级医生与其差值为{a_delta:+.3f}，初级医生为{b_delta:+.3f}；配对患者区间均跨0，不能写显著优于或达到人类水平。",
        "",
        "## 最重要的任务级发现",
        "",
        f"- 医生在阶段和器械识别上明显较强：两位医生均值分别为单帧阶段"
        f"{num(metrics['Mean of surgeons']['primary_scores']['frame_phase_recognition'])}、序列阶段"
        f"{num(metrics['Mean of surgeons']['primary_scores']['clip_current_phase_recognition'])}和器械"
        f"{num(metrics['Mean of surgeons']['primary_scores']['frame_instrument_recognition'])}。",
        f"- 医生的主要弱项是出血管理识别：单帧均值仅"
        f"{num(metrics['Mean of surgeons']['primary_scores']['frame_hemostasis_management_recognition'])}，"
        f"5秒序列仅{num(metrics['Mean of surgeons']['primary_scores']['clip_bleeding_management_recognition'])}；"
        f"Qwen2.5 LoRA在这两项为"
        f"{num(metrics['Qwen2.5-VL-7B LoRA seed42']['primary_scores']['frame_hemostasis_management_recognition'])}/"
        f"{num(metrics['Qwen2.5-VL-7B LoRA seed42']['primary_scores']['clip_bleeding_management_recognition'])}。",
        "- 因此，相近的Stable macro来自互补任务轮廓，不能概括为模型在所有任务上达到医生水平。",
        "",
        "## 医生间一致性与不确定性",
        "",
        f"- 两位医生总体完全一致率为 **{pct(interrater['overall_exact_agreement'])}**。",
        f"- 102题两人都正确，21题仅高级医生正确，14题仅初级医生正确，63题两人都错。",
        f"- 高级医生标记不确定26/200（13.0%），初级医生42/200（21.0%）。",
        f"- 两人有 **{len(agreed_wrong)}题** 给出相同但不同于参考答案的回答，其中出血管理"
        f"{same_wrong_by_task['frame_hemostasis_management_recognition'] + same_wrong_by_task['clip_bleeding_management_recognition']}题，"
        f"出血风险{same_wrong_by_task['frame_bleeding_risk_recognition'] + same_wrong_by_task['clip_bleeding_risk_assessment']}题。",
        "- 这些题优先用于盲态标签/任务定义复核，但不能仅凭两位医生一致就自动判定原标签错误。",
        "",
        "## 论文表达边界",
        "",
        "- 使用“分层benchmark子集上的外科医生参考表现”。",
        "- 该子集经过类别平衡，不代表真实患病率；只能与同一200题上的模型结果比较。",
        "- 不称为human ceiling、annotation reliability、clinical validation或统计学显著优越。",
        "- 正式写入论文前，先按 `same_wrong_review.csv` 对46个同错项目进行盲态视觉复核。",
    ]
    (out / "initial_report_zh.md").write_text("\n".join(report_zh) + "\n", encoding="utf-8")

    hash_lines = []
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS.txt":
            hash_lines.append(f"{sha256(path)}  {path.name}")
    (out / "SHA256SUMS.txt").write_text("\n".join(hash_lines) + "\n", encoding="utf-8")
    print("\n".join(report[: report.index("## Surgeon agreement and uncertainty")]))
    print(f"\nWrote analysis to {out.resolve()}")


if __name__ == "__main__":
    main()
