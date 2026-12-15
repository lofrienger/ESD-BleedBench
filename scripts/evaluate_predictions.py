#!/usr/bin/env python3
"""Evaluate ESD MLLM predictions from JSONL files."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from esd_schema import (
    BLEEDING_RISK_LABELS,
    HEMOSTASIS_COARSE_LABELS,
    INSTRUMENT_LABELS,
    NO_HEMOSTASIS_ACTIVITY,
    PHASE_COARSE_LABELS,
    POINT_TASK,
    read_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="JSONL with gold answer and prediction.")
    parser.add_argument("--output-json", default="reports/eval_metrics.json")
    parser.add_argument("--output-md", default="reports/eval_metrics.md")
    return parser.parse_args()


def get_prediction(row: dict[str, Any]) -> str:
    for key in ("prediction", "response", "pred", "output"):
        value = row.get(key)
        if value is not None:
            return str(value)
    if row.get("messages"):
        for message in reversed(row["messages"]):
            if message.get("role") == "assistant":
                return str(message.get("content", ""))
    return ""


def get_gold(row: dict[str, Any]) -> str:
    for key in ("answer", "gold", "label", "target"):
        value = row.get(key)
        if value is not None:
            return str(value)
    if row.get("messages"):
        for message in reversed(row["messages"]):
            if message.get("role") == "assistant":
                return str(message.get("content", ""))
    return ""


def normalize_text(value: str) -> str:
    value = re.sub(r"\s+", " ", value.strip()).lower()
    return value.strip(" .,:;\"'")


BINARY_TASKS = {
    "bleeding_management_event_onset_prediction",
    "bleeding_risk_escalation_prediction",
    "instrument_appearance_prediction",
}

TASK_LABELS = {
    "frame_bleeding_risk_recognition": BLEEDING_RISK_LABELS,
    "clip_bleeding_risk_assessment": BLEEDING_RISK_LABELS,
    "frame_phase_recognition": PHASE_COARSE_LABELS,
    "clip_current_phase_recognition": PHASE_COARSE_LABELS,
    "phase_next_prediction": PHASE_COARSE_LABELS,
    "frame_hemostasis_management_recognition": HEMOSTASIS_COARSE_LABELS,
    "clip_bleeding_management_recognition": HEMOSTASIS_COARSE_LABELS
    + [NO_HEMOSTASIS_ACTIVITY],
}


# Locked paper protocol. The primary metric is selected by task rather than by
# dictionary order or a generic preference list.
PRIMARY_METRIC = {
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


def parse_yes_no(value: str) -> str | None:
    text = normalize_text(value)
    if re.match(r"^yes\b", text):
        return "Yes"
    if re.match(r"^no\b", text):
        return "No"
    return None


def extract_canonical_label(value: str, labels: list[str]) -> str | None:
    text = normalize_text(value)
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
    if set(labels) == set(BLEEDING_RISK_LABELS):
        if re.search(r"\bhigh\b", text) and not re.search(r"\blow\b|\bmoderate\b", text):
            return "High Bleeding Risk"
        if re.search(r"\blow\b", text) and not re.search(r"\bhigh\b|\bmoderate\b", text):
            return "Low Bleeding Risk"
    return None


def single_class_metrics(rows: list[dict[str, Any]], task: str = "") -> dict[str, Any]:
    if task in BINARY_TASKS:
        labels = ["No", "Yes"]
    elif task in TASK_LABELS:
        labels = list(TASK_LABELS[task])
    else:
        labels = sorted({get_gold(row).strip() for row in rows})
    tp = Counter()
    fp = Counter()
    fn = Counter()
    correct = 0
    parsed = 0
    for row in rows:
        gold = get_gold(row).strip()
        raw_pred = get_prediction(row).strip()
        if task in BINARY_TASKS:
            pred = parse_yes_no(raw_pred)
        elif task in TASK_LABELS:
            pred = extract_canonical_label(raw_pred, TASK_LABELS[task])
        else:
            pred = raw_pred
        if pred is not None:
            parsed += 1
        if pred is not None and normalize_text(gold) == normalize_text(pred):
            correct += 1
            tp[gold] += 1
        else:
            if pred is not None:
                fp[pred] += 1
            fn[gold] += 1

    per_label = {}
    recalls = []
    f1s = []
    for label in labels:
        recall = tp[label] / (tp[label] + fn[label]) if tp[label] + fn[label] else 0.0
        precision = tp[label] / (tp[label] + fp[label]) if tp[label] + fp[label] else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp[label] + fn[label],
        }
        recalls.append(recall)
        f1s.append(f1)

    return {
        "n": len(rows),
        "accuracy": correct / len(rows) if rows else 0.0,
        "balanced_accuracy": sum(recalls) / len(recalls) if recalls else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "parsed": parsed,
        "invalid": len(rows) - parsed,
        "per_label": per_label,
    }


def parse_multi_labels(value: str) -> set[str]:
    text = value.strip()
    if not text or normalize_text(text) in {"none", "no visible instrument", "no instrument"}:
        return set()
    labels = set()
    for label in INSTRUMENT_LABELS:
        if normalize_text(label) in normalize_text(text):
            labels.add(label)
    if labels:
        return labels
    return {part.strip() for part in re.split(r"[,;|]", text) if part.strip()}


def multi_label_prediction_is_valid(value: str) -> bool:
    text = value.strip()
    if not text or normalize_text(text) in {"none", "no visible instrument", "no instrument"}:
        return True
    parsed = parse_multi_labels(text)
    return bool(parsed) and parsed.issubset(set(INSTRUMENT_LABELS))


def multi_label_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = INSTRUMENT_LABELS
    tp = Counter()
    fp = Counter()
    fn = Counter()
    exact = 0
    parsed = 0
    for row in rows:
        gold = parse_multi_labels(get_gold(row))
        raw_pred = get_prediction(row)
        pred = parse_multi_labels(raw_pred)
        if multi_label_prediction_is_valid(raw_pred):
            parsed += 1
        else:
            pred = set()
        if gold == pred:
            exact += 1
        for label in labels:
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
    for label in labels:
        precision = tp[label] / (tp[label] + fp[label]) if tp[label] + fp[label] else 0.0
        recall = tp[label] / (tp[label] + fn[label]) if tp[label] + fn[label] else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp[label] + fn[label],
        }
        f1s.append(f1)

    return {
        "n": len(rows),
        "exact_match": exact / len(rows) if rows else 0.0,
        "micro_f1": micro_f1,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "parsed": parsed,
        "invalid": len(rows) - parsed,
        "per_label": per_label,
    }


def parse_second(value: str) -> int | None:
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
        return {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}[match.group(1)]
    match = re.search(
        r"\b(?:at|around|approximately|about|near)\s+(?:the\s+)?([1-5])(?:st|nd|rd|th)?(?:[-\s]second|\s+seconds?)\b",
        text,
    )
    if match:
        return int(match.group(1))
    return None


def temporal_grounding_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    exact = 0
    within_one = 0
    distances = []
    parsed = 0
    for row in rows:
        gold = parse_second(get_gold(row))
        pred = parse_second(get_prediction(row))
        if gold is None or pred is None:
            continue
        parsed += 1
        distance = abs(pred - gold)
        distances.append(distance)
        exact += distance == 0
        within_one += distance <= 1
    return {
        "n": len(rows),
        "parsed": parsed,
        "invalid": len(rows) - parsed,
        "exact_second_accuracy": exact / len(rows) if rows else 0.0,
        "within_1s_accuracy": within_one / len(rows) if rows else 0.0,
        "mae_seconds": sum(distances) / len(distances) if distances else None,
    }


STRICT_POINT_PATTERN = re.compile(
    r"^\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]\s*$"
)


def parse_point(value: str) -> tuple[float, float] | None:
    match = STRICT_POINT_PATTERN.fullmatch(value)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def point_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    distances = []
    parsed = 0
    by_patient: dict[str, list[float]] = defaultdict(list)
    total_by_patient: Counter[str] = Counter()

    for row in rows:
        patient_id = str(row.get("patient_id", "unknown"))
        total_by_patient[patient_id] += 1
        pred = parse_point(get_prediction(row))
        if pred is None:
            continue
        if "point_x_norm_1000" in row and "point_y_norm_1000" in row:
            gold = (float(row["point_x_norm_1000"]), float(row["point_y_norm_1000"]))
        elif "point_x_raw" in row and "point_y_raw" in row:
            gold = (float(row["point_x_raw"]), float(row["point_y_raw"]))
        else:
            parsed_gold = parse_point(get_gold(row))
            if parsed_gold is None:
                continue
            gold = parsed_gold
        parsed += 1
        dist = math.dist(pred, gold)
        distances.append(dist)
        by_patient[patient_id].append(dist)

    def sample_pck(threshold: float) -> float:
        return sum(distance <= threshold for distance in distances) / len(rows) if rows else 0.0

    def patient_macro_pck(threshold: float) -> float:
        values = [
            sum(distance <= threshold for distance in by_patient[patient_id]) / total
            for patient_id, total in sorted(total_by_patient.items())
            if total
        ]
        return sum(values) / len(values) if values else 0.0

    sorted_distances = sorted(distances)
    median_distance = (
        sorted_distances[len(sorted_distances) // 2]
        if len(sorted_distances) % 2 == 1
        else (
            sorted_distances[len(sorted_distances) // 2 - 1]
            + sorted_distances[len(sorted_distances) // 2]
        )
        / 2
        if sorted_distances
        else None
    )
    return {
        "n": len(rows),
        "parsed": parsed,
        "invalid": len(rows) - parsed,
        "mean_distance": sum(distances) / len(distances) if distances else None,
        "median_distance": median_distance,
        "sample_pck50": sample_pck(50),
        "sample_pck100": sample_pck(100),
        "sample_pck150": sample_pck(150),
        "patient_macro_pck50": patient_macro_pck(50),
        "patient_macro_pck100": patient_macro_pck(100),
        "patient_macro_pck150": patient_macro_pck(150),
        "coordinate_note": (
            "Uses normalized 0-1000 coordinates when present; otherwise uses raw coordinate fields."
        ),
    }


def metric_for_task(task: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if task == "frame_instrument_recognition":
        return multi_label_metrics(rows)
    if task == POINT_TASK:
        return point_metrics_with_pixels(rows)
    if "temporal_grounding" in task:
        return temporal_grounding_metrics(rows)
    return single_class_metrics(rows, task)


def write_markdown(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Evaluation Metrics", ""]
    for task, task_metrics in sorted(metrics.items()):
        lines.append(f"## {task}")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        for key, value in task_metrics.items():
            if key == "per_label":
                continue
            if isinstance(value, float):
                lines.append(f"| {key} | {value:.6f} |")
            else:
                lines.append(f"| {key} | {value} |")
        if task_metrics.get("per_label"):
            lines.append("")
            lines.append("| Label | Precision | Recall | F1 |")
            lines.append("|---|---:|---:|---:|")
            for label, values in sorted(task_metrics["per_label"].items()):
                lines.append(
                    f"| {label} | {values['precision']:.6f} | "
                    f"{values['recall']:.6f} | {values['f1']:.6f} |"
                )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = read_jsonl(Path(args.predictions))
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[row.get("task", "unknown")].append(row)
    metrics = {task: metric_for_task(task, task_rows) for task, task_rows in by_task.items()}
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_markdown(Path(args.output_md), metrics)
    print(f"Wrote metrics for {len(metrics)} task(s)")


def point_metrics_with_pixels(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = point_metrics(rows)
    for old_key, new_key in (("mean_distance", "mean_distance_norm"), ("median_distance", "median_distance_norm"), ("sample_pck50", "sample_pck50_norm"), ("sample_pck100", "sample_pck100_norm"), ("sample_pck150", "sample_pck150_norm"), ("patient_macro_pck50", "patient_macro_pck50_norm"), ("patient_macro_pck100", "patient_macro_pck100_norm"), ("patient_macro_pck150", "patient_macro_pck150_norm")):
        if old_key in metrics:
            metrics[new_key] = metrics.pop(old_key)
    distances_px: list[float] = []
    dx_norms: list[float] = []
    dy_norms: list[float] = []
    dx_pxs: list[float] = []
    dy_pxs: list[float] = []
    by_patient_px: dict[str, list[float]] = defaultdict(list)
    total_by_patient_px: Counter[str] = Counter()
    for row in rows:
        patient_id = str(row.get("patient_id", "unknown"))
        if "image_width" in row and "image_height" in row:
            total_by_patient_px[patient_id] += 1
        pred = parse_point(get_prediction(row))
        if pred is None or "image_width" not in row or "image_height" not in row:
            continue
        if "point_x_norm_1000" in row and "point_y_norm_1000" in row:
            gold = (float(row["point_x_norm_1000"]), float(row["point_y_norm_1000"]))
        else:
            gold = parse_point(get_gold(row))
            if gold is None:
                continue
        dx_norm = pred[0] - gold[0]
        dy_norm = pred[1] - gold[1]
        dx_px = dx_norm / 1000 * float(row["image_width"])
        dy_px = dy_norm / 1000 * float(row["image_height"])
        dist_px = math.hypot(dx_px, dy_px)
        dx_norms.append(dx_norm); dy_norms.append(dy_norm)
        dx_pxs.append(dx_px); dy_pxs.append(dy_px)
        distances_px.append(dist_px)
        by_patient_px[patient_id].append(dist_px)
    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None
    def median(values: list[float]) -> float | None:
        values = sorted(values)
        if not values:
            return None
        mid = len(values) // 2
        return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2
    def sample_pck(threshold: float) -> float:
        return sum(distance <= threshold for distance in distances_px) / len(rows) if rows else 0.0
    def patient_macro_pck(threshold: float) -> float:
        values = [
            sum(distance <= threshold for distance in by_patient_px[patient_id]) / total
            for patient_id, total in sorted(total_by_patient_px.items())
            if total
        ]
        return sum(values) / len(values) if values else 0.0
    metrics.update({
        "mean_distance_px": mean(distances_px),
        "median_distance_px": median(distances_px),
        "sample_pck50_px": sample_pck(50),
        "sample_pck100_px": sample_pck(100),
        "sample_pck150_px": sample_pck(150),
        "patient_macro_pck50_px": patient_macro_pck(50),
        "patient_macro_pck100_px": patient_macro_pck(100),
        "patient_macro_pck150_px": patient_macro_pck(150),
        "bias_dx_norm": mean(dx_norms),
        "bias_dy_norm": mean(dy_norms),
        "bias_dx_px": mean(dx_pxs),
        "bias_dy_px": mean(dy_pxs),
        "pixel_metric_rows": len(distances_px),
        "coordinate_note": "*_norm metrics use normalized 0-1000 coordinate units. *_px metrics convert normalized errors to image pixels using per-row image_width/image_height when available.",
    })
    return metrics


if __name__ == "__main__":
    main()
