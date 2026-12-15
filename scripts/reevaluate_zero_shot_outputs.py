#!/usr/bin/env python3
"""Recompute saved zero-shot metrics without rerunning model inference."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", default="/mnt/data1/wa/esd_bleed/ESD_MLLM")
    parser.add_argument("--run-dir", action="append", default=[])
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def primary_metric(metrics: dict[str, Any]) -> tuple[str, float | int | None]:
    if not metrics:
        return "none", None
    task_metrics = next(iter(metrics.values()))
    for key in (
        "accuracy",
        "macro_f1",
        "micro_f1",
        "exact_second_accuracy",
        "patient_macro_pck50",
        "balanced_accuracy",
    ):
        if key in task_metrics:
            return key, task_metrics[key]
    for key, value in task_metrics.items():
        if isinstance(value, (int, float)):
            return key, value
    return "none", None


def write_summary(run_dir: Path, summaries: list[dict[str, Any]]) -> None:
    (run_dir / "summary.json").write_text(
        json.dumps({"tasks": summaries}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    model = ""
    for item in summaries:
        pred_path = Path(item["predictions"])
        rows = read_jsonl(pred_path)
        if rows:
            model = str(rows[0].get("model", ""))
            break
    lines = [
        "# Zero-Shot Validation Summary",
        "",
        f"- Model: `{model}`",
        f"- CUDA_VISIBLE_DEVICES: `{os.environ.get('CUDA_VISIBLE_DEVICES', '')}`",
        "- Note: metrics recomputed from saved predictions after parser updates.",
        "",
        "| Task | Rows | Status | Primary metric | Value | Avg infer seconds |",
        "|---|---:|---|---|---:|---:|",
    ]
    for item in summaries:
        value = item.get("primary_metric_value")
        value_text = "" if value is None else f"{value:.6f}" if isinstance(value, float) else str(value)
        avg_time = item.get("avg_infer_seconds")
        avg_text = "" if avg_time is None else f"{avg_time:.3f}"
        lines.append(
            f"| `{item['task']}` | {item['rows']} | {item['status']} | "
            f"{item.get('primary_metric_name', '')} | {value_text} | {avg_text} |"
        )
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = Path(args.benchmark_root)
    sys.path.insert(0, str(root / "scripts"))
    from evaluate_predictions import metric_for_task, write_markdown

    run_dirs = [root / path for path in args.run_dir]
    if not run_dirs:
        run_dirs = sorted((root / "outputs/zero_shot").glob("*/val"))
    for run_dir in run_dirs:
        summaries = []
        for pred_path in sorted((run_dir / "predictions").glob("*.predictions.jsonl")):
            rows = read_jsonl(pred_path)
            by_task: dict[str, list[dict[str, Any]]] = {}
            for row in rows:
                by_task.setdefault(str(row.get("task", "unknown")), []).append(row)
            metrics = {task: metric_for_task(task, task_rows) for task, task_rows in by_task.items()}
            task_name = pred_path.name.removesuffix(".predictions.jsonl")
            metrics_json = run_dir / "metrics" / f"{task_name}.metrics.json"
            metrics_md = run_dir / "metrics" / f"{task_name}.metrics.md"
            metrics_json.parent.mkdir(parents=True, exist_ok=True)
            metrics_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            write_markdown(metrics_md, metrics)
            metric_name, metric_value = primary_metric(metrics)
            avg_infer = (
                sum(float(row.get("infer_seconds", 0.0)) for row in rows) / len(rows)
                if rows
                else None
            )
            summaries.append(
                {
                    "task": task_name,
                    "rows": len(rows),
                    "status": "completed",
                    "predictions": str(pred_path),
                    "metrics_json": str(metrics_json),
                    "metrics_md": str(metrics_md),
                    "primary_metric_name": metric_name,
                    "primary_metric_value": metric_value,
                    "avg_infer_seconds": avg_infer,
                }
            )
        write_summary(run_dir, summaries)
        print(f"Recomputed {len(summaries)} tasks in {run_dir}")


if __name__ == "__main__":
    main()
