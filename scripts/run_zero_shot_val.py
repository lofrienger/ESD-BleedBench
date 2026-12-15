#!/usr/bin/env python3
"""Run zero-shot validation inference for ESD ms-swift JSONL tasks."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


POINT_TASK = "frame_bleeding_source_point_localization"


@dataclass
class TaskSpec:
    name: str
    input_path: Path
    prediction_path: Path
    metrics_json_path: Path
    metrics_md_path: Path
    rows: int


def parse_args() -> argparse.Namespace:
    root_default = os.environ.get("SERVER_BENCHMARK_ROOT", ".")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", default=root_default)
    parser.add_argument("--model", required=True, help="Local base model path or model id.")
    parser.add_argument(
        "--adapter",
        action="append",
        default=None,
        help="Optional LoRA/PEFT adapter checkpoint path. Repeatable.",
    )
    parser.add_argument("--eval-dir", default="swift_jsonl/eval/test")
    parser.add_argument("--output-root", default="outputs/zero_shot/qwen25vl7b/test")
    parser.add_argument("--split-name", default="test")
    parser.add_argument("--include-open", action="store_true")
    parser.add_argument(
        "--include-raw-point",
        action="store_true",
        help="Include raw point JSONL even when normalized point JSONL exists.",
    )
    parser.add_argument("--task", action="append", help="Run only selected task/file stem. Repeatable.")
    parser.add_argument("--limit-per-task", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--max-length",
        type=int,
        default=0,
        help="Override template max_length / engine max_model_len (0 = model default).",
    )
    parser.add_argument(
        "--truncation-strategy",
        default=None,
        choices=["raise", "left", "right", "split"],
        help="Override template truncation when inputs exceed max_length.",
    )
    parser.add_argument("--torch-dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--max-batch-size", type=int, default=1)
    parser.add_argument("--write-batch-size", type=int, default=20)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--require-cuda-visible-devices",
        default=None,
        help="Fail unless CUDA_VISIBLE_DEVICES exactly matches this value.",
    )
    return parser.parse_args()


def read_jsonl(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]], *, append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def count_jsonl(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def assistant_answer(row: dict[str, Any]) -> str:
    for message in reversed(row.get("messages", [])):
        if message.get("role") == "assistant":
            return str(message.get("content", ""))
    return ""


def user_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    messages = [
        {"role": message["role"], "content": str(message.get("content", ""))}
        for message in row.get("messages", [])
        if message.get("role") != "assistant"
    ]
    if not messages:
        raise ValueError(f"Row has no non-assistant messages: {row.get('sample_id')}")
    return messages


def resolve_images(root: Path, row: dict[str, Any]) -> list[str]:
    images = []
    for image in row.get("images") or []:
        path = Path(image)
        images.append(str(path if path.is_absolute() else root / path))
    return images


def task_name_from_path(path: Path) -> str:
    name = path.name
    return name[:-len(".jsonl")]


def select_eval_files(eval_dir: Path, *, include_open: bool, include_raw_point: bool) -> list[Path]:
    files = sorted(eval_dir.glob("*.jsonl"))
    has_normalized_point = (eval_dir / f"{POINT_TASK}.normalized.jsonl").exists()
    selected: list[Path] = []
    for path in files:
        stem = task_name_from_path(path)
        if not include_open and stem.endswith("__open"):
            continue
        if (
            not include_raw_point
            and has_normalized_point
            and path.name == f"{POINT_TASK}.jsonl"
        ):
            continue
        selected.append(path)
    return selected


def build_task_specs(root: Path, args: argparse.Namespace) -> list[TaskSpec]:
    eval_dir = root / args.eval_dir
    output_root = root / args.output_root
    selected_tasks = set(args.task or [])
    specs: list[TaskSpec] = []
    for input_path in select_eval_files(
        eval_dir,
        include_open=args.include_open,
        include_raw_point=args.include_raw_point,
    ):
        task_name = task_name_from_path(input_path)
        if selected_tasks and task_name not in selected_tasks and input_path.stem not in selected_tasks:
            continue
        rows = count_jsonl(input_path)
        if args.limit_per_task:
            rows = min(rows, args.limit_per_task)
        specs.append(
            TaskSpec(
                name=task_name,
                input_path=input_path,
                prediction_path=output_root / "predictions" / f"{task_name}.predictions.jsonl",
                metrics_json_path=output_root / "metrics" / f"{task_name}.metrics.json",
                metrics_md_path=output_root / "metrics" / f"{task_name}.metrics.md",
                rows=rows,
            )
        )
    if selected_tasks and not specs:
        raise ValueError(f"No selected tasks matched: {sorted(selected_tasks)}")
    return specs


def completed_sample_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    for row in read_jsonl(path):
        sample_id = row.get("sample_id")
        if isinstance(sample_id, str):
            ids.add(sample_id)
    return ids


def load_metric_helpers(root: Path):
    scripts_dir = root / "scripts"
    sys.path.insert(0, str(scripts_dir))
    from evaluate_predictions import PRIMARY_METRIC, metric_for_task, write_markdown

    return PRIMARY_METRIC, metric_for_task, write_markdown


def evaluate_task(root: Path, spec: TaskSpec) -> dict[str, Any]:
    _, metric_for_task, write_markdown = load_metric_helpers(root)
    rows = read_jsonl(spec.prediction_path)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_task.setdefault(str(row.get("task", "unknown")), []).append(row)
    metrics = {task: metric_for_task(task, task_rows) for task, task_rows in by_task.items()}
    spec.metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
    spec.metrics_json_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_markdown(spec.metrics_md_path, metrics)
    return metrics


def primary_metric(root: Path, metrics: dict[str, Any]) -> tuple[str, float | int | None]:
    if not metrics:
        return "none", None
    primary_metrics, _, _ = load_metric_helpers(root)
    if len(metrics) != 1:
        raise ValueError(f"Expected one task in metrics, found: {sorted(metrics)}")
    task, task_metrics = next(iter(metrics.items()))
    if task not in primary_metrics:
        raise KeyError(f"No locked primary metric for task: {task}")
    key = primary_metrics[task]
    if key not in task_metrics:
        raise KeyError(f"Metric {key} missing for {task}: {sorted(task_metrics)}")
    return key, task_metrics[key]


def write_task_manifest(root: Path, args: argparse.Namespace, specs: list[TaskSpec]) -> None:
    output_root = root / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark_root": str(root),
        "eval_dir": str(root / args.eval_dir),
        "output_root": str(output_root),
        "include_open": args.include_open,
        "include_raw_point": args.include_raw_point,
        "limit_per_task": args.limit_per_task,
        "tasks": [
            {
                "name": spec.name,
                "input": str(spec.input_path),
                "rows": spec.rows,
                "predictions": str(spec.prediction_path),
                "metrics_json": str(spec.metrics_json_path),
            }
            for spec in specs
        ],
    }
    (output_root / "task_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_summary(root: Path, args: argparse.Namespace, summaries: list[dict[str, Any]]) -> None:
    output_root = root / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    summary_json = output_root / "summary.json"
    summary_md = output_root / "summary.md"
    summary_json.write_text(
        json.dumps({"tasks": summaries}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Zero-Shot Validation Summary",
        "",
        f"- Model: `{args.model}`",
        f"- Split: `{args.split_name}`",
        f"- CUDA_VISIBLE_DEVICES: `{os.environ.get('CUDA_VISIBLE_DEVICES', '')}`",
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
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.require_cuda_visible_devices is not None:
        actual = os.environ.get("CUDA_VISIBLE_DEVICES")
        if actual != args.require_cuda_visible_devices:
            raise RuntimeError(
                f"CUDA_VISIBLE_DEVICES={actual!r}, expected {args.require_cuda_visible_devices!r}"
            )

    root = Path(args.benchmark_root).expanduser().resolve()
    specs = build_task_specs(root, args)
    write_task_manifest(root, args, specs)
    print(f"Selected {len(specs)} task file(s):")
    for spec in specs:
        print(f"- {spec.name}: {spec.rows} rows")
    if args.dry_run:
        return

    if "internvl" in args.model.lower():
        from internvl_transformers_compat import apply as apply_internvl_compat

        apply_internvl_compat()

    import torch
    from swift.infer_engine import RequestConfig, TransformersEngine
    from swift.utils import seed_everything

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.torch_dtype]

    seed_everything(42)
    t0 = time.time()
    engine = TransformersEngine(
        args.model,
        adapters=args.adapter,
        torch_dtype=dtype,
        max_batch_size=args.max_batch_size,
    )
    if args.max_length > 0:
        engine.template.max_length = args.max_length
        engine.max_model_len = args.max_length
    if args.truncation_strategy is not None:
        engine.template.truncation_strategy = args.truncation_strategy
    load_seconds = time.time() - t0
    request_config = RequestConfig(
        max_tokens=args.max_new_tokens,
        temperature=0,
        repetition_penalty=1,
    )

    summaries: list[dict[str, Any]] = []
    for spec in specs:
        if args.overwrite and spec.prediction_path.exists():
            spec.prediction_path.unlink()
        done_ids = completed_sample_ids(spec.prediction_path)
        rows = read_jsonl(spec.input_path, args.limit_per_task)
        rows_to_run = [
            row for row in rows
            if not isinstance(row.get("sample_id"), str) or row["sample_id"] not in done_ids
        ]
        print(
            f"Running {spec.name}: total={len(rows)} already_done={len(done_ids)} "
            f"remaining={len(rows_to_run)}",
            flush=True,
        )

        infer_times: list[float] = []
        batch_outputs: list[dict[str, Any]] = []
        for start in range(0, len(rows_to_run), args.max_batch_size):
            batch = rows_to_run[start:start + args.max_batch_size]
            requests = [
                {"messages": user_messages(row), "images": resolve_images(root, row)}
                for row in batch
            ]
            t1 = time.time()
            responses = engine.infer(requests, request_config=request_config)
            batch_seconds = time.time() - t1
            per_sample_seconds = batch_seconds / max(len(batch), 1)
            for row, response in zip(batch, responses):
                prediction = response.choices[0].message.content
                infer_times.append(per_sample_seconds)
                batch_outputs.append(
                    {
                        **row,
                        "gold": assistant_answer(row),
                        "prediction": prediction,
                        "model": args.model,
                        "adapter": args.adapter,
                        "load_seconds": load_seconds,
                        "infer_seconds": per_sample_seconds,
                    }
                )
            if len(batch_outputs) >= args.write_batch_size:
                write_jsonl(spec.prediction_path, batch_outputs, append=True)
                batch_outputs = []
            completed = min(start + len(batch), len(rows_to_run))
            if completed == len(rows_to_run) or completed % max(args.write_batch_size, 1) == 0:
                print(f"{spec.name}: {completed}/{len(rows_to_run)} remaining rows done", flush=True)
        if batch_outputs:
            write_jsonl(spec.prediction_path, batch_outputs, append=True)

        metrics = evaluate_task(root, spec)
        metric_name, metric_value = primary_metric(root, metrics)
        all_predictions = read_jsonl(spec.prediction_path)
        avg_infer = (
            sum(float(row.get("infer_seconds", 0.0)) for row in all_predictions) / len(all_predictions)
            if all_predictions
            else None
        )
        summaries.append(
            {
                "task": spec.name,
                "rows": len(all_predictions),
                "status": "completed",
                "predictions": str(spec.prediction_path),
                "metrics_json": str(spec.metrics_json_path),
                "metrics_md": str(spec.metrics_md_path),
                "primary_metric_name": metric_name,
                "primary_metric_value": metric_value,
                "avg_infer_seconds": avg_infer,
            }
        )
        write_summary(root, args, summaries)
        print(f"Completed {spec.name}: {metric_name}={metric_value}", flush=True)

    write_summary(root, args, summaries)


if __name__ == "__main__":
    main()
