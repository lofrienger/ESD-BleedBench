#!/usr/bin/env python3
"""Apply stable 5-way question diversification to training JSONL files only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", default="/mnt/data1/wa/esd_bleed/ESD_MLLM")
    parser.add_argument(
        "--dataset-dir",
        action="append",
        default=["swift_jsonl", "swift_jsonl_full"],
        help="Dataset export directory under benchmark root. Repeatable.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def set_user_question(row: dict[str, Any], question: str) -> None:
    image_prefix = "\n".join("<image>" for _ in row.get("images", []))
    content = f"{image_prefix}\n{question}" if image_prefix else question
    for message in row.get("messages", []):
        if message.get("role") == "user":
            message["content"] = content
            return
    row.setdefault("messages", []).insert(0, {"role": "user", "content": content})


def should_skip(row: dict[str, Any]) -> bool:
    prompt_variant = str(row.get("prompt_variant", "")).lower()
    sample_id = str(row.get("sample_id", ""))
    return prompt_variant == "open" or "|open|" in sample_id


def diversify_file(path: Path, *, dry_run: bool) -> tuple[int, int]:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from prompt_templates import (
        TRAIN_DIVERSIFIED_PROMPT_VARIANT,
        diversified_train_question,
    )

    rows = read_jsonl(path)
    changed = 0
    for row in rows:
        if should_skip(row):
            continue
        coordinate_space = str(row.get("coordinate_space", ""))
        question, question_variant = diversified_train_question(
            task=str(row["task"]),
            sample_id=str(row["sample_id"]),
            target_label=str(row.get("target_label") or ""),
            horizon=row.get("horizon_sec") or 5,
            coordinate_space=coordinate_space,
        )
        before = row.get("messages", [{}])[0].get("content") if row.get("messages") else None
        set_user_question(row, question)
        row["prompt_variant"] = TRAIN_DIVERSIFIED_PROMPT_VARIANT
        row["question_variant"] = question_variant
        after = row.get("messages", [{}])[0].get("content") if row.get("messages") else None
        if before != after:
            changed += 1
    if changed and not dry_run:
        write_jsonl(path, rows)
    return len(rows), changed


def main() -> None:
    args = parse_args()
    root = Path(args.benchmark_root)
    total_rows = 0
    total_changed = 0
    for dataset_dir in args.dataset_dir:
        export_dir = root / dataset_dir
        for name in ("train_mixed.jsonl", "train_mixed.point_normalized.jsonl"):
            path = export_dir / name
            if not path.exists():
                continue
            rows, changed = diversify_file(path, dry_run=args.dry_run)
            print(f"{path}: changed {changed}/{rows}")
            total_rows += rows
            total_changed += changed
    print(f"total changed {total_changed}/{total_rows} rows")


if __name__ == "__main__":
    main()
