#!/usr/bin/env python3
"""Normalize bleeding-source point labels to the official 0-1000 coordinate space."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


POINT_TASK = "frame_bleeding_source_point_localization"
TRAIN_DIVERSIFIED_PROMPT_VARIANT = "train_diversified_v1"


def parse_args() -> argparse.Namespace:
    root_default = os.environ.get("SERVER_BENCHMARK_ROOT", ".")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", default=root_default)
    parser.add_argument(
        "--image-root",
        default=None,
        help="Defaults to $SERVER_IMAGE_ROOT or [benchmark-root]/images.",
    )
    parser.add_argument(
        "--point-manifest",
        default="annotations/point_manifest.jsonl",
    )
    parser.add_argument(
        "--output-manifest",
        default="annotations/point_manifest_normalized.jsonl",
    )
    parser.add_argument(
        "--export-dir",
        action="append",
        default=["swift_jsonl"],
        help="ms-swift export directory to rewrite. Repeat for swift_jsonl_full.",
    )
    parser.add_argument(
        "--include-full",
        action="store_true",
        help="Also normalize swift_jsonl_full.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing normalized outputs.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Pass --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def resolve_image(path_value: str, benchmark_root: Path, image_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    root_relative = benchmark_root / path
    if root_relative.exists():
        return root_relative
    parts = path.parts
    if parts and parts[0] == "images":
        return image_root.joinpath(*parts[1:])
    return image_root / path


def format_coord(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:.4f}".rstrip("0").rstrip(".")


def format_point(x: float, y: float) -> str:
    return f"[{format_coord(x)}, {format_coord(y)}]"


def assistant_answer(row: dict[str, Any]) -> str | None:
    for message in reversed(row.get("messages", [])):
        if message.get("role") == "assistant":
            return str(message.get("content", ""))
    return None


def set_assistant_answer(row: dict[str, Any], answer: str) -> None:
    for message in reversed(row.get("messages", [])):
        if message.get("role") == "assistant":
            message["content"] = answer
            return
    row.setdefault("messages", []).append({"role": "assistant", "content": answer})


def set_user_question(row: dict[str, Any], question: str) -> None:
    image_prefix = "\n".join("<image>" for _ in row.get("images", []))
    content = f"{image_prefix}\n{question}" if image_prefix else question
    for message in row.get("messages", []):
        if message.get("role") == "user":
            message["content"] = content
            return
    row.setdefault("messages", []).insert(0, {"role": "user", "content": content})


def normalize_manifest_rows(
    rows: list[dict[str, Any]],
    *,
    benchmark_root: Path,
    image_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to read image dimensions") from exc

    normalized_rows: list[dict[str, Any]] = []
    by_sample_id: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    for row in rows:
        image_path = resolve_image(str(row["image"]), benchmark_root, image_root)
        if not image_path.exists():
            errors.append(f"Missing image for {row['sample_id']}: {image_path}")
            continue
        with Image.open(image_path) as handle:
            width, height = handle.size
        x_raw = float(row["point_x_raw"])
        y_raw = float(row["point_y_raw"])
        if not (0 <= x_raw <= width and 0 <= y_raw <= height):
            errors.append(
                f"Point outside bounds for {row['sample_id']}: "
                f"({x_raw}, {y_raw}) vs image {width}x{height}"
            )
            continue
        x_norm = x_raw / width * 1000
        y_norm = y_raw / height * 1000
        normalized = {
            **row,
            "image_width": width,
            "image_height": height,
            "point_x_norm_1000": x_norm,
            "point_y_norm_1000": y_norm,
            "coordinate_space": "normalized_0_1000",
            "raw_coordinate_space": row.get("coordinate_space", "raw_pixel"),
            "answer_requires_server_normalization": False,
            "answer": format_point(x_norm, y_norm),
        }
        normalized_rows.append(normalized)
        by_sample_id[str(row["sample_id"])] = normalized

    if errors:
        preview = "\n".join(errors[:20])
        raise RuntimeError(f"Point normalization failed with {len(errors)} error(s):\n{preview}")

    return normalized_rows, by_sample_id


def normalize_swift_row(
    row: dict[str, Any],
    normalized_by_sample_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if row.get("task") != POINT_TASK:
        return row
    sample_id = str(row.get("sample_id"))
    normalized = normalized_by_sample_id.get(sample_id)
    if normalized is None:
        raise KeyError(f"Point sample missing from normalized manifest: {sample_id}")
    answer = format_point(
        float(normalized["point_x_norm_1000"]),
        float(normalized["point_y_norm_1000"]),
    )
    updated = {
        **row,
        "point_x_raw": normalized["point_x_raw"],
        "point_y_raw": normalized["point_y_raw"],
        "image_width": normalized["image_width"],
        "image_height": normalized["image_height"],
        "point_x_norm_1000": normalized["point_x_norm_1000"],
        "point_y_norm_1000": normalized["point_y_norm_1000"],
        "coordinate_space": "normalized_0_1000",
    }
    prompt_variant = str(row.get("prompt_variant", ""))
    if prompt_variant != "open" and "|open|" not in sample_id:
        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from prompt_templates import diversified_train_question

        question, question_variant = diversified_train_question(
            task=POINT_TASK,
            sample_id=sample_id,
            coordinate_space=str(updated.get("coordinate_space", "")),
        )
        set_user_question(updated, question)
        updated["question_variant"] = question_variant
        updated["prompt_variant"] = TRAIN_DIVERSIFIED_PROMPT_VARIANT
    set_assistant_answer(updated, answer)
    return updated


def rewrite_export(
    export_dir: Path,
    *,
    normalized_by_sample_id: dict[str, dict[str, Any]],
    overwrite: bool,
) -> list[Path]:
    if not export_dir.exists():
        return []

    outputs: list[Path] = []
    train_path = export_dir / "train_mixed.jsonl"
    if train_path.exists():
        rows = [
            normalize_swift_row(row, normalized_by_sample_id)
            for row in read_jsonl(train_path)
        ]
        output = export_dir / "train_mixed.point_normalized.jsonl"
        write_jsonl(output, rows, overwrite=overwrite)
        outputs.append(output)

    eval_root = export_dir / "eval"
    if not eval_root.is_dir():
        return outputs
    for split_dir in sorted(eval_root.iterdir()):
        if not split_dir.is_dir():
            continue
        split_name = split_dir.name
        source = split_dir / f"{POINT_TASK}.jsonl"
        if not source.exists():
            continue
        rows = [
            normalize_swift_row(row, normalized_by_sample_id)
            for row in read_jsonl(source)
        ]
        output = export_dir / "eval" / split_name / f"{POINT_TASK}.normalized.jsonl"
        write_jsonl(output, rows, overwrite=overwrite)
        outputs.append(output)

    return outputs


def main() -> None:
    args = parse_args()
    benchmark_root = Path(args.benchmark_root).expanduser().resolve()
    image_root = Path(
        args.image_root
        or os.environ.get("SERVER_IMAGE_ROOT")
        or benchmark_root / "images"
    ).expanduser().resolve()

    point_manifest = resolve_path(benchmark_root, args.point_manifest)
    output_manifest = resolve_path(benchmark_root, args.output_manifest)
    rows = read_jsonl(point_manifest)
    normalized_rows, normalized_by_sample_id = normalize_manifest_rows(
        rows,
        benchmark_root=benchmark_root,
        image_root=image_root,
    )
    write_jsonl(output_manifest, normalized_rows, overwrite=args.overwrite)

    export_names = list(args.export_dir)
    if args.include_full and "swift_jsonl_full" not in export_names:
        export_names.append("swift_jsonl_full")

    written = [output_manifest]
    for export_name in export_names:
        written.extend(
            rewrite_export(
                resolve_path(benchmark_root, export_name),
                normalized_by_sample_id=normalized_by_sample_id,
                overwrite=args.overwrite,
            )
        )

    print(f"Normalized {len(normalized_rows)} point rows using image root: {image_root}")
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - CLI should return a concise failure.
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
