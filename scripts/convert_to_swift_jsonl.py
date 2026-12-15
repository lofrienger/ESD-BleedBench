#!/usr/bin/env python3
"""Convert local ESD manifests to ms-swift-compatible JSONL files."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from esd_schema import (
    POINT_TASK,
    answer_instruments,
    frame_name,
    frame_number_from_name,
    image_rel_path,
    open_question,
    read_jsonl,
    split_for_patient,
    write_jsonl,
)
from prompt_templates import (
    TRAIN_DIVERSIFIED_PROMPT_VARIANT,
    diversified_train_question,
)

OFFICIAL_EVAL_PROMPT_VARIANTS = {
    TRAIN_DIVERSIFIED_PROMPT_VARIANT,
    # Legacy export names kept for backward-compatible file stems.
    "closed",
    "canonical",
    "raw_pixel_pending_server_normalization",
    "normalized_0_1000",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-manifest", default="annotations/frame_manifest.jsonl")
    parser.add_argument("--point-manifest", default="annotations/point_manifest.jsonl")
    parser.add_argument(
        "--temporal-manifest",
        default="temporal_subset_final/temporal_subset_manifest.jsonl",
        help="Falls back to temporal_subset_0517_v2 if this file does not exist.",
    )
    parser.add_argument("--split-json", default="splits/patient_split_final.json")
    parser.add_argument("--output-dir", default="swift_jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-eval-per-label", type=int, default=500)
    parser.add_argument("--max-train-per-label", type=int, default=1200)
    parser.add_argument(
        "--open-train-ratio",
        type=int,
        default=5,
        help="Add one open-ended training variant for roughly 1/N closed frame samples.",
    )
    return parser.parse_args()


def load_split(path: Path) -> dict[str, list[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    split = payload.get("patients", payload)
    if {"train", "test"}.issubset(split):
        names = ("train", "test")
    elif {"train", "val", "test"}.issubset(split):
        names = ("train", "val", "test")
    else:
        raise ValueError(f"Split file must contain train/test (or legacy train/val/test) patients: {path}")
    return {name: list(split[name]) for name in names}


def load_temporal(path: Path) -> tuple[list[dict[str, Any]], Path | None]:
    if path.exists():
        return read_jsonl(path), path
    fallback = Path("temporal_subset_0517_v2/temporal_subset_manifest.jsonl")
    if fallback.exists():
        return read_jsonl(fallback), fallback
    return [], None


def stable_bucket(text: str, modulo: int) -> int:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % modulo


def format_point_raw(x: float, y: float) -> str:
    def fmt(value: float) -> str:
        if abs(value - round(value)) < 1e-6:
            return str(int(round(value)))
        return f"{value:.4f}".rstrip("0").rstrip(".")

    return f"[{fmt(x)}, {fmt(y)}]"


def image_prefix(images: list[str]) -> str:
    return "\n".join("<image>" for _ in images)


def make_swift_row(
    *,
    sample_id: str,
    task: str,
    patient_id: str,
    segment_id: str,
    images: list[str],
    question: str,
    answer: str,
    label_key: str,
    split_name: str,
    prompt_variant: str,
    source: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not images:
        raise ValueError(f"Sample {sample_id} has no images")
    metadata = {
        "sample_id": sample_id,
        "task": task,
        "patient_id": patient_id,
        "segment_id": segment_id,
        "split": split_name,
        "label_key": label_key,
        "prompt_variant": prompt_variant,
        "source_manifest": source,
    }
    if extra:
        metadata.update(extra)
    return {
        "messages": [
            {"role": "user", "content": f"{image_prefix(images)}\n{question}"},
            {"role": "assistant", "content": answer},
        ],
        "images": images,
        **metadata,
    }


def frame_task_samples(
    rows: list[dict[str, Any]],
    split: dict[str, list[str]],
    *,
    include_open: bool,
    open_train_ratio: int,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for row in rows:
        split_name = split_for_patient(row["patient_id"], split)
        if split_name is None:
            raise ValueError(f"Patient {row['patient_id']} is absent from split")
        base = {
            "patient_id": row["patient_id"],
            "segment_id": row["segment_id"],
            "images": [row["image"]],
            "split_name": split_name,
            "source": "frame_manifest",
        }

        task_answers: list[tuple[str, str, str]] = []
        if row.get("bleeding_risk_valid_single") and row.get("bleeding_risk"):
            task_answers.append(
                ("frame_bleeding_risk_recognition", row["bleeding_risk"], row["bleeding_risk"])
            )
        if row.get("phase_valid_single") and row.get("phase_coarse"):
            task_answers.append(("frame_phase_recognition", row["phase_coarse"], row["phase_coarse"]))
        if row.get("hemostasis_eval_eligible") and row.get("hemostasis_coarse"):
            task_answers.append(
                (
                    "frame_hemostasis_management_recognition",
                    row["hemostasis_coarse"],
                    row["hemostasis_coarse"],
                )
            )
        task_answers.append(
            (
                "frame_instrument_recognition",
                answer_instruments(row.get("instruments", [])),
                "|".join(row.get("instruments", [])) or "None",
            )
        )

        for task, answer, label_key in task_answers:
            sample_id = f"{task}|closed|{row['sample_id']}"
            question, question_variant = diversified_train_question(
                task=task,
                sample_id=sample_id,
            )
            samples.append(
                make_swift_row(
                    sample_id=sample_id,
                    task=task,
                    answer=answer,
                    question=question,
                    label_key=label_key,
                    prompt_variant=TRAIN_DIVERSIFIED_PROMPT_VARIANT,
                    extra={
                        "frame_number": row["frame_number"],
                        "frame_name": row["frame_name"],
                        "question_variant": question_variant,
                    },
                    **base,
                )
            )

            should_add_open = include_open and (
                split_name != "train"
                or stable_bucket(sample_id, max(open_train_ratio, 1)) == 0
            )
            if should_add_open:
                open_sample_id = f"{task}|open|{row['sample_id']}"
                samples.append(
                    make_swift_row(
                        sample_id=open_sample_id,
                        task=task,
                        answer=answer,
                        question=open_question(task),
                        label_key=label_key,
                        prompt_variant="open",
                        extra={"frame_number": row["frame_number"], "frame_name": row["frame_name"]},
                        **base,
                    )
                )
    return samples


def point_samples(rows: list[dict[str, Any]], split: dict[str, list[str]]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for row in rows:
        split_name = split_for_patient(row["patient_id"], split)
        if split_name is None:
            raise ValueError(f"Patient {row['patient_id']} is absent from split")
        answer = format_point_raw(float(row["point_x_raw"]), float(row["point_y_raw"]))
        question, question_variant = diversified_train_question(
            task=POINT_TASK,
            sample_id=str(row["sample_id"]),
        )
        extra = {
            "frame_number": row["frame_number"],
            "frame_name": row["frame_name"],
            "point_x_raw": row["point_x_raw"],
            "point_y_raw": row["point_y_raw"],
            "answer_requires_server_normalization": True,
            "question_variant": question_variant,
        }
        samples.append(
            make_swift_row(
                sample_id=row["sample_id"],
                task=POINT_TASK,
                patient_id=row["patient_id"],
                segment_id=row["segment_id"],
                images=[row["image"]],
                question=question,
                answer=answer,
                label_key=row["patient_id"],
                split_name=split_name,
                prompt_variant=TRAIN_DIVERSIFIED_PROMPT_VARIANT,
                source="point_manifest",
                extra=extra,
            )
        )
    return samples


def temporal_context_images(row: dict[str, Any]) -> list[str]:
    if row.get("context_frames"):
        frames = list(row["context_frames"])
    else:
        start_frame = frame_number_from_name(row["context_start_frame"])
        frame_count = int(row["context_end_sec"]) - int(row["context_start_sec"]) + 1
        frames = [frame_name(start_frame + i * 30) for i in range(frame_count)]
    return [image_rel_path(row["segment_id"], frame) for frame in frames]


def temporal_samples(rows: list[dict[str, Any]], split: dict[str, list[str]]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for row in rows:
        split_name = split_for_patient(row["patient_id"], split)
        if split_name is None:
            raise ValueError(f"Patient {row['patient_id']} is absent from split")
        label_key = f"{row.get('target_label') or row.get('answer')}|{row.get('sample_type')}"
        question, question_variant = diversified_train_question(
            task=str(row["task"]),
            sample_id=str(row["sample_id"]),
            target_label=str(row.get("target_label") or ""),
            horizon=row.get("horizon_sec") or 5,
        )
        extra = {
            "target_label": row.get("target_label"),
            "sample_type": row.get("sample_type"),
            "lead_time_sec": row.get("lead_time_sec"),
            "horizon_sec": row.get("horizon_sec"),
            "question_variant": question_variant,
        }
        samples.append(
            make_swift_row(
                sample_id=row["sample_id"],
                task=row["task"],
                patient_id=row["patient_id"],
                segment_id=row["segment_id"],
                images=temporal_context_images(row),
                question=question,
                answer=row["answer"],
                label_key=label_key,
                split_name=split_name,
                prompt_variant=TRAIN_DIVERSIFIED_PROMPT_VARIANT,
                source="temporal_manifest",
                extra=extra,
            )
        )
    return samples


def cap_samples(
    samples: list[dict[str, Any]],
    *,
    max_per_label: int,
    seed: int,
    include_prompt_variant_in_key: bool,
) -> list[dict[str, Any]]:
    if max_per_label <= 0:
        return samples
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        key = (sample["task"], sample["label_key"], sample.get("prompt_variant", ""))
        if not include_prompt_variant_in_key:
            key = (sample["task"], sample["label_key"], "")
        grouped[key].append(sample)
    rng = random.Random(seed)
    kept: list[dict[str, Any]] = []
    for key in sorted(grouped):
        group = grouped[key]
        if len(group) > max_per_label:
            kept.extend(rng.sample(group, max_per_label))
        else:
            kept.extend(group)
    kept.sort(key=lambda row: row["sample_id"])
    return kept


def write_eval_outputs(
    samples: list[dict[str, Any]],
    *,
    output_dir: Path,
    max_eval_per_label: int,
    seed: int,
) -> None:
    eval_splits = sorted({sample["split"] for sample in samples if sample["split"] != "train"})
    for split_name in eval_splits:
        split_samples = [sample for sample in samples if sample["split"] == split_name]
        by_task_variant: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for sample in split_samples:
            by_task_variant[(sample["task"], sample["prompt_variant"])].append(sample)
        for (task, variant), group in sorted(by_task_variant.items()):
            capped = cap_samples(
                group,
                max_per_label=max_eval_per_label,
                seed=seed,
                include_prompt_variant_in_key=False,
            )
            suffix = "" if variant in OFFICIAL_EVAL_PROMPT_VARIANTS else f"__{variant}"
            write_jsonl(output_dir / "eval" / split_name / f"{task}{suffix}.jsonl", capped)


def write_train_output(
    samples: list[dict[str, Any]],
    *,
    output_dir: Path,
    max_train_per_label: int,
    seed: int,
) -> None:
    train_samples = [sample for sample in samples if sample["split"] == "train"]
    capped = cap_samples(
        train_samples,
        max_per_label=max_train_per_label,
        seed=seed,
        include_prompt_variant_in_key=True,
    )
    random.Random(seed).shuffle(capped)
    write_jsonl(output_dir / "train_mixed.jsonl", capped)


def write_report(
    path: Path,
    *,
    all_samples: list[dict[str, Any]],
    temporal_source: Path | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    for sample in all_samples:
        counts[(sample["split"], sample["task"], sample["prompt_variant"])] += 1
    lines: list[str] = []
    lines.append("# ms-swift JSONL Conversion Report")
    lines.append("")
    lines.append(f"- Total generated samples before caps: `{len(all_samples)}`")
    lines.append(f"- Temporal source: `{temporal_source}`")
    lines.append("- Point samples use raw pixel answers locally and require server-side normalization before official point training/evaluation.")
    lines.append("")
    lines.append("| Split | Task | Prompt variant | Samples before caps |")
    lines.append("|---|---|---|---:|")
    for (split_name, task, variant), count in sorted(counts.items()):
        lines.append(f"| {split_name} | {task} | {variant} | {count} |")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    split = load_split(Path(args.split_json))
    frame_rows = read_jsonl(Path(args.frame_manifest))
    point_rows = read_jsonl(Path(args.point_manifest))
    temporal_rows, temporal_source = load_temporal(Path(args.temporal_manifest))

    samples: list[dict[str, Any]] = []
    samples.extend(
        frame_task_samples(
            frame_rows,
            split,
            include_open=True,
            open_train_ratio=args.open_train_ratio,
        )
    )
    samples.extend(point_samples(point_rows, split))
    samples.extend(temporal_samples(temporal_rows, split))

    output_dir = Path(args.output_dir)
    write_eval_outputs(
        samples,
        output_dir=output_dir,
        max_eval_per_label=args.max_eval_per_label,
        seed=args.seed,
    )
    write_train_output(
        samples,
        output_dir=output_dir,
        max_train_per_label=args.max_train_per_label,
        seed=args.seed,
    )
    write_report(
        output_dir / "swift_jsonl_report.md",
        all_samples=samples,
        temporal_source=temporal_source,
    )
    print(f"Wrote ms-swift JSONL files under {output_dir}")


if __name__ == "__main__":
    main()
