#!/usr/bin/env python3
"""Build the 1 FPS-aligned bleeding-source point manifest."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from esd_schema import (
    POINT_TASK,
    frame_name,
    frame_number_from_name,
    image_rel_path,
    patient_id_from_segment,
    patient_sort_key,
    read_jsonl,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-manifest", default="annotations/frame_manifest.jsonl")
    parser.add_argument("--point-dir", default="bleeding_point")
    parser.add_argument("--output-jsonl", default="annotations/point_manifest.jsonl")
    parser.add_argument("--output-csv", default="annotations/point_manifest.csv")
    parser.add_argument("--report", default="reports/point_manifest_report.md")
    return parser.parse_args()


def parse_point_file(path: Path) -> tuple[float, float] | None:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return None
    parts = text.split()
    if len(parts) < 2:
        raise ValueError(f"Malformed point label: {path}: {text!r}")
    try:
        x = float(parts[0])
        y = float(parts[1])
    except ValueError as exc:
        raise ValueError(f"Malformed point label: {path}: {text!r}") from exc
    return x, y


def build_excel_frame_index(frame_manifest: Path) -> tuple[dict[str, set[int]], dict[str, list[str]]]:
    rows = read_jsonl(frame_manifest)
    frames_by_patient: dict[str, set[int]] = defaultdict(set)
    segments_by_patient: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        patient = row["patient_id"]
        frames_by_patient[patient].add(int(row["frame_number"]))
        segments_by_patient[patient].add(row["segment_id"])
    return frames_by_patient, {
        patient: sorted(segments) for patient, segments in segments_by_patient.items()
    }


def build_rows(
    *,
    frame_manifest: Path,
    point_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    excel_frames, excel_segments = build_excel_frame_index(frame_manifest)
    rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "missing_patient_dirs": [],
        "ignored_non_excel_patients": Counter(),
        "not_1fps_overlap": Counter(),
        "empty_or_no_point": Counter(),
    }

    point_patient_dirs: dict[str, list[Path]] = defaultdict(list)
    for folder in sorted(point_dir.iterdir()):
        if not folder.is_dir():
            continue
        patient = patient_id_from_segment(folder.name)
        point_patient_dirs[patient].append(folder)

    for patient in sorted(excel_frames, key=patient_sort_key):
        if patient not in point_patient_dirs:
            stats["missing_patient_dirs"].append(patient)

    sample_ids: set[str] = set()
    for patient, folders in sorted(point_patient_dirs.items(), key=lambda item: patient_sort_key(item[0])):
        if patient not in excel_frames:
            txt_count = sum(1 for folder in folders for _ in folder.glob("*.txt"))
            stats["ignored_non_excel_patients"][patient] += txt_count
            continue

        allowed_frames = excel_frames[patient]
        for folder in sorted(folders):
            point_segment = folder.name
            for label_path in sorted(folder.glob("*.txt")):
                point = parse_point_file(label_path)
                if point is None:
                    stats["empty_or_no_point"][patient] += 1
                    continue

                frame_number = frame_number_from_name(label_path.stem)
                if frame_number not in allowed_frames:
                    stats["not_1fps_overlap"][patient] += 1
                    continue

                frame = frame_name(frame_number)
                sample_id = f"{POINT_TASK}|{point_segment}|{frame_number:08d}"
                if sample_id in sample_ids:
                    raise ValueError(f"Duplicate point sample id: {sample_id}")
                sample_ids.add(sample_id)

                rows.append(
                    {
                        "sample_id": sample_id,
                        "task": POINT_TASK,
                        "patient_id": patient,
                        "split_key": patient,
                        "segment_id": point_segment,
                        "matched_excel_segments": excel_segments[patient],
                        "frame_number": frame_number,
                        "frame_name": frame,
                        "image": image_rel_path(point_segment, frame),
                        "point_x_raw": point[0],
                        "point_y_raw": point[1],
                        "point_label_path": str(label_path),
                        "coordinate_space": "raw_pixel_pending_server_normalization",
                        "answer_requires_server_normalization": True,
                    }
                )

    rows.sort(key=lambda row: (patient_sort_key(row["patient_id"]), row["segment_id"], row["frame_number"]))
    return rows, stats


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["matched_excel_segments"] = "|".join(row["matched_excel_segments"])
            writer.writerow(csv_row)


def write_report(path: Path, rows: list[dict[str, Any]], stats: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_patient = Counter(row["patient_id"] for row in rows)
    by_segment = Counter(row["segment_id"] for row in rows)

    lines: list[str] = []
    lines.append("# Bleeding Point Manifest Report")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("- Matching rule: point label frame number must exactly match a 1 FPS Excel frame number for the same patient.")
    lines.append("- Coordinates are kept as raw pixel coordinates locally; server-side image dimension validation will normalize them to 0-1000.")
    lines.append(f"- Exact-overlap point samples: `{len(rows)}`")
    lines.append(f"- Patients with exact-overlap point samples: `{len(by_patient)}`")
    lines.append(f"- Point segments with exact-overlap samples: `{len(by_segment)}`")
    lines.append("")
    lines.append("## Patient Counts")
    lines.append("")
    lines.append("| Patient | Samples |")
    lines.append("|---|---:|")
    for patient in sorted(by_patient, key=patient_sort_key):
        lines.append(f"| {patient} | {by_patient[patient]} |")
    lines.append("")
    lines.append("## Segment Counts")
    lines.append("")
    lines.append("| Segment | Samples |")
    lines.append("|---|---:|")
    for segment, count in sorted(by_segment.items()):
        lines.append(f"| {segment} | {count} |")
    lines.append("")
    lines.append("## Exclusions")
    lines.append("")
    missing = ", ".join(stats["missing_patient_dirs"]) or "none"
    lines.append(f"- Excel patients without a point folder: {missing}")
    lines.append("")
    for title, counter in (
        ("Non-Excel point patients ignored", stats["ignored_non_excel_patients"]),
        ("Point labels not on exact 1 FPS Excel frames", stats["not_1fps_overlap"]),
        ("Empty point files", stats["empty_or_no_point"]),
    ):
        lines.append(f"### {title}")
        lines.append("")
        if not counter:
            lines.append("none")
        else:
            lines.append("| Patient | Files |")
            lines.append("|---|---:|")
            for patient, count in sorted(counter.items(), key=lambda item: patient_sort_key(item[0])):
                lines.append(f"| {patient} | {count} |")
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows, stats = build_rows(frame_manifest=Path(args.frame_manifest), point_dir=Path(args.point_dir))
    write_jsonl(Path(args.output_jsonl), rows)
    write_csv(Path(args.output_csv), rows)
    write_report(Path(args.report), rows, stats)
    print(f"Wrote {len(rows)} point rows to {args.output_jsonl}")


if __name__ == "__main__":
    main()
