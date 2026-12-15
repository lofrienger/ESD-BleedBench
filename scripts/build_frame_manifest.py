#!/usr/bin/env python3
"""Build frame-level ESD manifests from the curated Excel annotations."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import openpyxl

from esd_schema import (
    BLEEDING_RISK_LABELS,
    DEFAULT_EXCEL_DIRS,
    HEMOSTASIS_COARSE_MAP,
    HEMOSTASIS_FINE_LABELS,
    INSTRUMENT_LABELS,
    PHASE_COARSE_MAP,
    PHASE_FINE_LABELS,
    compact_json,
    image_rel_path,
    is_positive_cell,
    parse_frame_number,
    patient_id_from_segment,
    patient_sort_key,
    required_excel_headers,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--excel-dirs", nargs="+", default=list(DEFAULT_EXCEL_DIRS))
    parser.add_argument("--output-jsonl", default="annotations/frame_manifest.jsonl")
    parser.add_argument("--output-csv", default="annotations/frame_manifest.csv")
    parser.add_argument("--report", default="reports/frame_manifest_report.md")
    return parser.parse_args()


def require_headers(headers: list[Any], source: Path) -> None:
    missing = [label for label in required_excel_headers() if label not in headers]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"{source} is missing required columns: {joined}")


def iter_excel_paths(excel_dirs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for excel_dir in excel_dirs:
        folder = Path(excel_dir)
        if not folder.exists():
            raise FileNotFoundError(f"Excel folder not found: {folder}")
        paths.extend(
            path for path in sorted(folder.glob("*.xlsx")) if not path.name.startswith("~$")
        )
    if not paths:
        raise FileNotFoundError("No Excel files found")
    return paths


def build_rows(excel_paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_sample_ids: set[str] = set()

    for path in excel_paths:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
        require_headers(headers, path)
        idx = {header: i for i, header in enumerate(headers) if header is not None}

        segment_id = path.stem
        patient_id = patient_id_from_segment(segment_id)

        for offset, row in enumerate(ws.iter_rows(min_row=2, values_only=True)):
            second_index = offset
            frame_number, frame = parse_frame_number(row[0], second_index)

            bleeding_labels = [
                label for label in BLEEDING_RISK_LABELS if is_positive_cell(row[idx[label]])
            ]
            phase_raw = [label for label in PHASE_FINE_LABELS if is_positive_cell(row[idx[label]])]
            phase_coarse_labels = sorted(
                {PHASE_COARSE_MAP[label] for label in phase_raw if label in PHASE_COARSE_MAP}
            )
            hemo_raw = [
                label for label in HEMOSTASIS_FINE_LABELS if is_positive_cell(row[idx[label]])
            ]
            hemo_coarse_labels = sorted({HEMOSTASIS_COARSE_MAP[label] for label in hemo_raw})
            instruments = [
                label for label in INSTRUMENT_LABELS if is_positive_cell(row[idx[label]])
            ]

            sample_id = f"frame|{segment_id}|{frame_number:08d}"
            if sample_id in seen_sample_ids:
                raise ValueError(f"Duplicate sample id generated: {sample_id}")
            seen_sample_ids.add(sample_id)

            rows.append(
                {
                    "sample_id": sample_id,
                    "patient_id": patient_id,
                    "split_key": patient_id,
                    "segment_id": segment_id,
                    "source_excel": str(path),
                    "excel_row": offset + 2,
                    "second_index": second_index,
                    "frame_number": frame_number,
                    "frame_name": frame,
                    "image": image_rel_path(segment_id, frame),
                    "bleeding_risk_labels": bleeding_labels,
                    "bleeding_risk": bleeding_labels[0] if len(bleeding_labels) == 1 else None,
                    "bleeding_risk_valid_single": len(bleeding_labels) == 1,
                    "phase_fine_labels": phase_raw,
                    "phase_coarse_labels": phase_coarse_labels,
                    "phase_coarse": (
                        phase_coarse_labels[0] if len(phase_coarse_labels) == 1 else None
                    ),
                    "phase_valid_single": len(phase_coarse_labels) == 1,
                    "hemostasis_fine_labels": hemo_raw,
                    "hemostasis_coarse_labels": hemo_coarse_labels,
                    "hemostasis_coarse": (
                        hemo_coarse_labels[0] if len(hemo_coarse_labels) == 1 else None
                    ),
                    "hemostasis_eval_eligible": len(hemo_coarse_labels) == 1,
                    "hemostasis_multi_coarse": len(hemo_coarse_labels) > 1,
                    "instruments": instruments,
                    "has_any_label": bool(
                        bleeding_labels or phase_coarse_labels or hemo_coarse_labels or instruments
                    ),
                }
            )

        wb.close()

    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            csv_row = {
                key: compact_json(value) if isinstance(value, (list, dict)) else value
                for key, value in row.items()
            }
            writer.writerow(csv_row)


def write_report(path: Path, rows: list[dict[str, Any]], excel_paths: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    patient_counts = Counter(row["patient_id"] for row in rows)
    segment_counts = Counter(row["segment_id"] for row in rows)
    risk_counts = Counter(row["bleeding_risk"] for row in rows if row["bleeding_risk"])
    phase_counts = Counter(row["phase_coarse"] for row in rows if row["phase_coarse"])
    hemo_counts = Counter(row["hemostasis_coarse"] for row in rows if row["hemostasis_coarse"])
    instrument_counts: Counter[str] = Counter()
    for row in rows:
        instrument_counts.update(row["instruments"])

    multi_hemo_by_patient = Counter(
        row["patient_id"] for row in rows if row["hemostasis_multi_coarse"]
    )
    invalid = {
        "bleeding_not_single": sum(not row["bleeding_risk_valid_single"] for row in rows),
        "phase_not_single": sum(not row["phase_valid_single"] for row in rows),
        "hemostasis_multi_coarse": sum(row["hemostasis_multi_coarse"] for row in rows),
    }

    per_patient_label_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        patient = row["patient_id"]
        if row["bleeding_risk"]:
            per_patient_label_counts[patient][row["bleeding_risk"]] += 1
        if row["phase_coarse"]:
            per_patient_label_counts[patient][row["phase_coarse"]] += 1
        if row["hemostasis_coarse"]:
            per_patient_label_counts[patient][row["hemostasis_coarse"]] += 1
        for instrument in row["instruments"]:
            per_patient_label_counts[patient][instrument] += 1

    lines: list[str] = []
    lines.append("# Frame Manifest Report")
    lines.append("")
    lines.append("## Inputs")
    lines.append("")
    lines.append(f"- Excel files: `{len(excel_paths)}`")
    lines.append(f"- Patients: `{len(patient_counts)}`")
    lines.append(f"- Segments: `{len(segment_counts)}`")
    lines.append(f"- Rows / frames: `{len(rows)}`")
    lines.append("")
    lines.append("## Sanity Flags")
    lines.append("")
    for key, value in invalid.items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    lines.append("## Label Counts")
    lines.append("")
    for title, counts in (
        ("Bleeding risk", risk_counts),
        ("Phase coarse", phase_counts),
        ("Hemostasis coarse, single-label eligible", hemo_counts),
        ("Visible instruments", instrument_counts),
    ):
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| Label | Frames |")
        lines.append("|---|---:|")
        for label, count in sorted(counts.items()):
            lines.append(f"| {label} | {count} |")
        lines.append("")

    lines.append("## Patient Summary")
    lines.append("")
    lines.append("| Patient | Frames | Multi-coarse hemostasis frames | Top labels |")
    lines.append("|---|---:|---:|---|")
    for patient in sorted(patient_counts, key=patient_sort_key):
        top = ", ".join(
            f"{label}:{count}" for label, count in per_patient_label_counts[patient].most_common(8)
        )
        lines.append(
            f"| {patient} | {patient_counts[patient]} | "
            f"{multi_hemo_by_patient[patient]} | {top} |"
        )
    lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    excel_paths = iter_excel_paths(args.excel_dirs)
    rows = build_rows(excel_paths)
    write_jsonl(Path(args.output_jsonl), rows)
    write_csv(Path(args.output_csv), rows)
    write_report(Path(args.report), rows, excel_paths)
    print(f"Wrote {len(rows)} frame rows to {args.output_jsonl}")


if __name__ == "__main__":
    main()
