#!/usr/bin/env python3
"""
Extract conservative temporal-task subsets from 1 FPS ESD annotation excels.

Design goals:
- Use only labels that can be derived from the current annotation sheets.
- Use a fixed 5-second input clip for clip-level temporal understanding.
- Use a fixed 5-second lead time for temporal anticipation by default.
- Prefer high-confidence, auditable samples over large noisy subsets.
- Do not modify any source Excel file.

The script writes:
- temporal_subset_manifest.jsonl
- temporal_subset_manifest.csv
- temporal_subset_report.md

Each manifest row points to a source Excel segment and a second-level context
window. The actual frame/video loading can be attached later using segment_id and
frame names.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import openpyxl

from esd_schema import image_rel_path


PHASE_FINE_LABELS = [
    "Staining",
    "Lesion Demarcation Marking",
    "Submucosal Injection",
    "Circumferential Incision",
    "Submucosal Dissection",
    "Resection Bed Management",
    "Specimen Retrieval",
    "Transition",
    "Extracorporeal",
]

BLEEDING_RISK_LABELS = [
    "Low Bleeding Risk",
    "High Bleeding Risk",
]

HEMOSTASIS_FINE_LABELS = [
    "Initial Assessment of Bleeding",
    "Vessel Pre-coagulation with Electrosurgical Knife",
    "Initial Bleeding Source Identification",
    "Water-Pump Irrigation",
    "Water-Jet Irrigation with Electrosurgical Knife",
    "Insufflation",
    "Traction",
    "Hemostasis with Electrosurgical Knife",
    "Hemostasis with Electrothermal Forceps",
    "Reassessment of Bleeding",
]

INSTRUMENT_LABELS = [
    "Electrosurgical Knife",
    "Endoscopic Clip",
    "Electrothermal Forceps",
]

PHASE_COARSE_MAP = {
    "Staining": "Lesion Delineation",
    "Lesion Demarcation Marking": "Lesion Delineation",
    "Submucosal Injection": "Submucosal Injection",
    "Circumferential Incision": "Circumferential Incision",
    "Submucosal Dissection": "Submucosal Dissection",
    "Resection Bed Management": "Resection Bed Management",
    "Specimen Retrieval": "Specimen Retrieval / Procedure Completion",
    "Extracorporeal": "Specimen Retrieval / Procedure Completion",
    # Transition is deliberately excluded from the main phase taxonomy.
}

HEMOSTASIS_COARSE_MAP = {
    "Initial Assessment of Bleeding": "Bleeding Assessment and Localization",
    "Initial Bleeding Source Identification": "Bleeding Assessment and Localization",
    "Reassessment of Bleeding": "Bleeding Assessment and Localization",
    "Vessel Pre-coagulation with Electrosurgical Knife": "Preventive Vessel Treatment",
    "Water-Pump Irrigation": "Field Clearing and Exposure",
    "Water-Jet Irrigation with Electrosurgical Knife": "Field Clearing and Exposure",
    "Insufflation": "Field Clearing and Exposure",
    "Traction": "Field Clearing and Exposure",
    "Hemostasis with Electrosurgical Knife": (
        "Active Hemostasis with Electrosurgical Knife/Forceps"
    ),
    "Hemostasis with Electrothermal Forceps": (
        "Active Hemostasis with Electrosurgical Knife/Forceps"
    ),
}

ACTIVE_HEMOSTASIS = "Active Hemostasis with Electrosurgical Knife/Forceps"
HIGH_RISK = "High Bleeding Risk"
LOW_RISK = "Low Bleeding Risk"
PHASE_COARSE_LABELS = [
    "Lesion Delineation",
    "Submucosal Injection",
    "Circumferential Incision",
    "Submucosal Dissection",
    "Resection Bed Management",
    "Specimen Retrieval / Procedure Completion",
]
HEMOSTASIS_COARSE_LABELS = [
    "Bleeding Assessment and Localization",
    "Preventive Vessel Treatment",
    "Field Clearing and Exposure",
    ACTIVE_HEMOSTASIS,
]
NO_HEMOSTASIS_ACTIVITY = "No evident bleeding-management activity"


def one_of_suffix(labels: Iterable[str]) -> str:
    return (
        " Answer with one of: "
        + "; ".join(labels)
        + ". Return exactly one option from the list. Do not explain."
    )


def yes_no_suffix() -> str:
    return " Answer with exactly one of: Yes; No. Do not explain."


def second_suffix() -> str:
    return (
        " Answer with exactly one of: second 1; second 2; second 3; second 4; "
        "second 5. Do not explain."
    )


@dataclass(frozen=True)
class RowRecord:
    patient_id: str
    segment_id: str
    source_excel: str
    row_number: int
    second_index: int
    frame_number: int
    frame_name: str
    phase_raw: tuple[str, ...]
    phase_coarse: str | None
    bleeding_risk: str | None
    hemostasis_raw: tuple[str, ...]
    hemostasis_coarse: tuple[str, ...]
    instruments: tuple[str, ...]
    valid_phase_single: bool
    valid_bleeding_single: bool


@dataclass(frozen=True)
class TemporalSample:
    sample_id: str
    task: str
    split_key: str
    patient_id: str
    segment_id: str
    source_excel: str
    context_start_sec: int
    context_end_sec: int
    context_start_frame: str
    context_end_frame: str
    lead_time_sec: int
    horizon_sec: int
    target_start_sec: int | None
    target_end_sec: int | None
    question: str
    answer: str
    target_label: str
    current_label: str
    event_id: str
    quality_rule: str
    sample_type: str
    context_frame_numbers: tuple[int, ...] = ()
    context_frames: tuple[str, ...] = ()
    context_images: tuple[str, ...] = ()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract short-horizon temporal subsets from ESD Excel labels."
    )
    parser.add_argument(
        "--excel-dirs",
        nargs="+",
        default=["excel_0517", "unverified_rebuilt_from_raw"],
        help="Source Excel folders. Defaults to final verified set plus rebuilt added files.",
    )
    parser.add_argument(
        "--output-dir",
        default="temporal_subset_0517",
        help="Output directory for manifest and report.",
    )
    parser.add_argument(
        "--context-sec",
        type=int,
        default=5,
        help="Length of the observed context window in seconds.",
    )
    parser.add_argument(
        "--lead-times",
        default="5",
        help="Comma-separated exact lead times in seconds. Default is fixed at 5.",
    )
    parser.add_argument(
        "--clip-sec",
        type=int,
        default=5,
        help="Length of given-clip understanding and temporal-grounding clips.",
    )
    parser.add_argument(
        "--clip-stride-sec",
        type=int,
        default=5,
        help="Stride for stable current-clip understanding samples.",
    )
    parser.add_argument(
        "--negative-ratio",
        type=float,
        default=1.0,
        help="Number of negative samples per positive for binary tasks.",
    )
    parser.add_argument(
        "--max-samples-per-label",
        type=int,
        default=500,
        help="Deterministic cap per task/target label for clip understanding and grounding.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for negative sampling.",
    )
    parser.add_argument(
        "--max-transition-gap-sec",
        type=int,
        default=2,
        help=(
            "Maximum ignored gap between two phase runs for next-phase extraction. "
            "Ignored means Transition or empty phase."
        ),
    )
    return parser.parse_args()


def is_positive_cell(value: Any) -> bool:
    return str(value).strip() == "1"


def parse_frame_number(value: Any, fallback_second: int) -> tuple[int, str]:
    text = "" if value is None else str(value)
    match = re.search(r"(\d+)", text)
    if match:
        frame_number = int(match.group(1))
    else:
        frame_number = fallback_second * 30
    return frame_number, f"Frame{frame_number:05d}.png"


def patient_id_from_segment(segment_id: str) -> str:
    match = re.match(r"^(P\d+)", segment_id, flags=re.IGNORECASE)
    if not match:
        return segment_id
    return match.group(1).upper()


def require_headers(headers: list[Any], source: Path) -> None:
    missing = [
        label
        for label in (
            PHASE_FINE_LABELS
            + BLEEDING_RISK_LABELS
            + HEMOSTASIS_FINE_LABELS
            + INSTRUMENT_LABELS
        )
        if label not in headers
    ]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"{source} is missing required columns: {joined}")


def load_records(excel_paths: Iterable[Path]) -> dict[str, list[RowRecord]]:
    by_segment: dict[str, list[RowRecord]] = {}
    for path in excel_paths:
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        ws = wb.active
        headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
        require_headers(headers, path)
        idx = {header: i for i, header in enumerate(headers) if header is not None}

        segment_id = path.stem
        patient_id = patient_id_from_segment(segment_id)
        rows: list[RowRecord] = []

        for offset, row in enumerate(ws.iter_rows(min_row=2, values_only=True)):
            second_index = offset
            frame_number, frame_name = parse_frame_number(row[0], second_index)

            phase_raw = tuple(label for label in PHASE_FINE_LABELS if is_positive_cell(row[idx[label]]))
            phase_mapped = sorted(
                {
                    PHASE_COARSE_MAP[label]
                    for label in phase_raw
                    if label in PHASE_COARSE_MAP
                }
            )
            phase_coarse = phase_mapped[0] if len(phase_mapped) == 1 else None
            valid_phase_single = len(phase_mapped) == 1

            bleeding = tuple(
                label for label in BLEEDING_RISK_LABELS if is_positive_cell(row[idx[label]])
            )
            bleeding_risk = bleeding[0] if len(bleeding) == 1 else None
            valid_bleeding_single = len(bleeding) == 1

            hemo_raw = tuple(
                label for label in HEMOSTASIS_FINE_LABELS if is_positive_cell(row[idx[label]])
            )
            hemo_coarse = tuple(
                sorted({HEMOSTASIS_COARSE_MAP[label] for label in hemo_raw})
            )
            instruments = tuple(
                label for label in INSTRUMENT_LABELS if is_positive_cell(row[idx[label]])
            )

            rows.append(
                RowRecord(
                    patient_id=patient_id,
                    segment_id=segment_id,
                    source_excel=str(path),
                    row_number=offset + 2,
                    second_index=second_index,
                    frame_number=frame_number,
                    frame_name=frame_name,
                    phase_raw=phase_raw,
                    phase_coarse=phase_coarse,
                    bleeding_risk=bleeding_risk,
                    hemostasis_raw=hemo_raw,
                    hemostasis_coarse=hemo_coarse,
                    instruments=instruments,
                    valid_phase_single=valid_phase_single,
                    valid_bleeding_single=valid_bleeding_single,
                )
            )

        wb.close()
        by_segment[segment_id] = rows
    return by_segment


def contiguous_context(rows: list[RowRecord], start: int, end: int) -> bool:
    if start < 0 or end >= len(rows) or start > end:
        return False
    # Rows are 1 FPS; frame_number should increase by 30 unless a formula cell was
    # not materialized. The row index remains the source of truth for second-level
    # annotation, but this check avoids crossing malformed discontinuities.
    for i in range(start + 1, end + 1):
        if rows[i].second_index != rows[i - 1].second_index + 1:
            return False
    return True


def bool_runs(values: list[bool]) -> list[tuple[int, int, bool]]:
    runs: list[tuple[int, int, bool]] = []
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[j] == values[i]:
            j += 1
        runs.append((i, j - 1, values[i]))
        i = j
    return runs


def first_true_run_len(values: list[bool], start: int) -> int:
    if start < 0 or start >= len(values) or not values[start]:
        return 0
    end = start
    while end + 1 < len(values) and values[end + 1]:
        end += 1
    return end - start + 1


def all_absent(values: list[bool], start: int, end: int) -> bool:
    if start < 0 or end >= len(values) or start > end:
        return False
    return not any(values[start : end + 1])


def all_equal(
    rows: list[RowRecord],
    start: int,
    end: int,
    getter: Callable[[RowRecord], str | None],
    value: str,
) -> bool:
    if not contiguous_context(rows, start, end):
        return False
    return all(getter(row) == value for row in rows[start : end + 1])


def stable_label_after(
    rows: list[RowRecord],
    start: int,
    label: str,
    getter: Callable[[RowRecord], str | None],
    min_duration: int,
) -> bool:
    end = start + min_duration - 1
    return all_equal(rows, start, end, getter, label)


def balanced_cap(
    samples: list[TemporalSample],
    *,
    max_per_label: int,
    rng: random.Random,
) -> list[TemporalSample]:
    if max_per_label <= 0:
        return samples
    grouped: dict[tuple[str, str, str], list[TemporalSample]] = defaultdict(list)
    for sample in samples:
        grouped[(sample.task, sample.target_label, sample.sample_type)].append(sample)

    kept: list[TemporalSample] = []
    for key in sorted(grouped):
        group = grouped[key]
        if len(group) > max_per_label:
            kept.extend(rng.sample(group, max_per_label))
        else:
            kept.extend(group)
    return kept


def make_sample(
    *,
    task: str,
    sample_type: str,
    rows: list[RowRecord],
    context_start: int,
    context_end: int,
    lead_time: int,
    horizon: int,
    target_start: int | None,
    target_end: int | None,
    question: str,
    answer: str,
    target_label: str,
    current_label: str,
    event_id: str,
    quality_rule: str,
    ordinal: int,
) -> TemporalSample:
    start_row = rows[context_start]
    end_row = rows[context_end]
    context_rows = rows[context_start : context_end + 1]
    context_frame_numbers = tuple(row.frame_number for row in context_rows)
    context_frames = tuple(row.frame_name for row in context_rows)
    context_images = tuple(image_rel_path(row.segment_id, row.frame_name) for row in context_rows)
    return TemporalSample(
        sample_id=(
            f"{task}|{sample_type}|{start_row.segment_id}|"
            f"{context_start:05d}-{context_end:05d}|L{lead_time}|{ordinal:06d}"
        ),
        task=task,
        split_key=start_row.patient_id,
        patient_id=start_row.patient_id,
        segment_id=start_row.segment_id,
        source_excel=start_row.source_excel,
        context_start_sec=start_row.second_index,
        context_end_sec=end_row.second_index,
        context_start_frame=start_row.frame_name,
        context_end_frame=end_row.frame_name,
        lead_time_sec=lead_time,
        horizon_sec=horizon,
        target_start_sec=None if target_start is None else rows[target_start].second_index,
        target_end_sec=None if target_end is None else rows[target_end].second_index,
        question=question,
        answer=answer,
        target_label=target_label,
        current_label=current_label,
        event_id=event_id,
        quality_rule=quality_rule,
        sample_type=sample_type,
        context_frame_numbers=context_frame_numbers,
        context_frames=context_frames,
        context_images=context_images,
    )


def extract_current_clip_understanding_tasks(
    *,
    by_segment: dict[str, list[RowRecord]],
    clip_sec: int,
    clip_stride_sec: int,
    max_samples_per_label: int,
    rng: random.Random,
) -> list[TemporalSample]:
    samples: list[TemporalSample] = []
    ordinal = 0

    for segment_id, rows in by_segment.items():
        for start in range(0, len(rows) - clip_sec + 1, clip_stride_sec):
            end = start + clip_sec - 1
            if not contiguous_context(rows, start, end):
                continue
            clip = rows[start : end + 1]

            phase_values = [row.phase_coarse for row in clip]
            if phase_values[0] is not None and all(value == phase_values[0] for value in phase_values):
                ordinal += 1
                label = phase_values[0]
                samples.append(
                    make_sample(
                        task="clip_current_phase_recognition",
                        sample_type="stable_clip",
                        rows=rows,
                        context_start=start,
                        context_end=end,
                        lead_time=0,
                        horizon=clip_sec,
                        target_start=start,
                        target_end=end,
                        question=(
                            "What ESD phase is shown throughout this 5-second clip?"
                            + one_of_suffix(PHASE_COARSE_LABELS)
                        ),
                        answer=label,
                        target_label=label,
                        current_label=label,
                        event_id=f"{segment_id}:current_phase:{start}",
                        quality_rule=(
                            f"all {clip_sec} frames have the same non-transition "
                            "coarse phase label"
                        ),
                        ordinal=ordinal,
                    )
                )

            risk_values = [row.bleeding_risk for row in clip]
            if risk_values[0] is not None and all(value == risk_values[0] for value in risk_values):
                ordinal += 1
                label = risk_values[0]
                samples.append(
                    make_sample(
                        task="clip_bleeding_risk_assessment",
                        sample_type="stable_clip",
                        rows=rows,
                        context_start=start,
                        context_end=end,
                        lead_time=0,
                        horizon=clip_sec,
                        target_start=start,
                        target_end=end,
                        question=(
                            "What is the bleeding risk level in this 5-second clip?"
                            + one_of_suffix(BLEEDING_RISK_LABELS)
                        ),
                        answer=label,
                        target_label=label,
                        current_label=label,
                        event_id=f"{segment_id}:current_risk:{start}",
                        quality_rule=f"all {clip_sec} frames have the same bleeding risk label",
                        ordinal=ordinal,
                    )
                )

            hemo_sets = [set(row.hemostasis_coarse) for row in clip]
            hemo_union = set().union(*hemo_sets)
            if not hemo_union:
                ordinal += 1
                label = "No evident bleeding-management activity"
                samples.append(
                    make_sample(
                        task="clip_bleeding_management_recognition",
                        sample_type="stable_clip",
                        rows=rows,
                        context_start=start,
                        context_end=end,
                        lead_time=0,
                        horizon=clip_sec,
                        target_start=start,
                        target_end=end,
                        question=(
                            "What bleeding-management activity is occurring in "
                            "this 5-second clip?"
                            + one_of_suffix(HEMOSTASIS_COARSE_LABELS + [NO_HEMOSTASIS_ACTIVITY])
                        ),
                        answer=label,
                        target_label=label,
                        current_label=label,
                        event_id=f"{segment_id}:current_hemo:none:{start}",
                        quality_rule=f"no hemostasis-management label appears in any of the {clip_sec} frames",
                        ordinal=ordinal,
                    )
                )
            elif len(hemo_union) == 1:
                label = next(iter(hemo_union))
                positive_frames = sum(label in hemo_set for hemo_set in hemo_sets)
                if positive_frames >= 3:
                    ordinal += 1
                    samples.append(
                        make_sample(
                            task="clip_bleeding_management_recognition",
                            sample_type="stable_clip",
                            rows=rows,
                            context_start=start,
                            context_end=end,
                            lead_time=0,
                            horizon=clip_sec,
                            target_start=start,
                            target_end=end,
                            question=(
                                "What bleeding-management activity is occurring "
                                "in this 5-second clip?"
                                + one_of_suffix(HEMOSTASIS_COARSE_LABELS + [NO_HEMOSTASIS_ACTIVITY])
                            ),
                            answer=label,
                            target_label=label,
                            current_label=label,
                            event_id=f"{segment_id}:current_hemo:{label}:{start}",
                            quality_rule=(
                                "only one coarse bleeding-management class appears "
                                f"in the clip and it is present in >= 3/{clip_sec} frames"
                            ),
                            ordinal=ordinal,
                        )
                    )

    return balanced_cap(samples, max_per_label=max_samples_per_label, rng=rng)


def extract_binary_event_task(
    *,
    by_segment: dict[str, list[RowRecord]],
    task: str,
    target_label: str,
    label_present: Callable[[RowRecord], bool],
    question_template: str,
    context_sec: int,
    lead_times: list[int],
    min_event_duration: int,
    negative_ratio: float,
    rng: random.Random,
) -> list[TemporalSample]:
    positives: list[TemporalSample] = []
    negative_candidates: list[TemporalSample] = []
    ordinal = 0

    for segment_id, rows in by_segment.items():
        values = [label_present(row) for row in rows]
        for onset, end, active in bool_runs(values):
            if not active:
                continue
            event_len = end - onset + 1
            if event_len < min_event_duration:
                continue
            for lead in lead_times:
                anchor = onset - lead
                context_start = anchor - context_sec + 1
                context_end = anchor
                if not contiguous_context(rows, context_start, context_end):
                    continue
                if not all_absent(values, context_start, context_end):
                    continue
                ordinal += 1
                positives.append(
                    make_sample(
                        task=task,
                        sample_type="positive",
                        rows=rows,
                        context_start=context_start,
                        context_end=context_end,
                        lead_time=lead,
                        horizon=lead,
                        target_start=onset,
                        target_end=onset + min_event_duration - 1,
                        question=question_template.format(
                            target_label=target_label, horizon=lead
                        ),
                        answer="Yes",
                        target_label=target_label,
                        current_label="target_absent_in_context",
                        event_id=f"{segment_id}:{target_label}:{onset}",
                        quality_rule=(
                            f"target absent for {context_sec}s context; target onset "
                            f"exactly {lead}s after context; target persists >= "
                            f"{min_event_duration}s"
                        ),
                        ordinal=ordinal,
                    )
                )

        # Negatives are stable target-absent contexts with no target in the exact
        # future horizon and one extra second of guard time when available.
        for lead in lead_times:
            for anchor in range(context_sec - 1, len(rows) - lead):
                context_start = anchor - context_sec + 1
                context_end = anchor
                guard_end = min(len(rows) - 1, anchor + lead + 1)
                if not contiguous_context(rows, context_start, guard_end):
                    continue
                if not all_absent(values, context_start, guard_end):
                    continue
                ordinal += 1
                negative_candidates.append(
                    make_sample(
                        task=task,
                        sample_type="negative",
                        rows=rows,
                        context_start=context_start,
                        context_end=context_end,
                        lead_time=lead,
                        horizon=lead,
                        target_start=None,
                        target_end=None,
                        question=question_template.format(
                            target_label=target_label, horizon=lead
                        ),
                        answer="No",
                        target_label=target_label,
                        current_label="target_absent_in_context",
                        event_id=f"{segment_id}:{target_label}:negative:{anchor}",
                        quality_rule=(
                            f"target absent for {context_sec}s context and next "
                            f"{lead}s, with 1s guard when available"
                        ),
                        ordinal=ordinal,
                    )
                )

    max_negatives = int(round(len(positives) * negative_ratio))
    if max_negatives < len(negative_candidates):
        negatives = rng.sample(negative_candidates, max_negatives)
    else:
        negatives = negative_candidates
    return positives + negatives


def phase_value(row: RowRecord) -> str | None:
    return row.phase_coarse


def bleeding_value(row: RowRecord) -> str | None:
    return row.bleeding_risk


def extract_phase_next_task(
    *,
    by_segment: dict[str, list[RowRecord]],
    context_sec: int,
    lead_times: list[int],
    min_phase_duration: int,
    max_transition_gap_sec: int,
) -> list[TemporalSample]:
    samples: list[TemporalSample] = []
    ordinal = 0

    for segment_id, rows in by_segment.items():
        phase_seq = [row.phase_coarse for row in rows]
        runs: list[tuple[int, int, str | None]] = []
        i = 0
        while i < len(phase_seq):
            j = i + 1
            while j < len(phase_seq) and phase_seq[j] == phase_seq[i]:
                j += 1
            runs.append((i, j - 1, phase_seq[i]))
            i = j

        for run_idx, (prev_start, prev_end, prev_phase) in enumerate(runs):
            if prev_phase is None or prev_end - prev_start + 1 < min_phase_duration:
                continue
            gap = 0
            next_run_idx = run_idx + 1
            while next_run_idx < len(runs) and runs[next_run_idx][2] is None:
                gap += runs[next_run_idx][1] - runs[next_run_idx][0] + 1
                next_run_idx += 1
            if gap > max_transition_gap_sec or next_run_idx >= len(runs):
                continue
            next_start, next_end, next_phase = runs[next_run_idx]
            if (
                next_phase is None
                or next_phase == prev_phase
                or next_end - next_start + 1 < min_phase_duration
            ):
                continue

            for lead in lead_times:
                anchor = next_start - lead
                context_start = anchor - context_sec + 1
                context_end = anchor
                if not all_equal(rows, context_start, context_end, phase_value, prev_phase):
                    continue
                if not stable_label_after(
                    rows, next_start, next_phase, phase_value, min_phase_duration
                ):
                    continue
                ordinal += 1
                samples.append(
                    make_sample(
                        task="phase_next_prediction",
                        sample_type="positive",
                        rows=rows,
                        context_start=context_start,
                        context_end=context_end,
                        lead_time=lead,
                        horizon=lead,
                        target_start=next_start,
                        target_end=next_start + min_phase_duration - 1,
                        question=(
                            f"What ESD phase is expected to begin within the next "
                            f"{lead} seconds?"
                            + one_of_suffix(PHASE_COARSE_LABELS)
                        ),
                        answer=next_phase,
                        target_label=next_phase,
                        current_label=prev_phase,
                        event_id=f"{segment_id}:phase:{prev_phase}->{next_phase}:{next_start}",
                        quality_rule=(
                            f"current phase stable for {context_sec}s context; next "
                            f"phase starts exactly {lead}s later and persists >= "
                            f"{min_phase_duration}s; ignored transition gap <= "
                            f"{max_transition_gap_sec}s"
                        ),
                        ordinal=ordinal,
                    )
                )
    return samples


def extract_risk_escalation_task(
    *,
    by_segment: dict[str, list[RowRecord]],
    context_sec: int,
    lead_times: list[int],
    min_high_duration: int,
    negative_ratio: float,
    rng: random.Random,
) -> list[TemporalSample]:
    positives: list[TemporalSample] = []
    negative_candidates: list[TemporalSample] = []
    ordinal = 0

    for segment_id, rows in by_segment.items():
        is_high = [row.bleeding_risk == HIGH_RISK for row in rows]
        is_low = [row.bleeding_risk == LOW_RISK for row in rows]
        for onset, end, active in bool_runs(is_high):
            if not active or end - onset + 1 < min_high_duration:
                continue
            for lead in lead_times:
                anchor = onset - lead
                context_start = anchor - context_sec + 1
                context_end = anchor
                if not contiguous_context(rows, context_start, context_end):
                    continue
                if not all(is_low[i] for i in range(context_start, context_end + 1)):
                    continue
                ordinal += 1
                positives.append(
                    make_sample(
                        task="bleeding_risk_escalation_prediction",
                        sample_type="positive",
                        rows=rows,
                        context_start=context_start,
                        context_end=context_end,
                        lead_time=lead,
                        horizon=lead,
                        target_start=onset,
                        target_end=onset + min_high_duration - 1,
                        question=(
                            f"Will the bleeding risk become high within the next "
                            f"{lead} seconds?"
                            + yes_no_suffix()
                        ),
                        answer="Yes",
                        target_label=HIGH_RISK,
                        current_label=LOW_RISK,
                        event_id=f"{segment_id}:risk:{onset}",
                        quality_rule=(
                            f"context is Low Bleeding Risk for {context_sec}s; "
                            f"High Bleeding Risk starts exactly {lead}s later and "
                            f"persists >= {min_high_duration}s"
                        ),
                        ordinal=ordinal,
                    )
                )

        for lead in lead_times:
            for anchor in range(context_sec - 1, len(rows) - lead):
                context_start = anchor - context_sec + 1
                context_end = anchor
                guard_end = min(len(rows) - 1, anchor + lead + 1)
                if not contiguous_context(rows, context_start, guard_end):
                    continue
                if not all(is_low[i] for i in range(context_start, context_end + 1)):
                    continue
                if any(is_high[i] for i in range(anchor + 1, guard_end + 1)):
                    continue
                ordinal += 1
                negative_candidates.append(
                    make_sample(
                        task="bleeding_risk_escalation_prediction",
                        sample_type="negative",
                        rows=rows,
                        context_start=context_start,
                        context_end=context_end,
                        lead_time=lead,
                        horizon=lead,
                        target_start=None,
                        target_end=None,
                        question=(
                            f"Will the bleeding risk become high within the next "
                            f"{lead} seconds?"
                            + yes_no_suffix()
                        ),
                        answer="No",
                        target_label=HIGH_RISK,
                        current_label=LOW_RISK,
                        event_id=f"{segment_id}:risk:negative:{anchor}",
                        quality_rule=(
                            f"context is Low Bleeding Risk for {context_sec}s; no "
                            f"High Bleeding Risk in next {lead}s, with 1s guard "
                            f"when available"
                        ),
                        ordinal=ordinal,
                    )
                )

    max_negatives = int(round(len(positives) * negative_ratio))
    if max_negatives < len(negative_candidates):
        negatives = rng.sample(negative_candidates, max_negatives)
    else:
        negatives = negative_candidates
    return positives + negatives


def extract_binary_temporal_grounding_task(
    *,
    by_segment: dict[str, list[RowRecord]],
    task: str,
    target_label: str,
    label_present: Callable[[RowRecord], bool],
    clip_is_unambiguous: Callable[[list[RowRecord], str], bool],
    clip_sec: int,
    min_after_onset: int,
    max_samples_per_label: int,
    rng: random.Random,
) -> list[TemporalSample]:
    samples: list[TemporalSample] = []
    ordinal = 0
    valid_offsets = range(1, clip_sec - min_after_onset + 1)

    for segment_id, rows in by_segment.items():
        values = [label_present(row) for row in rows]
        for onset, end, active in bool_runs(values):
            if not active or end - onset + 1 < min_after_onset:
                continue
            for offset in valid_offsets:
                start = onset - offset
                clip_end = start + clip_sec - 1
                if not contiguous_context(rows, start, clip_end):
                    continue
                if any(values[start:onset]):
                    continue
                if not all(values[onset : onset + min_after_onset]):
                    continue
                clip = rows[start : clip_end + 1]
                if not clip_is_unambiguous(clip, target_label):
                    continue
                ordinal += 1
                onset_second = offset + 1
                samples.append(
                    make_sample(
                        task=task,
                        sample_type="temporal_grounding",
                        rows=rows,
                        context_start=start,
                        context_end=clip_end,
                        lead_time=0,
                        horizon=clip_sec,
                        target_start=onset,
                        target_end=onset + min_after_onset - 1,
                        question=(
                            f"At which second in this 5-second clip does "
                            f"{target_label} start?"
                            + second_suffix()
                        ),
                        answer=f"second {onset_second}",
                        target_label=target_label,
                        current_label="target_onset_within_clip",
                        event_id=f"{segment_id}:grounding:{target_label}:{onset}",
                        quality_rule=(
                            f"target absent before onset within clip; target starts "
                            f"at second {onset_second} and persists >= "
                            f"{min_after_onset}s; clip contains no competing target "
                            "category for this task"
                        ),
                        ordinal=ordinal,
                    )
                )

    return balanced_cap(samples, max_per_label=max_samples_per_label, rng=rng)


def hemostasis_clip_unambiguous(clip: list[RowRecord], target_label: str) -> bool:
    allowed = {target_label}
    for row in clip:
        row_labels = set(row.hemostasis_coarse)
        if not row_labels:
            continue
        if row_labels != allowed:
            return False
    return True


def instrument_clip_unambiguous(clip: list[RowRecord], target_label: str) -> bool:
    allowed = {target_label}
    for row in clip:
        row_labels = set(row.instruments)
        if not row_labels:
            continue
        if row_labels != allowed:
            return False
    return True


def bleeding_risk_clip_unambiguous(clip: list[RowRecord], target_label: str) -> bool:
    seen = {row.bleeding_risk for row in clip if row.bleeding_risk is not None}
    return seen.issubset({LOW_RISK, target_label}) and target_label in seen


def extract_phase_transition_grounding_task(
    *,
    by_segment: dict[str, list[RowRecord]],
    clip_sec: int,
    min_after_onset: int,
    max_samples_per_label: int,
    rng: random.Random,
) -> list[TemporalSample]:
    samples: list[TemporalSample] = []
    ordinal = 0
    valid_offsets = range(1, clip_sec - min_after_onset + 1)

    for segment_id, rows in by_segment.items():
        phases = [row.phase_coarse for row in rows]
        for onset in range(1, len(rows)):
            next_phase = phases[onset]
            prev_phase = phases[onset - 1]
            if next_phase is None or prev_phase is None or next_phase == prev_phase:
                continue
            for offset in valid_offsets:
                start = onset - offset
                clip_end = start + clip_sec - 1
                if not contiguous_context(rows, start, clip_end):
                    continue
                if any(phases[i] != prev_phase for i in range(start, onset)):
                    continue
                if any(phases[i] != next_phase for i in range(onset, onset + min_after_onset)):
                    continue
                if any(
                    phase not in {prev_phase, next_phase}
                    for phase in phases[start : clip_end + 1]
                ):
                    continue
                ordinal += 1
                onset_second = offset + 1
                samples.append(
                    make_sample(
                        task="phase_transition_temporal_grounding",
                        sample_type="temporal_grounding",
                        rows=rows,
                        context_start=start,
                        context_end=clip_end,
                        lead_time=0,
                        horizon=clip_sec,
                        target_start=onset,
                        target_end=onset + min_after_onset - 1,
                        question=(
                            f"At which second in this 5-second clip does the phase "
                            f"change to {next_phase}?"
                            + second_suffix()
                        ),
                        answer=f"second {onset_second}",
                        target_label=next_phase,
                        current_label=prev_phase,
                        event_id=f"{segment_id}:phase_grounding:{prev_phase}->{next_phase}:{onset}",
                        quality_rule=(
                            f"clip contains one clean phase transition from "
                            f"{prev_phase} to {next_phase}; new phase starts at "
                            f"second {onset_second} and persists >= {min_after_onset}s"
                        ),
                        ordinal=ordinal,
                    )
                )

    return balanced_cap(samples, max_per_label=max_samples_per_label, rng=rng)


def write_outputs(samples: list[TemporalSample], output_dir: Path, args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "temporal_subset_manifest.jsonl"
    csv_path = output_dir / "temporal_subset_manifest.csv"
    report_path = output_dir / "temporal_subset_report.md"

    fields = list(asdict(samples[0]).keys()) if samples else list(TemporalSample.__annotations__)
    with jsonl_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(asdict(sample), ensure_ascii=False) + "\n")

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for sample in samples:
            writer.writerow(asdict(sample))

    task_counts = Counter(sample.task for sample in samples)
    task_type_counts = Counter((sample.task, sample.sample_type) for sample in samples)
    label_counts = Counter((sample.task, sample.target_label, sample.sample_type) for sample in samples)
    lead_counts = Counter((sample.task, sample.lead_time_sec, sample.sample_type) for sample in samples)
    patient_counts = Counter((sample.task, sample.patient_id) for sample in samples)

    lines: list[str] = []
    lines.append("# Temporal Subset Extraction Report")
    lines.append("")
    lines.append("## Source and Rules")
    lines.append("")
    lines.append(f"- Source Excel dirs: `{', '.join(args.excel_dirs)}`")
    lines.append(f"- Context window: `{args.context_sec}` seconds at 1 FPS")
    lines.append(f"- Given-clip window: `{args.clip_sec}` seconds at 1 FPS")
    lines.append(f"- Anticipation lead time: `{args.lead_times}` seconds")
    lines.append("- Default temporal design uses 5 observed frames and a fixed 5-second lead time.")
    lines.append("- `Transition` is ignored for phase taxonomy and is not used as a target phase.")
    lines.append("- Samples crossing source Excel boundaries are never generated.")
    lines.append("- Positive event samples require clean absence in context and minimum future persistence.")
    lines.append("- Current-clip understanding samples require stable labels across the 5-second clip or a single dominant hemostasis-management category.")
    lines.append("- Temporal-grounding samples require one clean onset inside the 5-second clip.")
    lines.append("- Binary negative samples are balanced against positives and include a 1-second guard when available.")
    lines.append("- `split_key` is the patient id and should be used for patient-wise splitting.")
    lines.append("")
    lines.append("## Output Files")
    lines.append("")
    lines.append(f"- JSONL: `{jsonl_path.name}`")
    lines.append(f"- CSV: `{csv_path.name}`")
    lines.append("")
    lines.append("## Overall Counts")
    lines.append("")
    lines.append(f"- Total samples: `{len(samples)}`")
    lines.append("")
    lines.append("| Task | Samples | Positive | Negative | Other |")
    lines.append("|---|---:|---:|---:|---:|")
    for task, count in sorted(task_counts.items()):
        pos = task_type_counts.get((task, "positive"), 0)
        neg = task_type_counts.get((task, "negative"), 0)
        other = count - pos - neg
        lines.append(f"| {task} | {count} | {pos} | {neg} | {other} |")
    lines.append("")
    lines.append("## Label Counts")
    lines.append("")
    lines.append("| Task | Target Label | Type | Samples |")
    lines.append("|---|---|---|---:|")
    for (task, label, sample_type), count in sorted(label_counts.items()):
        lines.append(f"| {task} | {label} | {sample_type} | {count} |")
    lines.append("")
    lines.append("## Lead-Time Counts")
    lines.append("")
    lines.append("| Task | Lead Time (s) | Type | Samples |")
    lines.append("|---|---:|---|---:|")
    for (task, lead, sample_type), count in sorted(lead_counts.items()):
        lines.append(f"| {task} | {lead} | {sample_type} | {count} |")
    lines.append("")
    lines.append("## Patient Coverage")
    lines.append("")
    lines.append("| Task | Patients | Samples | Top Patients |")
    lines.append("|---|---:|---:|---|")
    for task in sorted(task_counts):
        per_patient = Counter(
            patient for (task_name, patient), count in patient_counts.items() if task_name == task for _ in range(count)
        )
        top = ", ".join(f"{patient}:{count}" for patient, count in per_patient.most_common(8))
        lines.append(f"| {task} | {len(per_patient)} | {sum(per_patient.values())} | {top} |")
    lines.append("")
    lines.append("## Recommended Use")
    lines.append("")
    lines.append("- Use `patient_id` / `split_key` for splitting; never split by sample row.")
    lines.append("- Report anticipation, current-clip understanding, and temporal-grounding tasks separately.")
    lines.append("- For temporal grounding, report onset-second accuracy in addition to answer accuracy.")
    lines.append("- Treat generated rationale text as a later template layer; this manifest only provides auditable labels.")
    lines.append("- For paper claims, call these 5-second, second-level temporal reasoning tasks, not frame-accurate 30 FPS forecasting.")
    lines.append("")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    lead_times = [int(value) for value in args.lead_times.split(",") if value.strip()]
    if not lead_times or any(lead < 1 or lead > 5 for lead in lead_times):
        raise ValueError("--lead-times must contain integers from 1 to 5 only")
    if args.context_sec < 1:
        raise ValueError("--context-sec must be >= 1")

    excel_paths: list[Path] = []
    for excel_dir in args.excel_dirs:
        folder = Path(excel_dir)
        if not folder.exists():
            raise FileNotFoundError(f"Excel folder not found: {folder}")
        excel_paths.extend(path for path in sorted(folder.glob("*.xlsx")) if not path.name.startswith("~$"))
    if not excel_paths:
        raise FileNotFoundError("No source Excel files found")

    rng = random.Random(args.seed)
    by_segment = load_records(excel_paths)

    samples: list[TemporalSample] = []
    samples.extend(
        extract_current_clip_understanding_tasks(
            by_segment=by_segment,
            clip_sec=args.clip_sec,
            clip_stride_sec=args.clip_stride_sec,
            max_samples_per_label=args.max_samples_per_label,
            rng=rng,
        )
    )
    samples.extend(
        extract_phase_next_task(
            by_segment=by_segment,
            context_sec=args.context_sec,
            lead_times=lead_times,
            min_phase_duration=3,
            max_transition_gap_sec=args.max_transition_gap_sec,
        )
    )
    samples.extend(
        extract_risk_escalation_task(
            by_segment=by_segment,
            context_sec=args.context_sec,
            lead_times=lead_times,
            min_high_duration=3,
            negative_ratio=args.negative_ratio,
            rng=rng,
        )
    )

    hemo_targets = [
        "Bleeding Assessment and Localization",
        "Preventive Vessel Treatment",
        "Field Clearing and Exposure",
        ACTIVE_HEMOSTASIS,
    ]
    for target in hemo_targets:
        samples.extend(
            extract_binary_event_task(
                by_segment=by_segment,
                task="bleeding_management_event_onset_prediction",
                target_label=target,
                label_present=lambda row, target=target: target in row.hemostasis_coarse,
                question_template=(
                    "Will {target_label} start within the next {horizon} seconds?"
                    + yes_no_suffix()
                ),
                context_sec=args.context_sec,
                lead_times=lead_times,
                min_event_duration=2,
                negative_ratio=args.negative_ratio,
                rng=rng,
            )
        )

    grounding_targets = [
        "Bleeding Assessment and Localization",
        "Preventive Vessel Treatment",
        "Field Clearing and Exposure",
        ACTIVE_HEMOSTASIS,
    ]
    for target in grounding_targets:
        samples.extend(
            extract_binary_temporal_grounding_task(
                by_segment=by_segment,
                task="bleeding_management_temporal_grounding",
                target_label=target,
                label_present=lambda row, target=target: target in row.hemostasis_coarse,
                clip_is_unambiguous=hemostasis_clip_unambiguous,
                clip_sec=args.clip_sec,
                min_after_onset=2,
                max_samples_per_label=args.max_samples_per_label,
                rng=rng,
            )
        )

    samples.extend(
        extract_binary_temporal_grounding_task(
            by_segment=by_segment,
            task="bleeding_risk_temporal_grounding",
            target_label=HIGH_RISK,
            label_present=lambda row: row.bleeding_risk == HIGH_RISK,
            clip_is_unambiguous=bleeding_risk_clip_unambiguous,
            clip_sec=args.clip_sec,
            min_after_onset=2,
            max_samples_per_label=args.max_samples_per_label,
            rng=rng,
        )
    )

    for target in INSTRUMENT_LABELS:
        samples.extend(
            extract_binary_temporal_grounding_task(
                by_segment=by_segment,
                task="instrument_temporal_grounding",
                target_label=target,
                label_present=lambda row, target=target: target in row.instruments,
                clip_is_unambiguous=instrument_clip_unambiguous,
                clip_sec=args.clip_sec,
                min_after_onset=2,
                max_samples_per_label=args.max_samples_per_label,
                rng=rng,
            )
        )

    samples.extend(
        extract_phase_transition_grounding_task(
            by_segment=by_segment,
            clip_sec=args.clip_sec,
            min_after_onset=2,
            max_samples_per_label=args.max_samples_per_label,
            rng=rng,
        )
    )

    for target in INSTRUMENT_LABELS:
        samples.extend(
            extract_binary_event_task(
                by_segment=by_segment,
                task="instrument_appearance_prediction",
                target_label=target,
                label_present=lambda row, target=target: target in row.instruments,
                question_template=(
                    "Will {target_label} appear within the next {horizon} seconds?"
                    + yes_no_suffix()
                ),
                context_sec=args.context_sec,
                lead_times=lead_times,
                min_event_duration=2,
                negative_ratio=args.negative_ratio,
                rng=rng,
            )
        )

    samples = sorted(
        samples,
        key=lambda sample: (
            sample.task,
            sample.patient_id,
            sample.segment_id,
            sample.context_start_sec,
            sample.lead_time_sec,
            sample.target_label,
            sample.sample_type,
        ),
    )
    write_outputs(samples, Path(args.output_dir), args)
    print(f"Wrote {len(samples)} samples to {args.output_dir}")


if __name__ == "__main__":
    main()
