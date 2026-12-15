#!/usr/bin/env python3
"""Shared schema, taxonomy, and helpers for the local ESD MLLM pipeline."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


DEFAULT_EXCEL_DIRS = ("excel_0517", "unverified_rebuilt_from_raw")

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
}

PHASE_COARSE_LABELS = [
    "Lesion Delineation",
    "Submucosal Injection",
    "Circumferential Incision",
    "Submucosal Dissection",
    "Resection Bed Management",
    "Specimen Retrieval / Procedure Completion",
]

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

HEMOSTASIS_COARSE_LABELS = [
    "Bleeding Assessment and Localization",
    "Preventive Vessel Treatment",
    "Field Clearing and Exposure",
    "Active Hemostasis with Electrosurgical Knife/Forceps",
]

NO_HEMOSTASIS_ACTIVITY = "No evident bleeding-management activity"
NO_VISIBLE_INSTRUMENT = "None"
POINT_TASK = "frame_bleeding_source_point_localization"


def is_positive_cell(value: Any) -> bool:
    return str(value).strip() == "1"


def patient_id_from_segment(segment_id: str) -> str:
    match = re.match(r"^(P\d+)", segment_id, flags=re.IGNORECASE)
    return match.group(1).upper() if match else segment_id


def patient_sort_key(patient_id: str) -> tuple[int, str]:
    match = re.match(r"^P(\d+)$", patient_id, flags=re.IGNORECASE)
    if match:
        return int(match.group(1)), patient_id
    return 10**9, patient_id


def parse_frame_number(value: Any, fallback_second: int = 0) -> tuple[int, str]:
    text = "" if value is None else str(value)
    match = re.search(r"(\d+)", text)
    frame_number = int(match.group(1)) if match else fallback_second * 30
    return frame_number, frame_name(frame_number)


def frame_name(frame_number: int) -> str:
    return f"Frame{frame_number:05d}.png"


def frame_number_from_name(value: str) -> int:
    match = re.search(r"(\d+)", value)
    if not match:
        raise ValueError(f"Could not parse frame number from {value!r}")
    return int(match.group(1))


def image_rel_path(segment_id: str, frame: str) -> str:
    return f"images/{segment_id}/{frame}"


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_for_patient(patient_id: str, split: dict[str, list[str]]) -> str | None:
    for split_name, patients in split.items():
        if patient_id in set(patients):
            return split_name
    return None


def required_excel_headers() -> list[str]:
    return (
        BLEEDING_RISK_LABELS
        + HEMOSTASIS_FINE_LABELS
        + INSTRUMENT_LABELS
        + PHASE_FINE_LABELS
    )


def closed_set_question(task: str, labels: list[str]) -> str:
    options = "; ".join(labels)
    suffix = " Return exactly one option from the list. Do not explain."
    if task == "frame_bleeding_risk_recognition":
        return f"What is the bleeding risk level in this frame? Answer with one of: {options}.{suffix}"
    if task == "frame_phase_recognition":
        return f"What ESD phase is shown in this frame? Answer with one of: {options}.{suffix}"
    if task == "frame_hemostasis_management_recognition":
        return (
            "What bleeding-management activity is shown in this frame? "
            f"Answer with one of: {options}.{suffix}"
        )
    if task == "frame_instrument_recognition":
        return (
            "Which surgical instruments are visible in this frame? "
            f"Answer with zero or more of: {options}. If none are visible, answer None. "
            "Return only canonical instrument names separated by commas, or None. Do not explain."
        )
    return f"Answer with one of: {options}.{suffix}"


def open_question(task: str) -> str:
    questions = {
        "frame_bleeding_risk_recognition": "What is the bleeding risk level in this frame?",
        "frame_phase_recognition": "What ESD phase is shown in this frame?",
        "frame_hemostasis_management_recognition": (
            "What bleeding-management activity is shown in this frame?"
        ),
        "frame_instrument_recognition": "Which surgical instruments are visible in this frame?",
        POINT_TASK: (
            "Where is the bleeding source point in this frame? Answer only as [x, y]. "
            "Do not explain."
        ),
    }
    return questions.get(task, "Answer the question based on the visual content.")


def answer_instruments(labels: list[str]) -> str:
    return ", ".join(labels) if labels else NO_VISIBLE_INSTRUMENT
