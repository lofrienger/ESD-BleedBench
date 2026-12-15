#!/usr/bin/env python3
"""Prompt template bank for ESD MLLM training question diversification."""

from __future__ import annotations

import hashlib

from esd_schema import (
    BLEEDING_RISK_LABELS,
    HEMOSTASIS_COARSE_LABELS,
    INSTRUMENT_LABELS,
    NO_HEMOSTASIS_ACTIVITY,
    PHASE_COARSE_LABELS,
    POINT_TASK,
)


TRAIN_DIVERSIFIED_PROMPT_VARIANT = "train_diversified_v1"
NUM_TRAIN_QUESTION_VARIANTS = 5


def stable_variant_id(key: str, modulo: int = NUM_TRAIN_QUESTION_VARIANTS) -> int:
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % modulo


def options(labels: list[str]) -> str:
    return "; ".join(labels)


def one_of_instruction(labels: list[str]) -> str:
    return f"Answer with one of: {options(labels)}."


def yes_no_instruction() -> str:
    return "Answer with exactly one of: Yes; No."


def seconds_instruction() -> str:
    return "Answer with exactly one of: second 1; second 2; second 3; second 4; second 5."


TEMPLATES: dict[str, list[str]] = {
    "frame_bleeding_risk_recognition": [
        "What is the bleeding risk level in this frame? {choice} Return exactly one option from the list. Do not explain.",
        "Classify this frame's bleeding risk. Valid labels: {options}. Return only the canonical label.",
        "Choose the bleeding-risk label for this ESD frame from: {options}. Do not add explanation.",
        "Based on this frame, identify the bleeding risk category. {choice} Answer with the label only.",
        "Select the best bleeding-risk class for this image. Options: {options}. Return exactly one option.",
    ],
    "frame_phase_recognition": [
        "What ESD phase is shown in this frame? {choice} Return exactly one option from the list. Do not explain.",
        "Classify the current ESD procedural phase in this image. Valid labels: {options}. Return only the label.",
        "Which coarse ESD phase does this frame show? Choose from: {options}. Do not explain.",
        "Identify the surgical workflow phase visible in this frame. {choice} Answer with one canonical label.",
        "Select the best ESD phase label for this image from: {options}. Return exactly one option.",
    ],
    "frame_hemostasis_management_recognition": [
        "What bleeding-management activity is shown in this frame? {choice} Return exactly one option from the list. Do not explain.",
        "Classify the hemostasis-management activity visible in this image. Valid labels: {options}. Return only the label.",
        "Which bleeding-management action best describes this frame? Choose from: {options}. Do not explain.",
        "Identify the current bleeding-management state in this ESD frame. {choice} Answer with one canonical label.",
        "Select the best hemostasis-management label for this frame from: {options}. Return exactly one option.",
    ],
    "frame_instrument_recognition": [
        "Which surgical instruments are visible in this frame? Answer with zero or more of: {options}. If none are visible, answer None. Return only canonical names separated by commas, or None. Do not explain.",
        "List the target instruments visible in this image. Valid instruments: {options}. If no target instrument is visible, return None. Do not explain.",
        "Identify all visible target instruments in this frame from: {options}. Return comma-separated labels, or None.",
        "Which of these instruments can be seen: {options}? Answer with canonical labels separated by commas, or None.",
        "Select every visible instrument label for this frame. Choices: {options}. If none apply, answer None. Do not explain.",
    ],
    POINT_TASK: [
        "Where is the bleeding source point in this frame? Answer only as [x, y]{coordinate_note}. Do not explain.",
        "Locate the bleeding source point. Return only the coordinate [x, y]{coordinate_note}.",
        "Give the bleeding-source point coordinate for this frame as [x, y]{coordinate_note}. Do not add text.",
        "Mark the likely bleeding source in this image. Answer strictly as [x, y]{coordinate_note}.",
        "Return the point location of the bleeding source as [x, y]{coordinate_note}. No explanation.",
    ],
    "clip_current_phase_recognition": [
        "What ESD phase is shown throughout this 5-second clip? {choice} Return exactly one option from the list. Do not explain.",
        "Classify the consistent ESD phase across this 5-second clip. Valid labels: {options}. Return only the label.",
        "Which coarse ESD phase best describes this clip? Choose from: {options}. Do not explain.",
        "Identify the ESD phase present across these five frames. {choice} Answer with one canonical label.",
        "Select the phase label for this 5-second ESD clip from: {options}. Return exactly one option.",
    ],
    "clip_bleeding_risk_assessment": [
        "What is the bleeding risk level in this 5-second clip? {choice} Return exactly one option from the list. Do not explain.",
        "Assess the bleeding risk across this 5-second clip. Valid labels: {options}. Return only the label.",
        "Which bleeding-risk category best fits this clip? Choose from: {options}. Do not explain.",
        "Classify this 5-second ESD clip by bleeding risk. {choice} Answer with one canonical label.",
        "Select the bleeding-risk label for these five frames from: {options}. Return exactly one option.",
    ],
    "clip_bleeding_management_recognition": [
        "What bleeding-management activity is occurring in this 5-second clip? {choice} Return exactly one option from the list. Do not explain.",
        "Classify the bleeding-management activity across this clip. Valid labels: {options}. Return only the label.",
        "Which hemostasis-management state best describes these five frames? Choose from: {options}. Do not explain.",
        "Identify the bleeding-management activity present in this 5-second clip. {choice} Answer with one canonical label.",
        "Select the best clip-level bleeding-management label from: {options}. Return exactly one option.",
    ],
    "bleeding_risk_escalation_prediction": [
        "Will the bleeding risk become high within the next {horizon} seconds? {yes_no} Do not explain.",
        "In the next {horizon} seconds, will the bleeding risk escalate to high? Answer only Yes or No.",
        "Predict whether High Bleeding Risk will start within {horizon} seconds. Valid answers: Yes; No.",
        "Does this context indicate a transition to High Bleeding Risk within the next {horizon} seconds? Return exactly Yes or No.",
        "Based on this context clip, will bleeding risk become high within {horizon} seconds? Answer Yes or No only.",
    ],
    "bleeding_management_event_onset_prediction": [
        "Will {target_label} start within the next {horizon} seconds? {yes_no} Do not explain.",
        "In the next {horizon} seconds, will {target_label} begin? Answer only Yes or No.",
        "Predict whether {target_label} will start within {horizon} seconds. Valid answers: Yes; No.",
        "Does the context indicate onset of {target_label} within the next {horizon} seconds? Return exactly Yes or No.",
        "Based on these frames, will {target_label} start within {horizon} seconds? Answer Yes or No only.",
    ],
    "instrument_appearance_prediction": [
        "Will {target_label} appear within the next {horizon} seconds? {yes_no} Do not explain.",
        "In the next {horizon} seconds, will {target_label} become visible? Answer only Yes or No.",
        "Predict whether {target_label} will appear within {horizon} seconds. Valid answers: Yes; No.",
        "Does the target instrument {target_label} appear in the upcoming {horizon}-second horizon? Return exactly Yes or No.",
        "Based on this context clip, will {target_label} appear within {horizon} seconds? Answer Yes or No only.",
    ],
    "phase_next_prediction": [
        "What ESD phase is expected to begin within the next {horizon} seconds? {choice} Return exactly one option from the list. Do not explain.",
        "Predict the next ESD phase that will start within {horizon} seconds. Valid labels: {options}. Return only the label.",
        "Which phase will begin in the next {horizon} seconds? Choose from: {options}. Do not explain.",
        "Based on this context clip, identify the upcoming ESD phase within {horizon} seconds. {choice} Answer with one canonical label.",
        "Select the phase expected to start within {horizon} seconds from: {options}. Return exactly one option.",
    ],
    "bleeding_risk_temporal_grounding": [
        "At which second in this 5-second clip does High Bleeding Risk start? {seconds} Do not explain.",
        "Identify the onset second of High Bleeding Risk in this clip. Valid answers: second 1; second 2; second 3; second 4; second 5.",
        "When does High Bleeding Risk begin in these five frames? Answer with one of: second 1; second 2; second 3; second 4; second 5.",
        "Select the second where High Bleeding Risk first appears. {seconds} Return only the second label.",
        "Ground the start of High Bleeding Risk in this 5-second clip. Answer exactly as second 1, second 2, second 3, second 4, or second 5.",
    ],
    "bleeding_management_temporal_grounding": [
        "At which second in this 5-second clip does {target_label} start? {seconds} Do not explain.",
        "Identify the onset second of {target_label} in this clip. Valid answers: second 1; second 2; second 3; second 4; second 5.",
        "When does {target_label} begin in these five frames? Answer with one of: second 1; second 2; second 3; second 4; second 5.",
        "Select the second where {target_label} first appears. {seconds} Return only the second label.",
        "Ground the start of {target_label} in this 5-second clip. Answer exactly as second 1, second 2, second 3, second 4, or second 5.",
    ],
    "instrument_temporal_grounding": [
        "At which second in this 5-second clip does {target_label} start? {seconds} Do not explain.",
        "Identify the first visible second of {target_label} in this clip. Valid answers: second 1; second 2; second 3; second 4; second 5.",
        "When does {target_label} first appear in these five frames? Answer with one of: second 1; second 2; second 3; second 4; second 5.",
        "Select the second where {target_label} becomes visible. {seconds} Return only the second label.",
        "Ground the appearance onset of {target_label} in this 5-second clip. Answer exactly as second 1, second 2, second 3, second 4, or second 5.",
    ],
    "phase_transition_temporal_grounding": [
        "At which second in this 5-second clip does the phase change to {target_label}? {seconds} Do not explain.",
        "Identify the second when the ESD phase transitions to {target_label}. Valid answers: second 1; second 2; second 3; second 4; second 5.",
        "When does the phase become {target_label} in these five frames? Answer with one of: second 1; second 2; second 3; second 4; second 5.",
        "Select the second where the phase changes to {target_label}. {seconds} Return only the second label.",
        "Ground the onset of phase {target_label} in this 5-second clip. Answer exactly as second 1, second 2, second 3, second 4, or second 5.",
    ],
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
    "frame_instrument_recognition": INSTRUMENT_LABELS,
}


def diversified_train_question(
    *,
    task: str,
    sample_id: str,
    target_label: str = "",
    horizon: int | str = 5,
    coordinate_space: str = "",
) -> tuple[str, int]:
    templates = TEMPLATES.get(task)
    if not templates:
        raise KeyError(f"No training prompt templates registered for task: {task}")
    variant_id = stable_variant_id(f"{task}|{sample_id}", len(templates))
    labels = TASK_LABELS.get(task, [])
    coordinate_note = (
        " using normalized 0-1000 image coordinates"
        if coordinate_space == "normalized_0_1000"
        else ""
    )
    question = templates[variant_id].format(
        choice=one_of_instruction(labels),
        options=options(labels),
        yes_no=yes_no_instruction(),
        seconds=seconds_instruction(),
        target_label=target_label,
        horizon=horizon,
        coordinate_note=coordinate_note,
    )
    return question, variant_id
