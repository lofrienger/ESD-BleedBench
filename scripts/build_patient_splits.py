#!/usr/bin/env python3
"""Search a frozen patient-wise train/test split for the ESD MLLM benchmark."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from esd_schema import patient_sort_key, read_jsonl


SPLIT_SIZES = {"train": 18, "test": 4}
TARGET_PROPORTIONS = {"train": 18 / 22, "test": 4 / 22}
PROTOCOL_VERSION = "train_test_v2"
DEFAULT_SPLIT_SEARCH_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-manifest", default="annotations/frame_manifest.jsonl")
    parser.add_argument("--point-manifest", default="annotations/point_manifest.jsonl")
    parser.add_argument(
        "--temporal-manifest",
        default="temporal_subset_final/temporal_subset_manifest.jsonl",
        help="Falls back to temporal_subset_0517_v2 if this file does not exist.",
    )
    parser.add_argument("--output-json", default="splits/patient_split_final.json")
    parser.add_argument("--report", default="reports/split_balance_report.md")
    parser.add_argument("--min-test-point-patients", type=int, default=2)
    parser.add_argument("--min-test-point-samples", type=int, default=20)
    parser.add_argument(
        "--split-search-seed",
        type=int,
        default=DEFAULT_SPLIT_SEARCH_SEED,
        help="Recorded in output JSON for reproducibility (search is deterministic).",
    )
    return parser.parse_args()


def load_temporal(path: Path) -> tuple[list[dict[str, Any]], Path | None]:
    if path.exists():
        return read_jsonl(path), path
    fallback = Path("temporal_subset_0517_v2/temporal_subset_manifest.jsonl")
    if fallback.exists():
        return read_jsonl(fallback), fallback
    return [], None


def add_feature(features: dict[str, Counter[str]], patient: str, key: str, count: int = 1) -> None:
    features[patient][key] += count


def build_features(
    frame_rows: list[dict[str, Any]],
    point_rows: list[dict[str, Any]],
    temporal_rows: list[dict[str, Any]],
) -> tuple[list[str], dict[str, Counter[str]], dict[str, Counter[str]], set[str], set[str]]:
    features: dict[str, Counter[str]] = defaultdict(Counter)
    display: dict[str, Counter[str]] = defaultdict(Counter)
    patients: set[str] = set()
    point_patients: set[str] = set()

    for row in frame_rows:
        patient = row["patient_id"]
        patients.add(patient)
        if row.get("bleeding_risk"):
            add_feature(features, patient, f"risk::{row['bleeding_risk']}")
            display[patient][row["bleeding_risk"]] += 1
        if row.get("phase_coarse"):
            add_feature(features, patient, f"phase::{row['phase_coarse']}")
            display[patient][row["phase_coarse"]] += 1
        if row.get("hemostasis_eval_eligible") and row.get("hemostasis_coarse"):
            add_feature(features, patient, f"hemostasis::{row['hemostasis_coarse']}")
            display[patient][row["hemostasis_coarse"]] += 1
        for instrument in row.get("instruments", []):
            add_feature(features, patient, f"instrument::{instrument}")
            display[patient][instrument] += 1

    for row in point_rows:
        patient = row["patient_id"]
        patients.add(patient)
        point_patients.add(patient)
        add_feature(features, patient, "point::bleeding_source")
        display[patient]["Bleeding source point"] += 1

    for row in temporal_rows:
        patient = row["patient_id"]
        patients.add(patient)
        task = row["task"]
        label = row.get("target_label") or row.get("answer") or "unknown"
        sample_type = row.get("sample_type") or "unknown"
        add_feature(features, patient, f"temporal_task::{task}")
        add_feature(features, patient, f"temporal_target::{task}::{label}::{sample_type}")
        display[patient][f"temporal:{task}"] += 1

    return sorted(patients, key=patient_sort_key), features, display, point_patients, set(
        row["patient_id"] for row in point_rows
    )


def feature_patient_coverage(features: dict[str, Counter[str]]) -> dict[str, set[str]]:
    coverage: dict[str, set[str]] = defaultdict(set)
    for patient, counter in features.items():
        for key, count in counter.items():
            if count > 0:
                coverage[key].add(patient)
    return coverage


def feature_weight(key: str) -> float:
    if key.startswith("point::"):
        return 5.0
    if key.startswith(("risk::", "phase::", "hemostasis::", "instrument::")):
        return 3.0
    if key.startswith("temporal_task::"):
        return 2.0
    if key.startswith("temporal_target::"):
        return 0.7
    return 1.0


def sum_counter(group: tuple[str, ...], features: dict[str, Counter[str]]) -> Counter[str]:
    total: Counter[str] = Counter()
    for patient in group:
        total.update(features[patient])
    return total


def subtract_counters(total: Counter[str], part: Counter[str]) -> Counter[str]:
    result: Counter[str] = Counter(total)
    for key, value in part.items():
        result[key] -= value
    return result


def valid_split(
    *,
    split_counts: dict[str, Counter[str]],
    split_patients: dict[str, tuple[str, ...]],
    hard_features: list[str],
    point_patients: set[str],
    min_test_point_patients: int,
    min_test_point_samples: int,
) -> bool:
    for feature in hard_features:
        if any(split_counts[name].get(feature, 0) <= 0 for name in ("train", "test")):
            return False
    test_point_patients = sum(1 for patient in split_patients["test"] if patient in point_patients)
    if test_point_patients < min_test_point_patients:
        return False
    if split_counts["test"].get("point::bleeding_source", 0) < min_test_point_samples:
        return False
    return True


def split_score(split_counts: dict[str, Counter[str]], total_counts: Counter[str]) -> float:
    score = 0.0
    for feature, total in total_counts.items():
        if total <= 0:
            continue
        weight = feature_weight(feature)
        for split_name, target_prop in TARGET_PROPORTIONS.items():
            observed = split_counts[split_name].get(feature, 0) / total
            score += weight * abs(observed - target_prop)
    return score


def search_split(
    *,
    patients: list[str],
    features: dict[str, Counter[str]],
    point_patients: set[str],
    hard_features: list[str],
    min_test_point_patients: int,
    min_test_point_samples: int,
) -> tuple[dict[str, tuple[str, ...]], dict[str, Counter[str]], float] | None:
    expected = sum(SPLIT_SIZES.values())
    if len(patients) != expected:
        raise ValueError(f"Expected {expected} patients for fixed split sizes, got {len(patients)}")

    total_counts = sum_counter(tuple(patients), features)
    all_patients = set(patients)
    test_size = SPLIT_SIZES["test"]
    train_size = SPLIT_SIZES["train"]

    best: tuple[float, dict[str, tuple[str, ...]], dict[str, Counter[str]]] | None = None

    for test in itertools.combinations(patients, test_size):
        train = tuple(sorted(all_patients - set(test), key=patient_sort_key))
        if len(train) != train_size:
            continue
        split_patients = {
            "train": train,
            "test": tuple(sorted(test, key=patient_sort_key)),
        }
        split_counts = {
            "test": sum_counter(split_patients["test"], features),
        }
        split_counts["train"] = subtract_counters(total_counts, split_counts["test"])
        if not valid_split(
            split_counts=split_counts,
            split_patients=split_patients,
            hard_features=hard_features,
            point_patients=point_patients,
            min_test_point_patients=min_test_point_patients,
            min_test_point_samples=min_test_point_samples,
        ):
            continue
        score = split_score(split_counts, total_counts)
        if best is None or score < best[0] or (score == best[0] and test < best[1]["test"]):
            best = (score, split_patients, split_counts)

    if best is None:
        return None
    return best[1], best[2], best[0]


def choose_split(
    *,
    patients: list[str],
    features: dict[str, Counter[str]],
    point_patients: set[str],
    min_test_point_patients: int,
    min_test_point_samples: int,
) -> tuple[dict[str, tuple[str, ...]], dict[str, Counter[str]], float, list[str], str]:
    coverage = feature_patient_coverage(features)
    core_hard = [
        feature
        for feature, pats in sorted(coverage.items())
        if feature.startswith(("risk::", "phase::", "hemostasis::", "instrument::"))
        and len(pats) >= 3
    ]
    temporal_hard = [
        feature
        for feature, pats in sorted(coverage.items())
        if feature.startswith("temporal_task::") and len(pats) >= 3
    ]

    attempts = [
        ("core+temporal-task coverage", core_hard + temporal_hard, min_test_point_patients, min_test_point_samples),
        ("core coverage", core_hard, min_test_point_patients, min_test_point_samples),
        ("core coverage, relaxed point sample minimum", core_hard, min_test_point_patients, 1),
    ]
    for strategy, hard_features, point_patient_min, point_sample_min in attempts:
        result = search_split(
            patients=patients,
            features=features,
            point_patients=point_patients,
            hard_features=hard_features,
            min_test_point_patients=point_patient_min,
            min_test_point_samples=point_sample_min,
        )
        if result is not None:
            split_patients, split_counts, score = result
            return split_patients, split_counts, score, hard_features, strategy

    raise RuntimeError("Could not find a train/test split satisfying the configured hard constraints")


def write_output(
    path: Path,
    *,
    split_patients: dict[str, tuple[str, ...]],
    score: float,
    hard_features: list[str],
    strategy: str,
    temporal_source: Path | None,
    split_search_seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "protocol_version": PROTOCOL_VERSION,
        "split_strategy": strategy,
        "split_search_seed": split_search_seed,
        "split_sizes": {key: len(value) for key, value in split_patients.items()},
        "score": score,
        "hard_features": hard_features,
        "temporal_source": str(temporal_source) if temporal_source else None,
        "patients": {key: list(value) for key, value in split_patients.items()},
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_report(
    path: Path,
    *,
    split_patients: dict[str, tuple[str, ...]],
    split_counts: dict[str, Counter[str]],
    score: float,
    strategy: str,
    hard_features: list[str],
    temporal_source: Path | None,
    split_search_seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    feature_totals = Counter()
    for counts in split_counts.values():
        feature_totals.update(counts)

    families = [
        ("Bleeding risk", "risk::"),
        ("Phase", "phase::"),
        ("Hemostasis", "hemostasis::"),
        ("Instrument", "instrument::"),
        ("Point", "point::"),
        ("Temporal tasks", "temporal_task::"),
    ]

    lines: list[str] = []
    lines.append("# Patient Split Balance Report")
    lines.append("")
    lines.append("## Selected Split")
    lines.append("")
    lines.append(f"- Protocol: `{PROTOCOL_VERSION}`")
    lines.append(f"- Strategy: `{strategy}`")
    lines.append(f"- Split search seed: `{split_search_seed}`")
    lines.append(f"- Optimization score: `{score:.6f}`")
    lines.append(f"- Temporal manifest: `{temporal_source}`")
    lines.append(f"- Hard coverage features: `{len(hard_features)}`")
    lines.append("")
    lines.append("| Split | Patients |")
    lines.append("|---|---|")
    for split_name in ("train", "test"):
        lines.append(f"| {split_name} | {', '.join(split_patients[split_name])} |")
    lines.append("")

    for title, prefix in families:
        features = sorted(feature for feature in feature_totals if feature.startswith(prefix))
        if not features:
            continue
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Feature | Train | Test | Total |")
        lines.append("|---|---:|---:|---:|")
        for feature in features:
            label = feature.split("::", 1)[1]
            lines.append(
                f"| {label} | {split_counts['train'].get(feature, 0)} | "
                f"{split_counts['test'].get(feature, 0)} | {feature_totals[feature]} |"
            )
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    frame_rows = read_jsonl(Path(args.frame_manifest))
    point_rows = read_jsonl(Path(args.point_manifest))
    temporal_rows, temporal_source = load_temporal(Path(args.temporal_manifest))
    patients, features, _display, point_patients, _ = build_features(
        frame_rows, point_rows, temporal_rows
    )
    split_patients, split_counts, score, hard_features, strategy = choose_split(
        patients=patients,
        features=features,
        point_patients=point_patients,
        min_test_point_patients=args.min_test_point_patients,
        min_test_point_samples=args.min_test_point_samples,
    )
    write_output(
        Path(args.output_json),
        split_patients=split_patients,
        score=score,
        hard_features=hard_features,
        strategy=strategy,
        temporal_source=temporal_source,
        split_search_seed=args.split_search_seed,
    )
    write_report(
        Path(args.report),
        split_patients=split_patients,
        split_counts=split_counts,
        score=score,
        strategy=strategy,
        hard_features=hard_features,
        temporal_source=temporal_source,
        split_search_seed=args.split_search_seed,
    )
    print(f"Wrote split to {args.output_json}")
    for name in ("train", "test"):
        print(f"{name}: {', '.join(split_patients[name])}")


if __name__ == "__main__":
    main()
