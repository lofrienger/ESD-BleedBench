#!/usr/bin/env python3
"""Print total optimizer steps for one epoch of LoRA SFT (for save_steps at training end)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-jsonl",
        default="swift_jsonl/train_mixed.point_normalized.jsonl",
    )
    parser.add_argument("--per-device-batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--nproc", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    return parser.parse_args()


def count_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def main() -> None:
    args = parse_args()
    rows = count_rows(Path(args.train_jsonl))
    effective_batch = max(args.per_device_batch * args.grad_accum * args.nproc, 1)
    steps_per_epoch = max(math.ceil(rows / effective_batch), 1)
    total_steps = steps_per_epoch * max(args.epochs, 1)
    print(total_steps)


if __name__ == "__main__":
    main()
