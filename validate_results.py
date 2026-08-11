#!/usr/bin/env python3
"""Validate the compact CMSA paper outputs without re-running benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PRIMARY_RAW = {"set_coverage", "footprint_ratio", "overfill", "set_cv"}
PRIMARY_SIGNED = {
    "signed_set_coverage",
    "signed_footprint_ratio",
    "signed_overfill",
    "signed_set_cv",
    "signed_miss_distance",
}
FORBIDDEN_EXPORT_TERMS = {"stride", "remedy", "recommendation"}


def require_columns(frame: pd.DataFrame, names: set[str], label: str) -> list[str]:
    missing = sorted(names - set(frame.columns))
    return [f"{label}: missing columns {missing}"] if missing else []


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory")
    args = parser.parse_args()
    root = Path(args.run_directory).resolve()
    errors: list[str] = []

    program_path = root / "Program.csv"
    object_path = root / "DataObjects.csv"
    timing_path = root / "Timing.csv"
    manifest_path = root / "Manifest.json"
    for path in (program_path, object_path, timing_path, manifest_path):
        if not path.exists():
            errors.append(f"missing file: {path.name}")
    if errors:
        print("INVALID")
        print("\n".join(f"- {item}" for item in errors))
        return 1

    program = pd.read_csv(program_path)
    objects = pd.read_csv(object_path)
    timing = pd.read_csv(timing_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors.extend(require_columns(
        program,
        PRIMARY_RAW | PRIMARY_SIGNED | {"miss_distance_long_pct", "pred_signed_score", "pred_family"},
        "Program.csv",
    ))
    errors.extend(require_columns(
        objects,
        PRIMARY_RAW | PRIMARY_SIGNED | {
            "miss_distance_long_pct",
            "pred_signed_score",
            "pred_family",
            "scope_basis",
            "counter_coverage",
            "global_fallback_used",
        },
        "DataObjects.csv",
    ))
    errors.extend(require_columns(
        timing,
        {"mode", "wall_seconds", "is_warmup", "return_code"},
        "Timing.csv",
    ))

    failed = program[program["status"] != "complete"]
    if not failed.empty:
        errors.append(f"{len(failed)} program rows are not complete")
    for run_id in program.loc[program["status"] == "complete", "run_id"].astype(str):
        counter_path = root / "Counters" / f"{run_id}.csv.gz"
        if not counter_path.exists():
            errors.append(f"missing counter file for {run_id}")
            continue
        counter = pd.read_csv(counter_path, nrows=5)
        errors.extend(require_columns(
            counter,
            PRIMARY_RAW | PRIMARY_SIGNED | {"counter_number", "pred_signed_score", "pred_family"},
            f"Counters/{run_id}.csv.gz",
        ))
        forbidden = [
            column for column in counter.columns
            if any(term in column.lower() for term in FORBIDDEN_EXPORT_TERMS)
        ]
        if forbidden:
            errors.append(f"Counters/{run_id}.csv.gz exports excluded columns: {forbidden}")

    if bool(manifest.get("ground_truth_enabled")):
        missing_gt = program[program["gt_family"].fillna("").eq("")]
        if not missing_gt.empty:
            errors.append("GT was enabled but one or more program rows have no GT family")

    expected_outputs = {"Program.csv", "DataObjects.csv", "Timing.csv", "Manifest.json", "Counters"}
    unexpected = []
    for item in root.iterdir():
        if item.name not in expected_outputs and item.name != "failures":
            unexpected.append(item.name)
    if unexpected:
        errors.append(f"unexpected output items: {sorted(unexpected)}")

    if errors:
        print("INVALID")
        print("\n".join(f"- {item}" for item in errors))
        return 1

    named = objects[objects["is_named_object"] == 1]
    fallback = named[pd.to_numeric(named["global_fallback_used"], errors="coerce").fillna(0) > 0]
    print("VALID")
    print(f"Program configurations: {len(program)}")
    print(f"Named data-object rows: {len(named)}")
    print(f"Object rows using disclosed global fallback: {len(fallback)}")
    print(f"Ground truth enabled: {bool(manifest.get('ground_truth_enabled'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
