"""Check the compact numerical evidence quoted by the ProTools 2026 paper."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "reference_results"


def read_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    programs = read_csv("program_agreement.csv")
    objects = read_csv("data_object_agreement.csv")
    ablation = read_csv("ablation_summary.csv")
    runtime = read_csv("runtime_overhead.csv")

    assert len(programs) == 12, "Expected 12 program configurations"
    assert all(row["agreement"] == "1" for row in programs)

    object_total = sum(int(row["evaluated_objects"]) for row in objects)
    object_correct = sum(int(row["correct_objects"]) for row in objects)
    capacity_total = sum(
        int(row["evaluated_objects"])
        for row in objects
        if row["reference_family"] == "capacity"
    )
    conflict_total = sum(
        int(row["evaluated_objects"])
        for row in objects
        if row["reference_family"] == "conflict"
    )
    assert object_total == 48, "Expected 48 evaluated data-object scopes"
    assert object_correct == 48, "Expected all 48 data-object scopes to agree"
    assert (capacity_total, conflict_total) == (29, 19)

    complete = next(
        row for row in ablation if row["signal_configuration"].startswith("Complete")
    )
    assert float(complete["combined_accuracy_pct"]) == 100.0

    cmsa = next(row for row in runtime if row["system"] == "CMSA")
    assert float(cmsa["cachegrind_relative_runtime_x"]) == 2.32
    assert float(cmsa["additional_overhead_pct"]) == 131.7
    assert cmsa["ground_truth_during_measurement"] == "no"

    print("VALID")
    print("Program configurations: 12/12 agree")
    print("Data-object scopes: 48/48 agree (29 capacity, 19 conflict)")
    print("Complete five-signal model: 100.0% program-level agreement")
    print("Paper operational timing: 2.32x baseline Cachegrind (GT disabled)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
