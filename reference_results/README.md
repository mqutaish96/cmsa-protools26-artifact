# Frozen paper-result summaries

These compact CSV files are the numerical values reported by the submitted
paper, *A Heuristic Based Cache Miss Classifier*. They are included so that
reviewers can audit the paper's counts without downloading multi-gigabyte raw
traces.

- `program_agreement.csv` contains all 12 evaluated program configurations.
- `data_object_agreement.csv` contains the per-configuration totals for the 48
  binary-evaluable named data-object scopes (29 capacity and 19 conflict).
- `ablation_summary.csv` and `leave_one_out.csv` contain the signal-set
  robustness values.
- `representative_results.csv` contains the representative object scopes used
  in the paper.
- `runtime_overhead.csv` records the paper's original model-only CMSA timing
  and the separately published CIG comparison.

These are archival aggregates from the full evaluation. A fresh compact-runner
execution writes new measurements under `results/`; it does not overwrite
these files. Counter-mode object attribution can use the disclosed global
fallback when exact object counter coverage is unavailable. Such fresh fallback
rows must not be presented as independent per-object counter histories.

Run `python verify_reference_results.py` from the repository root to verify the
paper totals and internal consistency.
