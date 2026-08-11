# CMSA ProTools 2026 Artifact

This is the standalone, compact reproduction package for the paper *A
Heuristic Based Cache Miss Classifier*. It is intentionally separate from the
larger Tkinter research tool:

- paper artifact: <https://github.com/mqutaish96/cmsa-protools26-artifact>
- full CMSA tool: <https://github.com/mqutaish96/cache-miss-signal-analyzer>
- augmented Cachegrind: <https://github.com/mqutaish96/augmented-cachegrind-cmsa/tree/cmsa-counter-stream>

Release `v1.0.0` is the frozen artifact associated with the submitted paper.

## What is included

- `analysis.py`: the provenance-preserving online reducer and five-signal
  classifier used by the paper runner;
- `paper_runner.py`: compilation, timing, FIFO collection, optional GT pass,
  and compact CSV export;
- `paper_experiments.json`: the 12 frozen paper configurations;
- `benchmarks/`: matrix multiplication, set-conflict, and four Himeno layout
  variants required by the manifest;
- `reference_results/`: compact numerical values reported in the paper;
- `verify_reference_results.py`: checks the paper's 12 program and 48
  data-object totals;
- `validate_results.py`: validates a newly generated artifact run; and
- `ARTIFACT_DESCRIPTION.md`: final reproducibility instructions and scope.

The package does not include the GUI, recommendation engine, heatmaps, raw
per-miss traces, or multi-gigabyte development result folders.

## Scientific scope

CMSA maps five primary signals to `[-1,+1]` and combines them using an equal
arithmetic mean:

1. Set Coverage;
2. Footprint Ratio;
3. Set Overfill;
4. Set Coefficient of Variation; and
5. Miss-Stream Distance.

Positive values support capacity-like behaviour and negative values support
conflict-like behaviour. Ground truth is never an input to these calculations.

## Ground-truth independence

The model-only pass always uses:

```text
--d1-ground-truth=no
```

When `--gt yes` is requested, the runner starts a separate evaluation pass with
the shadow-cache oracle enabled. It joins only the resulting GT columns to the
predictions that were already produced by the model-only pass. The two runtimes
are stored separately.

The paper's operational overhead is the original model-only measurement:
`2.32x` baseline Cachegrind, or `131.7%` additional overhead. A GT-enabled run
is an evaluation cost and must not be reported as the predictor overhead.

## Requirements

- Windows 10 or 11 with WSL2;
- Python 3.10 or later on Windows;
- NumPy 1.24 or later and Pandas 2.0 or later;
- GCC, GNU Make, and OpenMP support inside WSL; and
- the augmented Cachegrind build supporting:
  `--d1-trace=counter`, `--d1-counter-size`, `--d1-ground-truth`, and
  `--d1-trace-file`.

Install the Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Build the augmented Cachegrind implementation by following its repository
instructions. The runner accepts either `valgrind` from the WSL path or the
Windows path to `vg-in-place`.

## Fast paper-evidence check

This check requires no simulator and completes in seconds:

```powershell
python verify_reference_results.py
```

Expected output includes:

```text
VALID
Program configurations: 12/12 agree
Data-object scopes: 48/48 agree (29 capacity, 19 conflict)
Complete five-signal model: 100.0% program-level agreement
Paper operational timing: 2.32x baseline Cachegrind (GT disabled)
```

The tracked CSV files are frozen aggregates from the full paper evaluation.
They are not overwritten by a fresh run.

## Check the experiment manifest

List all 12 configurations and exact commands without executing them:

```powershell
python paper_runner.py --dry-run
```

The frozen set is matrix multiplication, the conflict microbenchmark, and ten
Himeno configurations: Base S/M/L, Padded S/M/L, AoS S/M/L, and AoS+Padded S.
S and M use 10 iterations; L uses 1 iteration.

## Run a short model-only test

```powershell
python paper_runner.py `
  --valgrind "C:\path\to\augmented-valgrind\vg-in-place" `
  --only MatMul `
  --gt no `
  --warmups 0 `
  --reference-repetitions 1
```

## Run the complete configured experiment

Operational model only:

```powershell
python paper_runner.py `
  --valgrind "C:\path\to\augmented-valgrind\vg-in-place" `
  --gt no
```

With the independent evaluation oracle:

```powershell
python paper_runner.py `
  --valgrind "C:\path\to\augmented-valgrind\vg-in-place" `
  --gt yes
```

Each invocation writes a timestamped directory under `results/`. Use
`--output <directory>` to select another location and `--resume` only with an
existing artifact output directory.

## Generated files

| File | Purpose |
|---|---|
| `Program.csv` | One row per configuration with raw/signed signals, prediction, optional GT, mapping coverage, and separate timing modes. |
| `DataObjects.csv` | Named-object signals, predictions, support fields, fallback disclosure, and optional GT. |
| `Timing.csv` | Native, baseline Cachegrind, model-only, and optional model-plus-GT trials. |
| `Counters/<run_id>.csv.gz` | Compressed per-counter values and classifications. |
| `Manifest.json` | Configuration, hashes, run state, and explicit exclusions. |

No raw trace is retained. A failed run may additionally create a small log
under `failures/`.

Validate a completed run:

```powershell
python validate_results.py results\paper_run_YYYYMMDD_HHMMSS
```

## Data-object interpretation

Counter mode uses stratified address samples for object attribution. Always
inspect these columns before presenting a fresh object-level result:

- `counter_coverage`;
- `scope_basis`;
- `global_fallback_used`; and
- `prediction_reliability`.

A row using the global fallback is still mapped to a named object, but its
five-signal context is not an independent per-object counter history. The 48
paper data-object results in `reference_results/` are the frozen evaluated
scope totals; a fresh fallback-heavy smoke run must not silently replace them.

## Frozen cache geometry

- 64 L1D sets;
- 12 ways;
- 64-byte lines;
- 768 cache lines; and
- `K = 1000` misses per non-overlapping counter period.

The values live in `paper_experiments.json`. Changing them creates a new
experiment and should be reported as such.

## Support

Open an issue at
<https://github.com/mqutaish96/cmsa-protools26-artifact/issues> or contact
Mo'ath Qutaish at `m.qutaish@uq.edu.au`. Include the release version,
`Manifest.json`, and failing `run_id`; do not attach large raw traces.

See `LICENSE-NOTICE.md` for the artifact's current reuse terms.
