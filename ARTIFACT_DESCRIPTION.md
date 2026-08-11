# Artifact Description Appendix

## Paper information

- **Title:** A Heuristic Based Cache Miss Classifier
- **Authors:** Mo'ath Qutaish, David Abramson, Chao Jin, Bronis R. de Supinski,
  and Jeffrey K. Hollingsworth
- **Venue:** ProTools 2026
- **Artifact version:** 1.0.0
- **Artifact repository:**
  <https://github.com/mqutaish96/cmsa-protools26-artifact>
- **Immutable release:**
  <https://github.com/mqutaish96/cmsa-protools26-artifact/releases/tag/v1.0.0>
- **Augmented Cachegrind dependency:**
  <https://github.com/mqutaish96/augmented-cachegrind-cmsa/tree/cmsa-counter-stream>
- **Support:**
  <https://github.com/mqutaish96/cmsa-protools26-artifact/issues> or
  `m.qutaish@uq.edu.au`

The artifact is a standalone paper package. It does not share a Git history
with the larger CMSA GUI repository.

## 1. Artifact overview

The paper presents an explainable cache-miss classifier that combines five
signals: Set Coverage, Footprint Ratio, Set Overfill, Set Coefficient of
Variation, and Miss-Stream Distance. Each signal is mapped to signed evidence
in `[-1,+1]`, and the five values are combined using an equal arithmetic mean.
Positive results support capacity-like behaviour and negative results support
conflict-like behaviour.

The artifact supports the paper through two complementary paths:

1. **Executable compact runner.** The runner compiles the supplied
   microbenchmarks and Himeno variants, consumes the augmented Cachegrind
   counter stream, calculates the five signals, and writes program and
   data-object summaries. Ground truth is optional and runs in a separate
   post-prediction pass.
2. **Frozen paper evidence.** Compact CSV files retain the numerical values
   used by the paper: 12 program classifications, 48 data-object scope totals,
   signal-set ablation values, representative object results, and runtime
   overhead. These files avoid distributing large raw traces.

The complete GUI, recommendation engine, exploratory plots, and raw per-miss
traces are deliberately excluded because they are not required to validate the
paper's classification claims.

## 2. Contributions supported

| Contribution | Artifact evidence |
|---|---|
| Five-signal classifier | `analysis.py`, counter CSVs, and the ablation summaries |
| Counter-period streaming | `paper_runner.py`, compressed counter outputs, and `Manifest.json` |
| Program and data-object attribution | `Program.csv`, `DataObjects.csv`, and frozen scope totals |
| Independent evaluation | Separate model-only and GT-enabled passes, plus post-prediction agreement columns |
| Runtime characterization | Separate baseline Cachegrind, model-only, and model-plus-GT timing fields |

Source-line attribution is part of the full CMSA tool, but the paper's headline
evaluation counts are at program and data-object scopes. The compact artifact
therefore does not export source-line tables.

## 3. Claims and expected results

The frozen evidence verifies the following paper statements:

1. CMSA agrees with the reference family for all 12 evaluated program
   configurations.
2. CMSA agrees for all 48 binary-evaluable named data-object scopes: 29
   capacity and 19 conflict.
3. The complete five-signal model has 100.0% program-level agreement; the
   three-signal baseline has 75.0%, and the five leave-one-out four-signal
   variants have a 91.7% mean with a 75.0%-100.0% range.
4. Matrix multiplication is the capacity endpoint, the set-aliasing
   microbenchmark is the conflict endpoint, default Himeno is conflict-like,
   and the evaluated padded/AoS Himeno layouts are capacity-like.
5. The original operational CMSA evaluation, with ground truth disabled,
   required 2.32 times baseline Cachegrind runtime, corresponding to 131.7%
   additional overhead.

The CIG value in the paper is a cross-paper runtime comparison only. Each
factor is normalized to its own Cachegrind baseline; identical workloads or
classification accuracy are not implied.

## 4. Ground-truth separation

The model-only execution always uses `--d1-ground-truth=no`. If independent
ground truth is requested, the runner performs a second execution with the
shadow-cache oracle enabled. GT columns from the second pass are joined only
after the model predictions exist. GT labels are not used in counter
construction, signal mapping, arithmetic averaging, or classification.

The artifact reports these timings separately:

- `model_only_seconds`: the operational signal model, with GT disabled; and
- `model_plus_gt_seconds`: the separate evaluation run including the oracle.

The latter is not the operational predictor overhead.

## 5. Artifact contents

| Path | Purpose |
|---|---|
| `analysis.py` | Online reducer, signal mappings, and equal-mean classifier |
| `paper_runner.py` | Build, timing, FIFO, model/GT passes, and compact export |
| `paper_experiments.json` | Frozen cache geometry and 12 configurations |
| `benchmarks/` | Matrix multiplication, conflict, and Himeno layout sources |
| `reference_results/` | Frozen numerical values reported in the paper |
| `verify_reference_results.py` | Fast consistency check for paper totals |
| `validate_results.py` | Schema and consistency checks for a fresh run |
| `CITATION.cff` | Artifact and paper citation metadata |

Generated `results/`, virtual environments, binaries, and raw traces are
ignored by Git.

## 6. Hardware and software requirements

### Tested environment

- Windows 11 build 26200 with WSL2;
- Ubuntu 26.04 LTS in WSL;
- Intel Core i5-11600K (6 cores, 12 hardware threads);
- approximately 7.7 GiB memory assigned to WSL;
- Python 3.12.13;
- GCC 15.2.0; and
- augmented Valgrind/Cachegrind 3.23.0.

### Minimum practical environment

- Windows 10/11 with WSL2;
- an x86-64 CPU with at least 4 cores;
- 16 GiB host RAM recommended;
- 20 GiB free storage for setup and compact runs;
- Python 3.10 or later on Windows;
- NumPy 1.24 or later and Pandas 2.0 or later;
- GCC, GNU Make, and OpenMP support in WSL; and
- the augmented Cachegrind build linked above.

No GPU, accelerator, or external scientific dataset is required. Counter mode
is the intended path and does not retain large per-miss trace files.

## 7. Installation

Clone the standalone artifact and select the frozen release:

```powershell
git clone https://github.com/mqutaish96/cmsa-protools26-artifact.git
cd cmsa-protools26-artifact
git checkout v1.0.0
```

Create the Python environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Build the augmented Cachegrind implementation by following:

<https://github.com/mqutaish96/augmented-cachegrind-cmsa/tree/cmsa-counter-stream>

The required options are:

```text
--d1-trace=counter
--d1-counter-size=<misses>
--d1-ground-truth=yes|no
--d1-trace-file=<path>
```

## 8. Evaluation workflow

### 8.1 Verify the frozen paper values

```powershell
python verify_reference_results.py
```

Expected output:

```text
VALID
Program configurations: 12/12 agree
Data-object scopes: 48/48 agree (29 capacity, 19 conflict)
Complete five-signal model: 100.0% program-level agreement
Paper operational timing: 2.32x baseline Cachegrind (GT disabled)
```

Expected time: less than one minute. This task requires no Cachegrind build.

### 8.2 Check the executable experiment manifest

```powershell
python paper_runner.py --dry-run
```

Expected result: the runner lists 12 configurations and their exact compile and
execution commands. No benchmark is run.

### 8.3 Run a model-only smoke test

```powershell
python paper_runner.py `
  --valgrind "C:\path\to\augmented-valgrind\vg-in-place" `
  --only MatMul `
  --gt no `
  --warmups 0 `
  --reference-repetitions 1
```

Expected result: a timestamped `results/` directory containing `Program.csv`,
`DataObjects.csv`, `Timing.csv`, a compressed counter file, and
`Manifest.json`. The MatMul program classification should be capacity-like.

### 8.4 Run independent evaluation

```powershell
python paper_runner.py `
  --valgrind "C:\path\to\augmented-valgrind\vg-in-place" `
  --only MatMul `
  --gt yes `
  --warmups 0 `
  --reference-repetitions 1
```

Expected result: the model prediction remains the result of the GT-disabled
pass, and additional GT/agreement columns are populated from the second pass.

### 8.5 Run all configured workloads

Model only:

```powershell
python paper_runner.py `
  --valgrind "C:\path\to\augmented-valgrind\vg-in-place" `
  --gt no
```

With the optional oracle:

```powershell
python paper_runner.py `
  --valgrind "C:\path\to\augmented-valgrind\vg-in-place" `
  --gt yes
```

Full regeneration can take several hours and is host dependent. GT-enabled
execution is substantially more expensive. The fast frozen-evidence check is
sufficient to audit the numerical values printed in the paper.

### 8.6 Validate a fresh run

```powershell
python validate_results.py results\paper_run_YYYYMMDD_HHMMSS
```

The validator checks required schemas, configuration completion, counter
files, optional GT consistency, and the absence of recommendation/stride
exports.

## 9. Frozen experiment definition

The evaluated L1D geometry is:

- 64 sets;
- 12 ways;
- 64-byte lines;
- 768 cache lines (48 KiB); and
- non-overlapping counter periods of `K = 1000` D1 misses.

The 12 configurations are Matrix multiplication (`N=128`), the controlled
set-aliasing conflict benchmark, and ten Himeno cases: Base S/M/L, Padded
S/M/L, AoS S/M/L, and AoS+Padded S. S and M use 10 iterations and L uses 1.

## 10. Data-object limitation and interpretation

Counter mode retains stratified addresses for object attribution. A fresh
`DataObjects.csv` row can use a disclosed global-joint fallback when exact
object counter-period coverage is unavailable. Reviewers should inspect
`counter_coverage`, `scope_basis`, `global_fallback_used`, and
`prediction_reliability`.

A fallback row is mapped to a named object, but its five-signal context is not
an independent per-object history. The tracked 48-scope values are frozen
aggregates from the full paper evaluation. A fallback-heavy smoke run should
not be substituted for those results without reporting the fallback.

## 11. Reuse and contact

The artifact is provided for review and reproducibility. See
`LICENSE-NOTICE.md` for current reuse terms and `CITATION.cff` for citation
metadata. Questions may be filed publicly in the artifact repository or sent
to `m.qutaish@uq.edu.au`.
