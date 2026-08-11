# Artifact Description

## Overview of Contributions and Artifacts

### Paper's Main Contributions

1. **Five-signal cache-miss classification.** CMSA combines Set Coverage,
   Footprint Ratio, Set Overfill, Set Coefficient of Variation, and
   Miss-Stream Distance. Each signal is mapped to signed evidence in
   `[-1,+1]`, and the five values are combined using an arithmetic mean.
2. **Streaming counter-period analysis.** The augmented collector summarizes
   consecutive groups of `K` D1 misses using fixed-size counters and tables,
   so its analysis state does not grow with execution length.
3. **Data-centric attribution.** CMSA reports classifications at program and
   named data-object scopes. Optional shadow-cache labels are generated in a
   separate evaluation pass and never enter signal calculation or prediction.
4. **Evaluation evidence.** The artifact supplies the program-level,
   data-object, signal-robustness, and runtime values reported in the paper.

### Computational Artifacts

| Artifact | Purpose | Contributions supported |
|---|---|---|
| **A1. CMSA ProTools 2026 artifact** | Analysis code, compact runner, benchmark sources, reference-result tables, and verification scripts | 1-4 |
| **A2. Augmented Cachegrind** | Produces fixed-size counter records and, when requested, independent shadow-cache labels | 2-4 |

**A1 repository:**
<https://github.com/mqutaish96/cmsa-protools26-artifact>

**A1 release:**
<https://github.com/mqutaish96/cmsa-protools26-artifact/releases/tag/v1.0.1>

**A2 repository:**
<https://github.com/mqutaish96/augmented-cachegrind-cmsa/tree/cmsa-counter-stream>

## Artifact Identification

### A1. CMSA ProTools 2026 Artifact

#### Relationship to Contributions

A1 contains the five-signal implementation, the 12 paper configurations,
benchmark source code, compact reference-result CSV files, and scripts for
checking reference or newly generated results. It supports the paper's
classification, data-object attribution, robustness, and overhead results.
The larger exploratory GUI and raw per-miss traces are intentionally excluded.

#### Expected Results

Running `python verify_reference_results.py` should report:

```text
VALID
Program configurations: 12/12 agree
Data-object scopes: 48/48 agree (29 capacity, 19 conflict)
Complete five-signal model: 100.0% program-level agreement
Paper operational timing: 2.32x baseline Cachegrind (GT disabled)
```

A fresh execution produces compact program, data-object, counter-period, and
timing tables. Timing values may vary by host, but model-only and
ground-truth-enabled runtimes remain separate. Ground-truth fields are absent
unless explicitly requested.

#### Expected Reproduction Time

- Reference-result verification: less than one minute.
- Manifest dry run: less than one minute.
- One fresh smoke configuration: approximately 5-30 minutes.
- Complete 12-configuration execution: several hours, depending on hardware;
  enabling ground truth substantially increases runtime.

#### Artifact Inputs

**Hardware.** An x86-64 Windows 10/11 system with WSL2 is required for the
supplied runner. At least 16 GiB of memory and 20 GiB of free storage are
recommended for fresh experiments. Reference-result verification requires
only Python and negligible additional storage.

**Software.** Python 3.10 or later, NumPy 1.24 or later, Pandas 2.0 or later,
WSL2, GCC, GNU Make, OpenMP, and A2. The evaluated A2 implementation is based
on Valgrind/Cachegrind 3.23.0 and supports `--d1-trace=counter`,
`--d1-counter-size`, `--d1-ground-truth`, and `--d1-trace-file`.

**Datasets and program inputs.** No external dataset is required. A1 includes
the matrix-multiplication and set-conflict microbenchmarks, four Himeno source
layouts, the 12-configuration manifest, and compact reference-result CSV
files. Large raw traces are neither included nor required.

**Installation and deployment.** Clone or download the A1 release, install
`requirements.txt`, and build A2 using its repository instructions. Detailed
commands and path examples are provided in A1's `README.md`.

#### Artifact Computational Workflow

1. Run `python verify_reference_results.py` to check the numerical evidence
   used in the paper without executing Cachegrind.
2. Run `python paper_runner.py --dry-run` to inspect the 12 configured
   benchmark commands and cache parameters.
3. For a fresh experiment, run `paper_runner.py` with the A2 executable. The
   model-only path uses `--gt no`, streams counter records into CMSA, and
   produces predictions without shadow-cache labels.
4. Optionally repeat with `--gt yes`. A separate Cachegrind pass produces
   reference labels, which are joined with the already computed predictions
   only for post-prediction evaluation.
5. Run `validate_results.py` on the generated output directory.

The paper configuration is 64 L1D sets, 12 ways, 64-byte lines, 768 cache
lines, and `K=1000` misses per non-overlapping counter period. The 12
configurations comprise matrix multiplication, the conflict microbenchmark,
and ten Himeno layout/size combinations.

#### Artifact Outputs

- `Program.csv`: one row per benchmark configuration with raw and signed
  signals, CMSA prediction, optional reference label, and timing fields.
- `DataObjects.csv`: named-object signals, predictions, mapping coverage,
  reliability fields, and optional reference labels.
- `Timing.csv`: baseline Cachegrind, model-only, and optional model-plus-GT
  timing trials.
- `Counters/*.csv.gz`: compressed counter-period values and classifications.
- `Manifest.json`: configuration, hashes, run state, and exclusions.
- `reference_results/*.csv`: compact values used to audit the paper's reported
  totals without retaining raw traces.

Fresh data-object rows disclose `counter_coverage`, `scope_basis`,
`global_fallback_used`, and `prediction_reliability`. A row using a global
fallback is mapped to a named object but does not represent an independent
per-object counter history.

### A2. Augmented Cachegrind

#### Relationship to Contributions

A2 observes D1 accesses, maintains counter-period state, and emits fixed-size
binary records consumed by A1. When ground truth is enabled, its independent
infinite and fully associative shadow caches provide evaluation labels only.

#### Expected Results and Outputs

In model-only mode, A2 emits counter records without ground-truth labels. In
evaluation mode, it additionally emits reference miss-type information. A1
consumes these records online; A2 does not need to retain a raw per-miss trace.

#### Expected Reproduction Time and Inputs

Building A2 typically takes 30-90 minutes. Its hardware and software inputs
are the same as those listed for A1. Build and invocation instructions are in
the A2 repository and A1 `README.md`.

## Support

Questions and reproducibility reports may be submitted at
<https://github.com/mqutaish96/cmsa-protools26-artifact/issues> or sent to
Mo'ath Qutaish at `m.qutaish@uq.edu.au`.
