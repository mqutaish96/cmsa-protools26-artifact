#!/usr/bin/env python3
"""Minimal reproducibility runner for the CMSA paper.

This runner deliberately exposes a smaller surface than the full Tkinter
application.  It keeps the published counter-to-signal implementation, but it
exports only:

* whole-program five-signal values and classification;
* named data-object five-signal values and classification;
* one compact row per K-miss counter period;
* native, baseline-Cachegrind, model-only, and optional model-plus-GT timing;
* a machine-readable manifest.

Important independence rule: the model-only pass always runs with ground truth
disabled.  If GT is requested, a second pass collects labels for evaluation and
only its GT columns are merged into the model results after prediction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis import OnlineTraceReducer, parse_data_object_map_file


ARTIFACT_VERSION = "1.0-paper-minimal"
PRIMARY_SIGNALS = (
    "set_coverage",
    "footprint_ratio",
    "overfill",
    "set_cv",
    "miss_distance",
)

PROGRAM_COLUMNS = [
    "run_id",
    "benchmark",
    "variant",
    "problem_size",
    "iterations",
    "status",
    "timestamp_utc",
    "cache_sets",
    "cache_ways",
    "cache_capacity_lines",
    "cache_line_size_bytes",
    "counter_size_k",
    "counter_count",
    "cache_misses",
    "estimated_hits_since_last",
    "estimated_accesses",
    "miss_density",
    "diagnostic_basis",
    "set_coverage",
    "footprint_ratio",
    "overfill",
    "set_cv",
    "miss_distance_long_pct",
    "signed_set_coverage",
    "signed_footprint_ratio",
    "signed_overfill",
    "signed_set_cv",
    "signed_miss_distance",
    "pred_signed_score",
    "pred_family",
    "pred_confidence",
    "score_method",
    "model_version",
    "ground_truth_collected",
    "gt_capacity_misses",
    "gt_conflict_misses",
    "gt_compulsory_misses",
    "gt_unknown_misses",
    "gt_signed_score",
    "gt_family",
    "prediction_matches_gt_family",
    "named_objects_detected",
    "expected_objects",
    "missing_expected_objects",
    "named_object_misses_estimate",
    "unknown_object_misses_estimate",
    "object_mapping_coverage",
    "native_median_seconds",
    "cachegrind_baseline_median_seconds",
    "model_only_seconds",
    "model_plus_gt_seconds",
    "cachegrind_vs_native_x",
    "model_vs_native_x",
    "model_vs_cachegrind_x",
    "model_added_overhead_pct",
    "gt_added_overhead_vs_model_pct",
    "notes",
]

OBJECT_COLUMNS = [
    "run_id",
    "benchmark",
    "variant",
    "problem_size",
    "iterations",
    "object",
    "is_named_object",
    "misses_estimate",
    "miss_share_pct",
    "count_estimation_basis",
    "counter_count",
    "counter_event_count",
    "counter_coverage",
    "scope_basis",
    "scope_window_reliable",
    "global_fallback_used",
    "prediction_reliability",
    "set_coverage",
    "footprint_ratio",
    "overfill",
    "set_cv",
    "miss_distance_long_pct",
    "miss_distance_available",
    "miss_distance_basis",
    "signed_set_coverage",
    "signed_footprint_ratio",
    "signed_overfill",
    "signed_set_cv",
    "signed_miss_distance",
    "pred_signed_score",
    "pred_family",
    "pred_confidence",
    "low_support_scope",
    "ground_truth_collected",
    "gt_capacity_misses",
    "gt_conflict_misses",
    "gt_compulsory_misses",
    "gt_unknown_misses",
    "gt_signed_score",
    "gt_family",
    "prediction_matches_gt_family",
]

COUNTER_COLUMNS = [
    "run_id",
    "benchmark",
    "variant",
    "problem_size",
    "iterations",
    "counter_number",
    "counter_size_k",
    "miss_start",
    "miss_end",
    "seq_start",
    "seq_end",
    "misses",
    "estimated_hits_since_last",
    "estimated_accesses",
    "miss_density",
    "unique_sets",
    "set_coverage",
    "footprint_ratio",
    "overfill",
    "set_cv",
    "miss_distance_long_ratio",
    "exec_miss_distance_long_ratio",
    "signed_set_coverage",
    "signed_footprint_ratio",
    "signed_overfill",
    "signed_set_cv",
    "signed_miss_distance",
    "pred_signed_score",
    "pred_family",
    "ground_truth_collected",
    "gt_capacity_misses",
    "gt_conflict_misses",
    "gt_compulsory_misses",
    "gt_unknown_misses",
    "gt_signed_score",
    "gt_family",
    "prediction_matches_gt_family",
]

TIMING_COLUMNS = [
    "run_id",
    "benchmark",
    "variant",
    "problem_size",
    "iterations",
    "mode",
    "trial",
    "is_warmup",
    "wall_seconds",
    "user_cpu_seconds",
    "system_cpu_seconds",
    "max_rss_kib",
    "return_code",
]


class ArtifactRunError(RuntimeError):
    """A benchmark or trace pass failed with a user-facing explanation."""


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def clean_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip()).strip("_") or "run"


def to_scalar(value: Any, default: Any = np.nan) -> Any:
    if value is None:
        return default
    if isinstance(value, np.generic):
        return value.item()
    return value


def as_float(value: Any, default: float = np.nan) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out


def safe_ratio(numerator: Any, denominator: Any) -> float:
    num = as_float(numerator)
    den = as_float(denominator)
    if not np.isfinite(num) or not np.isfinite(den) or den == 0.0:
        return np.nan
    return num / den


def resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def windows_to_wsl(value: str | Path) -> str:
    """Convert a Windows path to the matching WSL mount path."""
    text = str(value)
    if text.startswith("/"):
        return text.replace("\\", "/")
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if not match:
        return text.replace("\\", "/")
    drive, tail = match.groups()
    return f"/mnt/{drive.lower()}/{tail.replace(chr(92), '/')}"


def launcher_for_wsl(value: str, base_dir: Path) -> str:
    expanded = os.path.expandvars(os.path.expanduser(str(value).strip()))
    if re.match(r"^[A-Za-z]:[\\/]", expanded):
        return windows_to_wsl(Path(expanded).resolve())
    if expanded.startswith("."):
        return windows_to_wsl(resolve_path(expanded, base_dir))
    return expanded or "valgrind"


def shell_env(env: Dict[str, Any]) -> str:
    parts = []
    for key, value in sorted(env.items()):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(key)):
            raise ValueError(f"Invalid environment variable name: {key}")
        parts.append(f"{key}={shlex.quote(str(value))}")
    return " ".join(parts)


def run_wsl(script: str, timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["wsl", "bash", "-lc", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )


def read_time_file(path: Path) -> Dict[str, float]:
    if not path.exists():
        raise ArtifactRunError(f"Timing file was not created: {path}")
    lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    if not lines:
        raise ArtifactRunError(f"Timing file is empty: {path}")
    parts = lines[-1].split(",")
    if len(parts) != 4:
        raise ArtifactRunError(f"Unexpected /usr/bin/time output: {lines[-1]}")
    return {
        "wall_seconds": float(parts[0]),
        "user_cpu_seconds": float(parts[1]),
        "system_cpu_seconds": float(parts[2]),
        "max_rss_kib": float(parts[3]),
    }


def metrics_dict(reducer: OnlineTraceReducer) -> Dict[str, Any]:
    frame = reducer.summary_metrics_dataframe()
    if frame.empty:
        return {}
    return {str(row.metric): to_scalar(row.value) for row in frame.itertuples(index=False)}


def family_from_counts(capacity: Any, conflict: Any, compulsory: Any = 0, unknown: Any = 0) -> Tuple[float, str]:
    cap = max(0.0, as_float(capacity, 0.0))
    conf = max(0.0, as_float(conflict, 0.0))
    comp = max(0.0, as_float(compulsory, 0.0))
    unk = max(0.0, as_float(unknown, 0.0))
    cap_conf = cap + conf
    total = cap_conf + comp + unk
    if total > 0 and comp / total >= 0.5 and cap_conf / total < 0.5:
        return np.nan, "compulsory"
    if cap_conf <= 0:
        return np.nan, "unknown"
    signed = (cap - conf) / cap_conf
    family = "capacity" if signed >= 0.2 else ("conflict" if signed <= -0.2 else "mixed")
    return signed, family


def bool_from_config(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv_atomic(frame: pd.DataFrame, path: Path, columns: Sequence[str], gzip: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = frame.copy()
    for column in columns:
        if column not in normalized.columns:
            normalized[column] = np.nan
    normalized = normalized[list(columns)]
    suffix = ".tmp.gz" if gzip else ".tmp"
    temp_path = path.with_name(path.name + suffix)
    normalized.to_csv(temp_path, index=False, compression="gzip" if gzip else None)
    os.replace(temp_path, path)


def load_csv(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=list(columns))
    frame = pd.read_csv(path)
    for column in columns:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame[list(columns)]


def append_rows(existing: pd.DataFrame, rows: Iterable[Dict[str, Any]], columns: Sequence[str]) -> pd.DataFrame:
    new_frame = pd.DataFrame(list(rows))
    if new_frame.empty:
        return existing
    for column in columns:
        if column not in new_frame.columns:
            new_frame[column] = np.nan
    return pd.concat([existing, new_frame[list(columns)]], ignore_index=True)


def valgrind_d1_option(cache: Dict[str, Any]) -> str:
    sets = int(cache["sets"])
    ways = int(cache["ways"])
    line_size = int(cache["line_size"])
    size_bytes = sets * ways * line_size
    return f"--D1={size_bytes},{ways},{line_size}"


def check_valgrind(launcher: str) -> None:
    command = f"{shlex.quote(launcher)} --tool=cachegrind --help"
    result = run_wsl(command, timeout=60)
    output = f"{result.stdout}\n{result.stderr}"
    normalized_output = output.lower()
    required = ("--d1-trace" in normalized_output and "--d1-ground-truth" in normalized_output)
    if result.returncode != 0 or not required:
        detail = output.strip()[-2000:] or "(no help output)"
        raise ArtifactRunError(
            "The selected launcher is not the augmented Cachegrind build required by this artifact.\n"
            f"Launcher: {launcher}\n"
            "Expected --d1-trace and --d1-ground-truth in Cachegrind help output.\n"
            f"Exit code: {result.returncode}\n"
            f"Help output:\n{detail}"
        )


def compile_experiment(experiment: Dict[str, Any], config_dir: Path) -> None:
    compile_command = str(experiment.get("compile", "")).strip()
    if not compile_command:
        return
    work_dir = resolve_path(experiment["work_dir"], config_dir)
    script = f"cd {shlex.quote(windows_to_wsl(work_dir))} && {compile_command}"
    print(f"[build] {experiment['name']}: {compile_command}", flush=True)
    result = run_wsl(script)
    if result.returncode != 0:
        raise ArtifactRunError(
            f"Build failed for {experiment['name']}.\n"
            f"stdout:\n{result.stdout[-4000:]}\n"
            f"stderr:\n{result.stderr[-4000:]}"
        )


def timing_command(
    mode: str,
    experiment: Dict[str, Any],
    config_dir: Path,
    launcher: str,
    cache: Dict[str, Any],
) -> str:
    command = str(experiment["command"])
    if mode == "native":
        return command
    if mode == "cachegrind_baseline":
        return (
            f"{shlex.quote(launcher)} --tool=cachegrind --cache-sim=yes "
            f"--cachegrind-out-file=/dev/null {valgrind_d1_option(cache)} "
            f"--d1-trace=off --d1-ground-truth=no {command}"
        )
    raise ValueError(f"Unsupported timing mode: {mode}")


def measure_reference_mode(
    mode: str,
    experiment: Dict[str, Any],
    config_dir: Path,
    launcher: str,
    cache: Dict[str, Any],
    warmups: int,
    repetitions: int,
) -> List[Dict[str, Any]]:
    work_dir = resolve_path(experiment["work_dir"], config_dir)
    work_wsl = windows_to_wsl(work_dir)
    env = dict(experiment.get("env", {}))
    env.update({"DEBUGINFOD_URLS": "", "DATA_OBJECT_MAP": "/dev/null"})
    command = timing_command(mode, experiment, config_dir, launcher, cache)
    rows: List[Dict[str, Any]] = []
    total = max(0, warmups) + max(1, repetitions)
    with tempfile.TemporaryDirectory(prefix="cmsa_paper_timing_") as temp_dir:
        for index in range(total):
            is_warmup = index < warmups
            trial = index + 1 if is_warmup else index - warmups + 1
            time_path = Path(temp_dir) / f"{mode}_{index}.time"
            script = (
                f"cd {shlex.quote(work_wsl)} && "
                f"{shell_env(env)} /usr/bin/time -f '%e,%U,%S,%M' "
                f"-o {shlex.quote(windows_to_wsl(time_path))} "
                f"{command} >/dev/null 2>&1"
            )
            label = "warm-up" if is_warmup else "measured"
            print(f"[timing] {experiment['name']} {mode} {label} {trial}", flush=True)
            result = run_wsl(script)
            timing = read_time_file(time_path) if time_path.exists() else {
                "wall_seconds": np.nan,
                "user_cpu_seconds": np.nan,
                "system_cpu_seconds": np.nan,
                "max_rss_kib": np.nan,
            }
            row = {
                "run_id": experiment["run_id"],
                "benchmark": experiment.get("benchmark", experiment["name"]),
                "variant": experiment.get("variant", ""),
                "problem_size": experiment.get("problem_size", ""),
                "iterations": experiment.get("iterations", ""),
                "mode": mode,
                "trial": trial,
                "is_warmup": int(is_warmup),
                "return_code": result.returncode,
                **timing,
            }
            rows.append(row)
            if result.returncode != 0:
                raise ArtifactRunError(
                    f"{mode} timing failed for {experiment['name']} (return code {result.returncode}).\n"
                    f"stderr:\n{result.stderr[-4000:]}"
                )
    return rows


def median_measured(rows: Sequence[Dict[str, Any]], mode: str) -> float:
    values = [
        as_float(row.get("wall_seconds"))
        for row in rows
        if row.get("mode") == mode and not bool(row.get("is_warmup"))
    ]
    values = [value for value in values if np.isfinite(value)]
    return float(np.median(values)) if values else np.nan


def wait_for_object_map(
    path: Path,
    reducer: OnlineTraceReducer,
    expected_objects: Sequence[str],
    process: subprocess.Popen,
    timeout_seconds: float = 60.0,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[str]]:
    expected = {str(name) for name in expected_objects if str(name).strip()}
    deadline = time.monotonic() + max(1.0, timeout_seconds)
    last_signature: Optional[Tuple[int, int]] = None
    stable_since = time.monotonic()
    regions: Dict[str, List[Dict[str, Any]]] = {}
    while time.monotonic() < deadline:
        if path.exists() and path.stat().st_size > 0:
            stat = path.stat()
            signature = (stat.st_size, stat.st_mtime_ns)
            if signature != last_signature:
                last_signature = signature
                stable_since = time.monotonic()
            try:
                parsed = parse_data_object_map_file(str(path))
            except Exception:
                parsed = {}
            if parsed:
                regions = parsed
                loaded = set(parsed)
                ready_marker = "DATA_OBJECT_MAP_READY" in path.read_text(
                    encoding="utf-8", errors="replace"
                )
                stable = time.monotonic() - stable_since >= 0.5
                if ready_marker or expected.issubset(loaded) or (not expected and stable):
                    reducer.set_data_regions(parsed)
                    return parsed, sorted(expected - loaded)
        if process.poll() is not None and not regions:
            break
        time.sleep(0.05)
    if regions:
        reducer.set_data_regions(regions)
    return regions, sorted(expected - set(regions))


def make_reducer(cache: Dict[str, Any], collect_gt: bool) -> OnlineTraceReducer:
    counter_size = int(cache["counter_size"])
    return OnlineTraceReducer(
        cache_sets=int(cache["sets"]),
        cache_ways=int(cache["ways"]),
        phase_size=int(cache.get("phase_size", 50000)),
        assoc_window_size=counter_size,
        max_sample_events=int(cache.get("max_sample_events", 50000)),
        bounded_mode=True,
        max_phase_entries=int(cache.get("max_phase_entries", 2000)),
        max_stride_entries=1,
        max_reuse_tracked_lines=int(cache.get("max_reuse_tracked_lines", 1000000)),
        max_unique_cache_lines_tracked=int(cache.get("max_reuse_tracked_lines", 1000000)),
        max_object_remap_cache_lines=int(cache.get("max_object_remap_cache_lines", 1000000)),
        stream_report_interval=1000000,
        sample_update_interval=10000,
        collect_ground_truth=collect_gt,
        fast_mode=True,
    )


def run_counter_pass(
    experiment: Dict[str, Any],
    config_dir: Path,
    launcher: str,
    cache: Dict[str, Any],
    collect_gt: bool,
    failure_dir: Path,
) -> Tuple[OnlineTraceReducer, Dict[str, float], Dict[str, Any]]:
    mode = "model_plus_gt" if collect_gt else "model_only"
    reducer = make_reducer(cache, collect_gt=collect_gt)
    work_dir = resolve_path(experiment["work_dir"], config_dir)
    work_wsl = windows_to_wsl(work_dir)
    expected_objects = list(experiment.get("expected_objects", []))
    run_token = f"{clean_id(experiment['run_id'])}_{mode}_{uuid.uuid4().hex[:8]}"

    with tempfile.TemporaryDirectory(prefix="cmsa_paper_stream_") as temp_dir_text:
        temp_dir = Path(temp_dir_text)
        map_path = temp_dir / "data_objects.map"
        time_path = temp_dir / f"{mode}.time"
        log_path = temp_dir / f"{mode}.log"
        fifo_path = f"/tmp/cmsa_paper_{run_token}.fifo"
        env = dict(experiment.get("env", {}))
        env.update({
            "DEBUGINFOD_URLS": "",
            "DATA_OBJECT_MAP": windows_to_wsl(map_path),
        })
        gt_value = "yes" if collect_gt else "no"
        command = (
            f"{shlex.quote(launcher)} --tool=cachegrind --cache-sim=yes "
            f"--cachegrind-out-file=/dev/null {valgrind_d1_option(cache)} "
            f"--d1-trace=counter --d1-counter-size={int(cache['counter_size'])} "
            f"--d1-ground-truth={gt_value} --d1-trace-file={shlex.quote(fifo_path)} "
            f"{experiment['command']}"
        )
        script = (
            f"cd {shlex.quote(work_wsl)} || exit 1; "
            f"rm -f {shlex.quote(fifo_path)}; "
            f"mkfifo {shlex.quote(fifo_path)} || exit 1; "
            f"(cat {shlex.quote(fifo_path)}) & catpid=$!; "
            f"{shell_env(env)} /usr/bin/time -f '%e,%U,%S,%M' "
            f"-o {shlex.quote(windows_to_wsl(time_path))} "
            f"{command} >{shlex.quote(windows_to_wsl(log_path))} 2>&1; "
            "status=$?; "
            "if [ $status -ne 0 ]; then kill $catpid 2>/dev/null; fi; "
            "wait $catpid 2>/dev/null; "
            f"rm -f {shlex.quote(fifo_path)}; exit $status"
        )

        print(f"[stream] {experiment['name']} {mode} (GT={'on' if collect_gt else 'off'})", flush=True)
        process = subprocess.Popen(
            ["wsl", "bash", "-lc", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=4 * 1024 * 1024,
        )
        regions, missing_expected = wait_for_object_map(
            map_path,
            reducer,
            expected_objects,
            process,
            timeout_seconds=float(experiment.get("object_map_timeout_seconds", 60.0)),
        )
        last_progress = 0.0
        last_map_signature: Optional[Tuple[int, int]] = None

        def progress_callback(_records: int, misses: int) -> None:
            nonlocal last_progress, last_map_signature, regions, missing_expected
            now = time.monotonic()
            if map_path.exists() and map_path.stat().st_size > 0:
                stat = map_path.stat()
                signature = (stat.st_size, stat.st_mtime_ns)
                if signature != last_map_signature:
                    last_map_signature = signature
                    try:
                        parsed = parse_data_object_map_file(str(map_path))
                    except Exception:
                        parsed = {}
                    if parsed:
                        regions = parsed
                        reducer.set_data_regions(parsed)
                        missing_expected = sorted(set(expected_objects) - set(parsed))
            if now - last_progress >= 2.0:
                last_progress = now
                print(f"  {misses:,} misses reduced", flush=True)

        stream_error = ""
        try:
            if process.stdout is None:
                raise ArtifactRunError("WSL FIFO stdout was not available.")
            reducer.process_binary_stream(process.stdout, progress_callback=progress_callback)
        except Exception as exc:
            stream_error = str(exc)
            process.terminate()

        return_code = process.wait()
        shell_stderr = ""
        if process.stderr is not None:
            shell_stderr = process.stderr.read().decode("utf-8", errors="replace")
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        if stream_error or return_code != 0 or reducer.total_misses <= 0:
            failure_dir.mkdir(parents=True, exist_ok=True)
            saved_log = failure_dir / f"{clean_id(experiment['run_id'])}_{mode}.log"
            saved_log.write_text(
                f"stream_error={stream_error}\nreturn_code={return_code}\n\n"
                f"shell stderr:\n{shell_stderr}\n\nValgrind output:\n{log_text}",
                encoding="utf-8",
            )
            raise ArtifactRunError(
                f"{mode} failed for {experiment['name']}. See {saved_log}"
            )
        timing = read_time_file(time_path)
        map_info = {
            "object_map_names": sorted(regions),
            "missing_expected_objects": missing_expected,
            "object_map_region_count": sum(len(items) for items in regions.values()),
        }
        return reducer, timing, map_info


def merge_gt_columns(
    model_frame: pd.DataFrame,
    gt_frame: Optional[pd.DataFrame],
    key: str,
) -> pd.DataFrame:
    if gt_frame is None or gt_frame.empty or model_frame.empty:
        return model_frame.copy()
    gt_columns = [
        key,
        "gt_capacity_misses",
        "gt_conflict_misses",
        "gt_compulsory_misses",
        "gt_unknown_misses",
        "gt_signed",
        "gt_family",
        "gt_family_from_scope",
    ]
    available = [column for column in gt_columns if column in gt_frame.columns]
    gt_part = gt_frame[available].copy()
    rename = {column: f"_eval_{column}" for column in available if column != key}
    gt_part = gt_part.rename(columns=rename)
    return model_frame.merge(gt_part, on=key, how="left")


def build_counter_output(
    experiment: Dict[str, Any],
    model: OnlineTraceReducer,
    gt: Optional[OnlineTraceReducer],
) -> pd.DataFrame:
    frame = model.counter_summary_dataframe().copy()
    gt_frame = gt.counter_summary_dataframe().copy() if gt is not None else None
    frame = merge_gt_columns(frame, gt_frame, "counter_number")
    prefix = {
        "run_id": experiment["run_id"],
        "benchmark": experiment.get("benchmark", experiment["name"]),
        "variant": experiment.get("variant", ""),
        "problem_size": experiment.get("problem_size", ""),
        "iterations": experiment.get("iterations", ""),
    }
    rows = []
    for row in frame.to_dict("records"):
        cap = row.get("_eval_gt_capacity_misses", 0) if gt is not None else np.nan
        conf = row.get("_eval_gt_conflict_misses", 0) if gt is not None else np.nan
        comp = row.get("_eval_gt_compulsory_misses", 0) if gt is not None else np.nan
        unk = row.get("_eval_gt_unknown_misses", 0) if gt is not None else np.nan
        gt_signed, gt_family = family_from_counts(cap, conf, comp, unk) if gt is not None else (np.nan, "")
        pred_family = str(row.get("pred_family", ""))
        out = {
            **prefix,
            "counter_number": row.get("counter_number"),
            "counter_size_k": row.get("counter_size"),
            "miss_start": row.get("miss_start"),
            "miss_end": row.get("miss_end"),
            "seq_start": row.get("seq_start"),
            "seq_end": row.get("seq_end"),
            "misses": row.get("misses"),
            "estimated_hits_since_last": row.get("estimated_hits_since_last"),
            "estimated_accesses": row.get("estimated_accesses"),
            "miss_density": row.get("miss_density"),
            "unique_sets": row.get("unique_sets"),
            "set_coverage": row.get("set_coverage"),
            "footprint_ratio": row.get("footprint_ratio"),
            "overfill": row.get("overfill"),
            "set_cv": row.get("set_cv"),
            "miss_distance_long_ratio": row.get("long_reuse_ratio"),
            "exec_miss_distance_long_ratio": row.get("long_exec_reuse_ratio"),
            "signed_set_coverage": row.get("signed_setcov"),
            "signed_footprint_ratio": row.get("signed_footprint"),
            "signed_overfill": row.get("signed_overfill"),
            "signed_set_cv": row.get("signed_setcv"),
            "signed_miss_distance": row.get("signed_miss_dist"),
            "pred_signed_score": row.get("pred_signed_score"),
            "pred_family": pred_family,
            "ground_truth_collected": int(gt is not None),
            "gt_capacity_misses": cap,
            "gt_conflict_misses": conf,
            "gt_compulsory_misses": comp,
            "gt_unknown_misses": unk,
            "gt_signed_score": gt_signed,
            "gt_family": gt_family,
            "prediction_matches_gt_family": (
                int(pred_family == gt_family)
                if gt_family in {"capacity", "conflict", "mixed"} else np.nan
            ),
        }
        rows.append(out)
    return pd.DataFrame(rows, columns=COUNTER_COLUMNS)


def build_object_output(
    experiment: Dict[str, Any],
    model: OnlineTraceReducer,
    gt: Optional[OnlineTraceReducer],
) -> pd.DataFrame:
    frame = model.object_summary_dataframe().copy()
    gt_frame = gt.object_summary_dataframe().copy() if gt is not None else None
    frame = merge_gt_columns(frame, gt_frame, "object")
    prefix = {
        "run_id": experiment["run_id"],
        "benchmark": experiment.get("benchmark", experiment["name"]),
        "variant": experiment.get("variant", ""),
        "problem_size": experiment.get("problem_size", ""),
        "iterations": experiment.get("iterations", ""),
    }
    rows = []
    for row in frame.to_dict("records"):
        name = str(row.get("object", "unknown") or "unknown")
        cap = row.get("_eval_gt_capacity_misses", 0) if gt is not None else np.nan
        conf = row.get("_eval_gt_conflict_misses", 0) if gt is not None else np.nan
        comp = row.get("_eval_gt_compulsory_misses", 0) if gt is not None else np.nan
        unk = row.get("_eval_gt_unknown_misses", 0) if gt is not None else np.nan
        gt_signed, gt_family = family_from_counts(cap, conf, comp, unk) if gt is not None else (np.nan, "")
        pred_family = str(row.get("cheap_pred_family", ""))
        out = {
            **prefix,
            "object": name,
            "is_named_object": int(name.lower() != "unknown"),
            "misses_estimate": row.get("misses"),
            "miss_share_pct": row.get("miss_pct"),
            "count_estimation_basis": row.get("count_estimation_basis"),
            "counter_count": row.get("cheap_window_count", row.get("counter_count")),
            "counter_event_count": row.get("cheap_window_event_count", row.get("counter_event_count")),
            "counter_coverage": row.get("cheap_scope_counter_coverage", row.get("object_counter_coverage")),
            "scope_basis": row.get("cheap_diagnostic_basis", row.get("window_estimation_basis")),
            "scope_window_reliable": row.get("cheap_object_window_reliable", row.get("object_window_reliable")),
            "global_fallback_used": row.get("cheap_object_used_global_joint_fallback", row.get("object_used_global_joint_fallback")),
            "prediction_reliability": row.get("cheap_prediction_reliability"),
            "set_coverage": row.get("cheap_set_coverage"),
            "footprint_ratio": row.get("cheap_footprint_proxy"),
            "overfill": row.get("cheap_overfill"),
            "set_cv": row.get("cheap_set_cv"),
            "miss_distance_long_pct": row.get("cheap_scope_miss_dist_input_pct"),
            "miss_distance_available": row.get("cheap_scope_miss_dist_available"),
            "miss_distance_basis": row.get("cheap_scope_miss_dist_basis"),
            "signed_set_coverage": row.get("cheap_signed_setcov"),
            "signed_footprint_ratio": row.get("cheap_signed_footprint_proxy"),
            "signed_overfill": row.get("cheap_signed_overfill"),
            "signed_set_cv": row.get("cheap_signed_setcv"),
            "signed_miss_distance": row.get("cheap_signed_miss_dist_neutral"),
            "pred_signed_score": row.get("cheap_pred_signed_score"),
            "pred_family": pred_family,
            "pred_confidence": row.get("cheap_pred_confidence"),
            "low_support_scope": row.get("cheap_low_support_scope"),
            "ground_truth_collected": int(gt is not None),
            "gt_capacity_misses": cap,
            "gt_conflict_misses": conf,
            "gt_compulsory_misses": comp,
            "gt_unknown_misses": unk,
            "gt_signed_score": gt_signed,
            "gt_family": gt_family,
            "prediction_matches_gt_family": (
                int(pred_family == gt_family)
                if gt_family in {"capacity", "conflict", "mixed"} and pred_family != "unknown"
                else np.nan
            ),
        }
        rows.append(out)
    return pd.DataFrame(rows, columns=OBJECT_COLUMNS)


def build_program_output(
    experiment: Dict[str, Any],
    cache: Dict[str, Any],
    model: OnlineTraceReducer,
    gt: Optional[OnlineTraceReducer],
    object_frame: pd.DataFrame,
    timing_rows: Sequence[Dict[str, Any]],
    model_timing: Dict[str, float],
    gt_timing: Optional[Dict[str, float]],
    map_info: Dict[str, Any],
) -> Dict[str, Any]:
    metrics = metrics_dict(model)
    gt_metrics = metrics_dict(gt) if gt is not None else {}
    gt_cap = gt_metrics.get("gt_capacity_misses", np.nan) if gt is not None else np.nan
    gt_conf = gt_metrics.get("gt_conflict_misses", np.nan) if gt is not None else np.nan
    gt_comp = gt_metrics.get("gt_compulsory_misses", np.nan) if gt is not None else np.nan
    gt_unk = gt_metrics.get("gt_unknown_misses", np.nan) if gt is not None else np.nan
    gt_signed, gt_family = family_from_counts(gt_cap, gt_conf, gt_comp, gt_unk) if gt is not None else (np.nan, "")
    native_seconds = median_measured(timing_rows, "native")
    baseline_seconds = median_measured(timing_rows, "cachegrind_baseline")
    model_seconds = as_float(model_timing.get("wall_seconds"))
    gt_seconds = as_float(gt_timing.get("wall_seconds")) if gt_timing else np.nan
    named = object_frame[object_frame["is_named_object"] == 1] if not object_frame.empty else object_frame
    unknown = object_frame[object_frame["is_named_object"] == 0] if not object_frame.empty else object_frame
    named_misses = float(pd.to_numeric(named.get("misses_estimate", pd.Series(dtype=float)), errors="coerce").sum())
    unknown_misses = float(pd.to_numeric(unknown.get("misses_estimate", pd.Series(dtype=float)), errors="coerce").sum())
    object_total = named_misses + unknown_misses
    detected_names = sorted(str(name) for name in named.get("object", pd.Series(dtype=str)).dropna().unique())
    expected_names = sorted(str(name) for name in experiment.get("expected_objects", []))
    pred_family = str(metrics.get("pred_family", ""))
    return {
        "run_id": experiment["run_id"],
        "benchmark": experiment.get("benchmark", experiment["name"]),
        "variant": experiment.get("variant", ""),
        "problem_size": experiment.get("problem_size", ""),
        "iterations": experiment.get("iterations", ""),
        "status": "complete",
        "timestamp_utc": utc_now(),
        "cache_sets": int(cache["sets"]),
        "cache_ways": int(cache["ways"]),
        "cache_capacity_lines": int(cache["sets"]) * int(cache["ways"]),
        "cache_line_size_bytes": int(cache["line_size"]),
        "counter_size_k": int(cache["counter_size"]),
        "counter_count": metrics.get("counter_summary_records"),
        "cache_misses": metrics.get("cache_misses"),
        "estimated_hits_since_last": metrics.get("estimated_hits_since_last"),
        "estimated_accesses": metrics.get("estimated_accesses_miss_plus_hits_since_last"),
        "miss_density": metrics.get("miss_density"),
        "diagnostic_basis": metrics.get("diagnostic_basis"),
        "set_coverage": metrics.get("set_coverage"),
        "footprint_ratio": metrics.get("footprint_ratio"),
        "overfill": metrics.get("overfill"),
        "set_cv": metrics.get("set_cv"),
        "miss_distance_long_pct": metrics.get("miss_dist_long_pct"),
        "signed_set_coverage": metrics.get("signed_setcov"),
        "signed_footprint_ratio": metrics.get("signed_footprint"),
        "signed_overfill": metrics.get("signed_overfill"),
        "signed_set_cv": metrics.get("signed_setcv"),
        "signed_miss_distance": metrics.get("signed_miss_dist"),
        "pred_signed_score": metrics.get("pred_signed_score"),
        "pred_family": pred_family,
        "pred_confidence": metrics.get("pred_confidence"),
        "score_method": metrics.get("score_method"),
        "model_version": metrics.get("model_version"),
        "ground_truth_collected": int(gt is not None),
        "gt_capacity_misses": gt_cap,
        "gt_conflict_misses": gt_conf,
        "gt_compulsory_misses": gt_comp,
        "gt_unknown_misses": gt_unk,
        "gt_signed_score": gt_signed,
        "gt_family": gt_family,
        "prediction_matches_gt_family": (
            int(pred_family == gt_family)
            if gt_family in {"capacity", "conflict", "mixed"} else np.nan
        ),
        "named_objects_detected": ",".join(detected_names),
        "expected_objects": ",".join(expected_names),
        "missing_expected_objects": ",".join(map_info.get("missing_expected_objects", [])),
        "named_object_misses_estimate": named_misses,
        "unknown_object_misses_estimate": unknown_misses,
        "object_mapping_coverage": safe_ratio(named_misses, object_total),
        "native_median_seconds": native_seconds,
        "cachegrind_baseline_median_seconds": baseline_seconds,
        "model_only_seconds": model_seconds,
        "model_plus_gt_seconds": gt_seconds,
        "cachegrind_vs_native_x": safe_ratio(baseline_seconds, native_seconds),
        "model_vs_native_x": safe_ratio(model_seconds, native_seconds),
        "model_vs_cachegrind_x": safe_ratio(model_seconds, baseline_seconds),
        "model_added_overhead_pct": (
            (safe_ratio(model_seconds, baseline_seconds) - 1.0) * 100.0
            if np.isfinite(safe_ratio(model_seconds, baseline_seconds)) else np.nan
        ),
        "gt_added_overhead_vs_model_pct": (
            (safe_ratio(gt_seconds, model_seconds) - 1.0) * 100.0
            if np.isfinite(safe_ratio(gt_seconds, model_seconds)) else np.nan
        ),
        "notes": (
            "Predictions come from the GT-disabled pass. Data-object fallback and reliability are disclosed in DataObjects.csv."
        ),
    }


def save_manifest(path: Path, manifest: Dict[str, Any]) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temp, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the minimal CMSA paper/AD experiment and emit compact CSV results."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Experiment JSON file (defaults to paper_experiments.json beside this script).",
    )
    parser.add_argument("--valgrind", default="", help="Augmented Valgrind launcher path or WSL command.")
    parser.add_argument("--output", default="", help="New output directory. A timestamped directory is used by default.")
    parser.add_argument("--gt", choices=("config", "yes", "no"), default="config", help="Override optional GT collection.")
    parser.add_argument("--only", default="", help="Comma-separated run IDs or names to run.")
    parser.add_argument("--resume", action="store_true", help="Resume an existing output directory.")
    parser.add_argument("--no-build", action="store_true", help="Use existing benchmark binaries.")
    parser.add_argument("--skip-timing", action="store_true", help="Skip native and baseline Cachegrind reference timings.")
    parser.add_argument("--warmups", type=int, default=None, help="Override timing warm-ups.")
    parser.add_argument("--reference-repetitions", type=int, default=None, help="Override measured reference repetitions.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and list the selected experiments without running them.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    config_path = (
        resolve_path(args.config, Path.cwd())
        if args.config
        else script_dir / "paper_experiments.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config_dir = config_path.parent
    cache = dict(config["cache"])
    required_cache = {"sets", "ways", "line_size", "counter_size"}
    missing_cache = required_cache - set(cache)
    if missing_cache:
        raise ArtifactRunError(f"Missing cache configuration fields: {sorted(missing_cache)}")

    launcher_value = args.valgrind or config.get("valgrind_launcher", "valgrind")
    launcher = launcher_for_wsl(str(launcher_value), config_dir)
    gt_enabled = bool_from_config(config.get("ground_truth", False))
    if args.gt != "config":
        gt_enabled = args.gt == "yes"
    timing_config = dict(config.get("timing", {}))
    warmups = max(0, args.warmups if args.warmups is not None else int(timing_config.get("warmups", 1)))
    repetitions = max(1, args.reference_repetitions if args.reference_repetitions is not None else int(timing_config.get("reference_repetitions", 5)))

    experiments = []
    for raw in config.get("experiments", []):
        experiment = dict(raw)
        experiment["run_id"] = clean_id(experiment.get("run_id", experiment["name"]))
        experiments.append(experiment)
    only = {clean_id(item) for item in args.only.split(",") if item.strip()}
    if only:
        experiments = [
            experiment for experiment in experiments
            if experiment["run_id"] in only or clean_id(experiment["name"]) in only
        ]
    if not experiments:
        raise ArtifactRunError("No experiments were selected.")

    if args.output:
        output_dir = resolve_path(args.output, Path.cwd())
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = script_dir / "results" / f"paper_run_{stamp}"
    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume:
        raise ArtifactRunError(
            f"Output directory is not empty: {output_dir}\nUse --resume or choose a new directory."
        )

    print(f"CMSA paper artifact {ARTIFACT_VERSION}")
    print(f"Config: {config_path}")
    print(f"Augmented Valgrind: {launcher}")
    print(f"GT evaluation pass: {'enabled' if gt_enabled else 'disabled'}")
    print("Selected experiments:")
    for experiment in experiments:
        print(f"  - {experiment['run_id']}: {experiment['command']}")
    if args.dry_run:
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    counters_dir = output_dir / "Counters"
    failures_dir = output_dir / "failures"
    counters_dir.mkdir(exist_ok=True)
    program_path = output_dir / "Program.csv"
    objects_path = output_dir / "DataObjects.csv"
    timing_path = output_dir / "Timing.csv"
    manifest_path = output_dir / "Manifest.json"
    program_table = load_csv(program_path, PROGRAM_COLUMNS)
    object_table = load_csv(objects_path, OBJECT_COLUMNS)
    timing_table = load_csv(timing_path, TIMING_COLUMNS)
    completed = set(
        program_table.loc[program_table["status"] == "complete", "run_id"].astype(str)
    ) if not program_table.empty else set()

    manifest: Dict[str, Any] = {
        "artifact_version": ARTIFACT_VERSION,
        "started_utc": utc_now(),
        "completed_utc": None,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "analysis_sha256": sha256_file(script_dir / "analysis.py"),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "valgrind_launcher": launcher,
        "ground_truth_enabled": gt_enabled,
        "ground_truth_independence": "GT is collected in a separate pass and merged after model prediction.",
        "cache": cache,
        "timing": {"warmups": warmups, "reference_repetitions": repetitions},
        "outputs": {
            "program": "Program.csv",
            "data_objects": "DataObjects.csv",
            "timing": "Timing.csv",
            "counters": "Counters/<run_id>.csv.gz",
        },
        "excluded_outputs": [
            "remedies",
            "stride analysis",
            "heatmaps",
            "phase tables",
            "source-line tables",
            "replacement relationships",
            "raw traces",
        ],
        "runs": [],
    }
    save_manifest(manifest_path, manifest)

    check_valgrind(launcher)
    if not args.no_build:
        compiled: set[Tuple[str, str]] = set()
        for experiment in experiments:
            compile_command = str(experiment.get("compile", "")).strip()
            if not compile_command:
                continue
            work_dir = str(resolve_path(experiment["work_dir"], config_dir))
            key = (work_dir, compile_command)
            if key not in compiled:
                compile_experiment(experiment, config_dir)
                compiled.add(key)

    for run_index, experiment in enumerate(experiments, start=1):
        run_id = experiment["run_id"]
        if args.resume and run_id in completed:
            print(f"[skip] {run_id} already complete", flush=True)
            continue
        print(f"\n[{run_index}/{len(experiments)}] {run_id}", flush=True)
        run_timing_rows: List[Dict[str, Any]] = []
        try:
            if not args.skip_timing:
                run_timing_rows.extend(measure_reference_mode(
                    "native", experiment, config_dir, launcher, cache, warmups, repetitions
                ))
                run_timing_rows.extend(measure_reference_mode(
                    "cachegrind_baseline", experiment, config_dir, launcher, cache, warmups, repetitions
                ))

            model, model_timing, model_map = run_counter_pass(
                experiment, config_dir, launcher, cache, False, failures_dir
            )
            run_timing_rows.append({
                "run_id": run_id,
                "benchmark": experiment.get("benchmark", experiment["name"]),
                "variant": experiment.get("variant", ""),
                "problem_size": experiment.get("problem_size", ""),
                "iterations": experiment.get("iterations", ""),
                "mode": "model_only",
                "trial": 1,
                "is_warmup": 0,
                "return_code": 0,
                **model_timing,
            })

            gt_reducer: Optional[OnlineTraceReducer] = None
            gt_timing: Optional[Dict[str, float]] = None
            if gt_enabled:
                gt_reducer, gt_timing, _gt_map = run_counter_pass(
                    experiment, config_dir, launcher, cache, True, failures_dir
                )
                run_timing_rows.append({
                    "run_id": run_id,
                    "benchmark": experiment.get("benchmark", experiment["name"]),
                    "variant": experiment.get("variant", ""),
                    "problem_size": experiment.get("problem_size", ""),
                    "iterations": experiment.get("iterations", ""),
                    "mode": "model_plus_gt",
                    "trial": 1,
                    "is_warmup": 0,
                    "return_code": 0,
                    **gt_timing,
                })

            counter_frame = build_counter_output(experiment, model, gt_reducer)
            object_frame = build_object_output(experiment, model, gt_reducer)
            program_row = build_program_output(
                experiment,
                cache,
                model,
                gt_reducer,
                object_frame,
                run_timing_rows,
                model_timing,
                gt_timing,
                model_map,
            )
            counter_path = counters_dir / f"{run_id}.csv.gz"
            write_csv_atomic(counter_frame, counter_path, COUNTER_COLUMNS, gzip=True)

            program_table = program_table[program_table["run_id"].astype(str) != run_id]
            object_table = object_table[object_table["run_id"].astype(str) != run_id]
            timing_table = timing_table[timing_table["run_id"].astype(str) != run_id]
            program_table = append_rows(program_table, [program_row], PROGRAM_COLUMNS)
            object_table = append_rows(object_table, object_frame.to_dict("records"), OBJECT_COLUMNS)
            timing_table = append_rows(timing_table, run_timing_rows, TIMING_COLUMNS)
            write_csv_atomic(program_table, program_path, PROGRAM_COLUMNS)
            write_csv_atomic(object_table, objects_path, OBJECT_COLUMNS)
            write_csv_atomic(timing_table, timing_path, TIMING_COLUMNS)

            manifest["runs"].append({
                "run_id": run_id,
                "status": "complete",
                "completed_utc": utc_now(),
                "counter_file": str(counter_path.relative_to(output_dir)),
                "counter_rows": len(counter_frame),
                "object_rows": len(object_frame),
                "ground_truth_collected": gt_enabled,
                "object_map_names": model_map.get("object_map_names", []),
                "missing_expected_objects": model_map.get("missing_expected_objects", []),
            })
            save_manifest(manifest_path, manifest)
            print(
                f"[done] {run_id}: {program_row['pred_family']} "
                f"({int(program_row['cache_misses']):,} misses, {len(counter_frame):,} counters)",
                flush=True,
            )
        except KeyboardInterrupt:
            print("Interrupted by user. Partial aggregate tables remain usable.", file=sys.stderr)
            return 130
        except Exception as exc:
            failure_row = {
                "run_id": run_id,
                "benchmark": experiment.get("benchmark", experiment["name"]),
                "variant": experiment.get("variant", ""),
                "problem_size": experiment.get("problem_size", ""),
                "iterations": experiment.get("iterations", ""),
                "status": "failed",
                "timestamp_utc": utc_now(),
                "notes": str(exc),
            }
            program_table = program_table[program_table["run_id"].astype(str) != run_id]
            program_table = append_rows(program_table, [failure_row], PROGRAM_COLUMNS)
            timing_table = timing_table[timing_table["run_id"].astype(str) != run_id]
            timing_table = append_rows(timing_table, run_timing_rows, TIMING_COLUMNS)
            write_csv_atomic(program_table, program_path, PROGRAM_COLUMNS)
            write_csv_atomic(timing_table, timing_path, TIMING_COLUMNS)
            manifest["runs"].append({
                "run_id": run_id,
                "status": "failed",
                "completed_utc": utc_now(),
                "error": str(exc),
            })
            save_manifest(manifest_path, manifest)
            print(f"[failed] {run_id}: {exc}", file=sys.stderr, flush=True)
            if bool_from_config(config.get("stop_on_error", True)):
                return 1

    manifest["completed_utc"] = utc_now()
    save_manifest(manifest_path, manifest)
    print(f"\nResults: {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ArtifactRunError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
