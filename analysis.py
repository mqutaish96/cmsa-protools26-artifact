#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""CMSA analysis engine copied from the full research tool.

Artifact note
-------------
This file is intentionally kept close to the main project's implementation so
that the paper artifact runs the same counter-to-signal calculations.  The
paper-facing runner imports only ``OnlineTraceReducer`` and the object-map
parser, then exports the five primary signals, classifications, optional
ground truth, and timing data.  Remedy, stride, heatmap, source-line, phase,
and replacement outputs are deliberately excluded by ``paper_runner.py``.

Ground-truth fields are never inputs to the five-signal prediction.  When GT
is enabled, it is collected in a separate pass and merged only for evaluation.
"""

import os
import re
import json
import io
import math
import random
import struct
import time
import concurrent.futures
from bisect import bisect_right
from datetime import datetime
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Any, Set

import pandas as pd
import numpy as np

from constants import CACHE_LINE_SIZE


# =============================================================================
# DATA CLASSES
# =============================================================================
@dataclass
class WindowResult:
    idx: int
    start: int
    end: int
    unique_sets: int
    coverage: float
    label: str


@dataclass
class WindowDeviationStats:
    window_idx: int
    start: int
    end: int
    setcov: float
    footprint: float
    overfill: float
    set_cv: float
    self_evict_rate: float
    young_evict_rate: float
    setcov_zscore: float = 0.0
    footprint_zscore: float = 0.0
    overfill_zscore: float = 0.0
    set_cv_zscore: float = 0.0
    anomaly_score: float = 0.0


@dataclass
class Phase:
    start: int
    end: int
    length: int
    unique_sets: int
    avg_coverage: float
    phase_type: str


@dataclass
class ClassificationResult:
    gt_capacity_count: int = 0
    gt_conflict_count: int = 0
    gt_capacity_pct: float = 0.0
    gt_conflict_pct: float = 0.0
    gt_dominant: str = "unknown"
    pred_capacity_score: float = 0.0
    pred_conflict_score: float = 0.0
    pred_combined_score: float = 0.0
    pred_dominant: str = "mixed"
    pred_confidence: float = 0.0
    signal_scores: Dict[str, float] = field(default_factory=dict)
    signal_interpretations: Dict[str, str] = field(default_factory=dict)
    raw_signals: Dict[str, float] = field(default_factory=dict)
    primary_recommendation: str = ""
    secondary_recommendation: str = ""
    detailed_actions: List[str] = field(default_factory=list)
    prediction_correct: bool = False
    error_magnitude: float = 0.0
    remedy_scores: Dict[str, float] = field(default_factory=dict)
    remedy_recommendation: Dict[str, Any] = field(default_factory=dict)


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def align_addr(addr: int) -> int:
    return addr & ~(CACHE_LINE_SIZE - 1)


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b != 0 else default


def set_concentration_overfill(counts_full: np.ndarray) -> float:
    """Return hotspot-sensitive relative set overfill.

    The intended meaning is "how much hotter a high-pressure set is than the
    uniform expectation".  A pure p95 is good for balanced traces, but it fails
    when only one or two sets are active: with 64 sets and one hot set, the 95th
    percentile is still zero.  In that sparse-hotset case, use the max set count
    as the hotspot representative.

    Balanced capacity pressure across all sets -> about 1.0.
    One-set conflict pressure with 64 sets -> about 64.0.
    """
    if counts_full is None or len(counts_full) == 0:
        return 1.0
    counts = np.asarray(counts_full, dtype=float)
    total = float(np.sum(counts))
    if total <= 0:
        return 1.0
    expected = total / float(len(counts))
    if expected <= 0:
        return 1.0

    p95_count = float(np.percentile(counts, 95))
    max_count = float(np.max(counts))
    representative_hot_count = p95_count

    # Sparse conflict edge case: p95 can be below the mean even though one set is
    # dramatically hotter than expected. Use max only when p95 would hide a real
    # hotspot; this preserves p95 behavior for broad balanced pressure.
    if max_count > expected and p95_count < expected:
        representative_hot_count = max_count

    return representative_hot_count / expected


def _empty_assoc_pressure_metrics(window_size: int = 0) -> Dict[str, float]:
    return {
        "assoc_window_size": int(window_size or 0),
        "assoc_pressure_avg": 0.0,
        "assoc_pressure_p95": 0.0,
        "assoc_pressure_max": 0.0,
        "assoc_max_pressure_avg": 0.0,
        "assoc_overfull_set_ratio_avg": 0.0,
        "assoc_overfull_window_ratio": 0.0,
        "assoc_excess_line_ratio_avg": 0.0,
        "window_footprint_avg": 0.0,
        "window_footprint_p95": 0.0,
    }


def compute_windowed_associativity_pressure(
    sets: List[int],
    cache_lines: List[int],
    cache_sets: int,
    cache_ways: int,
    window_size: int,
) -> Dict[str, float]:
    """Measure set associativity pressure inside miss windows.

    Overfill/SetCV catch *imbalanced* conflict, where one or a few sets are hot.
    Himeno-style stencil codes can show a different pattern: all sets are used
    evenly, but each set has more distinct competing lines than the associativity
    can hold in a short execution slice. This metric keeps that case visible.

    The input is miss-observed, not a full cache stack distance. Treat it as a
    supporting conflict signal, especially when it combines with high miss
    density or irregular inter-array access.
    """
    if (
        not sets or not cache_lines or cache_sets <= 0 or cache_ways <= 0
        or window_size <= 0
    ):
        return _empty_assoc_pressure_metrics(window_size)

    n = min(len(sets), len(cache_lines))
    if n <= 0:
        return _empty_assoc_pressure_metrics(window_size)

    wsize = max(1, int(window_size))
    capacity = max(1, int(cache_sets) * int(cache_ways))
    pressure_vals: List[float] = []
    max_pressure_vals: List[float] = []
    overfull_set_ratios: List[float] = []
    overfull_windows = 0
    excess_ratios: List[float] = []
    footprint_vals: List[float] = []

    for start in range(0, n, wsize):
        end = min(start + wsize, n)
        per_set_lines: List[Set[int]] = [set() for _ in range(cache_sets)]

        for s, line_id in zip(sets[start:end], cache_lines[start:end]):
            try:
                si = int(s)
                li = int(line_id)
            except Exception:
                continue
            if 0 <= si < cache_sets and li >= 0:
                per_set_lines[si].add(li)

        unique_counts = np.asarray([len(v) for v in per_set_lines], dtype=float)
        unique_total = float(unique_counts.sum())
        if unique_total <= 0:
            continue

        p95_pressure = float(np.percentile(unique_counts, 95)) / float(cache_ways)
        max_pressure = float(np.max(unique_counts)) / float(cache_ways)
        overfull_ratio = float(np.mean(unique_counts > float(cache_ways)))
        excess_ratio = float(np.maximum(unique_counts - float(cache_ways), 0.0).sum() / unique_total)
        footprint_ratio = float(unique_total / float(capacity))

        pressure_vals.append(p95_pressure)
        max_pressure_vals.append(max_pressure)
        overfull_set_ratios.append(overfull_ratio)
        excess_ratios.append(excess_ratio)
        footprint_vals.append(footprint_ratio)
        if p95_pressure > 1.0 or overfull_ratio > 0.25:
            overfull_windows += 1

    if not pressure_vals:
        return _empty_assoc_pressure_metrics(window_size)

    return {
        "assoc_window_size": int(wsize),
        "assoc_pressure_avg": float(np.mean(pressure_vals)),
        "assoc_pressure_p95": float(np.percentile(pressure_vals, 95)),
        "assoc_pressure_max": float(np.max(max_pressure_vals)),
        "assoc_max_pressure_avg": float(np.mean(max_pressure_vals)),
        "assoc_overfull_set_ratio_avg": float(np.mean(overfull_set_ratios)),
        "assoc_overfull_window_ratio": float(overfull_windows / float(len(pressure_vals))),
        "assoc_excess_line_ratio_avg": float(np.mean(excess_ratios)),
        "window_footprint_avg": float(np.mean(footprint_vals)),
        "window_footprint_p95": float(np.percentile(footprint_vals, 95)),
    }


def percent_of_total(a: int, b: int) -> Tuple[float, float]:
    total = a + b
    if total == 0:
        return 0.0, 0.0
    return (100.0 * a / total, 100.0 * b / total)


def next_pow2(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))

def clip_signed(x: float) -> float:
    return max(-1.0, min(1.0, float(x)))

def map_linear_signed(x: float, center: float, half_range: float, reverse: bool = False) -> float:
    if half_range <= 0 or x is None or not np.isfinite(x):
        return 0.0
    score = (float(x) - float(center)) / float(half_range)
    if reverse:
        score = -score
    return clip_signed(score)

def map_log_signed(x: float, center: float, half_range_log2: float, reverse: bool = False, eps: float = 1e-9) -> float:
    if center <= 0 or half_range_log2 <= 0 or x is None:
        return 0.0
    x_val = max(float(x), eps)
    score = (np.log2(x_val) - np.log2(float(center))) / float(half_range_log2)
    if reverse:
        score = -score
    return clip_signed(score)

WINDOW_CALIBRATED_MODEL_VERSION = "window_v10_strict_five_signal_mean"


def _window_calibrated_primary_scores(
    setcov: float,
    footprint: float,
    overfill: float,
    setcv: float,
    miss_dist_long_pct: float,
    window_size: int,
    cache_sets: int,
    cache_ways: int,
    window_event_count: Optional[float] = None,
) -> Dict[str, Any]:
    """Map bounded counter-window signals onto the signed diagnosis scale.

    The global signal mappings assume that the analysis scope can observe an
    arbitrarily large working set. Counter windows cannot: in K miss events the
    maximum miss-observed footprint is K / cache_capacity. This calibration keeps
    the old signal meanings, but scales the thresholds to what one bounded
    counter period can actually prove.
    """
    events = float(window_event_count if window_event_count is not None else window_size)
    if not np.isfinite(events) or events <= 0:
        events = float(window_size or 0)
    events = max(1.0, events)
    cache_sets_i = max(1, int(cache_sets or 1))
    cache_ways_i = max(1, int(cache_ways or 1))
    cache_capacity = float(cache_sets_i * cache_ways_i)
    expected_per_set = max(events / float(cache_sets_i), 1e-9)

    scores: Dict[str, Any] = {}

    # SetCoverage: if a tiny scope cannot possibly touch many sets, damp the
    # signed magnitude rather than treating limited observability as conflict.
    max_observable_setcov = clip01(events / float(cache_sets_i))
    if max_observable_setcov >= 0.995:
        setcov_score = map_linear_signed(setcov, center=0.45, half_range=0.35, reverse=False)
    else:
        normalized_setcov = clip01(safe_div(float(setcov), max_observable_setcov))
        observability = clip01(max_observable_setcov / 0.70)
        setcov_score = clip_signed(
            map_linear_signed(normalized_setcov, center=0.45, half_range=0.35, reverse=False) *
            max(0.25, observability)
        )
    scores["setcov"] = setcov_score

    # Footprint: for K near cache capacity, a footprint near K/capacity is the
    # strongest capacity evidence the bounded window can show.
    max_observable_footprint = max(0.0, events / cache_capacity)
    if max_observable_footprint > 1.0:
        footprint_half_range = max(0.15, min(1.0, max_observable_footprint - 1.0))
        footprint_score = map_linear_signed(
            footprint,
            center=1.0,
            half_range=footprint_half_range,
            reverse=False,
        )
    else:
        footprint_score = map_linear_signed(footprint, center=1.0, half_range=1.0, reverse=False)
        # A window smaller than the cache cannot prove low-footprint conflict.
        footprint_score = max(footprint_score, -0.25 * clip01(max_observable_footprint))
    scores["footprint"] = clip_signed(footprint_score)

    # Overfill and SetCV need a sampling-noise allowance. With only a bounded
    # number of misses per set, balanced traces naturally fluctuate around 1.0
    # overfill and nonzero CV. The allowance shrinks as expected_per_set grows.
    overfill_noise = 2.0 / math.sqrt(expected_per_set)
    balanced_overfill_limit = max(1.15, min(2.00, 1.0 + overfill_noise))
    conflict_overfill_limit = max(2.50, balanced_overfill_limit * 2.0)
    if overfill <= balanced_overfill_limit:
        overfill_score = 1.0
    elif overfill >= conflict_overfill_limit:
        overfill_score = -1.0
    else:
        overfill_score = 1.0 - 2.0 * safe_div(
            float(overfill) - balanced_overfill_limit,
            conflict_overfill_limit - balanced_overfill_limit,
        )
    scores["overfill"] = clip_signed(overfill_score)

    setcv_noise = 1.0 / math.sqrt(expected_per_set)
    balanced_setcv_limit = max(0.10, min(1.25, 1.75 * setcv_noise))
    conflict_setcv_limit = max(1.00, balanced_setcv_limit * 3.0)
    if setcv <= balanced_setcv_limit:
        setcv_score = 1.0
    elif setcv >= conflict_setcv_limit:
        setcv_score = -1.0
    else:
        setcv_score = 1.0 - 2.0 * safe_div(
            float(setcv) - balanced_setcv_limit,
            conflict_setcv_limit - balanced_setcv_limit,
        )
    scores["setcv"] = clip_signed(setcv_score)

    scores["miss_dist"] = map_linear_signed(miss_dist_long_pct, center=50.0, half_range=30.0, reverse=False)
    scores["window_effective_events"] = float(events)
    scores["window_expected_per_set"] = float(expected_per_set)
    scores["window_max_observable_setcov"] = float(max_observable_setcov)
    scores["window_max_observable_footprint"] = float(max_observable_footprint)
    scores["window_balanced_overfill_limit"] = float(balanced_overfill_limit)
    scores["window_conflict_overfill_limit"] = float(conflict_overfill_limit)
    scores["window_balanced_setcv_limit"] = float(balanced_setcv_limit)
    scores["window_conflict_setcv_limit"] = float(conflict_setcv_limit)
    scores["score_calibration"] = "counter_window"
    return scores

def signed_score_label(score: float) -> str:
    if score >= 0.6:
        return "strong capacity"
    if score >= 0.2:
        return "capacity-leaning"
    if score <= -0.6:
        return "strong conflict"
    if score <= -0.2:
        return "conflict-leaning"
    return "mixed/uncertain"

def signed_score_to_01(score: float) -> float:
    return clip01((float(score) + 1.0) / 2.0)

def compute_zscore(values: List[float]) -> List[float]:
    if not values or len(values) < 2:
        return [0.0] * len(values)
    arr = np.array(values, dtype=float)
    mean = np.mean(arr)
    std = np.std(arr)
    if std < 1e-10:
        return [0.0] * len(values)
    return ((arr - mean) / std).tolist()


def _pos(x: float) -> float:
    """Positive/capacity-like evidence from a signed signal."""
    try:
        return max(float(x), 0.0)
    except Exception:
        return 0.0


def _conf(x: float) -> float:
    """Conflict-like evidence from a signed signal (negative side made positive)."""
    try:
        return max(-float(x), 0.0)
    except Exception:
        return 0.0


def detect_source_hints(source_line_text: Optional[str] = None, source_context_text: Optional[str] = None) -> Dict[str, float]:
    """Extract source hints for remedy specificity only.

    These hints must not override the trace-based capacity/conflict diagnosis.
    They help choose between remedies when the trace can be explained by more
    than one code mechanism, such as matrix multiplication versus a pure strided
    traversal.
    """
    line = str(source_line_text or "")
    context = str(source_context_text or "")
    text = (line + "\n" + context).lower()
    line_lower = line.lower()

    matrix_mult_hint = 0.0
    blocked_matrix_hint = 0.0
    stride_traversal_hint = 0.0

    def _has_all(keys: List[str]) -> bool:
        return all(k.lower() in text for k in keys)

    # A/B/C multiply-add style: C[i][j] += A[i][k] * B[k][j], including lowercase.
    abc_arrays = (
        re.search(r"\bc\s*\[", text) is not None and
        re.search(r"\ba\s*\[", text) is not None and
        re.search(r"\bb\s*\[", text) is not None
    )
    multiply_update = "*" in line and ("+=" in line or re.search(r"=\s*[^;]*\+", line) is not None)
    if multiply_update and abc_arrays:
        matrix_mult_hint = 1.0

    # Generic multiply-add with at least three array references in a nested-loop context.
    try:
        array_refs = re.findall(r"\b([A-Za-z_]\w*)\s*\[", line)
        unique_refs = {name.lower() for name in array_refs}
        if "*" in line and len(unique_refs) >= 3 and text.count("for") >= 2:
            matrix_mult_hint = max(matrix_mult_hint, 0.95)
    except Exception:
        pass

    # Function names and comments.
    if (
        _has_all(["matrix", "multiply"]) or
        "matrix multiplication" in text or
        "matrix_mult" in text or
        "matrix_multiply" in text or
        "matmul" in text or
        "non_blocked_matrix_mult" in text or
        "blocked_matrix_multiply" in text
    ):
        matrix_mult_hint = max(matrix_mult_hint, 0.85)

    # Triple loop over i/j/k is a supporting matrix-kernel clue.
    loop_vars = set(re.findall(r"for\s*\([^;]*\b([ijk])\b", text))
    if {"i", "j", "k"}.issubset(loop_vars):
        matrix_mult_hint = max(matrix_mult_hint, 0.75)

    explicit_blocked_name = (
        ("blocked_matrix" in text or "blocked matrix" in text)
        and "non_blocked" not in text
        and "non-blocked" not in text
    )
    if (
        explicit_blocked_name or
        "block_size" in text or
        "tile_size" in text or
        len({"ii", "jj", "kk"}.intersection(set(re.findall(r"\b(ii|jj|kk)\b", text)))) >= 2
    ):
        blocked_matrix_hint = 1.0
        if matrix_mult_hint > 0:
            matrix_mult_hint = max(matrix_mult_hint, 0.95)

    # Pure strided traversal: matrix[i * stride + s] and close variants.
    if re.search(r"\[\s*\w+\s*\*\s*(stride|width|ld|lda|cols|columns|n)\s*\+\s*\w+", line_lower):
        stride_traversal_hint = 1.0
    if re.search(r"\[\s*\w+\s*\*\s*\w+\s*\+\s*\w+", line_lower) and "stride" in text:
        stride_traversal_hint = max(stride_traversal_hint, 0.9)
    if "stride" in line_lower and "*" in line and "+" in line:
        stride_traversal_hint = max(stride_traversal_hint, 0.9)
    if ("stride benchmark" in text or "strided traversal" in text or "pure stride" in text) and matrix_mult_hint < 0.5:
        stride_traversal_hint = max(stride_traversal_hint, 0.85)

    # Do not let the B[k][j] access in matrix multiplication masquerade as a pure
    # stride benchmark.
    if matrix_mult_hint >= 0.75:
        stride_traversal_hint *= 0.25

    return {
        "matrix_mult_hint": float(clip01(matrix_mult_hint)),
        "blocked_matrix_hint": float(clip01(blocked_matrix_hint)),
        "stride_traversal_hint": float(clip01(stride_traversal_hint)),
        "loop_depth_hint": float(clip01(min(text.count("for"), 4) / 4.0)),
    }



def _bounded_inverse_strength(x: float, center: float = 0.0, width: float = 0.35) -> float:
    """High when signed score is near center; lower when it is strongly positive/negative."""
    try:
        return clip01(1.0 - abs(float(x) - center) / max(width, 1e-9))
    except Exception:
        return 0.0


def _mixed_strength(x: float, low: float = -0.25, high: float = 0.45) -> float:
    """High when x is in a useful mixed/moderate range."""
    try:
        x = float(x)
    except Exception:
        return 0.0
    if x < low or x > high:
        return 0.0
    mid = (low + high) / 2.0
    half = (high - low) / 2.0
    return clip01(1.0 - abs(x - mid) / max(half, 1e-9))


def recommend_specific_remedies_signed(
    signal_scores: Dict[str, float],
    raw_signals: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Reasoning-based recommendation engine for specific cache remedies.

    This stage is intentionally different from the capacity/conflict diagnosis.
    The signed diagnosis tells whether behaviour is capacity-like or conflict-like.
    The remedy engine asks a more specific question: which optimization mechanism
    is most consistent with the signal pattern?

    Current remedies:
      Capacity-oriented:
        1. Blocking / tiling
        2. Working-set reduction / phase splitting
        3. Loop reordering / interchange
      Conflict-oriented:
        4. Padding / layout reshaping
        5. Stride / indexing change
        6. Data layout transformation
    """
    raw_signals = raw_signals or {}

    # Optional source-level context supplied by the GUI. These hints are used only
    # for remedy specificity, not for the capacity/conflict diagnosis. They help
    # separate cases that produce similar cache signals but have different code
    # mechanisms, e.g., matrix multiplication (blocking) vs a regular strided
    # traversal (loop/access-order change).
    source_line_text = str(raw_signals.get("source_line_text", "") or "")
    source_context_text = str(raw_signals.get("source_context_text", "") or "")
    source_hints = detect_source_hints(source_line_text, source_context_text)
    matrix_mult_hint = float(source_hints.get("matrix_mult_hint", 0.0))
    blocked_matrix_hint = float(source_hints.get("blocked_matrix_hint", 0.0))
    stride_traversal_hint = float(source_hints.get("stride_traversal_hint", 0.0))
    loop_depth_hint = float(source_hints.get("loop_depth_hint", 0.0))

    setcov = float(signal_scores.get("setcov", 0.0))
    footprint = float(signal_scores.get("footprint", 0.0))
    overfill = float(signal_scores.get("overfill", 0.0))
    setcv = float(signal_scores.get("setcv", 0.0))
    miss_dist = float(signal_scores.get("miss_dist", 0.0))

    # ------------------------------------------------------------------
    # Extra working-set evidence for capacity-oriented remedies.
    # ------------------------------------------------------------------
    filtered_lines = int(raw_signals.get("filtered_unique_lines", raw_signals.get("total_unique_lines", 0)) or 0)
    program_lines = int(raw_signals.get("program_unique_lines", 0) or 0)
    cache_capacity_lines = int(raw_signals.get("cache_capacity", 0) or 0)

    # Fallback: derive miss-working-set size from footprint × cache capacity.
    if filtered_lines <= 0 and cache_capacity_lines > 0:
        try:
            fp_raw = float(raw_signals.get("global_footprint", raw_signals.get("footprint", 0.0)) or 0.0)
            filtered_lines = int(round(fp_raw * cache_capacity_lines))
        except Exception:
            filtered_lines = 0

    filtered_bytes = filtered_lines * CACHE_LINE_SIZE
    program_bytes = program_lines * CACHE_LINE_SIZE
    cache_bytes = cache_capacity_lines * CACHE_LINE_SIZE
    filtered_vs_cache = (filtered_lines / cache_capacity_lines) if cache_capacity_lines > 0 else 0.0
    filtered_vs_program = (filtered_lines / program_lines) if program_lines > 0 else 0.0

    # Convert working-set ratio to a bounded 0..1 evidence term.
    # 0.0 => not enough evidence; >= 2.5x cache => very strong working-set pressure.
    working_set_ratio_score = clip01((filtered_vs_cache - 1.0) / 1.5) if filtered_vs_cache > 0 else 0.0

    # ------------------------------------------------------------------
    # Raw metric evidence used for remedy specificity.
    # The signed scores are still used for the high-level behaviour direction,
    # but the raw values preserve severity after clipping.  This prevents cases
    # such as footprint=2x and footprint=20x from looking identical to the
    # remedy engine.
    # ------------------------------------------------------------------
    setcov_raw = float(raw_signals.get("global_setcov", raw_signals.get("setcov", 0.0)) or 0.0)
    footprint_raw = float(raw_signals.get("global_footprint", raw_signals.get("footprint", 0.0)) or 0.0)
    overfill_raw = float(raw_signals.get("global_overfill", raw_signals.get("overfill", 1.0)) or 1.0)
    setcv_raw = float(raw_signals.get("global_cv", raw_signals.get("setcv", raw_signals.get("set_cv", 0.0))) or 0.0)
    md_long_pct_raw = float(raw_signals.get("miss_dist_long_pct", 50.0) or 50.0)
    md_short_pct_raw = float(raw_signals.get("miss_dist_short_pct", 50.0) or 50.0)
    repeated_line_ratio = float(raw_signals.get("repeated_line_ratio", 0.0) or 0.0)
    repeated_event_ratio = float(raw_signals.get("repeated_event_ratio", 0.0) or 0.0)
    dominant_stride_ratio = float(raw_signals.get("dominant_stride_ratio", 0.0) or 0.0)
    dominant_stride_delta_lines = float(raw_signals.get("dominant_stride_delta_lines", 0.0) or 0.0)
    dominant_stride_abs_lines = abs(dominant_stride_delta_lines)
    dominant_stride_bytes = dominant_stride_abs_lines * CACHE_LINE_SIZE
    access_size_bytes = float(raw_signals.get("access_size_bytes", raw_signals.get("median_access_size", 0.0)) or 0.0)
    spatial_utilization = clip01(access_size_bytes / float(CACHE_LINE_SIZE)) if access_size_bytes > 0 else 0.0
    spatial_waste = clip01(1.0 - spatial_utilization) if access_size_bytes > 0 else 0.0
    hot_set_top1_fraction = float(raw_signals.get("hot_set_top1_fraction", 0.0) or 0.0)
    hot_set_top4_fraction = float(raw_signals.get("hot_set_top4_fraction", 0.0) or 0.0)

    # Raw evidence terms in 0..1.
    raw_fp_pressure = clip01((footprint_raw - 1.0) / 3.0)             # >=4x cache -> strong
    raw_ws_pressure = clip01((filtered_vs_cache - 1.0) / 3.0)         # >=4x cache -> strong
    raw_broad_sets = clip01((setcov_raw - 0.35) / 0.45)               # broad if most sets touched
    raw_low_setcov = clip01((0.35 - setcov_raw) / 0.35)               # narrow-set evidence
    raw_long_reuse = clip01((md_long_pct_raw - 50.0) / 40.0)          # long recurrence
    raw_short_reuse = clip01((50.0 - md_long_pct_raw) / 50.0)         # short recurrence
    raw_overfill_hot = clip01(np.log2(max(overfill_raw, 1e-9)) / 5.0) # 32x+ -> strong
    raw_setcv_imbalance = clip01(setcv_raw / 4.0)                     # 4+ -> strong
    raw_hotset_focus = clip01(0.55 * hot_set_top1_fraction + 0.45 * hot_set_top4_fraction)
    raw_stride_regular = clip01(dominant_stride_ratio)
    # Regular strides should be interpreted using spatial utilization, not only
    # by absolute line distance. For int64_t data, a stride of 8 elements is a
    # 64-byte jump: exactly one cache line. That is already a strong spatial
    # locality problem because each miss fetches 64 B while the access uses only
    # 8 B (12.5% line utilization). Larger strides remain strong too.
    raw_line_stride_at_least_one = 1.0 if dominant_stride_abs_lines >= 1.0 else 0.0
    raw_large_stride = clip01(max(dominant_stride_abs_lines / 4.0, raw_line_stride_at_least_one * spatial_waste))
    raw_spatial_stride = clip01(raw_stride_regular * raw_large_stride)
    # Source-aware spatial-stride evidence. A regular stride of one cache line can
    # already indicate poor spatial locality when the source expression explicitly
    # walks matrix[i * stride + s] / matrix[i * width + j].  However, matrix
    # multiplication often also contains large regular deltas from B[k][j], where
    # blocking is the more canonical remedy; matrix_mult_hint suppresses this.
    source_access_order_evidence = clip01(stride_traversal_hint * raw_stride_regular * (1.0 - 0.85 * matrix_mult_hint))
    raw_access_order_stride = clip01(max(raw_spatial_stride * (1.0 - 0.75 * matrix_mult_hint), source_access_order_evidence))
    # Explicit spatial-locality case: broad/balanced sets + regular one-cache-line
    # or larger stride + small access size. This is still capacity-like in ground
    # truth, but the first remedy should be traversal/stride change rather than
    # blocking. Example: int64_t with stride=8 -> 8*8 B = 64 B.
    spatial_locality_case = clip01(
        raw_stride_regular *
        raw_line_stride_at_least_one *
        spatial_waste *
        max(stride_traversal_hint, 0.65 if dominant_stride_abs_lines >= 1.0 else 0.0) *
        (1.0 - 0.85 * matrix_mult_hint)
    )
    raw_access_order_stride = clip01(max(raw_access_order_stride, spatial_locality_case))

    raw_reuse_exists = clip01(max(repeated_line_ratio, repeated_event_ratio))

    # Shared higher-level evidence terms.  Signed and raw evidence are blended:
    # signed values provide direction; raw terms provide severity/specificity.
    set_contention_signed = clip01(0.45 * _conf(overfill) + 0.35 * _conf(setcv) + 0.20 * _conf(setcov))
    capacity_pressure_signed = clip01(0.45 * _pos(footprint) + 0.30 * _pos(miss_dist) + 0.25 * _pos(setcov))
    set_contention_raw = clip01(0.35 * raw_overfill_hot + 0.30 * raw_setcv_imbalance + 0.20 * raw_low_setcov + 0.15 * raw_hotset_focus)
    capacity_pressure_raw = clip01(0.35 * raw_fp_pressure + 0.30 * raw_ws_pressure + 0.20 * raw_broad_sets + 0.15 * raw_long_reuse)
    set_contention = clip01(0.55 * set_contention_signed + 0.45 * set_contention_raw)
    capacity_pressure = clip01(0.55 * capacity_pressure_signed + 0.45 * capacity_pressure_raw)
    no_set_contention = clip01(1.0 - set_contention)
    broad_balanced_sets = clip01(0.40 * raw_broad_sets + 0.25 * _pos(setcov) + 0.20 * _pos(overfill) + 0.15 * _pos(setcv))
    short_or_mixed_recurrence = clip01(0.55 * raw_short_reuse + 0.30 * _conf(miss_dist) + 0.15 * _bounded_inverse_strength(miss_dist, 0.0, 0.45))
    moderate_or_large_footprint = clip01(max(raw_fp_pressure, _pos(footprint), 0.25 if footprint > -0.15 else 0.0))
    mixed_setcov = _mixed_strength(setcov, low=-0.25, high=0.55)

    # ------------------------------------------------------------------
    # Capacity-oriented remedies.
    # ------------------------------------------------------------------
    # Blocking / tiling is specific to reusable working-set pressure.
    # It gets an explicit specificity boost from: (i) filtered working set > cache,
    # (ii) broad/balanced set use, (iii) recurrence/reuse evidence, and
    # (iv) low set-contention evidence.
    tileability = clip01(0.40 * raw_ws_pressure + 0.25 * raw_broad_sets + 0.20 * raw_long_reuse + 0.15 * raw_reuse_exists)
    # A regular large stride is a different capacity/locality mechanism from tiling:
    # the first remedy should usually be changing access order / loop interchange,
    # not blocking, when this evidence dominates.
    spatial_stride_penalty = 0.90 * raw_access_order_stride * no_set_contention * (1.0 - 0.85 * matrix_mult_hint)
    blocking_base = (
        0.35 * raw_ws_pressure +
        0.25 * raw_fp_pressure +
        0.20 * raw_long_reuse +
        0.15 * raw_broad_sets +
        0.05 * raw_reuse_exists
    )
    # Matrix multiplication is a canonical reusable nested-loop kernel; if the
    # source context indicates this pattern, blocking/tiling becomes the most
    # specific concrete remedy rather than a generic capacity remedy.
    matrix_blocking_boost = 1.0 + 0.30 * matrix_mult_hint * max(loop_depth_hint, 0.5)
    blocking_score = clip01(blocking_base * (0.65 + 0.35 * tileability) * (1.0 - 0.70 * set_contention) * (1.0 - spatial_stride_penalty) * matrix_blocking_boost)

    # Working-set reduction / phase splitting is broader than blocking.  It is
    # useful when the active miss-working set is large, but it is penalized when
    # the evidence is very tileable because blocking is then the more specific remedy.
    workset_base = (
        0.45 * raw_ws_pressure +
        0.35 * raw_fp_pressure +
        0.15 * raw_broad_sets +
        0.05 * _pos(footprint)
    )
    workset_score = clip01(workset_base * (1.0 - 0.35 * set_contention) * (1.0 - 0.45 * tileability) * (1.0 - 0.45 * raw_access_order_stride))

    # Loop reordering / access-order change is specific when a regular large
    # stride causes poor spatial locality while set contention remains low.
    # This separates strided scans from blocked matrix-style working-set pressure.
    access_order_specificity = clip01(
        0.45 * raw_access_order_stride +
        0.25 * raw_broad_sets +
        0.20 * moderate_or_large_footprint +
        0.10 * no_set_contention
    )
    reorder_specificity = clip01(
        0.50 * access_order_specificity +
        0.25 * short_or_mixed_recurrence +
        0.25 * no_set_contention
    )
    reorder_base = (
        0.45 * raw_access_order_stride +
        0.20 * raw_broad_sets +
        0.15 * moderate_or_large_footprint +
        0.20 * no_set_contention
    )
    # If this is matrix multiplication, do not let the B[k][j] stride alone
    # dominate the remedy choice; blocking is the more specific optimization.
    reorder_score = clip01(reorder_base * (0.55 + 0.45 * reorder_specificity) * (1.0 - 0.55 * set_contention) * (1.0 - 0.70 * matrix_mult_hint))
    # For a clear regular strided traversal with broad/balanced set use, make
    # loop/access-order change the specific remedy even though the high-level
    # miss type remains capacity.
    if spatial_locality_case >= 0.55 and no_set_contention >= 0.70 and raw_broad_sets >= 0.70:
        reorder_score = max(reorder_score, clip01(0.72 + 0.25 * spatial_locality_case))

    # ------------------------------------------------------------------
    # Conflict-oriented remedies.
    # ------------------------------------------------------------------
    # Padding / layout reshaping is a specific fix for narrow-set aliasing.
    # It is high when the top set(s) dominate and set coverage is low.
    padding_specificity = clip01(0.35 * raw_low_setcov + 0.30 * raw_overfill_hot + 0.20 * raw_setcv_imbalance + 0.15 * raw_hotset_focus)
    padding_base = (
        0.35 * raw_overfill_hot +
        0.30 * raw_setcv_imbalance +
        0.20 * raw_low_setcov +
        0.15 * raw_hotset_focus
    )
    padding_score = clip01(padding_base * (0.70 + 0.30 * padding_specificity) * (1.0 - 0.55 * capacity_pressure))

    # Stride / indexing change is specific to regular stride-driven aliasing.
    # It needs conflict evidence plus a dominant stride/short recurrence pattern.
    stride_specificity = clip01(0.45 * raw_stride_regular + 0.25 * raw_short_reuse + 0.20 * raw_overfill_hot + 0.10 * raw_setcv_imbalance)
    stride_base = (
        0.30 * raw_stride_regular +
        0.25 * raw_short_reuse +
        0.20 * raw_overfill_hot +
        0.15 * raw_setcv_imbalance +
        0.10 * moderate_or_large_footprint
    )
    stride_score = clip01(stride_base * (0.65 + 0.35 * stride_specificity) * (1.0 - 0.35 * capacity_pressure))
    if spatial_locality_case >= 0.55 and no_set_contention >= 0.70:
        stride_score = max(stride_score, clip01(0.55 + 0.20 * spatial_locality_case))

    # Data layout transformation is the broader conflict remedy.  It is favoured
    # when there is set imbalance together with a non-trivial footprint, but it is
    # penalized when padding or stride evidence is very specific.
    layout_specificity = clip01(0.35 * raw_setcv_imbalance + 0.25 * raw_overfill_hot + 0.25 * moderate_or_large_footprint + 0.15 * mixed_setcov)
    layout_base = (
        0.30 * raw_setcv_imbalance +
        0.25 * raw_overfill_hot +
        0.25 * moderate_or_large_footprint +
        0.20 * mixed_setcov
    )
    layout_score = clip01(layout_base * layout_specificity * (1.0 - 0.25 * raw_stride_regular) * (1.0 - 0.25 * padding_specificity))

    scores_by_remedy = {
        "blocking": float(blocking_score),
        "working_set_reduction": float(workset_score),
        "loop_reordering": float(reorder_score),
        "padding": float(padding_score),
        "stride_indexing": float(stride_score),
        "data_layout": float(layout_score),
    }

    remedy_meta = {
        "blocking": {
            "label": "Blocking / tiling",
            "category": "capacity",
            "reason": (
                "The signal pattern specifically supports reusable working-set pressure: high footprint, long or delayed miss recurrence, "
                "broad set use, and no dominant set-hotspotting. Blocking/tiling can reduce the active data region per phase."
            ),
            "actions": [
                "Apply loop blocking/tiling so each tile has a smaller active miss-working set.",
                "Choose tile sizes so the reused data inside each tile is close to the target cache capacity.",
                "Re-profile the same source line/data structure and check whether footprint and miss-distance pressure decrease.",
            ],
        },
        "working_set_reduction": {
            "label": "Working-set reduction / phase splitting",
            "category": "capacity",
            "reason": (
                "The selected region appears to keep too much active miss-observed data relative to cache capacity, but the evidence is not necessarily a pure tiling pattern. "
                "Reducing active data volume or splitting computation phases may reduce capacity pressure."
            ),
            "actions": [
                "Split the computation into smaller phases so fewer arrays/regions are active at once.",
                "Reduce temporary arrays or separate rarely used data from hot data.",
                "Re-profile and check whether the filtered miss-working-set/cache ratio decreases.",
            ],
        },
        "loop_reordering": {
            "label": "Loop reordering / access-order change",
            "category": "capacity",
            "reason": (
                "The signal pattern suggests poor spatial locality from a regular large-stride access while set contention is low. "
                "Changing the loop order or traversal order can move contiguous memory accesses into the inner loop."
            ),
            "actions": [
                "Interchange loops so the inner loop follows contiguous memory order.",
                "Move the unit-stride dimension into the inner loop where possible.",
                "Re-profile and check whether dominant stride size, footprint pressure, and total misses decrease.",
            ],
        },
        "padding": {
            "label": "Padding / layout reshaping",
            "category": "conflict",
            "reason": (
                "The signal pattern specifically supports set-level aliasing: overfill, SetCV, and SetCoverage indicate concentrated or imbalanced cache-set pressure. "
                "Padding can shift address mapping and reduce repeated collisions."
            ),
            "actions": [
                "Add padding to array rows or structures to break repeated cache-set mapping.",
                "Change leading dimensions away from powers of two or cache-size multiples.",
                "Re-profile and check whether overfill and SetCV decrease.",
            ],
        },
        "stride_indexing": {
            "label": "Stride / indexing change",
            "category": "conflict",
            "reason": (
                "The pattern suggests stride-induced set aliasing: conflict-like overfill/SetCV combine with short recurrence and a non-trivial footprint. "
                "Changing the indexing expression or traversal stride can distribute references more evenly across sets."
            ),
            "actions": [
                "Avoid power-of-two or cache-size-multiple strides where possible.",
                "Change index expressions or traversal order to reduce repeated mapping to the same set subset.",
                "Consider changing leading dimension or using an address/hash transformation for table-like access.",
            ],
        },
        "data_layout": {
            "label": "Data layout transformation",
            "category": "conflict",
            "reason": (
                "The selected region shows set imbalance together with a non-trivial footprint, suggesting a broader layout issue rather than a simple padding-only case. "
                "Changing how data is organized may reduce interference and improve locality."
            ),
            "actions": [
                "Consider changing Array-of-Structures to Structure-of-Arrays, or the reverse, depending on the access pattern.",
                "Separate hot and cold fields or split data structures that interfere in cache.",
                "Adjust layout/alignment of multiple arrays that are accessed together.",
            ],
        },
    }

    min_specific_score = 0.55
    min_margin = 0.12
    sorted_scores = sorted(scores_by_remedy.items(), key=lambda kv: kv[1], reverse=True)
    best_key, best_score = sorted_scores[0]
    second_key, second_score = sorted_scores[1]
    margin = best_score - second_score

    best_cat = remedy_meta.get(best_key, {}).get("category", "unknown")
    second_cat = remedy_meta.get(second_key, {}).get("category", "unknown")

    if best_score < min_specific_score:
        primary = "No single remedy is dominant"
        category = "uncertain"
        confidence = best_score
        reason = (
            "No remedy-specific score is high enough. The selected region may be weak, mixed, or not well explained by the current remedy set. "
            "Inspect line/data-structure filters and windowed plots before applying a major optimization."
        )
        actions = [
            "Inspect signal evolution to check for phase changes.",
            "Try filtering by the hottest source line or a specific data structure.",
            "Run small controlled experiments before committing to a major code transformation.",
        ]
    elif margin < min_margin and best_cat != second_cat:
        # Only call the result mixed when the competing remedies belong to different
        # families (capacity vs conflict).  If the top remedies are in the same
        # family, the engine selects the most specific top remedy and reports the
        # second one as supporting context.
        primary = "Mixed / staged remedy"
        category = "mixed"
        confidence = best_score
        best_label = remedy_meta[best_key]["label"]
        second_label = remedy_meta[second_key]["label"]
        reason = (
            f"The strongest capacity/conflict remedy candidates are close ({best_label}: {best_score:.2f}, {second_label}: {second_score:.2f}). "
            "This suggests the selected region may contain both working-set pressure and set-contention behaviour."
        )
        actions = [
            f"Start with a small experiment for {best_label}.",
            f"Compare against a small experiment for {second_label}.",
            "Choose the transformation that reduces misses more for the same selected line/data structure.",
        ]
    else:
        meta = remedy_meta[best_key]
        primary = meta["label"]
        category = meta["category"]
        confidence = best_score
        reason = meta["reason"]
        actions = list(meta["actions"])
        if margin < min_margin and best_cat == second_cat:
            second_label = remedy_meta[second_key]["label"]
            reason += (
                f" The second-strongest remedy is {second_label} ({second_score:.2f}), "
                "which is in the same remedy family and is treated as supporting context rather than a separate mixed diagnosis."
            )

    notes = [
        f"Filtered miss-working set: {filtered_lines:,} unique miss lines ({filtered_bytes/1024:.1f} KiB).",
        f"Target cache capacity: {cache_capacity_lines:,} lines ({cache_bytes/1024:.1f} KiB).",
        f"Filtered working set / cache: {filtered_vs_cache:.2f}x.",
    ]
    if program_lines > 0:
        notes.append(
            f"Filtered working set / whole-program miss working set: {filtered_vs_program*100:.1f}% "
            f"({filtered_lines:,}/{program_lines:,} lines)."
        )

    # Explain the semantic families used by the remedy engine.
    notes.append(f"Set-contention evidence: {set_contention:.2f}; capacity-pressure evidence: {capacity_pressure:.2f}.")
    notes.append(
        f"Raw specificity: footprint={footprint_raw:.2f}x, setcov={setcov_raw:.2f}, "
        f"overfill={overfill_raw:.2f}x, setCV={setcv_raw:.2f}, long-distance={md_long_pct_raw:.1f}%."
    )
    notes.append(
        f"Extra features: repeated-line ratio={repeated_line_ratio:.2f}, dominant-stride ratio={dominant_stride_ratio:.2f}, "
        f"dominant-stride size={dominant_stride_abs_lines:.0f} cache lines ({dominant_stride_bytes:.0f} B), "
        f"access size={access_size_bytes:.0f} B, spatial line utilization={spatial_utilization*100:.1f}%, "
        f"spatial-locality case={spatial_locality_case:.2f}, "
        f"top-1/top-4 set share={hot_set_top1_fraction:.2f}/{hot_set_top4_fraction:.2f}."
    )
    if source_line_text:
        notes.append(
            f"Source hints: matrix-multiply={matrix_mult_hint:.2f}, already-blocked={blocked_matrix_hint:.2f}, strided-traversal={stride_traversal_hint:.2f}, "
            f"loop-depth hint={loop_depth_hint:.2f}."
        )

    return {
        "primary": primary,
        "primary_key": best_key,
        "category": category,
        "confidence": float(confidence),
        "scores_by_remedy": scores_by_remedy,
        "blocking_score": float(blocking_score),
        "workset_score": float(workset_score),
        "reorder_score": float(reorder_score),
        "padding_score": float(padding_score),
        "stride_score": float(stride_score),
        "layout_score": float(layout_score),
        "blocking_base": float(blocking_base),
        "padding_base": float(padding_base),
        "set_contention": float(set_contention),
        "capacity_pressure": float(capacity_pressure),
        "working_set_ratio_score": float(working_set_ratio_score),
        "raw_spatial_stride": float(raw_spatial_stride),
        "raw_access_order_stride": float(raw_access_order_stride),
        "spatial_locality_case": float(spatial_locality_case),
        "access_size_bytes": float(access_size_bytes),
        "spatial_utilization": float(spatial_utilization),
        "matrix_mult_hint": float(matrix_mult_hint),
        "blocked_matrix_hint": float(blocked_matrix_hint),
        "stride_traversal_hint": float(stride_traversal_hint),
        "loop_depth_hint": float(loop_depth_hint),
        "dominant_stride_delta_lines": float(dominant_stride_delta_lines),
        "dominant_stride_bytes": float(dominant_stride_bytes),
        "margin": float(margin),
        "second_best": remedy_meta.get(second_key, {}).get("label", second_key),
        "second_best_score": float(second_score),
        "reason": reason,
        "actions": actions,
        "working_set_notes": notes,
        "filtered_unique_lines": filtered_lines,
        "program_unique_lines": program_lines,
        "filtered_working_set_bytes": filtered_bytes,
        "program_working_set_bytes": program_bytes,
        "cache_bytes": cache_bytes,
        "filtered_vs_cache": float(filtered_vs_cache),
        "filtered_vs_program": float(filtered_vs_program),
    }



# =============================================================================
# ACTION SCORE FUNCTIONS
# =============================================================================
def action_score_from_footprint(footprint: float) -> float:
    """
    Footprint = unique lines / cache capacity
    High footprint (>1) = working set exceeds cache = CAPACITY
    Low footprint (<1) = working set fits = potential CONFLICT

    Score: 0 = conflict, 1 = capacity
    """
    if footprint >= 5.0:
        return 1.0
    elif footprint >= 2.0:
        return 0.95
    elif footprint >= 1.5:
        return 0.9
    elif footprint >= 1.0:
        return 0.8
    elif footprint >= 0.7:
        return 0.6
    elif footprint >= 0.4:
        return 0.4
    elif footprint >= 0.2:
        return 0.25
    else:
        return 0.1


def action_score_from_overfill(overfill: float) -> float:
    """
    Overfill = p95 set accesses / expected if uniform
    High overfill = concentrated access = potential CONFLICT
    Low overfill = uniform access = CAPACITY

    Score: 0 = conflict, 1 = capacity
    """
    if overfill >= 20.0:
        return 0.0
    elif overfill >= 10.0:
        return 0.05
    elif overfill >= 5.0:
        return 0.1
    elif overfill >= 3.0:
        return 0.2
    elif overfill >= 2.0:
        return 0.35
    elif overfill >= 1.5:
        return 0.5
    elif overfill >= 1.2:
        return 0.7
    elif overfill >= 1.0:
        return 0.85
    else:
        return 0.95


def action_score_from_setcv(cv: float) -> float:
    """
    CV of set access counts
    High CV = non-uniform = potential CONFLICT
    Low CV = uniform = CAPACITY

    Score: 0 = conflict, 1 = capacity
    """
    if not np.isfinite(cv):
        return 0.5
    if cv >= 10.0:
        return 0.0
    elif cv >= 5.0:
        return 0.05
    elif cv >= 3.0:
        return 0.15
    elif cv >= 2.0:
        return 0.25
    elif cv >= 1.5:
        return 0.4
    elif cv >= 1.0:
        return 0.55
    elif cv >= 0.5:
        return 0.75
    elif cv >= 0.2:
        return 0.9
    else:
        return 1.0


def action_score_from_missdist(long_pct: float) -> float:
    """
    Miss distance: % of reuses with distance > threshold
    High long% = long reuse distances = CAPACITY
    Low long% = short reuse distances = CONFLICT

    Score: 0 = conflict, 1 = capacity
    """
    return clip01(long_pct / 100.0)


def action_score_from_setcoverage(setcov: float) -> float:
    """
    Set coverage = unique sets touched / total sets
    High coverage = uniform access = CAPACITY
    Low coverage = concentrated = CONFLICT

    Score: 0 = conflict, 1 = capacity
    """
    if setcov >= 0.9:
        return 1.0
    elif setcov >= 0.7:
        return 0.85
    elif setcov >= 0.5:
        return 0.65
    elif setcov >= 0.3:
        return 0.45
    elif setcov >= 0.15:
        return 0.25
    elif setcov >= 0.05:
        return 0.1
    else:
        return 0.05


def action_score_from_self_eviction(rate: float) -> float:
    """
    Self-eviction = line evicts itself (cycled through cache)
    High rate = CAPACITY indicator
    """
    if rate >= 0.15:
        return 1.0
    elif rate >= 0.08:
        return 0.85
    elif rate >= 0.03:
        return 0.7
    elif rate >= 0.01:
        return 0.55
    else:
        return 0.4


def action_score_from_young_eviction(rate: float) -> float:
    """
    Young eviction = recently used line evicted
    High rate = CONFLICT indicator
    Low rate = CAPACITY indicator

    Score: 0 = conflict, 1 = capacity
    """
    if rate >= 0.25:
        return 0.0
    elif rate >= 0.15:
        return 0.2
    elif rate >= 0.08:
        return 0.4
    elif rate >= 0.03:
        return 0.6
    elif rate >= 0.01:
        return 0.75
    else:
        return 0.9


# =============================================================================
# TRACE PARSING
# =============================================================================
def _parse_int_value(value, default=None):
    """Parse decimal or hex integer tokens from the custom Cachegrind trace."""
    if value is None:
        return default
    try:
        text = str(value).strip().rstrip(",;")
        if text.lower().startswith("0x"):
            return int(text, 16)
        return int(text)
    except Exception:
        return default


RE_KV = re.compile(r"(\w+)=([^\s]+)")

D1_BINARY_TRACE_MAGIC = b"CGD1MISS"
D1_BINARY_HEADER_STRUCT = struct.Struct("<8s7I")
D1_BINARY_RECORD_STRUCT = struct.Struct("<5Q2I2i2I")
D1_COUNTER_TRACE_MAGIC = b"CGD1CNTR"
D1_COUNTER_HEADER_STRUCT = struct.Struct("<8s8I")
D1_COUNTER_MAX_SETS = 64
D1_COUNTER_LINE_SLOTS = 16
D1_COUNTER_SAMPLE_SLOTS = 4
D1_COUNTER_SAMPLE_STRUCT_V1 = struct.Struct("<3QI i4I".replace(" ", ""))
D1_COUNTER_SAMPLE_STRUCT_V2 = struct.Struct("<5QI i6I".replace(" ", ""))
D1_COUNTER_SAMPLE_VALUE_COUNT_V1 = 9
D1_COUNTER_SAMPLE_VALUE_COUNT_V2 = 13
D1_COUNTER_RECORD_PREFIX_FORMAT = (
    "<7Qq"
    + "22I"
    + f"{D1_COUNTER_MAX_SETS}H"
    + f"{D1_COUNTER_MAX_SETS}H"
    + f"{D1_COUNTER_LINE_SLOTS}i"
    + f"{D1_COUNTER_LINE_SLOTS}I"
)
D1_COUNTER_RECORD_STRUCT_V1 = struct.Struct(
    D1_COUNTER_RECORD_PREFIX_FORMAT
    + D1_COUNTER_SAMPLE_STRUCT_V1.format[1:] * D1_COUNTER_SAMPLE_SLOTS
)
D1_COUNTER_RECORD_STRUCT_V2 = struct.Struct(
    D1_COUNTER_RECORD_PREFIX_FORMAT
    + D1_COUNTER_SAMPLE_STRUCT_V2.format[1:] * D1_COUNTER_SAMPLE_SLOTS
)
# Latest format alias used for progress estimates and newly generated traces.
D1_COUNTER_RECORD_STRUCT = D1_COUNTER_RECORD_STRUCT_V2
D1_BINARY_MISS_TYPES = {
    0: "compulsory",
    1: "conflict",
    2: "capacity",
    3: "unknown",
}


def is_binary_d1_trace_file(filename: str) -> bool:
    """Return True for custom per-miss or counter-summary D1 binary files."""
    try:
        with open(filename, "rb") as f:
            magic = f.read(len(D1_BINARY_TRACE_MAGIC))
            return magic in {D1_BINARY_TRACE_MAGIC, D1_COUNTER_TRACE_MAGIC}
    except Exception:
        return False


def _binary_record_to_dict(
    values: Tuple[Any, ...],
    row_idx: int,
    lean: bool = False,
) -> Dict[str, Any]:
    (
        seq,
        hits_since_last,
        addr,
        tag,
        evicted_addr,
        set_id,
        way,
        evicted_cache_line,
        line_num,
        size,
        miss_type_id,
    ) = values
    miss_type = D1_BINARY_MISS_TYPES.get(int(miss_type_id), "unknown")
    rec = {
        "seq": int(seq),
        "hits_since_last": int(hits_since_last),
        "has_hits_since_last": 1,
        "addr": int(addr),
        "miss_addr": int(addr),
        "tag": int(tag),
        "size": int(size),
        "evicted_addr": int(evicted_addr),
        "set": int(set_id),
        "way": int(way),
        "evicted_cache_line": int(evicted_cache_line),
        "line_num": int(line_num),
        "miss_type": miss_type,
    }
    if not lean:
        rec["cache"] = "D1"
        rec["chunk_idx"] = 0
        rec["row_idx"] = int(row_idx)
    return rec


def _counter_record_to_dict(
    values: Tuple[Any, ...],
    row_idx: int,
    cache_sets: int,
    cache_ways: int,
    cache_line_size: int,
    counter_size: int,
    version: int = 1,
    record_size: int = 0,
) -> Dict[str, Any]:
    """Convert one fixed-size C counter record into a compact Python record."""
    (
        counter_number,
        miss_start,
        seq_start,
        seq_end,
        hits_since_last,
        reuse_miss_sum,
        reuse_seq_sum,
        dominant_stride_bytes,
    ) = values[:8]
    scalar_names = [
        "misses",
        "unique_lines",
        "total_evicts",
        "self_evicts",
        "young_evicts",
        "reuse_events",
        "long_reuse_events",
        "exec_reuse_events",
        "long_exec_reuse_events",
        "stride_count",
        "dominant_stride_count",
        "small_stride_count",
        "large_stride_count",
        "distinct_stride_count",
        "access_size_sum",
        "line_slot_count",
        "line_overflow_misses",
        "sample_count",
    ]
    scalar_values = values[8:26]
    rec: Dict[str, Any] = {
        "_record_kind": "counter",
        "counter_number": int(counter_number),
        "miss_start": int(miss_start),
        "seq_start": int(seq_start),
        "seq_end": int(seq_end),
        "hits_since_last": int(hits_since_last),
        "reuse_miss_sum": int(reuse_miss_sum),
        "reuse_seq_sum": int(reuse_seq_sum),
        "dominant_stride_bytes": int(dominant_stride_bytes),
        "binary_cache_sets": int(cache_sets),
        "binary_cache_ways": int(cache_ways),
        "binary_cache_line_size": int(cache_line_size),
        "binary_counter_size": int(counter_size),
        "binary_counter_version": int(version),
        "_binary_record_size": int(record_size or 0),
        "row_idx": int(row_idx),
    }
    rec.update({name: int(value) for name, value in zip(scalar_names, scalar_values)})

    gt_values = values[26:30]
    rec["gt_counts"] = {
        "compulsory": int(gt_values[0]),
        "conflict": int(gt_values[1]),
        "capacity": int(gt_values[2]),
        "unknown": int(gt_values[3]),
    }
    offset = 30
    rec["set_counts"] = tuple(
        int(v) for v in values[offset:offset + D1_COUNTER_MAX_SETS]
    )
    offset += D1_COUNTER_MAX_SETS
    rec["unique_lines_per_set"] = tuple(
        int(v) for v in values[offset:offset + D1_COUNTER_MAX_SETS]
    )
    offset += D1_COUNTER_MAX_SETS
    line_numbers = values[offset:offset + D1_COUNTER_LINE_SLOTS]
    offset += D1_COUNTER_LINE_SLOTS
    line_counts = values[offset:offset + D1_COUNTER_LINE_SLOTS]
    offset += D1_COUNTER_LINE_SLOTS
    rec["line_counts"] = {
        int(line_num): int(count)
        for line_num, count in zip(line_numbers, line_counts)
        if int(line_num) > 0 and int(count) > 0
    }

    samples = []
    sample_value_count = (
        D1_COUNTER_SAMPLE_VALUE_COUNT_V2
        if int(version) >= 2
        else D1_COUNTER_SAMPLE_VALUE_COUNT_V1
    )
    for sample_idx in range(min(int(rec["sample_count"]), D1_COUNTER_SAMPLE_SLOTS)):
        sample_values = values[offset:offset + sample_value_count]
        offset += sample_value_count
        if int(version) >= 2:
            (
                addr,
                evicted_addr,
                seq,
                reuse_miss_distance,
                reuse_seq_distance,
                sample_hits,
                line_num,
                set_id,
                way,
                size,
                miss_type_id,
                reuse_flags,
                _reserved,
            ) = sample_values
        else:
            (
                addr,
                evicted_addr,
                seq,
                sample_hits,
                line_num,
                set_id,
                way,
                size,
                miss_type_id,
            ) = sample_values
            reuse_miss_distance = 0
            reuse_seq_distance = 0
            reuse_flags = 0
        samples.append({
            "seq": int(seq),
            "hits_since_last": int(sample_hits),
            "has_hits_since_last": 1,
            "addr": int(addr),
            "miss_addr": int(addr),
            "tag": int(addr) // max(1, int(cache_line_size)),
            "size": int(size),
            "evicted_addr": int(evicted_addr),
            "set": int(set_id),
            "way": int(way),
            "evicted_cache_line": -1,
            "line_num": int(line_num),
            "miss_type": D1_BINARY_MISS_TYPES.get(int(miss_type_id), "unknown"),
            "reuse_miss_distance": int(reuse_miss_distance),
            "reuse_seq_distance": int(reuse_seq_distance),
            "reuse_valid": int(bool(int(reuse_flags) & 1)),
            "reuse_long": int(bool(int(reuse_flags) & 2)),
            "exec_reuse_valid": int(bool(int(reuse_flags) & 4)),
            "exec_reuse_long": int(bool(int(reuse_flags) & 8)),
            "counter_number": int(counter_number),
            "_counter_sample_index": int(sample_idx),
        })
    rec["samples"] = samples
    return rec


def _read_exact_binary(stream, size: int) -> bytes:
    chunks = []
    remaining = int(size)
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _iter_binary_d1_trace_records_from_stream(
    stream,
    total_bytes: Optional[int] = None,
    progress_callback=None,
    records_per_chunk: int = 65536,
    include_record_metadata: bool = True,
):
    """Yield per-miss or counter-summary records from a binary D1 stream.

    The C-side format is intentionally fixed-size and little-endian:
    ``CGD1MISS`` contains one record per miss. ``CGD1CNTR`` contains one
    bounded aggregate per counter period plus a few stratified address samples.
    """
    magic = _read_exact_binary(stream, len(D1_BINARY_TRACE_MAGIC))
    if len(magic) != len(D1_BINARY_TRACE_MAGIC):
        raise ValueError("Binary D1 trace is too small to contain a valid header.")

    if magic == D1_BINARY_TRACE_MAGIC:
        header_struct = D1_BINARY_HEADER_STRUCT
        header_tail = _read_exact_binary(stream, header_struct.size - len(magic))
        header_blob = magic + header_tail
        if len(header_blob) != header_struct.size:
            raise ValueError("Binary D1 miss trace has a truncated header.")
        (
            _magic,
            version,
            record_size,
            cache_sets,
            cache_ways,
            cache_line_size,
            word_size,
            addr_size,
        ) = header_struct.unpack(header_blob)
        counter_size = 0
        record_struct = D1_BINARY_RECORD_STRUCT
        record_kind = "miss"
    elif magic == D1_COUNTER_TRACE_MAGIC:
        header_struct = D1_COUNTER_HEADER_STRUCT
        header_tail = _read_exact_binary(stream, header_struct.size - len(magic))
        header_blob = magic + header_tail
        if len(header_blob) != header_struct.size:
            raise ValueError("Binary D1 counter trace has a truncated header.")
        (
            _magic,
            version,
            record_size,
            cache_sets,
            cache_ways,
            cache_line_size,
            word_size,
            addr_size,
            counter_size,
        ) = header_struct.unpack(header_blob)
        if version == 1:
            record_struct = D1_COUNTER_RECORD_STRUCT_V1
        elif version == 2:
            record_struct = D1_COUNTER_RECORD_STRUCT_V2
        else:
            raise ValueError(f"Unsupported binary D1 counter trace version: {version}")
        record_kind = "counter"
    else:
        raise ValueError("Not a CGD1MISS binary D1 trace file.")
    if record_kind == "miss" and version != 1:
        raise ValueError(f"Unsupported binary D1 trace version: {version}")
    if record_size < record_struct.size:
        raise ValueError(
            f"Unsupported D1 record size {record_size}; expected at least {record_struct.size}."
        )

    row_idx = 0
    bytes_read = header_struct.size
    chunk_bytes = max(record_size, int(records_per_chunk) * record_size)
    pending = b""
    while True:
        blob = stream.read(chunk_bytes)
        if not blob:
            break
        bytes_read += len(blob)
        pending += blob
        usable = len(pending) - (len(pending) % record_size)
        if usable <= 0:
            continue
        records_blob = pending[:usable]
        pending = pending[usable:]
        for pos in range(0, usable, record_size):
            rec_blob = records_blob[pos : pos + record_struct.size]
            values = record_struct.unpack(rec_blob)
            if record_kind == "counter":
                rec = _counter_record_to_dict(
                    values,
                    row_idx,
                    cache_sets,
                    cache_ways,
                    cache_line_size,
                    counter_size,
                    version=version,
                    record_size=record_size,
                )
            else:
                rec = _binary_record_to_dict(
                    values,
                    row_idx,
                    lean=not include_record_metadata,
                )
                if include_record_metadata:
                    rec["binary_cache_sets"] = int(cache_sets)
                    rec["binary_cache_ways"] = int(cache_ways)
                    rec["binary_cache_line_size"] = int(cache_line_size)
                    rec["binary_word_size"] = int(word_size)
                    rec["binary_addr_size"] = int(addr_size)
            yield rec
            row_idx += 1

        if progress_callback and total_bytes and total_bytes > 0:
            progress_callback(min(100, int(bytes_read / total_bytes * 100)))


def iter_binary_d1_trace_records(
    filename: str,
    progress_callback=None,
    records_per_chunk: int = 65536,
    include_record_metadata: bool = True,
):
    """Yield records from the custom Cachegrind CGD1MISS binary file format."""
    total_bytes = os.path.getsize(filename)
    with open(filename, "rb") as f:
        yield from _iter_binary_d1_trace_records_from_stream(
            f,
            total_bytes=total_bytes,
            progress_callback=progress_callback,
            records_per_chunk=records_per_chunk,
            include_record_metadata=include_record_metadata,
        )


def iter_binary_d1_trace_stream(
    stream,
    records_per_chunk: int = 65536,
    include_record_metadata: bool = True,
):
    """Yield records from a live CGD1MISS binary byte stream such as a FIFO cat."""
    yield from _iter_binary_d1_trace_records_from_stream(
        stream,
        total_bytes=None,
        progress_callback=None,
        records_per_chunk=records_per_chunk,
        include_record_metadata=include_record_metadata,
    )


def parse_binary_d1_trace_file(filename: str, progress_callback=None) -> pd.DataFrame:
    records = []
    last_progress = -1

    def progress(pct):
        nonlocal last_progress
        if progress_callback and pct != last_progress:
            last_progress = pct
            progress_callback(pct)

    for rec in iter_binary_d1_trace_records(filename, progress_callback=progress):
        if rec.get("_record_kind") == "counter":
            samples = rec.get("samples", [])
            weight = safe_div(int(rec.get("misses", 0)), len(samples))
            for sample in samples:
                sample = dict(sample)
                sample["sample_weight"] = float(weight)
                records.append(sample)
        else:
            records.append(rec)

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame.from_records(records)
    df = add_derived_columns(df)
    if progress_callback:
        progress_callback(100)
    return df


def parse_trace_line(line: str) -> Optional[dict]:
    """
    Parse both the old trace format and the new modified cg_sim.c format.

    New format example:
      D1 MISS: seq=1718592 hits_since_last=9 addr=0x4a88ba0 tag=0x12a22e size=8
      evicted_addr=0x129f2e set=46 way=4 evicted_cache_line=556 miss_type=capacity line_num=66

    Old format example:
      D1 MISS:0x4a88ba0 evicted_addr=0x129f2e set=46 way=4 miss_type=capacity line_num=66

    The rest of the existing tool expects miss_addr/miss_id naming, so the new raw addr
    is stored in BOTH addr and miss_addr. This keeps old visualisations working while
    enabling raw-address stride/reuse/phase analysis.
    """
    line = line.strip()
    if not line or "MISS" not in line:
        return None

    rec: Dict[str, Any] = {}

    cache_match = re.match(r"^(?P<cache>\w+)\s+MISS", line)
    rec["cache"] = cache_match.group("cache") if cache_match else "D1"

    # Tolerant key-value parsing for the new trace. This also collects the
    # trailing fields in old MISS:0x... traces.
    kv = {k: v.strip().rstrip(",;") for k, v in RE_KV.findall(line)}

    # Address can appear as either "MISS:0x..." / "MISS: 0x..." or as addr=0x...
    addr = _parse_int_value(kv.get("addr"), None)
    if addr is None:
        m = re.search(r"\bMISS:\s*(0x[0-9a-fA-F]+)", line)
        if m:
            addr = _parse_int_value(m.group(1), None)
    if addr is None:
        # Last-resort compatibility: use the first hex token after MISS: and
        # before the first key=value pair.
        m = re.search(r"\bMISS:\s*([^\n=]*?)\s+\w+=", line)
        if m:
            hex_match = re.search(r"0x[0-9a-fA-F]+", m.group(1))
            if hex_match:
                addr = _parse_int_value(hex_match.group(0), None)
    if addr is None and "tag" in kv:
        # If a newer partial trace has a cache-line/block tag but omits addr,
        # use tag * line_size as a conservative byte-address fallback. It keeps
        # old analysis paths alive, but the address mode inference still decides
        # whether values are byte addresses or line IDs.
        tag_val = _parse_int_value(kv.get("tag"), None)
        if tag_val is not None:
            addr = int(tag_val) * CACHE_LINE_SIZE
    if addr is None:
        return None

    rec["addr"] = addr
    rec["miss_addr"] = addr
    rec["seq"] = _parse_int_value(kv.get("seq"), None)
    rec["hits_since_last"] = _parse_int_value(kv.get("hits_since_last"), 0)
    rec["has_hits_since_last"] = int("hits_since_last" in kv)
    rec["tag"] = _parse_int_value(kv.get("tag"), 0)
    rec["size"] = _parse_int_value(kv.get("size"), 0)
    rec["evicted_addr"] = _parse_int_value(kv.get("evicted_addr"), -1)
    rec["set"] = _parse_int_value(kv.get("set"), 0)
    rec["way"] = _parse_int_value(kv.get("way"), 0)
    rec["evicted_cache_line"] = _parse_int_value(kv.get("evicted_cache_line"), -1)
    rec["miss_type"] = str(kv.get("miss_type", "unknown")).strip().lower() or "unknown"
    rec["line_num"] = _parse_int_value(kv.get("line_num"), 0)
    return rec

def parse_lines_chunk(args: Tuple[int, List[str]]) -> Tuple[int, List[dict]]:
    chunk_idx, lines = args
    records = []
    for row_idx, line in enumerate(lines):
        parsed = parse_trace_line(line)
        if parsed:
            parsed["chunk_idx"] = chunk_idx
            parsed["row_idx"] = row_idx
            records.append(parsed)
    return chunk_idx, records


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    df = df.copy()
    original_order = pd.Series(np.arange(len(df), dtype=np.int64), index=df.index)
    df["_row_order_for_seq"] = original_order

    if "miss_addr" not in df.columns:
        df["miss_addr"] = df["addr"] if "addr" in df.columns else 0
    if "addr" not in df.columns:
        df["addr"] = df["miss_addr"]
    if "evicted_addr" not in df.columns:
        df["evicted_addr"] = -1

    for col, default in [
        ("miss_addr", 0),
        ("addr", 0),
        ("evicted_addr", -1),
        ("tag", 0),
        ("size", 0),
        ("set", 0),
        ("way", 0),
        ("evicted_cache_line", -1),
        ("line_num", 0),
        ("hits_since_last", 0),
    ]:
        if col not in df.columns:
            df[col] = default
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default).astype("int64")

    if "seq" not in df.columns:
        df["seq"] = df["_row_order_for_seq"]
    else:
        seq = pd.to_numeric(df["seq"], errors="coerce")
        df["seq"] = seq.fillna(df["_row_order_for_seq"]).astype("int64")

    if "miss_type" not in df.columns:
        df["miss_type"] = "unknown"
    df["miss_type"] = df["miss_type"].fillna("unknown").astype(str).str.strip().str.lower()

    # Execution order matters for reuse, stride and phase analysis.
    df = df.sort_values(["seq", "_row_order_for_seq"], kind="mergesort").reset_index(drop=True)

    # Keep addr and miss_addr explicitly synchronized for the new trace format.
    df["addr"] = pd.to_numeric(df["addr"], errors="coerce").fillna(df["miss_addr"]).astype("int64")
    df["miss_addr"] = pd.to_numeric(df["miss_addr"], errors="coerce").fillna(df["addr"]).astype("int64")

    df["miss_aligned"] = (df["miss_addr"] & ~(CACHE_LINE_SIZE - 1)).astype("int64")
    df["evicted_aligned"] = (df["evicted_addr"] & ~(CACHE_LINE_SIZE - 1)).astype("int64")
    df["miss_line"] = (df["miss_addr"] // CACHE_LINE_SIZE).astype("int64")
    df["evicted_line"] = (df["evicted_addr"] // CACHE_LINE_SIZE).astype("int64")

    # CRITICAL: evicted_id must be in the same address space as miss_id (= miss_addr // cache_line_size).
    # evicted_cache_line is a cache-internal index and must not be compared with miss_id.
    df["cache_line"] = df["miss_line"].astype("int64")
    df["miss_id"] = df["cache_line"].astype("int64")
    df["evicted_id"] = df["evicted_line"].astype("int64")
    df["aligned_addr"] = (df["cache_line"] * CACHE_LINE_SIZE).astype("int64")

    df["miss_index"] = np.arange(len(df), dtype=np.int64)

    # Raw-address and cache-line stride signals.
    df["addr_delta"] = df["addr"].diff()
    df["abs_addr_delta"] = df["addr_delta"].abs()
    df["line_delta"] = df["cache_line"].astype(float).diff()
    df["abs_line_delta"] = df["line_delta"].abs()
    df["line_local_addr_delta"] = df.groupby("line_num", dropna=False)["addr"].diff()
    df["line_local_abs_delta"] = df["line_local_addr_delta"].abs()
    df["line_local_line_delta"] = df.groupby("line_num", dropna=False)["cache_line"].diff()
    df["line_local_abs_line_delta"] = df["line_local_line_delta"].abs()
    df["set_local_addr_delta"] = df.groupby("set", dropna=False)["addr"].diff()
    df["set_local_abs_delta"] = df["set_local_addr_delta"].abs()

    # Execution-aware reuse distance. Miss-only reuse distance is also kept.
    df["prev_seq_same_line"] = df.groupby("cache_line", dropna=False)["seq"].shift(1)
    df["prev_miss_index_same_line"] = df.groupby("cache_line", dropna=False)["miss_index"].shift(1)
    df["reuse_seq_distance"] = df["seq"] - df["prev_seq_same_line"]
    df["reuse_miss_distance"] = df["miss_index"] - df["prev_miss_index_same_line"]
    df["exec_gap"] = df["hits_since_last"].astype(float) + 1.0

    phase_size = 50000
    miss_phase_size = 1000
    df["phase_id"] = (df["seq"] // phase_size).astype("int64")
    df["miss_phase_id"] = (df["miss_index"] // miss_phase_size).astype("int64")
    try:
        df["expected_set_from_addr"] = (df["cache_line"] % max(1, int(df["set"].max()) + 1)).astype("int64")
    except Exception:
        pass

    df = df.drop(columns=["_row_order_for_seq"], errors="ignore")
    return df



def get_line_id_lists_from_df(
    df: pd.DataFrame,
    cache_sets: int,
    cache_line_size: int = 64,
) -> Tuple[List[int], List[int], List[int], List[int], str, Dict[str, float]]:
    """Infer whether trace 'miss_addr'/'evicted_addr' are BYTE ADDRESSES or already CACHE-LINE IDs.

    Many instrumented Cachegrind outputs log a monotonically increasing ID that already represents
    the cache-line (or a synthetic line ID). In that case, dividing by cache_line_size again
    destroys footprint/reuse metrics.

    We infer the mode using the provided 'set' column:
      - If set ≈ (addr % cache_sets) -> addr is a line-id
      - If set ≈ ((addr//cache_line_size) % cache_sets) -> addr is a byte address

    Returns:
      sets, miss_ids, evicted_ids, addresses_bytes_like, mode, info
    where:
      - miss_ids/evicted_ids are ALWAYS cache-line IDs
      - addresses_bytes_like is what should be passed to compute_all_window_stats(addresses=...)
        so footprint counts unique cache lines correctly (uses addr//cache_line_size internally).
    """
    if df is None or df.empty:
        return [], [], [], [], "empty", {"mode": "empty", "match_line": 0.0, "match_byte": 0.0}

    if "miss_addr" not in df.columns or "evicted_addr" not in df.columns:
        sets = df["set"].astype(int).tolist() if "set" in df.columns else []
        return sets, [], [], [], "missing_addr_cols", {"mode": "missing_addr_cols", "match_line": 0.0, "match_byte": 0.0}

    miss_addr = pd.to_numeric(df["miss_addr"], errors="coerce").fillna(0).astype("int64")
    ev_addr = pd.to_numeric(df["evicted_addr"], errors="coerce").fillna(-1).astype("int64")
    sets_series = pd.to_numeric(df["set"], errors="coerce").fillna(0).astype("int64") if "set" in df.columns else None

    # Candidate interpretations
    miss_line_if_byte = miss_addr // cache_line_size
    ev_line_if_byte = ev_addr // cache_line_size

    miss_line_if_lineid = miss_addr
    ev_line_if_lineid = ev_addr

    match_line = 0.0
    match_byte = 0.0
    if sets_series is not None and cache_sets and cache_sets > 0:
        try:
            match_line = float(((miss_line_if_lineid % cache_sets) == (sets_series % cache_sets)).mean())
            match_byte = float(((miss_line_if_byte % cache_sets) == (sets_series % cache_sets)).mean())
        except Exception:
            match_line = 0.0
            match_byte = 0.0

    # Decide mode
    if match_line >= max(0.80, match_byte + 0.05):
        mode = "line_id"
        miss_ids = miss_line_if_lineid.tolist()
        evicted_ids = ev_line_if_lineid.tolist()
        addresses = (miss_line_if_lineid * cache_line_size).tolist()
    else:
        mode = "byte_addr"
        miss_ids = miss_line_if_byte.tolist()
        evicted_ids = ev_line_if_byte.tolist()
        addresses = miss_addr.tolist()

    sets_list = sets_series.tolist() if sets_series is not None else []
    info = {"mode": mode, "match_line": match_line, "match_byte": match_byte}
    return sets_list, miss_ids, evicted_ids, addresses, mode, info

def parallel_parse_trace_file(
    filename: str,
    chunk_size: int = 100000,
    num_workers: int = 8,
    progress_callback=None,
) -> pd.DataFrame:
    if is_binary_d1_trace_file(filename):
        return parse_binary_d1_trace_file(filename, progress_callback=progress_callback)

    total_bytes = os.path.getsize(filename)
    processed_bytes = 0
    chunks: List[List[str]] = []

    with open(filename, "r", encoding="utf-8", errors="replace") as f:
        lines_buffer = []
        line_bytes = 0
        for line in f:
            lines_buffer.append(line)
            line_bytes += len(line.encode("utf-8", errors="replace"))
            if len(lines_buffer) >= chunk_size:
                chunks.append(lines_buffer)
                processed_bytes += line_bytes
                if progress_callback and total_bytes > 0:
                    progress_callback(min(50, int(processed_bytes / total_bytes * 50)))
                lines_buffer = []
                line_bytes = 0
        if lines_buffer:
            chunks.append(lines_buffer)

    if not chunks:
        return pd.DataFrame()

    results_by_idx = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(parse_lines_chunk, (idx, chunks[idx])): idx for idx in range(len(chunks))}
        completed = 0
        for fut in concurrent.futures.as_completed(futures):
            chunk_idx, records = fut.result()
            results_by_idx[chunk_idx] = records
            completed += 1
            if progress_callback:
                progress_callback(50 + int(completed / len(chunks) * 50))

    all_records = []
    for idx in range(len(chunks)):
        all_records.extend(results_by_idx.get(idx, []))

    if not all_records:
        return pd.DataFrame()

    df = pd.DataFrame.from_records(all_records)
    for col in ["miss_addr", "addr", "evicted_addr", "tag", "size", "seq", "hits_since_last", "set", "way", "line_num", "chunk_idx", "row_idx", "evicted_cache_line"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["chunk_idx", "row_idx"]).reset_index(drop=True)
    if "seq" not in df.columns:
        df["seq"] = np.arange(len(df), dtype=np.int64)
    else:
        df["seq"] = pd.to_numeric(df["seq"], errors="coerce")
        df["seq"] = df["seq"].fillna(pd.Series(np.arange(len(df)), index=df.index)).astype("int64")
    if "addr" not in df.columns and "miss_addr" in df.columns:
        df["addr"] = df["miss_addr"]
    if "miss_addr" in df.columns:
        df["miss_addr"] = df["miss_addr"].fillna(0).astype("int64")
    if "evicted_addr" in df.columns:
        df["evicted_addr"] = df["evicted_addr"].fillna(-1).astype("int64")
    for col in ["tag", "size", "hits_since_last", "set", "way", "line_num", "chunk_idx", "row_idx", "evicted_cache_line"]:
        if col in df.columns:
            df[col] = df[col].fillna(0 if col != "evicted_cache_line" else -1).astype("int64")

    df = add_derived_columns(df)
    return df


# =============================================================================
# FILTERING
# =============================================================================
RE_VAR_ADDR1 = re.compile(r"([a-zA-Z_]\w*)[\s:]+.*0x([0-9a-fA-F]+)")
RE_VAR_ADDR2 = re.compile(r"([a-zA-Z_]\w*)\s+addr.*0x([0-9a-fA-F]+)")
RE_KV_TOKEN = re.compile(r"([A-Za-z_]\w*)=([^\s]+)")


def _parse_map_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    """Parse decimal or hexadecimal integers from a data-object map token."""
    if value is None:
        return default
    text = str(value).strip().rstrip(",;")
    if not text:
        return default
    try:
        return int(text, 0)
    except Exception:
        return default


def parse_data_object_map_file(path: str) -> Dict[str, List[Dict[str, Any]]]:
    """Parse a benchmark-emitted data object map.

    Expected format, one region per line:

        DATA_OBJECT name=A kind=row index=0 base=0x4a80000 size=1024 elem_size=8

    A compact whitespace format is also accepted:

        A 0x4a80000 1024 8

    The result groups regions by logical object name.  This supports both
    contiguous objects and row-by-row allocations such as int64_t ** matrices.
    """
    regions: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if not path:
        return {}

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue

            kv = {m.group(1): m.group(2).strip().strip('"') for m in RE_KV_TOKEN.finditer(raw)}
            if kv:
                name = kv.get("name") or kv.get("object") or kv.get("var")
                base = _parse_map_int(kv.get("base") or kv.get("addr") or kv.get("start"))
                size = _parse_map_int(kv.get("size") or kv.get("size_bytes"))
                end = _parse_map_int(kv.get("end"))
                elem_size = _parse_map_int(kv.get("elem_size") or kv.get("element_size"), 0)
                kind = kv.get("kind", "region")
                index = _parse_map_int(kv.get("index"), -1)
            else:
                parts = raw.split()
                if len(parts) < 3:
                    continue
                name = parts[0]
                base = _parse_map_int(parts[1])
                size = _parse_map_int(parts[2])
                elem_size = _parse_map_int(parts[3], 0) if len(parts) >= 4 else 0
                end = None
                kind = "region"
                index = -1

            if not name or base is None:
                continue
            if size is None and end is not None:
                size = max(0, int(end) - int(base))
            if size is None or size <= 0:
                continue

            start = int(base)
            stop = int(base) + int(size)
            if stop <= start:
                continue

            regions[str(name)].append({
                "name": str(name),
                "kind": str(kind),
                "index": int(index) if index is not None else -1,
                "base": start,
                "start": start,
                "end": stop,
                "size": int(size),
                "elem_size": int(elem_size or 0),
                "line_no": int(line_no),
            })

    for name in list(regions.keys()):
        regions[name] = sorted(regions[name], key=lambda r: (int(r["start"]), int(r["end"])))
    return dict(regions)


def _object_region_mask(sub: pd.DataFrame, regions: List[Dict[str, Any]], addr_col: str) -> Optional[pd.Series]:
    """Return a boolean mask for addresses that fall inside any object region."""
    if sub is None or sub.empty or not regions or addr_col not in sub.columns:
        return None

    addrs = pd.to_numeric(sub[addr_col], errors="coerce").fillna(-1).astype("int64")
    mask = pd.Series(False, index=sub.index)
    for region in regions:
        try:
            start = int(region.get("start", region.get("base", 0)))
            end = int(region.get("end", start + int(region.get("size", 0))))
        except Exception:
            continue
        if end <= start:
            continue
        mask |= (addrs >= start) & (addrs < end)
    return mask


def annotate_df_with_data_objects(df: pd.DataFrame, data_regions: Optional[Dict[str, List[Dict[str, Any]]]]) -> pd.DataFrame:
    """Add data-object columns to a trace DataFrame using raw miss/evicted addresses.

    The input trace remains miss-oriented.  These labels are exact only when the
    trace contains raw byte addresses from the same execution that produced the
    data-object map.
    """
    if df is None or df.empty:
        return df

    out = df.copy()
    for col, default in [
        ("data_object", ""),
        ("data_region_kind", ""),
        ("data_region_index", -1),
        ("data_object_offset", -1),
        ("evicted_data_object", ""),
        ("evicted_data_region_kind", ""),
        ("evicted_data_region_index", -1),
        ("evicted_data_object_offset", -1),
    ]:
        out[col] = default

    if not data_regions:
        return out

    miss_addrs = pd.to_numeric(out.get("miss_addr", out.get("addr", pd.Series([], dtype="int64"))), errors="coerce").fillna(-1).astype("int64")
    ev_addrs = pd.to_numeric(out.get("evicted_addr", pd.Series([], dtype="int64")), errors="coerce").fillna(-1).astype("int64")

    for name, regions in data_regions.items():
        for region in regions:
            start = int(region.get("start", region.get("base", 0)))
            end = int(region.get("end", start + int(region.get("size", 0))))
            if end <= start:
                continue
            kind = str(region.get("kind", "region"))
            index = int(region.get("index", -1))

            miss_mask = (miss_addrs >= start) & (miss_addrs < end) & (out["data_object"] == "")
            if miss_mask.any():
                out.loc[miss_mask, "data_object"] = str(name)
                out.loc[miss_mask, "data_region_kind"] = kind
                out.loc[miss_mask, "data_region_index"] = index
                out.loc[miss_mask, "data_object_offset"] = (miss_addrs[miss_mask] - start).astype("int64")

            ev_mask = (ev_addrs >= start) & (ev_addrs < end) & (out["evicted_data_object"] == "")
            if ev_mask.any():
                out.loc[ev_mask, "evicted_data_object"] = str(name)
                out.loc[ev_mask, "evicted_data_region_kind"] = kind
                out.loc[ev_mask, "evicted_data_region_index"] = index
                out.loc[ev_mask, "evicted_data_object_offset"] = (ev_addrs[ev_mask] - start).astype("int64")

    return out


def data_object_region_summary(data_regions: Optional[Dict[str, List[Dict[str, Any]]]]) -> pd.DataFrame:
    """Summarize object-map coverage before it is joined to a trace."""
    rows: List[Dict[str, Any]] = []
    if not data_regions:
        return pd.DataFrame(rows)
    for name, regions in sorted(data_regions.items()):
        total_bytes = int(sum(int(r.get("size", 0) or 0) for r in regions))
        kinds = ", ".join(sorted({str(r.get("kind", "region")) for r in regions}))
        elem_sizes = sorted({int(r.get("elem_size", 0) or 0) for r in regions if int(r.get("elem_size", 0) or 0) > 0})
        rows.append({
            "object": name,
            "regions": len(regions),
            "mapped_bytes": total_bytes,
            "mapped_kib": total_bytes / 1024.0,
            "kinds": kinds,
            "elem_size": elem_sizes[0] if len(elem_sizes) == 1 else (",".join(map(str, elem_sizes)) if elem_sizes else ""),
            "min_base": min(int(r.get("start", 0)) for r in regions) if regions else 0,
            "max_end": max(int(r.get("end", 0)) for r in regions) if regions else 0,
        })
    return pd.DataFrame(rows)


def data_object_trace_summary(
    df: pd.DataFrame,
    data_regions: Optional[Dict[str, List[Dict[str, Any]]]],
    cache_sets: int = 64,
    cache_ways: int = 12,
) -> pd.DataFrame:
    """Summarize miss behavior by data object for the GUI."""
    rows: List[Dict[str, Any]] = []
    if df is None or df.empty or not data_regions:
        return pd.DataFrame(rows)

    full = add_derived_columns(df)
    total = max(1, len(full))
    region_info = data_object_region_summary(data_regions)
    region_by_name = {str(row["object"]): row for _, row in region_info.iterrows()} if not region_info.empty else {}

    for name in sorted(data_regions.keys()):
        sub = filter_df_replacement(full, selected_data=name, data_regions=data_regions, role="src")
        misses = int(len(sub)) if sub is not None else 0
        metrics = compute_enhanced_metrics_for_slice(sub, cache_sets, cache_ways) if misses else {}
        top_line = ""
        if misses and "line_num" in sub.columns:
            vc = sub["line_num"].dropna().astype(int).value_counts()
            if not vc.empty:
                top_line = f"{int(vc.index[0])} ({int(vc.iloc[0])})"
        rinfo = region_by_name.get(name, {})
        rows.append({
            "object": name,
            "regions": int(rinfo.get("regions", len(data_regions.get(name, []))) or 0),
            "mapped_kib": float(rinfo.get("mapped_kib", 0.0) or 0.0),
            "misses": misses,
            "miss_pct": (misses / total) * 100.0,
            "unique_lines": int(metrics.get("unique_lines", 0) or 0),
            "set_coverage": float(metrics.get("set_coverage", 0.0) or 0.0),
            "overfill": float(metrics.get("overfill", 1.0) or 1.0),
            "set_cv": float(metrics.get("set_cv", 0.0) or 0.0),
            "assoc_pressure_p95": float(metrics.get("assoc_pressure_p95", 0.0) or 0.0),
            "overfull_set_ratio": float(metrics.get("assoc_overfull_set_ratio_avg", 0.0) or 0.0),
            "balanced_conflict_score": float(metrics.get("balanced_conflict_score", 0.0) or 0.0),
            "dominant_stride_bytes": metrics.get("dominant_stride_bytes", np.nan),
            "dominant_stride_ratio": float(metrics.get("dominant_stride_ratio", 0.0) or 0.0),
            "spatial_utilization": float(metrics.get("spatial_utilization", 1.0) or 1.0),
            "top_source_line": top_line,
        })

    if not rows:
        return pd.DataFrame(rows)
    return pd.DataFrame(rows).sort_values(["misses", "object"], ascending=[False, True]).reset_index(drop=True)


class OnlineTraceReducer:
    """Bounded online reducer for very large Cachegrind miss streams.

    It consumes trace lines one at a time, updates compact counters, and keeps a
    bounded reservoir sample for the existing GUI views.  This is the bridge
    from "write a huge raw trace" to "stream now, summarize as we go".
    """

    def __init__(
        self,
        cache_sets: int = 64,
        cache_ways: int = 12,
        phase_size: int = 50000,
        assoc_window_size: Optional[int] = None,
        max_sample_events: int = 250000,
        data_regions: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        bounded_mode: bool = False,
        max_phase_entries: int = 0,
        max_stride_entries: int = 0,
        max_reuse_tracked_lines: int = 0,
        max_unique_cache_lines_tracked: int = 0,
        max_object_remap_cache_lines: int = 0,
        stream_report_interval: int = 0,
        sample_update_interval: int = 0,
        collect_ground_truth: bool = True,
        fast_mode: bool = False,
    ):
        self.cache_sets = max(1, int(cache_sets))
        self.cache_ways = max(1, int(cache_ways))
        self.phase_size = max(1, int(phase_size))
        self.assoc_window_size = max(1, int(assoc_window_size or max(1000, self.cache_sets * self.cache_ways)))
        self.max_sample_events = max(0, int(max_sample_events))
        self.bounded_mode = bool(bounded_mode)
        self.max_phase_entries = max(0, int(max_phase_entries or (2000 if self.bounded_mode else 0)))
        self.max_stride_entries = max(0, int(max_stride_entries or (2048 if self.bounded_mode else 0)))
        self.max_reuse_tracked_lines = max(0, int(max_reuse_tracked_lines or (1_000_000 if self.bounded_mode else 0)))
        self.max_unique_cache_lines_tracked = max(
            0,
            int(max_unique_cache_lines_tracked or self.max_reuse_tracked_lines or (1_000_000 if self.bounded_mode else 0)),
        )
        self.max_object_remap_cache_lines = max(
            0,
            int(max_object_remap_cache_lines or (5_000_000 if self.bounded_mode else self.max_unique_cache_lines_tracked)),
        )
        self.stream_report_interval = max(1, int(stream_report_interval or (5_000_000 if self.bounded_mode else 50_000)))
        self.sample_update_interval = max(1, int(sample_update_interval or (1000 if self.bounded_mode else 1)))
        self.collect_ground_truth = bool(collect_ground_truth)
        self.fast_mode = bool(fast_mode)
        self.counter_summary_mode = False
        self.counter_summary_records = 0
        self.counter_sample_records_seen = 0
        self.counter_sample_weight_total = 0.0
        self.counter_line_overflow_misses = 0
        self.counter_unique_lines_sum = 0
        self.counter_unique_lines_max = 0
        self.counter_stride_count = 0
        self.counter_small_stride_count = 0
        self.counter_large_stride_count = 0
        self.ingest_wall_seconds = 0.0
        self.ingest_cpu_seconds = 0.0
        self.phase_capped = False
        self.stride_tracking_capped = False
        self.reuse_tracking_capped = False
        self.unique_line_tracking_capped = False
        self.object_remap_tracking_capped = False
        self.total_lines_seen = 0
        self.total_misses = 0
        self.total_hits_since_last = 0
        self.hit_gap_records = 0
        self.sample_records: List[Dict[str, Any]] = []
        self.miss_type_counts: Counter = Counter()
        self.line_counts: Counter = Counter()
        self.set_counts: Counter = Counter()
        self.phase_counts: Counter = Counter()
        self.object_counts: Counter = Counter()
        self.line_set_counts: Counter = Counter()
        self.line_phase_counts: Counter = Counter()
        self.set_phase_counts: Counter = Counter()
        self.line_miss_type_counts: Counter = Counter()
        self.object_miss_type_counts: Counter = Counter()
        self.object_line_counts: Counter = Counter()
        self.object_set_counts: Counter = Counter()
        self.object_phase_counts: Counter = Counter()
        self.object_reuse_count: Counter = Counter()
        self.object_reuse_long_count: Counter = Counter()
        self.object_exec_reuse_count: Counter = Counter()
        self.object_exec_reuse_long_count: Counter = Counter()
        self.object_reuse_sample_observations: Counter = Counter()
        self.line_reuse_count: Counter = Counter()
        self.line_reuse_long_count: Counter = Counter()
        self.line_exec_reuse_count: Counter = Counter()
        self.line_exec_reuse_long_count: Counter = Counter()
        self.line_reuse_sample_observations: Counter = Counter()
        self._sample_object_reuse_cache_signature = None
        self._sample_object_reuse_cache: Dict[str, Counter] = {}
        self.line_stride_counts: Dict[int, Counter] = defaultdict(Counter)
        self.stride_counts: Counter = Counter()
        self.object_stride_counts: Dict[str, Counter] = defaultdict(Counter)
        self.addr_line_counts: Counter = Counter()
        self.addr_line_miss_type_counts: Counter = Counter()
        self.addr_line_source_counts: Counter = Counter()
        self.addr_line_set_counts: Counter = Counter()
        self.addr_line_phase_counts: Counter = Counter()
        self.addr_replacement_counts: Counter = Counter()
        self.addr_replacement_miss_type_counts: Counter = Counter()
        self.addr_replacement_set_counts: Counter = Counter()
        self.addr_replacement_counter_counts: Counter = Counter()
        self.addr_line_replacement_counts: Counter = Counter()
        self.addr_line_replacement_miss_type_counts: Counter = Counter()
        self.addr_line_replacement_set_counts: Counter = Counter()
        self.addr_line_replacement_counter_counts: Counter = Counter()
        self.cache_lines_seen: Set[int] = set()
        self.phase_seq_min: Dict[int, int] = {}
        self.phase_seq_max: Dict[int, int] = {}
        self.prev_addr: Optional[int] = None
        self.prev_set_miss_index: Dict[int, int] = {}
        self.prev_cache_line_miss_index: Dict[int, int] = {}
        self.prev_cache_line_seq: Dict[int, int] = {}
        self.repeated_cache_lines: Set[int] = set()
        self.set_reuse_count = 0
        self.set_reuse_long_count = 0
        self.set_reuse_distance_sum = 0
        self.cache_line_reuse_count = 0
        self.cache_line_reuse_long_count = 0
        self.cache_line_reuse_distance_sum = 0
        self.cache_line_exec_reuse_count = 0
        self.cache_line_exec_reuse_long_count = 0
        self.cache_line_exec_reuse_sum = 0
        self.prev_line_addr: Dict[int, int] = {}
        self.prev_obj_addr: Dict[str, int] = {}
        self._assoc_window_events = 0
        self._assoc_window_lines_by_set: List[Set[int]] = [set() for _ in range(self.cache_sets)]
        self.assoc_pressure_values: List[float] = []
        self.assoc_max_pressure_values: List[float] = []
        self.assoc_overfull_set_ratios: List[float] = []
        self.assoc_excess_line_ratios: List[float] = []
        self.assoc_window_footprints: List[float] = []
        self.assoc_overfull_windows = 0
        self._diag_window_events = 0
        self._diag_window_set_counts: Counter = Counter()
        self._diag_window_cache_lines: Set[int] = set()
        self._diag_window_lines_by_set: List[Set[int]] = [set() for _ in range(self.cache_sets)]
        self._diag_window_recent_access: Dict[int, int] = {}
        self._diag_window_total_evicts = 0
        self._diag_window_self_evicts = 0
        self._diag_window_young_evicts = 0
        self._diag_window_miss_type_counts: Counter = Counter()
        self._diag_window_hits_since_last = 0
        self._diag_window_start_miss = 0
        self.max_counter_rows = 200_000 if self.bounded_mode else 0
        self.counter_rows_capped = False
        self.counter_summary_rows: List[Dict[str, Any]] = []
        self.window_signal_count = 0
        self.window_signal_event_count = 0
        self.window_signal_sums: Counter = Counter()
        self.window_signal_sumsq: Counter = Counter()
        self.window_signal_max: Dict[str, float] = {}
        self._diag_line_windows: Dict[int, Dict[str, Any]] = {}
        self._diag_object_windows: Dict[str, Dict[str, Any]] = {}
        self.line_window_signal_count: Counter = Counter()
        self.line_window_signal_event_count: Counter = Counter()
        self.line_window_signal_sums: Counter = Counter()
        self.line_window_signal_sumsq: Counter = Counter()
        self.line_window_signal_max: Counter = Counter()
        self.object_window_signal_count: Counter = Counter()
        self.object_window_signal_event_count: Counter = Counter()
        self.object_window_signal_sums: Counter = Counter()
        self.object_window_signal_sumsq: Counter = Counter()
        self.object_window_signal_max: Counter = Counter()
        self.object_replacement_counts: Counter = Counter()
        self.object_replacement_miss_type_counts: Counter = Counter()
        self.object_replacement_line_counts: Counter = Counter()
        self.object_replacement_set_counts: Counter = Counter()
        self.object_replacement_counter_counts: Counter = Counter()
        self.line_replacement_counts: Counter = Counter()
        self.line_replacement_miss_type_counts: Counter = Counter()
        self.line_replacement_set_counts: Counter = Counter()
        self.line_replacement_counter_counts: Counter = Counter()
        self._diag_replacement_windows: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.replacement_window_signal_count: Counter = Counter()
        self.replacement_window_signal_event_count: Counter = Counter()
        self.replacement_window_signal_sums: Counter = Counter()
        self.replacement_window_signal_sumsq: Counter = Counter()
        self.replacement_window_signal_max: Counter = Counter()
        self.max_replacement_samples = min(100_000, max(0, self.max_sample_events))
        self.replacement_sample_records: List[Dict[str, Any]] = []
        self.intervals: List[Tuple[int, int, str, str, Any]] = []
        self.interval_starts: List[int] = []
        self.object_map_active = False
        self.object_counters_rebuilt_from_premap = False
        self.object_map_activation_miss_index = -1
        self.object_map_update_count = 0
        self.object_map_region_count = 0
        self._object_rebuild_signature = None
        self._program_context_cache = None
        self._build_object_intervals(data_regions or {})
        if self.intervals:
            self.object_map_active = True
            self.object_map_activation_miss_index = 0
            self.object_map_update_count = 1
            self.object_map_region_count = len(self.intervals)

    def _phase_id_from_seq(self, seq: int) -> int:
        phase = int(seq // self.phase_size)
        if self.max_phase_entries > 0 and phase >= self.max_phase_entries:
            self.phase_capped = True
            return self.max_phase_entries - 1
        return phase

    def _remember_cache_line(self, cache_line: int) -> bool:
        if self.max_unique_cache_lines_tracked > 0 and cache_line not in self.cache_lines_seen:
            if len(self.cache_lines_seen) >= self.max_unique_cache_lines_tracked:
                self.unique_line_tracking_capped = True
                return False
        self.cache_lines_seen.add(cache_line)
        return True

    def _can_track_reuse_line(self, cache_line: int) -> bool:
        if self.max_reuse_tracked_lines <= 0:
            return True
        if cache_line in self.prev_cache_line_miss_index or cache_line in self.prev_cache_line_seq:
            return True
        if len(self.prev_cache_line_miss_index) >= self.max_reuse_tracked_lines:
            self.reuse_tracking_capped = True
            return False
        return True

    def _remember_address_line_aggregate(self, cache_line: int, line_num: int, set_id: int, phase: int, miss_type: str) -> None:
        if self.max_object_remap_cache_lines > 0 and cache_line not in self.addr_line_counts:
            if len(self.addr_line_counts) >= self.max_object_remap_cache_lines:
                self.object_remap_tracking_capped = True
                return
        self.addr_line_counts[cache_line] += 1
        if self.collect_ground_truth:
            self.addr_line_miss_type_counts[(cache_line, miss_type)] += 1
        if line_num > 0:
            self.addr_line_source_counts[(cache_line, line_num)] += 1
        if 0 <= set_id < self.cache_sets:
            self.addr_line_set_counts[(cache_line, set_id)] += 1
        self.addr_line_phase_counts[(cache_line, phase)] += 1

    def _remember_address_replacement_aggregate(
        self,
        cache_line: int,
        evicted_line: int,
        line_num: int,
        set_id: int,
        counter_number: int,
        miss_type: str,
    ) -> None:
        if cache_line < 0 or evicted_line < 0:
            return
        pair = (int(cache_line), int(evicted_line))
        if self.max_object_remap_cache_lines > 0 and pair not in self.addr_replacement_counts:
            if len(self.addr_replacement_counts) >= self.max_object_remap_cache_lines:
                self.object_remap_tracking_capped = True
                return
        self.addr_replacement_counts[pair] += 1
        if self.collect_ground_truth:
            self.addr_replacement_miss_type_counts[(pair[0], pair[1], miss_type)] += 1
        if 0 <= set_id < self.cache_sets:
            self.addr_replacement_set_counts[(pair[0], pair[1], set_id)] += 1
        self.addr_replacement_counter_counts[(pair[0], pair[1], int(counter_number))] += 1
        if line_num > 0:
            line_pair = (int(line_num), pair[0], pair[1])
            self.addr_line_replacement_counts[line_pair] += 1
            if self.collect_ground_truth:
                self.addr_line_replacement_miss_type_counts[(int(line_num), pair[0], pair[1], miss_type)] += 1
            if 0 <= set_id < self.cache_sets:
                self.addr_line_replacement_set_counts[(int(line_num), pair[0], pair[1], set_id)] += 1
            self.addr_line_replacement_counter_counts[(int(line_num), pair[0], pair[1], int(counter_number))] += 1

    def _lookup_object_for_cache_line(self, cache_line: int) -> Tuple[str, str, Any, int]:
        if not self.intervals:
            return "", "", "", -1
        line_start = int(cache_line) * CACHE_LINE_SIZE
        obj, kind, index, offset = self.lookup_object(line_start)
        if obj:
            return obj, kind, index, offset
        line_end = line_start + CACHE_LINE_SIZE
        best = None
        pos = bisect_right(self.interval_starts, line_end)
        scans = 0
        for j in range(pos - 1, -1, -1):
            start, end, name, kind, idx = self.intervals[j]
            if end <= line_start:
                break
            if start < line_end and end > line_start:
                overlap = min(end, line_end) - max(start, line_start)
                span = end - start
                # Address-line remapping works from cache-line IDs, so the
                # exact access address may be lost.  Prefer the most specific
                # overlapping data region; otherwise a broad allocation range
                # can swallow tiny registered conflict slots in the same line.
                if best is None or span < best[1] or (span == best[1] and overlap > best[0]):
                    best = (overlap, span, start, name, kind, idx)
            scans += 1
            if scans >= 128:
                break
        if best is None:
            return "", "", "", -1
        _overlap, _span, start, name, kind, idx = best
        return str(name), str(kind), idx, max(0, line_start - int(start))

    def _rebuild_object_counters_from_address_lines(self) -> None:
        if not self.intervals or not self.addr_line_counts:
            return
        rebuilt_object_counts = Counter()
        rebuilt_miss_type_counts = Counter()
        rebuilt_line_counts = Counter()
        rebuilt_set_counts = Counter()
        rebuilt_phase_counts = Counter()
        rebuilt_replacement_counts = Counter()
        rebuilt_replacement_miss_types = Counter()
        rebuilt_replacement_lines = Counter()
        rebuilt_replacement_sets = Counter()
        rebuilt_replacement_counters = Counter()
        rebuilt_line_replacement_counts = Counter()
        rebuilt_line_replacement_miss_types = Counter()
        rebuilt_line_replacement_sets = Counter()
        rebuilt_line_replacement_counters = Counter()
        for cache_line, misses in self.addr_line_counts.items():
            obj, _kind, _region_idx, _offset = self._lookup_object_for_cache_line(int(cache_line))
            obj_key = obj or "unknown"
            rebuilt_object_counts[obj_key] += int(misses)
        for (cache_line, miss_type), cnt in self.addr_line_miss_type_counts.items():
            obj, _kind, _region_idx, _offset = self._lookup_object_for_cache_line(int(cache_line))
            rebuilt_miss_type_counts[(obj or "unknown", miss_type)] += int(cnt)
        for (cache_line, line_num), cnt in self.addr_line_source_counts.items():
            obj, _kind, _region_idx, _offset = self._lookup_object_for_cache_line(int(cache_line))
            rebuilt_line_counts[(obj or "unknown", line_num)] += int(cnt)
        for (cache_line, set_id), cnt in self.addr_line_set_counts.items():
            obj, _kind, _region_idx, _offset = self._lookup_object_for_cache_line(int(cache_line))
            rebuilt_set_counts[(obj or "unknown", set_id)] += int(cnt)
        for (cache_line, phase), cnt in self.addr_line_phase_counts.items():
            obj, _kind, _region_idx, _offset = self._lookup_object_for_cache_line(int(cache_line))
            rebuilt_phase_counts[(obj or "unknown", phase)] += int(cnt)
        for (src_line_id, ev_line_id), cnt in self.addr_replacement_counts.items():
            src_obj, _kind, _region_idx, _offset = self._lookup_object_for_cache_line(int(src_line_id))
            ev_obj, _ev_kind, _ev_region_idx, _ev_offset = self._lookup_object_for_cache_line(int(ev_line_id))
            rebuilt_replacement_counts[(src_obj or "unknown", ev_obj or "unknown")] += int(cnt)
        for (src_line_id, ev_line_id, miss_type), cnt in self.addr_replacement_miss_type_counts.items():
            src_obj, _kind, _region_idx, _offset = self._lookup_object_for_cache_line(int(src_line_id))
            ev_obj, _ev_kind, _ev_region_idx, _ev_offset = self._lookup_object_for_cache_line(int(ev_line_id))
            rebuilt_replacement_miss_types[(src_obj or "unknown", ev_obj or "unknown", miss_type)] += int(cnt)
        for (src_line_id, ev_line_id, set_id), cnt in self.addr_replacement_set_counts.items():
            src_obj, _kind, _region_idx, _offset = self._lookup_object_for_cache_line(int(src_line_id))
            ev_obj, _ev_kind, _ev_region_idx, _ev_offset = self._lookup_object_for_cache_line(int(ev_line_id))
            rebuilt_replacement_sets[(src_obj or "unknown", ev_obj or "unknown", set_id)] += int(cnt)
        for (src_line_id, ev_line_id, counter_num), cnt in self.addr_replacement_counter_counts.items():
            src_obj, _kind, _region_idx, _offset = self._lookup_object_for_cache_line(int(src_line_id))
            ev_obj, _ev_kind, _ev_region_idx, _ev_offset = self._lookup_object_for_cache_line(int(ev_line_id))
            rebuilt_replacement_counters[(src_obj or "unknown", ev_obj or "unknown", counter_num)] += int(cnt)
        for (line_num, src_line_id, ev_line_id), cnt in self.addr_line_replacement_counts.items():
            src_obj, _kind, _region_idx, _offset = self._lookup_object_for_cache_line(int(src_line_id))
            ev_obj, _ev_kind, _ev_region_idx, _ev_offset = self._lookup_object_for_cache_line(int(ev_line_id))
            key = (int(line_num), src_obj or "unknown", ev_obj or "unknown")
            rebuilt_line_replacement_counts[key] += int(cnt)
            rebuilt_replacement_lines[(src_obj or "unknown", ev_obj or "unknown", int(line_num))] += int(cnt)
        for (line_num, src_line_id, ev_line_id, miss_type), cnt in self.addr_line_replacement_miss_type_counts.items():
            src_obj, _kind, _region_idx, _offset = self._lookup_object_for_cache_line(int(src_line_id))
            ev_obj, _ev_kind, _ev_region_idx, _ev_offset = self._lookup_object_for_cache_line(int(ev_line_id))
            rebuilt_line_replacement_miss_types[(int(line_num), src_obj or "unknown", ev_obj or "unknown", miss_type)] += int(cnt)
        for (line_num, src_line_id, ev_line_id, set_id), cnt in self.addr_line_replacement_set_counts.items():
            src_obj, _kind, _region_idx, _offset = self._lookup_object_for_cache_line(int(src_line_id))
            ev_obj, _ev_kind, _ev_region_idx, _ev_offset = self._lookup_object_for_cache_line(int(ev_line_id))
            rebuilt_line_replacement_sets[(int(line_num), src_obj or "unknown", ev_obj or "unknown", set_id)] += int(cnt)
        for (line_num, src_line_id, ev_line_id, counter_num), cnt in self.addr_line_replacement_counter_counts.items():
            src_obj, _kind, _region_idx, _offset = self._lookup_object_for_cache_line(int(src_line_id))
            ev_obj, _ev_kind, _ev_region_idx, _ev_offset = self._lookup_object_for_cache_line(int(ev_line_id))
            rebuilt_line_replacement_counters[(int(line_num), src_obj or "unknown", ev_obj or "unknown", counter_num)] += int(cnt)

        # If address-line tracking was capped, the rebuilt counters represent the
        # tracked prefix/subset only.  Keep accounting honest by placing the
        # untracked remainder in "unknown" instead of leaving the whole run as
        # unknown.  This is much more useful for large Himeno runs, while still
        # making the bounded nature of the object summary visible.
        tracked_total = int(sum(rebuilt_object_counts.values()))
        if self.object_remap_tracking_capped and self.total_misses > tracked_total:
            rebuilt_object_counts["unknown"] += int(self.total_misses - tracked_total)

            for miss_type, total in self.miss_type_counts.items():
                tracked = sum(
                    int(cnt)
                    for (obj, mt), cnt in rebuilt_miss_type_counts.items()
                    if mt == miss_type
                )
                remainder = int(total) - int(tracked)
                if remainder > 0:
                    rebuilt_miss_type_counts[("unknown", miss_type)] += remainder

            for line_num, total in self.line_counts.items():
                tracked = sum(
                    int(cnt)
                    for (obj, ln), cnt in rebuilt_line_counts.items()
                    if ln == line_num
                )
                remainder = int(total) - int(tracked)
                if remainder > 0:
                    rebuilt_line_counts[("unknown", line_num)] += remainder

            for set_id, total in self.set_counts.items():
                tracked = sum(
                    int(cnt)
                    for (obj, sid), cnt in rebuilt_set_counts.items()
                    if sid == set_id
                )
                remainder = int(total) - int(tracked)
                if remainder > 0:
                    rebuilt_set_counts[("unknown", set_id)] += remainder

            for phase, total in self.phase_counts.items():
                tracked = sum(
                    int(cnt)
                    for (obj, ph), cnt in rebuilt_phase_counts.items()
                    if ph == phase
                )
                remainder = int(total) - int(tracked)
                if remainder > 0:
                    rebuilt_phase_counts[("unknown", phase)] += remainder

        self.object_counts = rebuilt_object_counts
        self.object_miss_type_counts = rebuilt_miss_type_counts
        self.object_line_counts = rebuilt_line_counts
        self.object_set_counts = rebuilt_set_counts
        self.object_phase_counts = rebuilt_phase_counts
        if self.addr_replacement_counts:
            self.object_replacement_counts = rebuilt_replacement_counts
            self.object_replacement_miss_type_counts = rebuilt_replacement_miss_types
            self.object_replacement_line_counts = rebuilt_replacement_lines
            self.object_replacement_set_counts = rebuilt_replacement_sets
            self.object_replacement_counter_counts = rebuilt_replacement_counters
            self.line_replacement_counts = rebuilt_line_replacement_counts
            self.line_replacement_miss_type_counts = rebuilt_line_replacement_miss_types
            self.line_replacement_set_counts = rebuilt_line_replacement_sets
            self.line_replacement_counter_counts = rebuilt_line_replacement_counters
        self._object_rebuild_signature = (
            tuple(self.intervals),
            len(self.addr_line_counts),
            len(self.addr_replacement_counts),
            int(self.total_misses),
        )

    def _increment_stride_counter(self, counter: Counter, stride: int, amount: int = 1) -> None:
        amount = max(0, int(amount))
        if stride <= 0 or amount <= 0:
            return
        if self.max_stride_entries > 0 and stride not in counter and len(counter) >= self.max_stride_entries:
            self.stride_tracking_capped = True
            counter["__other__"] += amount
            return
        counter[stride] += amount

    def _dominant_numeric_stride(self, counter: Counter) -> Tuple[Any, int, int]:
        numeric_items = [
            (stride, cnt)
            for stride, cnt in counter.items()
            if isinstance(stride, (int, float, np.integer, np.floating)) and np.isfinite(float(stride))
        ]
        total = int(sum(cnt for _stride, cnt in numeric_items))
        if not numeric_items:
            return (np.nan, 0, total)
        stride, count = max(numeric_items, key=lambda item: item[1])
        return (stride, int(count), total)

    def _record_assoc_window(self, reset: bool = True) -> None:
        if self._assoc_window_events <= 0:
            return
        unique_counts = np.asarray([len(v) for v in self._assoc_window_lines_by_set], dtype=float)
        unique_total = float(unique_counts.sum())
        if unique_total > 0:
            p95_pressure = float(np.percentile(unique_counts, 95)) / float(self.cache_ways)
            max_pressure = float(np.max(unique_counts)) / float(self.cache_ways)
            overfull_ratio = float(np.mean(unique_counts > float(self.cache_ways)))
            excess_ratio = float(np.maximum(unique_counts - float(self.cache_ways), 0.0).sum() / unique_total)
            footprint_ratio = float(unique_total / float(self.cache_sets * self.cache_ways))
            self.assoc_pressure_values.append(p95_pressure)
            self.assoc_max_pressure_values.append(max_pressure)
            self.assoc_overfull_set_ratios.append(overfull_ratio)
            self.assoc_excess_line_ratios.append(excess_ratio)
            self.assoc_window_footprints.append(footprint_ratio)
            if p95_pressure > 1.0 or overfull_ratio > 0.25:
                self.assoc_overfull_windows += 1
        if reset:
            self._assoc_window_events = 0
            self._assoc_window_lines_by_set = [set() for _ in range(self.cache_sets)]

    def _observe_diagnostic_window_value(self, key: str, value: float) -> None:
        try:
            value = float(value)
        except Exception:
            value = 0.0
        if not np.isfinite(value):
            value = 0.0
        self.window_signal_sums[key] += value
        self.window_signal_sumsq[key] += value * value
        self.window_signal_max[key] = max(float(self.window_signal_max.get(key, value)), value)

    def _record_diagnostic_window(self, reset: bool = True) -> None:
        """Summarize one counter window and discard its raw contents.

        This is the main online diagnostic path: program-level prediction should
        be based on these local counter periods, not on one global aggregate that can
        hide phase-local set pressure.
        """
        events = int(self._diag_window_events)
        if events <= 0:
            return
        counts_full = self._counts_full_from_counter(self._diag_window_set_counts)
        mean_count = float(np.mean(counts_full)) if self.cache_sets > 0 else 0.0
        setcov = safe_div(int(np.count_nonzero(counts_full)), self.cache_sets)
        overfill = set_concentration_overfill(counts_full) if events else 1.0
        set_cv = safe_div(float(np.std(counts_full)), mean_count) if mean_count > 0 else 0.0
        footprint = safe_div(len(self._diag_window_cache_lines), self.cache_sets * self.cache_ways)
        self_rate = safe_div(self._diag_window_self_evicts, self._diag_window_total_evicts)
        young_rate = safe_div(self._diag_window_young_evicts, self._diag_window_total_evicts)
        cap = int(self._diag_window_miss_type_counts.get("capacity", 0))
        conf = int(self._diag_window_miss_type_counts.get("conflict", 0))
        comp = int(self._diag_window_miss_type_counts.get("compulsory", 0))
        unk = int(self._diag_window_miss_type_counts.get("unknown", 0))
        cap_conf = cap + conf
        gt_signed = safe_div(cap - conf, cap_conf)
        gt_family = self._family_from_signed(gt_signed, known=cap_conf > 0)
        pred_signed, signed_scores = compute_combined_score(
            setcov,
            footprint,
            overfill,
            set_cv,
            50.0,
            self_rate,
            young_rate,
            self.assoc_window_size,
            self.cache_ways,
            cache_sets=self.cache_sets,
            window_event_count=events,
            score_mode="counter",
        )
        pred_family = self._family_from_signed(pred_signed, known=events > 0)
        counter_number = int(self.window_signal_count)
        if reset and (self.max_counter_rows <= 0 or len(self.counter_summary_rows) < self.max_counter_rows):
            self.counter_summary_rows.append({
                "counter_number": counter_number,
                "counter_size": int(self.assoc_window_size),
                "miss_start": int(self._diag_window_start_miss),
                "miss_end": int(self._diag_window_start_miss + events - 1),
                "misses": events,
                "estimated_hits_since_last": int(self._diag_window_hits_since_last),
                "estimated_accesses": int(events + self._diag_window_hits_since_last),
                "miss_density": safe_div(events, events + self._diag_window_hits_since_last),
                "unique_sets": int(np.count_nonzero(counts_full)),
                "set_coverage": float(setcov),
                "footprint_ratio": float(footprint),
                "overfill": float(overfill),
                "set_cv": float(set_cv),
                "self_evict_rate": float(self_rate),
                "young_evict_rate": float(young_rate),
                "signed_setcov": float(signed_scores.get("setcov", 0.0)),
                "signed_footprint": float(signed_scores.get("footprint", 0.0)),
                "signed_overfill": float(signed_scores.get("overfill", 0.0)),
                "signed_setcv": float(signed_scores.get("setcv", 0.0)),
                "signed_miss_dist": float(signed_scores.get("miss_dist", 0.0)),
                "score_calibration": str(signed_scores.get("score_calibration", "")),
                "score_window_max_footprint": float(signed_scores.get("window_max_observable_footprint", np.nan)),
                "score_balanced_overfill_limit": float(signed_scores.get("window_balanced_overfill_limit", np.nan)),
                "score_balanced_setcv_limit": float(signed_scores.get("window_balanced_setcv_limit", np.nan)),
                "pred_signed_score": float(pred_signed),
                "pred_family": pred_family,
                "gt_capacity_misses": cap,
                "gt_conflict_misses": conf,
                "gt_compulsory_misses": comp,
                "gt_unknown_misses": unk,
                "gt_signed": float(gt_signed),
                "gt_family": gt_family,
                "prediction_matches_gt_family": int(pred_family == gt_family) if gt_family != "unknown" else np.nan,
            })
        elif reset:
            self.counter_rows_capped = True

        self.window_signal_count += 1
        self.window_signal_event_count += events
        for key, value in [
            ("set_coverage", setcov),
            ("footprint_ratio", footprint),
            ("overfill", overfill),
            ("set_cv", set_cv),
            ("self_evict_rate", self_rate),
            ("young_evict_rate", young_rate),
        ]:
            self._observe_diagnostic_window_value(key, value)

        if reset:
            self._diag_window_events = 0
            self._diag_window_set_counts = Counter()
            self._diag_window_cache_lines = set()
            self._diag_window_lines_by_set = [set() for _ in range(self.cache_sets)]
            self._diag_window_recent_access = {}
            self._diag_window_total_evicts = 0
            self._diag_window_self_evicts = 0
            self._diag_window_young_evicts = 0
            self._diag_window_miss_type_counts = Counter()
            self._diag_window_hits_since_last = 0
            self._diag_window_start_miss = self.total_misses

    def _update_scope_diagnostic_window(
        self,
        store: Dict[Any, Dict[str, Any]],
        scope_key: Any,
        set_id: int,
        cache_line: Optional[int],
    ) -> None:
        if scope_key is None or scope_key == "":
            return
        bucket = store.get(scope_key)
        if bucket is None:
            bucket = {
                "events": 0,
                "set_counts": Counter(),
                "cache_lines": set(),
                "lines_by_set": defaultdict(set),
            }
            store[scope_key] = bucket
        bucket["events"] += 1
        try:
            set_id_int = int(set_id)
        except Exception:
            set_id_int = -1
        if 0 <= set_id_int < self.cache_sets:
            bucket["set_counts"][set_id_int] += 1
        if cache_line is not None:
            cache_line_int = int(cache_line)
            bucket["cache_lines"].add(cache_line_int)
            if 0 <= set_id_int < self.cache_sets:
                bucket["lines_by_set"][set_id_int].add(cache_line_int)

    def _observe_scope_window_value(
        self,
        sums: Counter,
        sumsq: Counter,
        maxes: Counter,
        scope_key: Any,
        metric: str,
        value: float,
    ) -> None:
        try:
            value = float(value)
        except Exception:
            value = 0.0
        if not np.isfinite(value):
            value = 0.0
        key = (scope_key, metric)
        sums[key] += value
        sumsq[key] += value * value
        maxes[key] = max(float(maxes.get(key, value)), value)

    def _record_scope_diagnostic_windows(
        self,
        store: Dict[Any, Dict[str, Any]],
        count_counter: Counter,
        event_counter: Counter,
        sums: Counter,
        sumsq: Counter,
        maxes: Counter,
        joint_lines_by_set: Optional[List[Set[int]]] = None,
        record_joint_pressure: bool = False,
        reset: bool = True,
    ) -> None:
        """Summarize per-line/per-object windows without retaining raw rows.

        For object scopes, ``joint_lines_by_set`` supplies the complete counter's
        cache-line occupancy. This attributes distributed inter-object pressure
        without retaining raw events or using Cachegrind ground truth.
        """
        cache_capacity = max(1, int(self.cache_sets * self.cache_ways))
        global_unique_lines_by_set = np.zeros(self.cache_sets, dtype=float)
        if record_joint_pressure and joint_lines_by_set is not None:
            for set_id in range(min(self.cache_sets, len(joint_lines_by_set))):
                global_unique_lines_by_set[set_id] = float(len(joint_lines_by_set[set_id]))
        global_overfull_mask = global_unique_lines_by_set > float(self.cache_ways)

        for scope_key, bucket in list(store.items()):
            events = int(bucket.get("events", 0) or 0)
            if events <= 0:
                continue
            set_counts = bucket.get("set_counts", Counter())
            counts_full = self._counts_full_from_counter(set_counts)
            mean_count = float(np.mean(counts_full)) if self.cache_sets > 0 else 0.0
            setcov = safe_div(int(np.count_nonzero(counts_full)), self.cache_sets)
            overfill = set_concentration_overfill(counts_full) if events else 1.0
            set_cv = safe_div(float(np.std(counts_full)), mean_count) if mean_count > 0 else 0.0
            footprint = safe_div(len(bucket.get("cache_lines", set())), cache_capacity)
            lines_by_set = bucket.get("lines_by_set", {})
            unique_lines_by_set = np.zeros(self.cache_sets, dtype=float)
            try:
                for set_id, lines in lines_by_set.items():
                    sid = int(set_id)
                    if 0 <= sid < self.cache_sets:
                        unique_lines_by_set[sid] = float(len(lines))
            except Exception:
                unique_lines_by_set = np.zeros(self.cache_sets, dtype=float)
            unique_total = float(unique_lines_by_set.sum())
            if unique_total > 0:
                assoc_pressure = float(np.percentile(unique_lines_by_set, 95)) / float(self.cache_ways)
                assoc_overfull_set_ratio = float(np.mean(unique_lines_by_set > float(self.cache_ways)))
                assoc_excess_line_ratio = float(np.maximum(unique_lines_by_set - float(self.cache_ways), 0.0).sum() / unique_total)
            else:
                assoc_pressure = 0.0
                assoc_overfull_set_ratio = 0.0
                assoc_excess_line_ratio = 0.0

            joint_assoc_pressure = 0.0
            joint_overfull_active_set_ratio = 0.0
            joint_lines_in_overfull_ratio = 0.0
            joint_excess_pressure_ratio = 0.0
            if record_joint_pressure and joint_lines_by_set is not None and unique_total > 0:
                active_mask = unique_lines_by_set > 0.0
                active_global_counts = global_unique_lines_by_set[active_mask]
                active_set_count = int(np.count_nonzero(active_mask))
                if active_set_count > 0 and active_global_counts.size > 0:
                    joint_assoc_pressure = float(np.percentile(active_global_counts, 95)) / float(self.cache_ways)
                    joint_overfull_active_set_ratio = float(
                        np.count_nonzero(global_overfull_mask & active_mask) / float(active_set_count)
                    )
                    joint_lines_in_overfull_ratio = float(
                        unique_lines_by_set[global_overfull_mask].sum() / unique_total
                    )
                    active_global_total = float(active_global_counts.sum())
                    if active_global_total > 0:
                        joint_excess_pressure_ratio = float(
                            np.maximum(active_global_counts - float(self.cache_ways), 0.0).sum() /
                            active_global_total
                        )

            count_counter[scope_key] += 1
            event_counter[scope_key] += events
            for metric, value in [
                ("set_coverage", setcov),
                ("footprint_ratio", footprint),
                ("overfill", overfill),
                ("set_cv", set_cv),
                ("assoc_pressure", assoc_pressure),
                ("assoc_overfull_set_ratio", assoc_overfull_set_ratio),
                ("assoc_excess_line_ratio", assoc_excess_line_ratio),
                ("joint_assoc_pressure", joint_assoc_pressure),
                ("joint_overfull_active_set_ratio", joint_overfull_active_set_ratio),
                ("joint_lines_in_overfull_ratio", joint_lines_in_overfull_ratio),
                ("joint_excess_pressure_ratio", joint_excess_pressure_ratio),
            ]:
                self._observe_scope_window_value(sums, sumsq, maxes, scope_key, metric, value)

        if reset:
            store.clear()

    def _scope_window_signal_stats(
        self,
        scope_key: Any,
        store: Dict[Any, Dict[str, Any]],
        count_counter: Counter,
        event_counter: Counter,
        sums: Counter,
        sumsq: Counter,
        maxes: Counter,
        joint_lines_by_set: Optional[List[Set[int]]] = None,
        record_joint_pressure: bool = False,
    ) -> Dict[str, float]:
        """Return window diagnostics for a line/object, including the open window."""
        saved = (
            Counter(count_counter),
            Counter(event_counter),
            Counter(sums),
            Counter(sumsq),
            Counter(maxes),
        )
        if store:
            self._record_scope_diagnostic_windows(
                store,
                count_counter,
                event_counter,
                sums,
                sumsq,
                maxes,
                joint_lines_by_set=joint_lines_by_set,
                record_joint_pressure=record_joint_pressure,
                reset=False,
            )

        count = max(0, int(count_counter.get(scope_key, 0) or 0))

        def mean(metric: str, default: float = 0.0) -> float:
            return safe_div(float(sums.get((scope_key, metric), 0.0)), count) if count else default

        def std(metric: str) -> float:
            if count <= 0:
                return 0.0
            m = mean(metric)
            var = max(0.0, safe_div(float(sumsq.get((scope_key, metric), 0.0)), count) - m * m)
            return math.sqrt(var)

        def p95(metric: str, default: float = 0.0) -> float:
            if count <= 0:
                return default
            estimate = mean(metric, default) + 1.645 * std(metric)
            return float(min(float(maxes.get((scope_key, metric), estimate)), estimate))

        out = {
            "window_count": count,
            "window_event_count": int(event_counter.get(scope_key, 0) or 0),
            "window_avg_set_coverage": mean("set_coverage", 0.0),
            "window_avg_footprint_ratio": mean("footprint_ratio", 0.0),
            "window_p95_footprint_ratio": p95("footprint_ratio", 0.0),
            "window_max_footprint_ratio": float(maxes.get((scope_key, "footprint_ratio"), 0.0)),
            "window_avg_overfill": mean("overfill", 1.0),
            "window_p95_overfill": p95("overfill", 1.0),
            "window_max_overfill": float(maxes.get((scope_key, "overfill"), 1.0)),
            "window_avg_set_cv": mean("set_cv", 0.0),
            "window_p95_set_cv": p95("set_cv", 0.0),
            "window_max_set_cv": float(maxes.get((scope_key, "set_cv"), 0.0)),
            "window_avg_assoc_pressure": mean("assoc_pressure", 0.0),
            "window_p95_assoc_pressure": p95("assoc_pressure", 0.0),
            "window_max_assoc_pressure": float(maxes.get((scope_key, "assoc_pressure"), 0.0)),
            "window_avg_assoc_overfull_set_ratio": mean("assoc_overfull_set_ratio", 0.0),
            "window_p95_assoc_overfull_set_ratio": p95("assoc_overfull_set_ratio", 0.0),
            "window_avg_assoc_excess_line_ratio": mean("assoc_excess_line_ratio", 0.0),
            "window_p95_assoc_excess_line_ratio": p95("assoc_excess_line_ratio", 0.0),
            "window_avg_joint_assoc_pressure": mean("joint_assoc_pressure", 0.0),
            "window_p95_joint_assoc_pressure": p95("joint_assoc_pressure", 0.0),
            "window_max_joint_assoc_pressure": float(maxes.get((scope_key, "joint_assoc_pressure"), 0.0)),
            "window_avg_joint_overfull_active_set_ratio": mean("joint_overfull_active_set_ratio", 0.0),
            "window_p95_joint_overfull_active_set_ratio": p95("joint_overfull_active_set_ratio", 0.0),
            "window_avg_joint_lines_in_overfull_ratio": mean("joint_lines_in_overfull_ratio", 0.0),
            "window_p95_joint_lines_in_overfull_ratio": p95("joint_lines_in_overfull_ratio", 0.0),
            "window_avg_joint_excess_pressure_ratio": mean("joint_excess_pressure_ratio", 0.0),
            "window_p95_joint_excess_pressure_ratio": p95("joint_excess_pressure_ratio", 0.0),
        }

        count_counter.clear()
        count_counter.update(saved[0])
        event_counter.clear()
        event_counter.update(saved[1])
        sums.clear()
        sums.update(saved[2])
        sumsq.clear()
        sumsq.update(saved[3])
        maxes.clear()
        maxes.update(saved[4])
        return out

    def _window_signal_stats_from_stream(self) -> Dict[str, float]:
        """Return bounded program-level window diagnostics.

        p95 is estimated as mean + 1.645*std and clipped by the observed max, so
        the reducer does not need to retain one row per window during very large
        runs.
        """
        saved = (
            self.window_signal_count,
            self.window_signal_event_count,
            Counter(self.window_signal_sums),
            Counter(self.window_signal_sumsq),
            dict(self.window_signal_max),
        )
        if self._diag_window_events > 0:
            self._record_diagnostic_window(reset=False)

        count = max(0, int(self.window_signal_count))

        def mean(key: str, default: float = 0.0) -> float:
            return safe_div(float(self.window_signal_sums.get(key, 0.0)), count) if count else default

        def std(key: str) -> float:
            if count <= 1:
                return 0.0
            m = mean(key)
            var = max(0.0, safe_div(float(self.window_signal_sumsq.get(key, 0.0)), count) - m * m)
            return float(math.sqrt(var))

        def p95_est(key: str, default: float = 0.0) -> float:
            if count <= 0:
                return default
            estimate = mean(key) + 1.645 * std(key)
            return float(min(float(self.window_signal_max.get(key, estimate)), estimate))

        stats = {
            "window_signal_count": count,
            "window_signal_event_count": int(self.window_signal_event_count),
            "window_avg_set_coverage": mean("set_coverage", 0.0),
            "window_avg_footprint_ratio": mean("footprint_ratio", 0.0),
            "window_p95_footprint_ratio": p95_est("footprint_ratio", mean("footprint_ratio", 0.0)),
            "window_max_footprint_ratio": float(self.window_signal_max.get("footprint_ratio", 0.0)),
            "window_avg_overfill": mean("overfill", 1.0),
            "window_p95_overfill": p95_est("overfill", mean("overfill", 1.0)),
            "window_max_overfill": float(self.window_signal_max.get("overfill", 1.0)),
            "window_avg_set_cv": mean("set_cv", 0.0),
            "window_p95_set_cv": p95_est("set_cv", mean("set_cv", 0.0)),
            "window_max_set_cv": float(self.window_signal_max.get("set_cv", 0.0)),
            "window_avg_self_evict_rate": mean("self_evict_rate", 0.0),
            "window_avg_young_evict_rate": mean("young_evict_rate", 0.0),
        }

        (
            self.window_signal_count,
            self.window_signal_event_count,
            self.window_signal_sums,
            self.window_signal_sumsq,
            self.window_signal_max,
        ) = saved
        return stats

    def _global_scope_window_fallback_metrics(self) -> Dict[str, float]:
        """Return full-program counters in the per-scope metric schema.

        This is used only when an object's exact counter coverage is too small
        to support a defensible object-only diagnosis. The fallback remains
        trace-only and bounded; GT is not consulted.
        """
        window = self._window_signal_stats_from_stream()
        assoc = self._assoc_metrics_from_stream()
        count = int(window.get("window_signal_count", 0) or 0)
        events = int(window.get("window_signal_event_count", 0) or 0)
        assoc_avg = float(assoc.get("assoc_pressure_avg", 0.0) or 0.0)
        assoc_p95 = float(assoc.get("assoc_pressure_p95", 0.0) or 0.0)
        assoc_max = float(assoc.get("assoc_pressure_max", 0.0) or 0.0)
        overfull = float(assoc.get("assoc_overfull_set_ratio_avg", 0.0) or 0.0)
        excess = float(assoc.get("assoc_excess_line_ratio_avg", 0.0) or 0.0)
        return {
            "window_estimation_basis": "global_joint_counters_low_object_coverage",
            "window_count": count,
            "window_event_count": events,
            "window_avg_set_coverage": float(window.get("window_avg_set_coverage", 0.0) or 0.0),
            "window_avg_footprint_ratio": float(window.get("window_avg_footprint_ratio", 0.0) or 0.0),
            "window_p95_footprint_ratio": float(window.get("window_p95_footprint_ratio", 0.0) or 0.0),
            "window_max_footprint_ratio": float(window.get("window_max_footprint_ratio", 0.0) or 0.0),
            "window_avg_overfill": float(window.get("window_avg_overfill", 1.0) or 1.0),
            "window_p95_overfill": float(window.get("window_p95_overfill", 1.0) or 1.0),
            "window_max_overfill": float(window.get("window_max_overfill", 1.0) or 1.0),
            "window_avg_set_cv": float(window.get("window_avg_set_cv", 0.0) or 0.0),
            "window_p95_set_cv": float(window.get("window_p95_set_cv", 0.0) or 0.0),
            "window_max_set_cv": float(window.get("window_max_set_cv", 0.0) or 0.0),
            "window_avg_assoc_pressure": assoc_avg,
            "window_p95_assoc_pressure": assoc_p95,
            "window_max_assoc_pressure": assoc_max,
            "window_avg_assoc_overfull_set_ratio": overfull,
            "window_p95_assoc_overfull_set_ratio": overfull,
            "window_avg_assoc_excess_line_ratio": excess,
            "window_p95_assoc_excess_line_ratio": excess,
            "window_avg_joint_assoc_pressure": assoc_avg,
            "window_p95_joint_assoc_pressure": assoc_p95,
            "window_max_joint_assoc_pressure": assoc_max,
            "window_avg_joint_overfull_active_set_ratio": overfull,
            "window_p95_joint_overfull_active_set_ratio": overfull,
            "window_avg_joint_lines_in_overfull_ratio": overfull,
            "window_p95_joint_lines_in_overfull_ratio": overfull,
            "window_avg_joint_excess_pressure_ratio": excess,
            "window_p95_joint_excess_pressure_ratio": excess,
        }

    def _assoc_metrics_from_stream(self) -> Dict[str, float]:
        pressure_vals = list(self.assoc_pressure_values)
        max_vals = list(self.assoc_max_pressure_values)
        overfull_vals = list(self.assoc_overfull_set_ratios)
        excess_vals = list(self.assoc_excess_line_ratios)
        footprint_vals = list(self.assoc_window_footprints)
        overfull_windows = int(self.assoc_overfull_windows)

        if self._assoc_window_events > 0:
            unique_counts = np.asarray([len(v) for v in self._assoc_window_lines_by_set], dtype=float)
            unique_total = float(unique_counts.sum())
            if unique_total > 0:
                partial_p95 = float(np.percentile(unique_counts, 95)) / float(self.cache_ways)
                partial_overfull = float(np.mean(unique_counts > float(self.cache_ways)))
                pressure_vals.append(partial_p95)
                max_vals.append(float(np.max(unique_counts)) / float(self.cache_ways))
                overfull_vals.append(partial_overfull)
                excess_vals.append(float(np.maximum(unique_counts - float(self.cache_ways), 0.0).sum() / unique_total))
                footprint_vals.append(float(unique_total / float(self.cache_sets * self.cache_ways)))
                if partial_p95 > 1.0 or partial_overfull > 0.25:
                    overfull_windows += 1

        if not pressure_vals:
            return _empty_assoc_pressure_metrics(self.assoc_window_size)

        return {
            "assoc_window_size": int(self.assoc_window_size),
            "assoc_pressure_avg": float(np.mean(pressure_vals)),
            "assoc_pressure_p95": float(np.percentile(pressure_vals, 95)),
            "assoc_pressure_max": float(np.max(max_vals)) if max_vals else 0.0,
            "assoc_max_pressure_avg": float(np.mean(max_vals)) if max_vals else 0.0,
            "assoc_overfull_set_ratio_avg": float(np.mean(overfull_vals)) if overfull_vals else 0.0,
            "assoc_overfull_window_ratio": float(overfull_windows / float(len(pressure_vals))),
            "assoc_excess_line_ratio_avg": float(np.mean(excess_vals)) if excess_vals else 0.0,
            "window_footprint_avg": float(np.mean(footprint_vals)) if footprint_vals else 0.0,
            "window_footprint_p95": float(np.percentile(footprint_vals, 95)) if footprint_vals else 0.0,
        }

    def _build_object_intervals(self, data_regions: Dict[str, List[Dict[str, Any]]]) -> None:
        intervals: List[Tuple[int, int, str, str, Any]] = []
        for name, regions in data_regions.items():
            for region in regions:
                start = int(region.get("start", region.get("base", 0)) or 0)
                end = int(region.get("end", start + int(region.get("size", 0) or 0)) or 0)
                if end <= start:
                    continue
                intervals.append((start, end, str(name), str(region.get("kind", "region")), region.get("index", "")))
        # If ranges overlap, prefer the narrower/specific range.  Sorting by
        # negative span makes a same-start narrow region appear later, which is
        # what bisect finds first.
        intervals.sort(key=lambda r: (r[0], -(r[1] - r[0]), r[2], r[3], str(r[4])))
        self.intervals = intervals
        self.interval_starts = [r[0] for r in intervals]

    def set_data_regions(self, data_regions: Optional[Dict[str, List[Dict[str, Any]]]]) -> None:
        """Install data-object ranges and relabel the bounded sample.

        Online FIFO runs may discover the benchmark-emitted map after the first
        trace records have already arrived.  Stream counters continue from the
        point where each map update becomes available, while address-line
        counters allow earlier records to be remapped when a partial map later
        becomes complete.
        """
        previous_intervals = tuple(self.intervals)
        self._build_object_intervals(data_regions or {})
        rebuild_signature = (
            tuple(self.intervals),
            len(self.addr_line_counts),
            len(self.addr_replacement_counts),
            int(self.total_misses),
        )
        map_changed = tuple(self.intervals) != previous_intervals
        map_arrived_after_stream_start = (
            not previous_intervals or self.object_map_activation_miss_index > 0
        )
        if (
            self.intervals
            and self.addr_line_counts
            and rebuild_signature != self._object_rebuild_signature
            and (map_changed or map_arrived_after_stream_start)
        ):
            self._rebuild_object_counters_from_address_lines()
            self.object_counters_rebuilt_from_premap = True
        if self.intervals:
            if not self.object_map_active:
                self.object_map_activation_miss_index = int(self.total_misses)
            self.object_map_active = True
            if tuple(self.intervals) != previous_intervals:
                self.object_map_update_count += 1
            self.object_map_region_count = len(self.intervals)
        if not self.sample_records:
            samples = []
        else:
            samples = self.sample_records
        for rec in samples:
            try:
                miss_addr = int(rec.get("miss_addr", rec.get("addr", -1)) or -1)
            except Exception:
                miss_addr = -1
            try:
                evicted_addr = int(rec.get("evicted_addr", -1) if rec.get("evicted_addr", None) is not None else -1)
            except Exception:
                evicted_addr = -1
            obj, kind, region_idx, obj_offset = self.lookup_object(miss_addr)
            ev_obj, ev_kind, ev_region_idx, ev_obj_offset = self.lookup_object(evicted_addr)
            rec["data_object"] = obj
            rec["data_region_kind"] = kind
            rec["data_region_index"] = region_idx
            rec["data_object_offset"] = obj_offset
            rec["evicted_data_object"] = ev_obj
            rec["evicted_data_region_kind"] = ev_kind
            rec["evicted_data_region_index"] = ev_region_idx
            rec["evicted_data_object_offset"] = ev_obj_offset
        self._sample_object_reuse_cache_signature = None
        for rec in self.replacement_sample_records:
            try:
                miss_addr = int(rec.get("miss_addr", -1) or -1)
            except Exception:
                miss_addr = -1
            try:
                evicted_addr = int(rec.get("evicted_addr", -1) or -1)
            except Exception:
                evicted_addr = -1
            obj, _kind, _region_idx, _obj_offset = self.lookup_object(miss_addr)
            ev_obj, _ev_kind, _ev_region_idx, _ev_obj_offset = self.lookup_object(evicted_addr)
            if obj:
                rec["source_object"] = obj
            if ev_obj:
                rec["evicted_object"] = ev_obj

    def lookup_object(self, addr: int) -> Tuple[str, str, Any, int]:
        if not self.intervals or addr < 0:
            return "", "", "", -1
        pos = bisect_right(self.interval_starts, int(addr))
        best = None
        scans = 0
        for j in range(pos - 1, -1, -1):
            start, end, name, kind, index = self.intervals[j]
            if start > addr:
                continue
            if start <= addr < end:
                span = end - start
                if best is None or span < best[0]:
                    best = (span, start, name, kind, index)
            scans += 1
            if scans >= 128:
                break
        if best is None:
            return "", "", "", -1
        _span, start, name, kind, index = best
        return name, kind, index, int(addr - start)

    def _remember_replacement_sample(self, rec: Dict[str, Any], src_obj: str, evicted_obj: str, counter_number: int) -> None:
        if self.max_replacement_samples <= 0:
            return
        sample = {
            "counter_number": int(counter_number),
            "miss_index": int(rec.get("miss_index", -1) or -1),
            "seq": int(rec.get("seq", -1) or -1),
            "line_num": int(rec.get("line_num", 0) or 0),
            "set": int(rec.get("set", -1) or -1),
            "way": int(rec.get("way", -1) or -1),
            "source_object": src_obj,
            "evicted_object": evicted_obj,
            "miss_addr": int(rec.get("miss_addr", rec.get("addr", -1)) or -1),
            "evicted_addr": int(rec.get("evicted_addr", -1) if rec.get("evicted_addr", None) is not None else -1),
            "miss_cache_line": int(rec.get("cache_line", -1) if rec.get("cache_line", None) is not None else -1),
            "evicted_cache_line_from_addr": int(rec.get("evicted_id", -1) if rec.get("evicted_id", None) is not None else -1),
            "miss_type": str(rec.get("miss_type", "unknown") or "unknown").lower(),
        }
        if len(self.replacement_sample_records) < self.max_replacement_samples:
            self.replacement_sample_records.append(sample)
            return
        if self.sample_update_interval > 1 and (self.total_misses % self.sample_update_interval) != 0:
            return
        sample_population = max(1, self.total_misses // max(1, self.sample_update_interval))
        replace_idx = random.randrange(sample_population)
        if replace_idx < self.max_replacement_samples:
            self.replacement_sample_records[replace_idx] = sample

    def process_line(self, line: str) -> bool:
        self.total_lines_seen += 1
        rec = parse_trace_line(line)
        if rec is None:
            return False
        self.process_record(rec)
        return True

    def _remember_counter_sample(self, rec: Dict[str, Any]) -> None:
        """Keep a bounded reservoir from the already sparse C-side samples."""
        if self.max_sample_events <= 0:
            return
        self.counter_sample_records_seen += 1
        if len(self.sample_records) < self.max_sample_events:
            self.sample_records.append(rec)
            self._sample_object_reuse_cache_signature = None
            return
        replace_idx = random.randrange(max(1, self.counter_sample_records_seen))
        if replace_idx < self.max_sample_events:
            self.sample_records[replace_idx] = rec
            self._sample_object_reuse_cache_signature = None

    def process_counter_record(self, rec: Dict[str, Any]) -> None:
        """Merge one C-side counter period without replaying its miss events.

        Program-level set, footprint, hit-gap, reuse, stride, and optional GT
        statistics are exact for the period. Source-line counts use the fixed
        C line table. Data-object and replacement totals are estimated from the
        four stratified addresses retained in each period.
        """
        events = max(0, int(rec.get("misses", 0) or 0))
        if events <= 0:
            return

        self.counter_summary_mode = True
        self.counter_summary_records += 1
        self.total_lines_seen += 1
        counter_size = max(1, int(rec.get("binary_counter_size", self.assoc_window_size) or self.assoc_window_size))
        self.assoc_window_size = counter_size
        counter_number = int(rec.get("counter_number", self.counter_summary_records - 1) or 0)
        miss_start = int(rec.get("miss_start", self.total_misses) or 0)
        seq_start = int(rec.get("seq_start", miss_start) or miss_start)
        seq_end = int(rec.get("seq_end", seq_start) or seq_start)
        phase = self._phase_id_from_seq((seq_start + seq_end) // 2)
        hits = max(0, int(rec.get("hits_since_last", 0) or 0))

        raw_counts = list(rec.get("set_counts", ()))
        raw_unique = list(rec.get("unique_lines_per_set", ()))
        counts_full = np.zeros(self.cache_sets, dtype=float)
        unique_full = np.zeros(self.cache_sets, dtype=float)
        for set_id in range(self.cache_sets):
            if set_id < len(raw_counts):
                counts_full[set_id] = max(0, int(raw_counts[set_id]))
            if set_id < len(raw_unique):
                unique_full[set_id] = max(0, int(raw_unique[set_id]))

        unique_lines = max(0, int(rec.get("unique_lines", int(unique_full.sum())) or 0))
        self.counter_unique_lines_sum += unique_lines
        self.counter_unique_lines_max = max(self.counter_unique_lines_max, unique_lines)
        self.total_misses += events
        self.total_hits_since_last += hits
        self.hit_gap_records += events

        for set_id, count in enumerate(counts_full):
            count_int = int(count)
            if count_int <= 0:
                continue
            self.set_counts[set_id] += count_int
            self.set_phase_counts[(set_id, phase)] += count_int
        self.phase_counts[phase] += events
        self.phase_seq_min[phase] = min(seq_start, self.phase_seq_min.get(phase, seq_start))
        self.phase_seq_max[phase] = max(seq_end, self.phase_seq_max.get(phase, seq_end))

        line_counts = rec.get("line_counts", {}) or {}
        for line_num, count in line_counts.items():
            line_num = int(line_num)
            count = max(0, int(count))
            if line_num <= 0 or count <= 0:
                continue
            self.line_counts[line_num] += count
            self.line_phase_counts[(line_num, phase)] += count
        self.counter_line_overflow_misses += max(
            0, int(rec.get("line_overflow_misses", 0) or 0)
        )

        gt_counts = rec.get("gt_counts", {}) or {}
        if self.collect_ground_truth:
            for miss_type in ("capacity", "conflict", "compulsory", "unknown"):
                self.miss_type_counts[miss_type] += max(
                    0, int(gt_counts.get(miss_type, 0) or 0)
                )

        reuse_events = max(0, int(rec.get("reuse_events", 0) or 0))
        long_reuse_events = max(0, int(rec.get("long_reuse_events", 0) or 0))
        exec_reuse_events = max(0, int(rec.get("exec_reuse_events", 0) or 0))
        long_exec_events = max(0, int(rec.get("long_exec_reuse_events", 0) or 0))
        self.cache_line_reuse_count += reuse_events
        self.cache_line_reuse_long_count += long_reuse_events
        self.cache_line_reuse_distance_sum += max(0, int(rec.get("reuse_miss_sum", 0) or 0))
        self.cache_line_exec_reuse_count += exec_reuse_events
        self.cache_line_exec_reuse_long_count += long_exec_events
        self.cache_line_exec_reuse_sum += max(0, int(rec.get("reuse_seq_sum", 0) or 0))

        stride_count = max(0, int(rec.get("stride_count", 0) or 0))
        dominant_stride = abs(int(rec.get("dominant_stride_bytes", 0) or 0))
        dominant_stride_count = max(0, int(rec.get("dominant_stride_count", 0) or 0))
        self.counter_stride_count += stride_count
        self.counter_small_stride_count += max(0, int(rec.get("small_stride_count", 0) or 0))
        self.counter_large_stride_count += max(0, int(rec.get("large_stride_count", 0) or 0))
        if dominant_stride > 0 and dominant_stride_count > 0:
            self._increment_stride_counter(
                self.stride_counts,
                dominant_stride,
                amount=dominant_stride_count,
            )

        total_evicts = max(0, int(rec.get("total_evicts", 0) or 0))
        self_evicts = max(0, int(rec.get("self_evicts", 0) or 0))
        young_evicts = max(0, int(rec.get("young_evicts", 0) or 0))
        setcov = safe_div(int(np.count_nonzero(counts_full)), self.cache_sets)
        footprint = safe_div(unique_lines, self.cache_sets * self.cache_ways)
        overfill = set_concentration_overfill(counts_full) if events else 1.0
        mean_count = float(np.mean(counts_full)) if self.cache_sets else 0.0
        set_cv = safe_div(float(np.std(counts_full)), mean_count) if mean_count > 0 else 0.0
        self_rate = safe_div(self_evicts, total_evicts)
        young_rate = safe_div(young_evicts, total_evicts)
        miss_dist_pct = (
            100.0 * safe_div(long_reuse_events, reuse_events)
            if reuse_events > 0 else 80.0
        )
        pred_signed, signed_scores = compute_combined_score(
            setcov,
            footprint,
            overfill,
            set_cv,
            miss_dist_pct,
            self_rate,
            young_rate,
            counter_size,
            self.cache_ways,
            cache_sets=self.cache_sets,
            window_event_count=events,
            score_mode="counter",
        )

        unique_total = float(unique_full.sum())
        if unique_total > 0:
            assoc_pressure = float(np.percentile(unique_full, 95)) / float(self.cache_ways)
            assoc_max = float(np.max(unique_full)) / float(self.cache_ways)
            assoc_overfull = float(np.mean(unique_full > float(self.cache_ways)))
            assoc_excess = float(
                np.maximum(unique_full - float(self.cache_ways), 0.0).sum() /
                unique_total
            )
        else:
            assoc_pressure = assoc_max = assoc_overfull = assoc_excess = 0.0
        self.assoc_pressure_values.append(assoc_pressure)
        self.assoc_max_pressure_values.append(assoc_max)
        self.assoc_overfull_set_ratios.append(assoc_overfull)
        self.assoc_excess_line_ratios.append(assoc_excess)
        self.assoc_window_footprints.append(footprint)
        if assoc_pressure > 1.0 or assoc_overfull > 0.25:
            self.assoc_overfull_windows += 1

        self.window_signal_count += 1
        self.window_signal_event_count += events
        for key, value in [
            ("set_coverage", setcov),
            ("footprint_ratio", footprint),
            ("overfill", overfill),
            ("set_cv", set_cv),
            ("self_evict_rate", self_rate),
            ("young_evict_rate", young_rate),
        ]:
            self._observe_diagnostic_window_value(key, value)

        cap = int(gt_counts.get("capacity", 0) or 0) if self.collect_ground_truth else 0
        conf = int(gt_counts.get("conflict", 0) or 0) if self.collect_ground_truth else 0
        comp = int(gt_counts.get("compulsory", 0) or 0) if self.collect_ground_truth else 0
        unk = int(gt_counts.get("unknown", 0) or 0) if self.collect_ground_truth else 0
        cap_conf = cap + conf
        gt_signed = safe_div(cap - conf, cap_conf)
        gt_family = self._family_from_signed(gt_signed, known=cap_conf > 0)
        pred_family = self._family_from_signed(pred_signed, known=True)
        if self.max_counter_rows <= 0 or len(self.counter_summary_rows) < self.max_counter_rows:
            self.counter_summary_rows.append({
                "counter_number": counter_number,
                "counter_size": counter_size,
                "miss_start": miss_start,
                "miss_end": miss_start + events - 1,
                "seq_start": seq_start,
                "seq_end": seq_end,
                "misses": events,
                "estimated_hits_since_last": hits,
                "estimated_accesses": events + hits,
                "miss_density": safe_div(events, events + hits),
                "unique_sets": int(np.count_nonzero(counts_full)),
                "set_coverage": float(setcov),
                "footprint_ratio": float(footprint),
                "overfill": float(overfill),
                "set_cv": float(set_cv),
                "assoc_pressure": float(assoc_pressure),
                "assoc_overfull_set_ratio": float(assoc_overfull),
                "assoc_excess_line_ratio": float(assoc_excess),
                "self_evict_rate": float(self_rate),
                "young_evict_rate": float(young_rate),
                "long_reuse_ratio": safe_div(long_reuse_events, reuse_events),
                "long_exec_reuse_ratio": safe_div(long_exec_events, exec_reuse_events),
                "dominant_stride_bytes": dominant_stride,
                "dominant_stride_ratio": safe_div(dominant_stride_count, stride_count),
                "signed_setcov": float(signed_scores.get("setcov", 0.0)),
                "signed_footprint": float(signed_scores.get("footprint", 0.0)),
                "signed_overfill": float(signed_scores.get("overfill", 0.0)),
                "signed_setcv": float(signed_scores.get("setcv", 0.0)),
                "signed_miss_dist": float(signed_scores.get("miss_dist", 0.0)),
                "score_calibration": str(signed_scores.get("score_calibration", "")),
                "score_window_max_footprint": float(signed_scores.get("window_max_observable_footprint", np.nan)),
                "score_balanced_overfill_limit": float(signed_scores.get("window_balanced_overfill_limit", np.nan)),
                "score_balanced_setcv_limit": float(signed_scores.get("window_balanced_setcv_limit", np.nan)),
                "pred_signed_score": float(pred_signed),
                "pred_family": pred_family,
                "gt_capacity_misses": cap,
                "gt_conflict_misses": conf,
                "gt_compulsory_misses": comp,
                "gt_unknown_misses": unk,
                "gt_signed": float(gt_signed),
                "gt_family": gt_family,
                "prediction_matches_gt_family": int(pred_family == gt_family) if gt_family != "unknown" else np.nan,
                "line_slot_count": int(rec.get("line_slot_count", len(line_counts)) or 0),
                "line_overflow_misses": int(rec.get("line_overflow_misses", 0) or 0),
                "sample_count": int(rec.get("sample_count", 0) or 0),
                "record_source": "cachegrind_counter",
            })
        else:
            self.counter_rows_capped = True

        samples = list(rec.get("samples", []) or [])
        sample_weight = safe_div(events, len(samples)) if samples else 0.0
        self.counter_sample_weight_total += sample_weight * len(samples)
        for sample_idx, sample in enumerate(samples):
            sample = dict(sample)
            sample["miss_index"] = int(
                miss_start + (sample_idx * counter_size) // max(1, len(samples))
            )
            sample["counter_number"] = counter_number
            sample["phase_id"] = self._phase_id_from_seq(int(sample.get("seq", seq_start) or seq_start))
            sample["sample_weight"] = float(sample_weight)
            miss_addr = int(sample.get("miss_addr", sample.get("addr", -1)) or -1)
            evicted_addr = int(sample.get("evicted_addr", -1) or -1)
            cache_line = miss_addr // CACHE_LINE_SIZE if miss_addr >= 0 else -1
            evicted_line = evicted_addr // CACHE_LINE_SIZE if evicted_addr > 0 else -1
            sample["cache_line"] = cache_line
            sample["miss_id"] = cache_line
            sample["evicted_id"] = evicted_line
            obj, kind, region_idx, obj_offset = self.lookup_object(miss_addr)
            ev_obj, ev_kind, ev_region_idx, ev_obj_offset = self.lookup_object(evicted_addr)
            obj_key = obj or "unknown"
            ev_obj_key = ev_obj or "unknown"
            sample.update({
                "data_object": obj,
                "data_region_kind": kind,
                "data_region_index": region_idx,
                "data_object_offset": obj_offset,
                "evicted_data_object": ev_obj,
                "evicted_data_region_kind": ev_kind,
                "evicted_data_region_index": ev_region_idx,
                "evicted_data_object_offset": ev_obj_offset,
            })
            line_num = int(sample.get("line_num", 0) or 0)
            set_id = int(sample.get("set", -1) if sample.get("set", None) is not None else -1)
            miss_type = str(sample.get("miss_type", "unknown") or "unknown").lower()
            sample_phase = int(sample["phase_id"])
            if int(sample.get("reuse_valid", 0) or 0):
                self.object_reuse_count[obj_key] += sample_weight
                self.object_reuse_sample_observations[obj_key] += 1
                if int(sample.get("reuse_long", 0) or 0):
                    self.object_reuse_long_count[obj_key] += sample_weight
                if line_num > 0:
                    self.line_reuse_count[line_num] += sample_weight
                    self.line_reuse_sample_observations[line_num] += 1
                    if int(sample.get("reuse_long", 0) or 0):
                        self.line_reuse_long_count[line_num] += sample_weight
            if int(sample.get("exec_reuse_valid", 0) or 0):
                self.object_exec_reuse_count[obj_key] += sample_weight
                if int(sample.get("exec_reuse_long", 0) or 0):
                    self.object_exec_reuse_long_count[obj_key] += sample_weight
                if line_num > 0:
                    self.line_exec_reuse_count[line_num] += sample_weight
                    if int(sample.get("exec_reuse_long", 0) or 0):
                        self.line_exec_reuse_long_count[line_num] += sample_weight
            self.object_counts[obj_key] += sample_weight
            self.object_phase_counts[(obj_key, sample_phase)] += sample_weight
            if line_num > 0:
                self.object_line_counts[(obj_key, line_num)] += sample_weight
            if 0 <= set_id < self.cache_sets:
                self.object_set_counts[(obj_key, set_id)] += sample_weight
                if line_num > 0:
                    self.line_set_counts[(line_num, set_id)] += sample_weight
            if self.collect_ground_truth:
                self.object_miss_type_counts[(obj_key, miss_type)] += sample_weight
                if line_num > 0:
                    self.line_miss_type_counts[(line_num, miss_type)] += sample_weight

            if evicted_line >= 0:
                pair_key = (obj_key, ev_obj_key)
                self.object_replacement_counts[pair_key] += sample_weight
                self.object_replacement_counter_counts[(obj_key, ev_obj_key, counter_number)] += sample_weight
                if 0 <= set_id < self.cache_sets:
                    self.object_replacement_set_counts[(obj_key, ev_obj_key, set_id)] += sample_weight
                if line_num > 0:
                    self.object_replacement_line_counts[(obj_key, ev_obj_key, line_num)] += sample_weight
                    self.line_replacement_counts[(line_num, obj_key, ev_obj_key)] += sample_weight
                    self.line_replacement_counter_counts[(line_num, obj_key, ev_obj_key, counter_number)] += sample_weight
                    if 0 <= set_id < self.cache_sets:
                        self.line_replacement_set_counts[(line_num, obj_key, ev_obj_key, set_id)] += sample_weight
                if self.collect_ground_truth:
                    self.object_replacement_miss_type_counts[(obj_key, ev_obj_key, miss_type)] += sample_weight
                    if line_num > 0:
                        self.line_replacement_miss_type_counts[(line_num, obj_key, ev_obj_key, miss_type)] += sample_weight
                self._remember_replacement_sample(sample, obj_key, ev_obj_key, counter_number)

            if cache_line >= 0:
                self._remember_cache_line(cache_line)
            self._remember_counter_sample(sample)

    def process_binary_file(self, filename: str, progress_callback=None) -> int:
        """Consume a per-miss or C-counter binary trace."""
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        parsed = 0
        start_misses = self.total_misses
        total_bytes = os.path.getsize(filename) if filename and os.path.exists(filename) else 0
        record_span = max(1, total_bytes - D1_BINARY_HEADER_STRUCT.size)
        last_report = -1

        for rec in iter_binary_d1_trace_records(
            filename,
            include_record_metadata=not self.fast_mode,
        ):
            if rec.get("_record_kind") == "counter":
                self.process_counter_record(rec)
                record_size = int(
                    rec.get("_binary_record_size", D1_COUNTER_RECORD_STRUCT.size)
                    or D1_COUNTER_RECORD_STRUCT.size
                )
            else:
                self.total_lines_seen += 1
                self.process_record(rec)
                record_size = D1_BINARY_RECORD_STRUCT.size
            parsed += 1
            if progress_callback and parsed % 50000 == 0:
                bytes_done = min(record_span, parsed * record_size)
                pct = int(bytes_done / record_span * 100) if record_span > 0 else 100
                if pct != last_report:
                    last_report = pct
                    progress_callback(pct, self.total_misses)

        if progress_callback:
            progress_callback(100, self.total_misses)
        self.ingest_wall_seconds += max(0.0, time.perf_counter() - wall_start)
        self.ingest_cpu_seconds += max(0.0, time.process_time() - cpu_start)
        return int(self.total_misses - start_misses)

    def process_binary_stream(self, stream, progress_callback=None) -> int:
        """Consume a live per-miss or C-counter stream."""
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        if isinstance(stream, io.RawIOBase):
            stream = io.BufferedReader(stream, buffer_size=4 * 1024 * 1024)
        parsed = 0
        start_misses = self.total_misses
        map_probe_interval = min(1000, max(1, int(self.stream_report_interval)))
        for rec in iter_binary_d1_trace_stream(
            stream,
            include_record_metadata=not self.fast_mode,
        ):
            if rec.get("_record_kind") == "counter":
                self.process_counter_record(rec)
            else:
                self.total_lines_seen += 1
                self.process_record(rec)
            parsed += 1
            if progress_callback and (
                parsed in {1, 10, 100, 1000, 5000, 10000, 50000}
                or parsed % map_probe_interval == 0
                or parsed % self.stream_report_interval == 0
            ):
                progress_callback(parsed, self.total_misses)
        if progress_callback:
            progress_callback(parsed, self.total_misses)
        self.ingest_wall_seconds += max(0.0, time.perf_counter() - wall_start)
        self.ingest_cpu_seconds += max(0.0, time.process_time() - cpu_start)
        return int(self.total_misses - start_misses)

    def process_record(self, rec: Dict[str, Any]) -> None:
        idx = self.total_misses
        self.total_misses += 1
        if not self.fast_mode:
            rec = dict(rec)
        rec["seq"] = int(rec.get("seq", idx) if rec.get("seq", None) is not None else idx)
        rec["hits_since_last"] = int(rec.get("hits_since_last", 0) or 0)
        has_hit_gap = bool(rec.get("has_hits_since_last", rec.get("_has_hits_since_last", False)))
        if has_hit_gap:
            self.hit_gap_records += 1
        self.total_hits_since_last += max(0, int(rec["hits_since_last"]))
        rec["miss_addr"] = int(rec.get("miss_addr", rec.get("addr", -1)) or -1)
        rec["addr"] = int(rec.get("addr", rec.get("miss_addr", -1)) or -1)
        rec["set"] = int(rec.get("set", -1) if rec.get("set", None) is not None else -1)
        rec["way"] = int(rec.get("way", -1) if rec.get("way", None) is not None else -1)
        rec["line_num"] = int(rec.get("line_num", 0) or 0)
        rec["size"] = int(rec.get("size", 0) or 0)
        rec["evicted_addr"] = int(rec.get("evicted_addr", -1) if rec.get("evicted_addr", None) is not None else -1)
        rec["miss_index"] = idx
        rec["counter_number"] = int(idx // self.assoc_window_size)
        rec["phase_id"] = self._phase_id_from_seq(int(rec["seq"]))
        miss_type = str(rec.get("miss_type", "unknown") or "unknown").lower()
        rec["miss_type"] = miss_type
        if rec["miss_addr"] >= 0:
            rec["cache_line"] = int(rec["miss_addr"] // CACHE_LINE_SIZE)
            rec["miss_id"] = rec["cache_line"]
            self._remember_cache_line(rec["cache_line"])
            if 0 <= rec["set"] < self.cache_sets:
                self._assoc_window_lines_by_set[rec["set"]].add(rec["cache_line"])
        if rec["evicted_addr"] >= 0:
            rec["evicted_id"] = int(rec["evicted_addr"] // CACHE_LINE_SIZE)
        else:
            rec["evicted_id"] = -1
        self._assoc_window_events += 1
        if self._assoc_window_events >= self.assoc_window_size:
            self._record_assoc_window(reset=True)

        cache_line_for_window = rec.get("cache_line", None)
        evicted_line_for_window = int(rec.get("evicted_id", -1) or -1)
        if 0 <= rec["set"] < self.cache_sets:
            self._diag_window_set_counts[rec["set"]] += 1
        if cache_line_for_window is not None:
            cache_line_for_window = int(cache_line_for_window)
            self._diag_window_cache_lines.add(cache_line_for_window)
            if 0 <= rec["set"] < self.cache_sets:
                self._diag_window_lines_by_set[rec["set"]].add(cache_line_for_window)
        if evicted_line_for_window >= 0:
            self._diag_window_total_evicts += 1
            if cache_line_for_window is not None and evicted_line_for_window == cache_line_for_window:
                self._diag_window_self_evicts += 1
            prev_window_idx = self._diag_window_recent_access.get(evicted_line_for_window)
            if prev_window_idx is not None:
                age = int(self._diag_window_events - prev_window_idx)
                if 0 < age <= self.cache_ways * 2:
                    self._diag_window_young_evicts += 1
        if cache_line_for_window is not None:
            self._diag_window_recent_access[cache_line_for_window] = int(self._diag_window_events)
        self._diag_window_events += 1
        if self.collect_ground_truth:
            self._diag_window_miss_type_counts[miss_type] += 1
        self._diag_window_hits_since_last += max(0, int(rec.get("hits_since_last", 0) or 0))

        obj, kind, region_idx, obj_offset = self.lookup_object(rec["miss_addr"])
        ev_obj, ev_kind, ev_region_idx, ev_obj_offset = self.lookup_object(rec["evicted_addr"])
        rec["data_object"] = obj
        rec["data_region_kind"] = kind
        rec["data_region_index"] = region_idx
        rec["data_object_offset"] = obj_offset
        rec["evicted_data_object"] = ev_obj
        rec["evicted_data_region_kind"] = ev_kind
        rec["evicted_data_region_index"] = ev_region_idx
        rec["evicted_data_object_offset"] = ev_obj_offset

        line_num = rec["line_num"]
        set_id = rec["set"]
        phase = rec["phase_id"]
        obj_key = obj or "unknown"
        ev_obj_key = ev_obj or "unknown"
        if line_num > 0:
            self._update_scope_diagnostic_window(
                self._diag_line_windows,
                line_num,
                set_id,
                cache_line_for_window,
            )
        if obj_key:
            self._update_scope_diagnostic_window(
                self._diag_object_windows,
                obj_key,
                set_id,
                cache_line_for_window,
            )
        if rec.get("cache_line", None) is not None:
            self._remember_address_line_aggregate(int(rec["cache_line"]), line_num, set_id, phase, miss_type)

        if evicted_line_for_window >= 0:
            if cache_line_for_window is not None:
                self._remember_address_replacement_aggregate(
                    int(cache_line_for_window),
                    int(evicted_line_for_window),
                    line_num,
                    set_id,
                    int(rec["counter_number"]),
                    miss_type,
                )
            pair_key = (obj_key, ev_obj_key)
            self.object_replacement_counts[pair_key] += 1
            if self.collect_ground_truth:
                self.object_replacement_miss_type_counts[(obj_key, ev_obj_key, miss_type)] += 1
            self.object_replacement_counter_counts[(obj_key, ev_obj_key, int(rec["counter_number"]))] += 1
            if line_num > 0:
                self.object_replacement_line_counts[(obj_key, ev_obj_key, line_num)] += 1
                self.line_replacement_counts[(line_num, obj_key, ev_obj_key)] += 1
                if self.collect_ground_truth:
                    self.line_replacement_miss_type_counts[(line_num, obj_key, ev_obj_key, miss_type)] += 1
                self.line_replacement_counter_counts[(line_num, obj_key, ev_obj_key, int(rec["counter_number"]))] += 1
            if 0 <= set_id < self.cache_sets:
                self.object_replacement_set_counts[(obj_key, ev_obj_key, set_id)] += 1
                if line_num > 0:
                    self.line_replacement_set_counts[(line_num, obj_key, ev_obj_key, set_id)] += 1
            self._update_scope_diagnostic_window(
                self._diag_replacement_windows,
                pair_key,
                set_id,
                cache_line_for_window,
            )
            self._remember_replacement_sample(rec, obj_key, ev_obj_key, int(rec["counter_number"]))

        set_miss_distance_threshold = max(1, self.cache_ways * 2)
        line_miss_distance_threshold = max(1, self.cache_sets * self.cache_ways)
        exec_distance_threshold = max(1, self.cache_sets * self.cache_ways)
        if 0 <= set_id < self.cache_sets:
            prev_set_idx = self.prev_set_miss_index.get(set_id)
            if prev_set_idx is not None:
                dist = int(idx - prev_set_idx)
                self.set_reuse_count += 1
                self.set_reuse_distance_sum += dist
                if dist > set_miss_distance_threshold:
                    self.set_reuse_long_count += 1
            self.prev_set_miss_index[set_id] = idx

        cache_line_for_reuse = rec.get("cache_line", None)
        if cache_line_for_reuse is not None and self._can_track_reuse_line(int(cache_line_for_reuse)):
            cache_line_for_reuse = int(cache_line_for_reuse)
            prev_line_idx = self.prev_cache_line_miss_index.get(cache_line_for_reuse)
            if prev_line_idx is not None:
                dist = int(idx - prev_line_idx)
                self.repeated_cache_lines.add(cache_line_for_reuse)
                self.cache_line_reuse_count += 1
                self.cache_line_reuse_distance_sum += dist
                self.object_reuse_count[obj_key] += 1
                self.object_reuse_sample_observations[obj_key] += 1
                if line_num > 0:
                    self.line_reuse_count[line_num] += 1
                    self.line_reuse_sample_observations[line_num] += 1
                if dist > line_miss_distance_threshold:
                    self.cache_line_reuse_long_count += 1
                    self.object_reuse_long_count[obj_key] += 1
                    if line_num > 0:
                        self.line_reuse_long_count[line_num] += 1
            self.prev_cache_line_miss_index[cache_line_for_reuse] = idx

            prev_line_seq = self.prev_cache_line_seq.get(cache_line_for_reuse)
            if prev_line_seq is not None:
                seq_dist = int(rec["seq"] - prev_line_seq)
                self.cache_line_exec_reuse_count += 1
                self.cache_line_exec_reuse_sum += seq_dist
                self.object_exec_reuse_count[obj_key] += 1
                if line_num > 0:
                    self.line_exec_reuse_count[line_num] += 1
                if seq_dist > exec_distance_threshold:
                    self.cache_line_exec_reuse_long_count += 1
                    self.object_exec_reuse_long_count[obj_key] += 1
                    if line_num > 0:
                        self.line_exec_reuse_long_count[line_num] += 1
            self.prev_cache_line_seq[cache_line_for_reuse] = int(rec["seq"])

        if self.collect_ground_truth:
            self.miss_type_counts[miss_type] += 1
        if line_num > 0:
            self.line_counts[line_num] += 1
            if self.collect_ground_truth:
                self.line_miss_type_counts[(line_num, miss_type)] += 1
            self.line_phase_counts[(line_num, phase)] += 1
            if 0 <= set_id < self.cache_sets:
                self.line_set_counts[(line_num, set_id)] += 1
        if 0 <= set_id < self.cache_sets:
            self.set_counts[set_id] += 1
            self.set_phase_counts[(set_id, phase)] += 1
        self.phase_counts[phase] += 1
        if obj_key:
            self.object_counts[obj_key] += 1
            if self.collect_ground_truth:
                self.object_miss_type_counts[(obj_key, miss_type)] += 1
            self.object_phase_counts[(obj_key, phase)] += 1
            if line_num > 0:
                self.object_line_counts[(obj_key, line_num)] += 1
            if 0 <= set_id < self.cache_sets:
                self.object_set_counts[(obj_key, set_id)] += 1

        if self._diag_window_events >= self.assoc_window_size:
            self._record_scope_diagnostic_windows(
                self._diag_line_windows,
                self.line_window_signal_count,
                self.line_window_signal_event_count,
                self.line_window_signal_sums,
                self.line_window_signal_sumsq,
                self.line_window_signal_max,
                joint_lines_by_set=self._diag_window_lines_by_set,
                record_joint_pressure=True,
                reset=True,
            )
            self._record_scope_diagnostic_windows(
                self._diag_object_windows,
                self.object_window_signal_count,
                self.object_window_signal_event_count,
                self.object_window_signal_sums,
                self.object_window_signal_sumsq,
                self.object_window_signal_max,
                joint_lines_by_set=self._diag_window_lines_by_set,
                record_joint_pressure=True,
                reset=True,
            )
            self._record_scope_diagnostic_windows(
                self._diag_replacement_windows,
                self.replacement_window_signal_count,
                self.replacement_window_signal_event_count,
                self.replacement_window_signal_sums,
                self.replacement_window_signal_sumsq,
                self.replacement_window_signal_max,
                joint_lines_by_set=self._diag_window_lines_by_set,
                record_joint_pressure=True,
                reset=True,
            )
            self._record_diagnostic_window(reset=True)

        self.phase_seq_min[phase] = min(rec["seq"], self.phase_seq_min.get(phase, rec["seq"]))
        self.phase_seq_max[phase] = max(rec["seq"], self.phase_seq_max.get(phase, rec["seq"]))

        if self.prev_addr is not None and rec["miss_addr"] >= 0:
            delta = abs(int(rec["miss_addr"]) - int(self.prev_addr))
            self._increment_stride_counter(self.stride_counts, delta)
        if rec["miss_addr"] >= 0:
            self.prev_addr = rec["miss_addr"]

        if line_num > 0:
            prev_line_addr = self.prev_line_addr.get(line_num)
            if prev_line_addr is not None and rec["miss_addr"] >= 0:
                delta = abs(int(rec["miss_addr"]) - int(prev_line_addr))
                self._increment_stride_counter(self.line_stride_counts[line_num], delta)
            if rec["miss_addr"] >= 0:
                self.prev_line_addr[line_num] = rec["miss_addr"]

        prev_obj_addr = self.prev_obj_addr.get(obj_key)
        if prev_obj_addr is not None and rec["miss_addr"] >= 0:
            delta = abs(int(rec["miss_addr"]) - int(prev_obj_addr))
            self._increment_stride_counter(self.object_stride_counts[obj_key], delta)
        if rec["miss_addr"] >= 0:
            self.prev_obj_addr[obj_key] = rec["miss_addr"]

        if self.max_sample_events <= 0:
            return
        if len(self.sample_records) < self.max_sample_events:
            self.sample_records.append(rec)
        else:
            if self.sample_update_interval > 1 and (idx % self.sample_update_interval) != 0:
                return
            sample_population = self.total_misses
            if self.sample_update_interval > 1:
                sample_population = max(1, self.total_misses // self.sample_update_interval)
            replace_idx = random.randrange(sample_population)
            if replace_idx < self.max_sample_events:
                self.sample_records[replace_idx] = rec

    def sample_dataframe(self) -> pd.DataFrame:
        if not self.sample_records:
            return pd.DataFrame()
        df = pd.DataFrame(self.sample_records)
        return add_derived_columns(df)

    def _counts_full_from_counter(self, counter: Counter) -> np.ndarray:
        counts = np.zeros(self.cache_sets, dtype=float)
        for s, count in counter.items():
            try:
                si = int(s)
            except Exception:
                continue
            if 0 <= si < self.cache_sets:
                counts[si] = float(count)
        return counts

    def _gt_columns_from_counter(self, counter: Counter, key: Any) -> Dict[str, Any]:
        capacity = int(counter.get((key, "capacity"), 0))
        conflict = int(counter.get((key, "conflict"), 0))
        compulsory = int(counter.get((key, "compulsory"), 0))
        unknown = int(counter.get((key, "unknown"), 0))
        gt_total = capacity + conflict + compulsory + unknown
        cap_conf = capacity + conflict
        return {
            "gt_capacity_misses": capacity,
            "gt_conflict_misses": conflict,
            "gt_compulsory_misses": compulsory,
            "gt_unknown_misses": unknown,
            "gt_capacity_pct": safe_div(capacity, cap_conf) * 100.0,
            "gt_conflict_pct": safe_div(conflict, cap_conf) * 100.0,
            "gt_signed": safe_div(capacity - conflict, cap_conf),
            "gt_known_miss_types": gt_total,
        }

    @staticmethod
    def _family_from_signed(score: float, known: bool = True) -> str:
        if not known:
            return "unknown"
        try:
            score = float(score)
        except Exception:
            return "unknown"
        if score >= 0.2:
            return "capacity"
        if score <= -0.2:
            return "conflict"
        return "mixed"

    def _program_trace_context(self) -> Dict[str, float]:
        """Trace-only program context used to gate scoped joint-pressure scores.

        Source-line and replacement-pair scopes can look broad and balanced in
        isolation even when they participate in an inter-object conflict.  This
        helper summarizes the full-program counter evidence without using GT so
        scoped rows can inherit joint conflict only when the surrounding trace
        also supports that diagnosis.
        """
        key = (
            int(self.total_misses),
            int(self.window_signal_count),
            int(self._diag_window_events),
            int(len(self.assoc_pressure_values)),
            int(self._assoc_window_events),
        )
        cached = self._program_context_cache
        if cached and cached[0] == key:
            return dict(cached[1])

        counts_full = self._counts_full_from_counter(self.set_counts)
        setcov_global = safe_div(int(np.count_nonzero(counts_full)), self.cache_sets)
        setcv_global = safe_div(float(np.std(counts_full)), float(np.mean(counts_full))) if np.mean(counts_full) > 0 else 0.0
        overfill_global = set_concentration_overfill(counts_full) if self.total_misses else 1.0
        cache_capacity_lines = max(1, int(self.cache_sets * self.cache_ways))
        footprint_global = safe_div(len(self.cache_lines_seen), cache_capacity_lines)
        window_metrics = self._window_signal_stats_from_stream()
        assoc_metrics = self._assoc_metrics_from_stream()
        window_count = int(window_metrics.get("window_signal_count", 0) or 0)
        diag_setcov = float(window_metrics.get("window_avg_set_coverage", setcov_global) if window_count else setcov_global)
        diag_footprint = float(window_metrics.get("window_p95_footprint_ratio", footprint_global) if window_count else footprint_global)
        diag_overfill = float(window_metrics.get("window_p95_overfill", overfill_global) if window_count else overfill_global)
        diag_setcv = float(window_metrics.get("window_p95_set_cv", setcv_global) if window_count else setcv_global)
        miss_density = safe_div(float(self.total_misses), float(self.total_misses + self.total_hits_since_last))

        assoc_strength = max(
            clip01((float(assoc_metrics.get("assoc_pressure_p95", 0.0) or 0.0) - 1.0) / 0.75),
            clip01(float(assoc_metrics.get("assoc_overfull_set_ratio_avg", 0.0) or 0.0) / 0.60),
            clip01(float(assoc_metrics.get("assoc_excess_line_ratio_avg", 0.0) or 0.0) / 0.25),
        )
        broad_balanced_sets = (
            clip01((diag_setcov - 0.70) / 0.30) *
            (1.0 - clip01(diag_setcv / 0.90)) *
            (1.0 - clip01(max(0.0, diag_overfill - 1.0) / 2.00))
        )
        dense_misses = clip01((miss_density - 0.05) / 0.20)
        assoc_conflict_score = clip01(assoc_strength * max(broad_balanced_sets, 0.35) * max(dense_misses, 0.25))
        if self.set_reuse_count > 0:
            program_miss_dist_long_pct = 100.0 * safe_div(
                self.set_reuse_long_count,
                self.set_reuse_count,
            )
        elif self.cache_line_reuse_count > 0:
            program_miss_dist_long_pct = 100.0 * safe_div(
                self.cache_line_reuse_long_count,
                self.cache_line_reuse_count,
            )
        else:
            program_miss_dist_long_pct = 80.0 if self.total_misses > 0 else 50.0

        pred_signed, _signed_scores = compute_combined_score(
            diag_setcov,
            diag_footprint,
            diag_overfill,
            diag_setcv,
            program_miss_dist_long_pct,
            0.0,
            0.0,
            self.assoc_window_size,
            self.cache_ways,
            cache_sets=self.cache_sets,
            window_event_count=self.assoc_window_size,
            score_mode="counter",
        )
        # Associativity pressure is retained as supporting/remedy evidence only.
        # The classifier itself is exactly the mean of the five primary signals.
        out = {
            "program_pred_signed": float(pred_signed),
            "program_conflict_context": float(assoc_conflict_score),
            "program_assoc_strength": float(assoc_strength),
            "program_broad_balanced_set_use": float(broad_balanced_sets),
            "program_miss_density": float(miss_density),
        }
        self._program_context_cache = (key, dict(out))
        return out

    def _sampled_object_reuse_counters(self) -> Dict[str, Counter]:
        """Remap bounded counter samples to the latest data-object ranges."""
        signature = (
            int(self.counter_sample_records_seen),
            len(self.sample_records),
            int(self.object_map_update_count),
            int(self.total_misses),
        )
        if signature == self._sample_object_reuse_cache_signature:
            return self._sample_object_reuse_cache

        counters = {
            "reuse": Counter(),
            "long_reuse": Counter(),
            "exec_reuse": Counter(),
            "long_exec_reuse": Counter(),
            "observations": Counter(),
        }
        for sample in self.sample_records:
            if not int(sample.get("reuse_valid", 0) or 0) and not int(
                sample.get("exec_reuse_valid", 0) or 0
            ):
                continue
            obj = str(sample.get("data_object", "") or "")
            if not obj:
                try:
                    addr = int(sample.get("miss_addr", sample.get("addr", -1)) or -1)
                except Exception:
                    addr = -1
                obj, _kind, _region_idx, _offset = self.lookup_object(addr)
            obj_key = obj or "unknown"
            weight = float(sample.get("sample_weight", 1.0) or 1.0)
            if int(sample.get("reuse_valid", 0) or 0):
                counters["reuse"][obj_key] += weight
                counters["observations"][obj_key] += 1
                if int(sample.get("reuse_long", 0) or 0):
                    counters["long_reuse"][obj_key] += weight
            if int(sample.get("exec_reuse_valid", 0) or 0):
                counters["exec_reuse"][obj_key] += weight
                if int(sample.get("exec_reuse_long", 0) or 0):
                    counters["long_exec_reuse"][obj_key] += weight

        self._sample_object_reuse_cache_signature = signature
        self._sample_object_reuse_cache = counters
        return counters

    def _scope_reuse_metrics(self, scope_type: str, scope_key: Any) -> Dict[str, Any]:
        """Return bounded recurrence evidence for one source line or data object."""
        basis_override = ""
        if scope_type == "data_object":
            if self.counter_summary_mode and self.sample_records:
                sampled = self._sampled_object_reuse_counters()
                reuse_events = float(sampled["reuse"].get(scope_key, 0.0) or 0.0)
                long_events = float(sampled["long_reuse"].get(scope_key, 0.0) or 0.0)
                exec_events = float(sampled["exec_reuse"].get(scope_key, 0.0) or 0.0)
                long_exec_events = float(sampled["long_exec_reuse"].get(scope_key, 0.0) or 0.0)
                observations = int(sampled["observations"].get(scope_key, 0) or 0)
                basis_override = (
                    "stratified_counter_recurrence_reservoir"
                    if self.counter_sample_records_seen > len(self.sample_records)
                    else "stratified_counter_recurrence_samples"
                )
            else:
                reuse_events = float(self.object_reuse_count.get(scope_key, 0.0) or 0.0)
                long_events = float(self.object_reuse_long_count.get(scope_key, 0.0) or 0.0)
                exec_events = float(self.object_exec_reuse_count.get(scope_key, 0.0) or 0.0)
                long_exec_events = float(self.object_exec_reuse_long_count.get(scope_key, 0.0) or 0.0)
                observations = int(self.object_reuse_sample_observations.get(scope_key, 0) or 0)
        elif scope_type == "source_line":
            reuse_events = float(self.line_reuse_count.get(scope_key, 0.0) or 0.0)
            long_events = float(self.line_reuse_long_count.get(scope_key, 0.0) or 0.0)
            exec_events = float(self.line_exec_reuse_count.get(scope_key, 0.0) or 0.0)
            long_exec_events = float(self.line_exec_reuse_long_count.get(scope_key, 0.0) or 0.0)
            observations = int(self.line_reuse_sample_observations.get(scope_key, 0) or 0)
        else:
            reuse_events = long_events = exec_events = long_exec_events = 0.0
            observations = 0

        available = reuse_events > 0.0
        return {
            "available": bool(available),
            "basis": (
                basis_override
                if basis_override
                else "stratified_counter_recurrence_samples"
                if self.counter_summary_mode and observations > 0
                else "exact_per_miss_recurrence"
                if observations > 0
                else "unavailable"
            ),
            "reuse_events": reuse_events,
            "long_reuse_events": long_events,
            "long_reuse_pct": 100.0 * safe_div(long_events, reuse_events) if available else 50.0,
            "exec_reuse_events": exec_events,
            "long_exec_reuse_events": long_exec_events,
            "long_exec_reuse_pct": 100.0 * safe_div(long_exec_events, exec_events) if exec_events > 0 else np.nan,
            "sample_observations": observations,
        }

    def _cheap_scope_prediction_columns(
        self,
        misses: int,
        set_counts: Counter,
        gt_cols: Dict[str, Any],
        window_metrics: Optional[Dict[str, Any]] = None,
        scope_type: str = "scope",
        reuse_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Cheap streamed model for source-line/data-object GT comparison.

        The prediction uses only counters available from the online reduction:
        miss count, per-set distribution and cache configuration.  Ground truth
        is intentionally passed only to add evaluation columns after prediction.
        """
        counts_full = self._counts_full_from_counter(set_counts)
        set_coverage = safe_div(len([s for s in set_counts if 0 <= int(s) < self.cache_sets]), self.cache_sets)
        overfill = set_concentration_overfill(counts_full) if misses else 1.0
        set_cv = safe_div(float(np.std(counts_full)), float(np.mean(counts_full))) if np.mean(counts_full) > 0 else 0.0
        cache_capacity_lines = max(1, int(self.cache_sets * self.cache_ways))
        miss_pressure_ratio = safe_div(float(misses), float(cache_capacity_lines))

        window_metrics = window_metrics or {}
        reuse_metrics = reuse_metrics or {}
        scope_miss_dist_available = bool(reuse_metrics.get("available", False))
        scope_miss_dist_input_pct = float(
            reuse_metrics.get("long_reuse_pct", 50.0) if scope_miss_dist_available else 50.0
        )
        window_count = int(window_metrics.get("window_count", 0) or 0)
        if window_count > 0:
            diagnostic_basis = str(window_metrics.get("window_estimation_basis", "windowed") or "windowed")
            model_name = "streamed_five_signal_mean_v1"
            if scope_type == "source_line":
                model_name = "streamed_source_line_five_signal_mean_v1"
            if diagnostic_basis == "line_window_proxy":
                model_name = "streamed_line_window_proxy_five_signal_mean_v1"
            diag_set_coverage = float(window_metrics.get("window_avg_set_coverage", set_coverage) or 0.0)
            diag_footprint = float(window_metrics.get("window_p95_footprint_ratio", min(4.0, miss_pressure_ratio)) or 0.0)
            diag_overfill = float(window_metrics.get("window_p95_overfill", overfill) or 1.0)
            diag_set_cv = float(window_metrics.get("window_p95_set_cv", set_cv) or 0.0)
            diag_assoc_pressure = float(window_metrics.get("window_p95_assoc_pressure", 0.0) or 0.0)
            diag_assoc_overfull = float(window_metrics.get("window_avg_assoc_overfull_set_ratio", 0.0) or 0.0)
            diag_assoc_excess = float(window_metrics.get("window_avg_assoc_excess_line_ratio", 0.0) or 0.0)
            diag_joint_assoc_pressure = float(window_metrics.get("window_p95_joint_assoc_pressure", 0.0) or 0.0)
            diag_joint_overfull = float(window_metrics.get("window_avg_joint_overfull_active_set_ratio", 0.0) or 0.0)
            diag_joint_line_ratio = float(window_metrics.get("window_avg_joint_lines_in_overfull_ratio", 0.0) or 0.0)
            diag_joint_excess = float(window_metrics.get("window_avg_joint_excess_pressure_ratio", 0.0) or 0.0)
            scope_window_density = safe_div(
                float(window_metrics.get("window_event_count", 0) or 0),
                float(max(1, window_count * self.assoc_window_size)),
            )
        else:
            diagnostic_basis = "aggregate_fallback"
            model_name = "streamed_aggregate_five_signal_mean_v1"
            diag_set_coverage = set_coverage
            # This is a pressure proxy, not exact unique footprint.  It stays cheap
            # because it avoids retaining per-line/per-object cache-line sets.
            diag_footprint = min(4.0, miss_pressure_ratio)
            diag_overfill = overfill
            diag_set_cv = set_cv
            diag_assoc_pressure = 0.0
            diag_assoc_overfull = 0.0
            diag_assoc_excess = 0.0
            diag_joint_assoc_pressure = 0.0
            diag_joint_overfull = 0.0
            diag_joint_line_ratio = 0.0
            diag_joint_excess = 0.0
            scope_window_density = 0.0

        avg_scope_events_per_counter = safe_div(
            float(window_metrics.get("window_event_count", 0) or 0),
            float(window_count),
        ) if window_count > 0 else 0.0
        scope_counter_coverage = float(
            window_metrics.get(
                "object_counter_coverage",
                safe_div(float(window_metrics.get("window_event_count", 0) or 0), float(max(1, misses))),
            ) or 0.0
        )
        object_window_reliable = bool(float(window_metrics.get("object_window_reliable", 1.0) or 0.0))
        object_used_global_joint_fallback = bool(
            float(window_metrics.get("object_used_global_joint_fallback", 0.0) or 0.0)
        )
        hit_gap_coverage = safe_div(float(self.hit_gap_records), float(self.total_misses))
        global_miss_density = safe_div(
            float(self.total_misses),
            float(self.total_misses + self.total_hits_since_last),
        )
        program_context = self._program_trace_context()
        program_pred_signed = float(program_context.get("program_pred_signed", 0.0) or 0.0)
        program_conflict_context = float(program_context.get("program_conflict_context", 0.0) or 0.0)
        program_is_conflict_like = program_pred_signed <= -0.20 or program_conflict_context >= 0.35
        has_hit_gap_density = hit_gap_coverage >= 0.50 and self.total_hits_since_last > 0
        sparse_scope_window = (
            window_count > 0 and
            avg_scope_events_per_counter < float(max(32, self.cache_sets * 2))
        )
        sparse_object_conflict_context = (
            program_is_conflict_like or
            program_conflict_context >= 0.35 or
            set_coverage < 0.70 or
            overfill >= 2.0 or
            set_cv >= 1.0
        )
        strong_sparse_object_window = (
            sparse_scope_window and
            scope_type == "data_object" and
            sparse_object_conflict_context and
            window_count >= max(16, self.cache_sets // 2) and
            avg_scope_events_per_counter >= float(max(16, self.cache_sets // 4)) and
            (
                diag_overfill >= 3.0 or
                diag_set_cv >= 1.0 or
                diag_assoc_pressure >= 1.25 or
                diag_assoc_overfull >= 0.25 or
                diag_assoc_excess >= 0.10
            )
        )
        kept_sparse_window_contention = False
        low_density_broad_balanced_scope = (
            has_hit_gap_density and
            global_miss_density < 0.02 and
            set_coverage >= 0.90 and
            overfill <= 1.35 and
            set_cv <= 0.35
        )
        if strong_sparse_object_window:
            # Himeno can produce data-object conflict as a distributed
            # associativity effect: each object appears in many short K-miss
            # periods, but with fewer than 128 events per period.  Falling back
            # to aggregate set distribution hides that pressure because the
            # aggregate view is broad and balanced.  Keep clearly strong
            # object-window overfill/SetCV evidence for these cases.
            kept_sparse_window_contention = True
            diagnostic_basis = f"{diagnostic_basis}+kept_sparse_window_contention"
        elif sparse_scope_window:
            # A source line/object/replacement pair with only a few events in a
            # K-miss counter can touch one or two sets in that counter simply
            # because the sample is tiny.  Treat per-window overfill/SetCV as
            # unreliable for that scope and fall back to the aggregate set
            # distribution.  True hot-set conflicts still show up in the
            # aggregate distribution as low SetCoverage/high Overfill/high SetCV.
            diag_set_coverage = set_coverage
            diag_overfill = overfill
            diag_set_cv = set_cv
            diag_assoc_pressure = 0.0
            diag_assoc_overfull = 0.0
            diag_assoc_excess = 0.0
            diagnostic_basis = f"{diagnostic_basis}+aggregate_sparse_scope"
        elif low_density_broad_balanced_scope:
            # With real hit-gap data, low miss density plus aggregate-uniform set
            # use usually means phase-local traversal pressure, not set conflict.
            # Use aggregate set balance for the signed primary signals while
            # still exporting the original window p95 columns for audit.
            diag_set_coverage = set_coverage
            diag_overfill = overfill
            diag_set_cv = set_cv
            diagnostic_basis = f"{diagnostic_basis}+aggregate_low_density_balanced"

        score_window_events = max(
            float(avg_scope_events_per_counter or 0.0),
            float(diag_footprint or 0.0) * float(cache_capacity_lines),
            1.0,
        )
        pred_signed, signed_scores = compute_combined_score(
            diag_set_coverage,
            diag_footprint,
            diag_overfill,
            diag_set_cv,
            scope_miss_dist_input_pct,
            0.0,
            0.0,
            self.assoc_window_size,
            self.cache_ways,
            cache_sets=self.cache_sets,
            window_event_count=score_window_events,
            score_mode="counter",
        )
        # Do not apply scope-specific score corrections. Source-line and
        # data-object predictions use the same five-signal arithmetic mean as the
        # whole-program classifier.
        assoc_strength = max(
            clip01((diag_assoc_pressure - 1.0) / 0.75),
            clip01(diag_assoc_overfull / 0.60),
            clip01(diag_assoc_excess / 0.25),
        )
        object_joint_conflict_strength = 0.0
        scoped_joint_conflict_strength = 0.0
        if scope_type == "data_object":
            object_joint_conflict_strength = max(
                clip01((diag_joint_assoc_pressure - 1.0) / 0.75),
                clip01(diag_joint_overfull / 0.35),
                clip01(diag_joint_line_ratio / 0.35),
                clip01(diag_joint_excess / 0.20),
            )
            assoc_strength = max(assoc_strength, object_joint_conflict_strength)
        elif scope_type in {"source_line", "replacement_pair"}:
            scoped_joint_conflict_strength = max(
                clip01((diag_joint_assoc_pressure - 1.0) / 0.75),
                clip01(diag_joint_overfull / 0.45),
                clip01(diag_joint_line_ratio / 0.45),
                clip01(diag_joint_excess / 0.25),
            )
            if program_is_conflict_like:
                assoc_strength = max(assoc_strength, scoped_joint_conflict_strength)
        broad_balanced_sets = (
            clip01((diag_set_coverage - 0.70) / 0.30) *
            (1.0 - clip01(diag_set_cv / 0.90)) *
            (1.0 - clip01(max(0.0, diag_overfill - 1.0) / 2.00))
        )
        # Scope-window density is really "presence inside miss counters": it
        # says how much of the K-miss counter is occupied by this line/object.
        # It is not a hit/miss density.  For new traces, hits_since_last gives a
        # cheap execution-context density, so use that to decide whether broad
        # associativity pressure should become conflict-like.  This prevents a
        # matrix-multiply line that dominates miss counters but has sparse
        # misses in execution time from being mislabeled as conflict.
        scope_window_presence = float(scope_window_density)
        scope_presence_strength = clip01((scope_window_presence - 0.03) / 0.17)
        execution_density_strength = (
            clip01((global_miss_density - 0.05) / 0.20)
            if has_hit_gap_density
            else scope_presence_strength
        )
        density_gate = (
            execution_density_strength
            if has_hit_gap_density
            else max(scope_presence_strength, 0.25 if assoc_strength >= 0.75 else 0.0)
        )
        balanced_conflict_score = clip01(
            assoc_strength *
            max(broad_balanced_sets, 0.35 if assoc_strength >= 0.65 else 0.0) *
            density_gate
        )
        # Distributed associativity pressure is a cross-line/cross-object
        # phenomenon.  At source-line granularity it can falsely blame sequential
        # initialization/copy lines whose own GT is capacity/compulsory.  Keep the
        # raw assoc evidence in the table, but do not turn it into a source-line
        # conflict prediction unless ordinary set-concentration evidence is also
        # visible.
        strong_scoped_joint_context = (
            scope_type in {"source_line", "replacement_pair"} and
            program_is_conflict_like and
            scoped_joint_conflict_strength >= 0.35 and
            (scope_window_presence >= 0.02 or global_miss_density >= 0.08)
        )
        if scope_type == "source_line" and diag_overfill < 2.0 and diag_set_cv < 1.0 and not strong_scoped_joint_context:
            balanced_conflict_score = 0.0
        pred_family = self._family_from_signed(pred_signed, known=misses > 0)
        min_scope_misses_for_prediction = int(max(128, self.cache_sets * 2))
        low_support_scope = misses < min_scope_misses_for_prediction
        if low_support_scope:
            pred_family = "unknown"
        gt_known = int(gt_cols.get("gt_capacity_misses", 0) or 0) + int(gt_cols.get("gt_conflict_misses", 0) or 0)
        gt_compulsory = int(gt_cols.get("gt_compulsory_misses", 0) or 0)
        gt_unknown = int(gt_cols.get("gt_unknown_misses", 0) or 0)
        gt_total_labeled = gt_known + gt_compulsory + gt_unknown
        gt_compulsory_ratio = safe_div(gt_compulsory, gt_total_labeled)
        gt_capconf_coverage = safe_div(gt_known, gt_total_labeled)
        gt_signed = float(gt_cols.get("gt_signed", 0.0) or 0.0)
        if gt_compulsory_ratio >= 0.50 and gt_capconf_coverage < 0.50:
            gt_family = "compulsory"
        else:
            gt_family = self._family_from_signed(gt_signed, known=gt_known > 0)
        match = (
            int(pred_family == gt_family)
            if gt_family in {"capacity", "conflict", "mixed"} and pred_family != "unknown"
            else np.nan
        )
        prediction_reliability = 0.65 if object_used_global_joint_fallback else 1.0
        if scope_type == "data_object" and not object_window_reliable and not object_used_global_joint_fallback:
            prediction_reliability = max(0.20, min(0.60, scope_counter_coverage))
        return {
            "cheap_model": model_name,
            "cheap_diagnostic_basis": diagnostic_basis,
            "cheap_pred_signed_score": float(pred_signed),
            "cheap_pred_family": pred_family,
            "cheap_pred_confidence": clip01(abs(float(pred_signed)) * prediction_reliability),
            "cheap_final_rating": signed_score_label(float(pred_signed)),
            "cheap_score_method": "arithmetic mean of counter-calibrated SetCoverage, Footprint, Overfill, SetCV, and scoped Miss Distance when recurrence support is sufficient (neutral otherwise); associativity and joint-pressure metrics are supporting/remedy evidence only; GT excluded from prediction",
            "cheap_score_calibration": str(signed_scores.get("score_calibration", "")),
            "cheap_score_window_effective_events": float(signed_scores.get("window_effective_events", score_window_events)),
            "cheap_score_window_max_footprint": float(signed_scores.get("window_max_observable_footprint", np.nan)),
            "cheap_score_balanced_overfill_limit": float(signed_scores.get("window_balanced_overfill_limit", np.nan)),
            "cheap_score_balanced_setcv_limit": float(signed_scores.get("window_balanced_setcv_limit", np.nan)),
            "cheap_min_scope_misses_for_prediction": min_scope_misses_for_prediction,
            "cheap_low_support_scope": float(low_support_scope),
            "cheap_prediction_gt_signed_error": float(pred_signed) - gt_signed if gt_known > 0 else np.nan,
            "cheap_prediction_matches_gt_family": match,
            "cheap_set_coverage": diag_set_coverage,
            "cheap_overfill": diag_overfill,
            "cheap_set_cv": diag_set_cv,
            "cheap_miss_pressure_per_cache_line": miss_pressure_ratio,
            "cheap_footprint_proxy": diag_footprint,
            "cheap_low_footprint_neutralized": float(signed_scores.get("low_footprint_neutralized", 0.0)),
            "cheap_global_set_coverage": set_coverage,
            "cheap_global_overfill": overfill,
            "cheap_global_set_cv": set_cv,
            "cheap_global_footprint_proxy": min(4.0, miss_pressure_ratio),
            "cheap_window_count": window_count,
            "cheap_window_event_count": int(window_metrics.get("window_event_count", 0) or 0),
            "cheap_window_avg_set_coverage": window_metrics.get("window_avg_set_coverage", np.nan),
            "cheap_window_avg_footprint_ratio": window_metrics.get("window_avg_footprint_ratio", np.nan),
            "cheap_window_p95_footprint_ratio": window_metrics.get("window_p95_footprint_ratio", np.nan),
            "cheap_window_avg_overfill": window_metrics.get("window_avg_overfill", np.nan),
            "cheap_window_p95_overfill": window_metrics.get("window_p95_overfill", np.nan),
            "cheap_window_avg_set_cv": window_metrics.get("window_avg_set_cv", np.nan),
            "cheap_window_p95_set_cv": window_metrics.get("window_p95_set_cv", np.nan),
            "cheap_window_avg_assoc_pressure": window_metrics.get("window_avg_assoc_pressure", np.nan),
            "cheap_window_p95_assoc_pressure": window_metrics.get("window_p95_assoc_pressure", np.nan),
            "cheap_window_max_assoc_pressure": window_metrics.get("window_max_assoc_pressure", np.nan),
            "cheap_window_avg_assoc_overfull_set_ratio": window_metrics.get("window_avg_assoc_overfull_set_ratio", np.nan),
            "cheap_window_avg_assoc_excess_line_ratio": window_metrics.get("window_avg_assoc_excess_line_ratio", np.nan),
            "cheap_avg_scope_events_per_counter": avg_scope_events_per_counter,
            "cheap_scope_counter_coverage": scope_counter_coverage,
            "cheap_object_window_reliable": float(object_window_reliable),
            "cheap_object_used_global_joint_fallback": float(object_used_global_joint_fallback),
            "cheap_prediction_reliability": prediction_reliability,
            "cheap_sparse_scope_window": float(sparse_scope_window),
            "cheap_sparse_object_conflict_context": float(sparse_object_conflict_context),
            "cheap_kept_sparse_window_contention": float(kept_sparse_window_contention),
            "cheap_low_density_broad_balanced_scope": float(low_density_broad_balanced_scope),
            "cheap_scope_window_density": scope_window_density,
            "cheap_scope_window_presence": scope_window_presence,
            "cheap_global_miss_density": global_miss_density,
            "cheap_hit_gap_coverage": hit_gap_coverage,
            "cheap_density_basis": "hits_since_last" if has_hit_gap_density else "scope_window_presence_fallback",
            "cheap_execution_density_strength": execution_density_strength,
            "cheap_assoc_pressure_p95": diag_assoc_pressure,
            "cheap_assoc_overfull_set_ratio": diag_assoc_overfull,
            "cheap_assoc_excess_line_ratio": diag_assoc_excess,
            "cheap_assoc_strength": assoc_strength,
            "cheap_joint_assoc_pressure_p95": diag_joint_assoc_pressure,
            "cheap_joint_overfull_active_set_ratio": diag_joint_overfull,
            "cheap_joint_lines_in_overfull_ratio": diag_joint_line_ratio,
            "cheap_joint_excess_pressure_ratio": diag_joint_excess,
            "cheap_object_joint_conflict_strength": object_joint_conflict_strength,
            "cheap_scoped_joint_conflict_strength": scoped_joint_conflict_strength,
            "cheap_program_pred_signed_context": program_pred_signed,
            "cheap_program_conflict_context": program_conflict_context,
            "cheap_program_conflict_context_used": float(program_is_conflict_like),
            "cheap_broad_balanced_set_use": broad_balanced_sets,
            "cheap_balanced_conflict_score": balanced_conflict_score,
            "cheap_gt_capconf_coverage": gt_capconf_coverage,
            "cheap_gt_compulsory_ratio": gt_compulsory_ratio,
            "cheap_signed_setcov": float(signed_scores.get("setcov", 0.0)),
            "cheap_signed_footprint_proxy": float(signed_scores.get("footprint", 0.0)),
            "cheap_signed_overfill": float(signed_scores.get("overfill", 0.0)),
            "cheap_signed_setcv": float(signed_scores.get("setcv", 0.0)),
            "cheap_signed_miss_dist": (
                float(signed_scores.get("miss_dist", 0.0))
                if scope_miss_dist_available else np.nan
            ),
            "cheap_signed_miss_dist_neutral": float(signed_scores.get("miss_dist", 0.0)),
            "cheap_scope_miss_dist_available": float(scope_miss_dist_available),
            "cheap_scope_miss_dist_input_pct": scope_miss_dist_input_pct,
            "cheap_scope_miss_dist_basis": str(reuse_metrics.get("basis", "unavailable")),
            "cheap_scope_reuse_events": float(reuse_metrics.get("reuse_events", 0.0) or 0.0),
            "cheap_scope_long_reuse_events": float(reuse_metrics.get("long_reuse_events", 0.0) or 0.0),
            "cheap_scope_exec_reuse_events": float(reuse_metrics.get("exec_reuse_events", 0.0) or 0.0),
            "cheap_scope_long_exec_reuse_pct": reuse_metrics.get("long_exec_reuse_pct", np.nan),
            "cheap_scope_reuse_sample_observations": int(reuse_metrics.get("sample_observations", 0) or 0),
            "gt_family_from_scope": gt_family,
        }

    def _line_window_proxy_for_object(self, line_counts: Counter) -> Dict[str, Any]:
        """Estimate object-level window signals from its source-line windows.

        During FIFO runs the benchmark may not make the data-object map visible
        until after many miss records have already streamed.  Exact object totals
        can be remapped from address-line counters, but exact object-window
        history cannot be reconstructed without storing raw events.  This proxy
        keeps the object prediction window-based by weighting the already
        windowed source-line diagnostics for lines that touched the object.
        """
        if not line_counts:
            return {}
        weighted: Dict[str, float] = defaultdict(float)
        total_weight = 0.0
        window_count_weighted = 0.0
        window_event_weighted = 0.0
        metrics = [
            "window_avg_set_coverage",
            "window_avg_footprint_ratio",
            "window_p95_footprint_ratio",
            "window_max_footprint_ratio",
            "window_avg_overfill",
            "window_p95_overfill",
            "window_max_overfill",
            "window_avg_set_cv",
            "window_p95_set_cv",
            "window_max_set_cv",
            "window_avg_assoc_pressure",
            "window_p95_assoc_pressure",
            "window_max_assoc_pressure",
            "window_avg_assoc_overfull_set_ratio",
            "window_p95_assoc_overfull_set_ratio",
            "window_avg_assoc_excess_line_ratio",
            "window_p95_assoc_excess_line_ratio",
        ]
        for line_num, misses in line_counts.items():
            weight = float(misses)
            if weight <= 0:
                continue
            line_metrics = self._scope_window_signal_stats(
                int(line_num),
                self._diag_line_windows,
                self.line_window_signal_count,
                self.line_window_signal_event_count,
                self.line_window_signal_sums,
                self.line_window_signal_sumsq,
                self.line_window_signal_max,
            )
            if int(line_metrics.get("window_count", 0) or 0) <= 0:
                continue
            total_weight += weight
            window_count_weighted += weight * float(line_metrics.get("window_count", 0) or 0)
            window_event_weighted += weight * float(line_metrics.get("window_event_count", 0) or 0)
            for metric in metrics:
                weighted[metric] += weight * float(line_metrics.get(metric, 0.0) or 0.0)

        if total_weight <= 0:
            return {}
        out = {
            "window_estimation_basis": "line_window_proxy",
            "window_count": int(round(window_count_weighted / total_weight)),
            "window_event_count": int(round(window_event_weighted / total_weight)),
        }
        for metric in metrics:
            out[metric] = float(weighted.get(metric, 0.0) / total_weight)
        return out

    def summary_metrics_dataframe(self) -> pd.DataFrame:
        counts_full = self._counts_full_from_counter(self.set_counts)
        expected_sets = int(np.count_nonzero(counts_full))
        dominant_stride, dominant_count, stride_total = self._dominant_numeric_stride(self.stride_counts)
        set_coverage = safe_div(expected_sets, self.cache_sets)
        set_cv = safe_div(float(np.std(counts_full)), float(np.mean(counts_full))) if np.mean(counts_full) > 0 else 0.0
        overfill = set_concentration_overfill(counts_full) if self.total_misses else 1.0
        cache_capacity_lines = int(self.cache_sets * self.cache_ways)
        footprint_ratio = safe_div(len(self.cache_lines_seen), cache_capacity_lines)
        assoc_metrics = self._assoc_metrics_from_stream()
        window_metrics = self._window_signal_stats_from_stream()
        window_count = int(window_metrics.get("window_signal_count", 0) or 0)
        window_event_count = int(window_metrics.get("window_signal_event_count", 0) or 0)
        if self.counter_summary_mode and window_count > 0:
            footprint_ratio = float(
                window_metrics.get("window_p95_footprint_ratio", footprint_ratio)
            )
        window_capacity_ratio = safe_div(float(self.assoc_window_size), float(cache_capacity_lines))
        window_trace_coverage = safe_div(float(window_event_count), float(self.total_misses))
        window_reliability_score = clip01(
            0.45 * clip01(window_count / 20.0) +
            0.35 * clip01(window_trace_coverage) +
            0.20 * (1.0 if self.assoc_window_size >= cache_capacity_lines else window_capacity_ratio)
        )
        diag_set_coverage = float(window_metrics.get("window_avg_set_coverage", set_coverage) if window_count else set_coverage)
        diag_footprint_ratio = float(window_metrics.get("window_p95_footprint_ratio", footprint_ratio) if window_count else footprint_ratio)
        diag_overfill = float(window_metrics.get("window_p95_overfill", overfill) if window_count else overfill)
        diag_set_cv = float(window_metrics.get("window_p95_set_cv", set_cv) if window_count else set_cv)
        diag_self_rate = float(window_metrics.get("window_avg_self_evict_rate", 0.0) if window_count else 0.0)
        diag_young_rate = float(window_metrics.get("window_avg_young_evict_rate", 0.0) if window_count else 0.0)
        miss_density = safe_div(self.total_misses, self.total_misses + self.total_hits_since_last)
        estimated_accesses = int(self.total_misses + self.total_hits_since_last)
        if self.counter_summary_mode and self.counter_stride_count > 0:
            large_stride_ratio = safe_div(
                self.counter_large_stride_count,
                self.counter_stride_count,
            )
            dominant_stride_ratio = safe_div(
                dominant_count,
                self.counter_stride_count,
            )
        else:
            large_stride_ratio = safe_div(
                sum(cnt for stride, cnt in self.stride_counts.items() if isinstance(stride, (int, float)) and stride >= CACHE_LINE_SIZE),
                stride_total,
            )
            dominant_stride_ratio = safe_div(dominant_count, stride_total)
        if self.set_reuse_count > 0:
            miss_dist_long_pct = 100.0 * safe_div(self.set_reuse_long_count, self.set_reuse_count)
            miss_dist_short_pct = 100.0 - miss_dist_long_pct
            miss_dist_avg_set = safe_div(self.set_reuse_distance_sum, self.set_reuse_count)
            miss_dist_avg_line = safe_div(self.cache_line_reuse_distance_sum, self.cache_line_reuse_count)
            miss_dist_basis = "set"
        elif self.cache_line_reuse_count > 0:
            miss_dist_long_pct = 100.0 * safe_div(self.cache_line_reuse_long_count, self.cache_line_reuse_count)
            miss_dist_short_pct = 100.0 - miss_dist_long_pct
            miss_dist_avg_set = 0.0
            miss_dist_avg_line = safe_div(self.cache_line_reuse_distance_sum, self.cache_line_reuse_count)
            miss_dist_basis = "cache_line"
        else:
            miss_dist_long_pct = 80.0 if self.total_misses > 0 else 50.0
            miss_dist_short_pct = 20.0 if self.total_misses > 0 else 50.0
            miss_dist_avg_set = 0.0
            miss_dist_avg_line = 0.0
            miss_dist_basis = "no_reuse"
        long_exec_reuse_ratio = safe_div(self.cache_line_exec_reuse_long_count, self.cache_line_exec_reuse_count)
        mean_exec_reuse_distance = safe_div(self.cache_line_exec_reuse_sum, self.cache_line_exec_reuse_count)
        if self.counter_summary_mode:
            repeated_line_ratio = np.nan
            repeated_event_ratio = safe_div(
                self.cache_line_reuse_count,
                self.total_misses,
            )
        else:
            repeated_line_ratio = safe_div(len(self.repeated_cache_lines), len(self.cache_lines_seen))
            repeated_event_ratio = safe_div(max(self.total_misses - len(self.cache_lines_seen), 0), self.total_misses)
        assoc_strength = max(
            clip01((float(assoc_metrics.get("assoc_pressure_p95", 0.0)) - 1.0) / 0.75),
            clip01(float(assoc_metrics.get("assoc_overfull_set_ratio_avg", 0.0)) / 0.60),
            clip01(float(assoc_metrics.get("assoc_excess_line_ratio_avg", 0.0)) / 0.25),
        )
        broad_balanced_sets = (
            clip01((diag_set_coverage - 0.70) / 0.30) *
            (1.0 - clip01(diag_set_cv / 0.90)) *
            (1.0 - clip01(max(0.0, diag_overfill - 1.0) / 2.00))
        )
        dense_misses = clip01((miss_density - 0.05) / 0.20)
        irregular_large_stride = clip01(large_stride_ratio * (1.0 - dominant_stride_ratio))
        dense_interleaved_misses = clip01(dense_misses * max(0.25, 1.0 - dominant_stride_ratio))
        balanced_conflict = clip01(assoc_strength * broad_balanced_sets * max(dense_interleaved_misses, 0.65 * irregular_large_stride))
        pred_signed, signed_scores = compute_combined_score(
            diag_set_coverage,
            diag_footprint_ratio,
            diag_overfill,
            diag_set_cv,
            miss_dist_long_pct,
            diag_self_rate,
            diag_young_rate,
            self.assoc_window_size,
            self.cache_ways,
            cache_sets=self.cache_sets,
            window_event_count=self.assoc_window_size,
            score_mode="counter",
        )
        assoc_conflict_score = clip01(assoc_strength * max(broad_balanced_sets, 0.35) * max(dense_misses, 0.25))
        window_conflict_score = max(float(balanced_conflict), float(assoc_conflict_score))
        # Keep windowed associativity pressure for remedy selection and audit,
        # but do not alter the five-primary-signal classifier score.
        pred_family = "capacity" if pred_signed >= 0.2 else ("conflict" if pred_signed <= -0.2 else "mixed")
        pred_confidence = clip01(abs(float(pred_signed)) * (0.70 + 0.30 * window_reliability_score))
        gt_capacity = int(self.miss_type_counts.get("capacity", 0))
        gt_conflict = int(self.miss_type_counts.get("conflict", 0))
        gt_compulsory = int(self.miss_type_counts.get("compulsory", 0))
        gt_unknown = int(self.miss_type_counts.get("unknown", 0))
        gt_cap_conf = gt_capacity + gt_conflict
        gt_signed = safe_div(gt_capacity - gt_conflict, gt_cap_conf)
        gt_family = "capacity" if gt_signed >= 0.2 else ("conflict" if gt_signed <= -0.2 else ("mixed" if gt_cap_conf > 0 else "unknown"))
        gt_available = bool(self.collect_ground_truth and gt_cap_conf > 0)
        rows = [
            ("bounded_mode", int(self.bounded_mode)),
            ("fast_mode", int(self.fast_mode)),
            ("counter_summary_mode", int(self.counter_summary_mode)),
            ("counter_summary_records", int(self.counter_summary_records)),
            ("counter_sample_records_seen", int(self.counter_sample_records_seen)),
            ("counter_sample_weight_total", self.counter_sample_weight_total),
            ("counter_line_overflow_misses", int(self.counter_line_overflow_misses)),
            (
                "counter_line_coverage",
                safe_div(
                    self.total_misses - self.counter_line_overflow_misses,
                    self.total_misses,
                ),
            ),
            ("counter_unique_lines_avg", safe_div(self.counter_unique_lines_sum, self.counter_summary_records)),
            ("counter_unique_lines_max", int(self.counter_unique_lines_max)),
            ("data_object_count_basis", "stratified_counter_address_estimate" if self.counter_summary_mode else "exact_per_miss"),
            ("source_line_count_basis", "fixed_counter_line_table" if self.counter_summary_mode else "exact_per_miss"),
            ("global_unique_line_basis", "counter_p95" if self.counter_summary_mode else "exact_tracked_lines"),
            ("ground_truth_enabled", int(self.collect_ground_truth)),
            ("ingest_wall_seconds", self.ingest_wall_seconds),
            ("ingest_cpu_seconds", self.ingest_cpu_seconds),
            (
                "ingest_misses_per_cpu_second",
                safe_div(self.total_misses, self.ingest_cpu_seconds),
            ),
            ("max_phase_entries", self.max_phase_entries),
            ("phase_capped", int(self.phase_capped)),
            ("max_stride_entries", self.max_stride_entries),
            ("stride_tracking_capped", int(self.stride_tracking_capped)),
            ("max_reuse_tracked_lines", self.max_reuse_tracked_lines),
            ("reuse_tracking_capped", int(self.reuse_tracking_capped)),
            ("max_unique_cache_lines_tracked", self.max_unique_cache_lines_tracked),
            ("unique_line_tracking_capped", int(self.unique_line_tracking_capped)),
            ("max_object_remap_cache_lines", self.max_object_remap_cache_lines),
            ("object_remap_tracking_capped", int(self.object_remap_tracking_capped)),
            ("object_remap_cache_lines_tracked", len(self.addr_line_counts)),
            ("object_map_activation_miss_index", self.object_map_activation_miss_index),
            ("object_map_activation_miss_pct", (
                safe_div(self.object_map_activation_miss_index, max(1, self.total_misses)) * 100.0
                if self.object_map_activation_miss_index >= 0 else np.nan
            )),
            ("object_map_update_count", self.object_map_update_count),
            ("object_map_region_count", self.object_map_region_count),
            ("stream_report_interval", self.stream_report_interval),
            ("sample_update_interval", self.sample_update_interval),
            ("counter_size", int(self.assoc_window_size)),
            ("counter_rows_written", len(self.counter_summary_rows)),
            ("counter_rows_capped", int(self.counter_rows_capped)),
            ("replacement_sample_rows", len(self.replacement_sample_records)),
            ("model_version", WINDOW_CALIBRATED_MODEL_VERSION),
            ("score_method", "arithmetic mean of the five counter-calibrated primary signals; associativity and joint line/object/set pressure are supporting/remedy evidence only; GT is exported only for evaluation"),
            ("score_calibration", signed_scores.get("score_calibration", "")),
            ("score_window_effective_events", signed_scores.get("window_effective_events", self.assoc_window_size)),
            ("score_window_max_footprint", signed_scores.get("window_max_observable_footprint", np.nan)),
            ("score_balanced_overfill_limit", signed_scores.get("window_balanced_overfill_limit", np.nan)),
            ("score_balanced_setcv_limit", signed_scores.get("window_balanced_setcv_limit", np.nan)),
            ("window_size_policy", "diagnostic counter period; signal thresholds are calibrated to what one K-miss counter can observe"),
            ("counter_size_policy", "signals are computed every K misses, one counter period is flushed, then the next counter starts"),
            ("window_capacity_ratio", window_capacity_ratio),
            ("window_reliability_score", window_reliability_score),
            ("final_rating", signed_score_label(float(pred_signed))),
            ("cache_misses", self.total_misses),
            ("estimated_hits_since_last", self.total_hits_since_last),
            ("estimated_accesses_miss_plus_hits_since_last", estimated_accesses),
            ("cache_capacity_lines", cache_capacity_lines),
            ("total_output_lines_seen", self.total_lines_seen),
            ("total_misses_parsed", self.total_misses),
            ("total_hits_since_last", self.total_hits_since_last),
            ("hit_gap_records", self.hit_gap_records),
            ("hit_gap_record_coverage", safe_div(self.hit_gap_records, self.total_misses)),
            ("sample_events_kept", len(self.sample_records)),
            ("unique_cache_lines", len(self.cache_lines_seen)),
            ("unique_source_lines", len(self.line_counts)),
            ("unique_data_objects", len([k for k in self.object_counts if k != "unknown"])),
            ("phase_count", len(self.phase_counts)),
            ("diagnostic_basis", "windowed"),
            ("window_signal_count", window_count),
            ("counter_signal_count", window_count),
            ("window_signal_event_count", window_event_count),
            ("counter_signal_event_count", window_event_count),
            ("window_trace_coverage", window_trace_coverage),
            ("footprint_ratio", diag_footprint_ratio),
            ("set_coverage", diag_set_coverage),
            ("set_cv", diag_set_cv),
            ("overfill", diag_overfill),
            ("global_footprint_ratio", footprint_ratio),
            ("global_set_coverage", set_coverage),
            ("global_set_cv", set_cv),
            ("global_overfill", overfill),
            ("window_avg_set_coverage", window_metrics.get("window_avg_set_coverage", np.nan)),
            ("window_avg_footprint_ratio", window_metrics.get("window_avg_footprint_ratio", np.nan)),
            ("window_p95_footprint_ratio", window_metrics.get("window_p95_footprint_ratio", np.nan)),
            ("window_max_footprint_ratio", window_metrics.get("window_max_footprint_ratio", np.nan)),
            ("window_avg_overfill", window_metrics.get("window_avg_overfill", np.nan)),
            ("window_p95_overfill", window_metrics.get("window_p95_overfill", np.nan)),
            ("window_max_overfill", window_metrics.get("window_max_overfill", np.nan)),
            ("window_avg_set_cv", window_metrics.get("window_avg_set_cv", np.nan)),
            ("window_p95_set_cv", window_metrics.get("window_p95_set_cv", np.nan)),
            ("window_max_set_cv", window_metrics.get("window_max_set_cv", np.nan)),
            ("miss_density", miss_density),
            ("miss_dist_long_pct", miss_dist_long_pct),
            ("miss_dist_short_pct", miss_dist_short_pct),
            # The simulator defines a long cache-line recurrence relative to
            # cache capacity in lines.  Keep the exported metadata consistent
            # with that definition; this does not alter the classifier.
            ("miss_dist_threshold", cache_capacity_lines),
            ("miss_dist_basis", miss_dist_basis),
            ("avg_set_miss_distance", miss_dist_avg_set),
            ("avg_line_miss_distance", miss_dist_avg_line),
            ("exec_reuse_distance_threshold", cache_capacity_lines),
            ("long_exec_reuse_ratio", long_exec_reuse_ratio),
            ("mean_exec_reuse_distance", mean_exec_reuse_distance),
            ("repeated_line_ratio", repeated_line_ratio),
            ("repeated_event_ratio", repeated_event_ratio),
            ("dominant_stride_bytes", dominant_stride),
            ("dominant_stride_ratio", dominant_stride_ratio),
            ("large_stride_ratio", large_stride_ratio),
            ("trace_balanced_conflict_score", balanced_conflict),
            ("assoc_conflict_score", assoc_conflict_score),
            ("window_conflict_score", window_conflict_score),
            ("balanced_conflict_score", window_conflict_score),
            ("signed_setcov", signed_scores.get("setcov", 0.0)),
            ("signed_footprint", signed_scores.get("footprint", 0.0)),
            ("signed_overfill", signed_scores.get("overfill", 0.0)),
            ("signed_setcv", signed_scores.get("setcv", 0.0)),
            ("signed_miss_dist", signed_scores.get("miss_dist", 0.0)),
            ("pred_signed_score", pred_signed),
            ("pred_family", pred_family),
            ("pred_confidence", pred_confidence),
            ("gt_capacity_misses", gt_capacity),
            ("gt_conflict_misses", gt_conflict),
            ("gt_compulsory_misses", gt_compulsory),
            ("gt_unknown_misses", gt_unknown),
            ("gt_available", int(gt_available)),
            ("gt_signed", gt_signed),
            ("gt_family", gt_family),
            ("prediction_gt_signed_error", pred_signed - gt_signed if gt_available else np.nan),
            ("prediction_matches_gt_family", int(pred_family == gt_family) if gt_available else np.nan),
        ]
        for key in [
            "assoc_window_size", "assoc_pressure_avg", "assoc_pressure_p95",
            "assoc_pressure_max", "assoc_overfull_set_ratio_avg",
            "assoc_overfull_window_ratio", "assoc_excess_line_ratio_avg",
            "window_footprint_avg", "window_footprint_p95",
        ]:
            rows.append((key, assoc_metrics.get(key, 0.0)))
        for miss_type, count in sorted(self.miss_type_counts.items()):
            rows.append((f"miss_type_{miss_type}", int(count)))
        return pd.DataFrame(rows, columns=["metric", "value"])

    def line_summary_dataframe(self) -> pd.DataFrame:
        rows = []
        total = max(1, self.total_misses)
        for line_num, misses in self.line_counts.most_common():
            object_counts = Counter()
            set_counts = Counter()
            for (obj, ln), cnt in self.object_line_counts.items():
                if ln == line_num:
                    object_counts[obj] += cnt
            for (ln, s), cnt in self.line_set_counts.items():
                if ln == line_num:
                    set_counts[s] += cnt
            window_metrics = self._scope_window_signal_stats(
                line_num,
                self._diag_line_windows,
                self.line_window_signal_count,
                self.line_window_signal_event_count,
                self.line_window_signal_sums,
                self.line_window_signal_sumsq,
                self.line_window_signal_max,
                joint_lines_by_set=self._diag_window_lines_by_set,
                record_joint_pressure=True,
            )
            top_obj = object_counts.most_common(1)[0][0] if object_counts else ""
            data_objects = [obj for obj, _cnt in object_counts.most_common() if obj and obj != "unknown"]
            counts_full = self._counts_full_from_counter(set_counts)
            stride_counter = self.line_stride_counts.get(line_num, Counter())
            dom_stride, dom_count, stride_total = self._dominant_numeric_stride(stride_counter)
            top1 = set_counts.most_common(1)[0][1] if set_counts else 0
            top4 = sum(cnt for _s, cnt in set_counts.most_common(4))
            gt_cols = self._gt_columns_from_counter(self.line_miss_type_counts, line_num)
            row = {
                "line_num": int(line_num),
                "misses": int(misses),
                "miss_pct": safe_div(misses, total) * 100.0,
                "count_estimation_basis": (
                    "fixed_counter_line_table"
                    if self.counter_summary_mode else "exact_per_miss"
                ),
                "unique_sets": len(set_counts),
                "set_coverage": safe_div(len(set_counts), self.cache_sets),
                "overfill": set_concentration_overfill(counts_full) if misses else 1.0,
                "set_cv": safe_div(float(np.std(counts_full)), float(np.mean(counts_full))) if np.mean(counts_full) > 0 else 0.0,
                "hot_set_top1_fraction": safe_div(top1, misses),
                "hot_set_top4_fraction": safe_div(top4, misses),
                "dominant_stride_bytes": dom_stride,
                "dominant_stride_ratio": safe_div(dom_count, stride_total),
                "data_object_count": len(data_objects),
                "data_objects": ", ".join(data_objects[:12]),
                "top_object": top_obj,
            }
            row.update(window_metrics)
            row["counter_count"] = row.get("window_count", 0)
            row["counter_event_count"] = row.get("window_event_count", 0)
            reuse_metrics = self._scope_reuse_metrics("source_line", line_num)
            row.update(self._cheap_scope_prediction_columns(
                int(misses),
                set_counts,
                gt_cols,
                window_metrics,
                scope_type="source_line",
                reuse_metrics=reuse_metrics,
            ))
            row.update(gt_cols)
            rows.append(row)
        return pd.DataFrame(rows)

    def object_summary_dataframe(self) -> pd.DataFrame:
        rows = []
        total = max(1, self.total_misses)
        global_fallback_metrics = self._global_scope_window_fallback_metrics()
        for obj, misses in self.object_counts.most_common():
            set_counts = Counter({s: cnt for (o, s), cnt in self.object_set_counts.items() if o == obj})
            line_counts = Counter({ln: cnt for (o, ln), cnt in self.object_line_counts.items() if o == obj})
            exact_window_metrics = self._scope_window_signal_stats(
                obj,
                self._diag_object_windows,
                self.object_window_signal_count,
                self.object_window_signal_event_count,
                self.object_window_signal_sums,
                self.object_window_signal_sumsq,
                self.object_window_signal_max,
                joint_lines_by_set=self._diag_window_lines_by_set,
                record_joint_pressure=True,
            )
            exact_window_count = int(exact_window_metrics.get("window_count", 0) or 0)
            exact_window_events = int(exact_window_metrics.get("window_event_count", 0) or 0)
            object_counter_coverage = safe_div(exact_window_events, int(misses))
            object_window_reliable = (
                obj == "unknown" or
                object_counter_coverage >= 0.50
            )
            window_metrics = dict(exact_window_metrics)
            window_metrics["window_estimation_basis"] = "exact_object_counters"
            if obj != "unknown" and not object_window_reliable:
                # A late/partial runtime map can leave an object with millions
                # of remapped misses but only a few exact object windows. Using
                # those few tail windows produced the p/wrk2 false-capacity
                # result in Himeno. Fall back to full-program joint counters and
                # keep the exact coverage columns for auditability.
                window_metrics = dict(global_fallback_metrics)
            window_metrics["object_exact_window_count"] = exact_window_count
            window_metrics["object_exact_window_event_count"] = exact_window_events
            window_metrics["object_counter_coverage"] = object_counter_coverage
            window_metrics["object_window_reliable"] = float(object_window_reliable)
            window_metrics["object_used_global_joint_fallback"] = float(
                obj != "unknown" and not object_window_reliable
            )
            counts_full = self._counts_full_from_counter(set_counts)
            stride_counter = self.object_stride_counts.get(obj, Counter())
            dom_stride, dom_count, stride_total = self._dominant_numeric_stride(stride_counter)
            top_line = ""
            if line_counts:
                ln, cnt = line_counts.most_common(1)[0]
                top_line = f"{int(ln)} ({int(cnt)})"
            gt_cols = self._gt_columns_from_counter(self.object_miss_type_counts, obj)
            row = {
                "object": obj,
                "misses": int(misses),
                "miss_pct": safe_div(misses, total) * 100.0,
                "count_estimation_basis": (
                    "stratified_counter_address_estimate"
                    if self.counter_summary_mode else "exact_per_miss"
                ),
                "counter_address_samples": int(self.counter_sample_records_seen),
                "unique_source_lines": len(line_counts),
                "unique_sets": len(set_counts),
                "set_coverage": safe_div(len(set_counts), self.cache_sets),
                "overfill": set_concentration_overfill(counts_full) if misses else 1.0,
                "set_cv": safe_div(float(np.std(counts_full)), float(np.mean(counts_full))) if np.mean(counts_full) > 0 else 0.0,
                "dominant_stride_bytes": dom_stride,
                "dominant_stride_ratio": safe_div(dom_count, stride_total),
                "top_source_line": top_line,
            }
            row.update(window_metrics)
            row["counter_count"] = row.get("window_count", 0)
            row["counter_event_count"] = row.get("window_event_count", 0)
            reuse_metrics = self._scope_reuse_metrics("data_object", obj)
            row.update(self._cheap_scope_prediction_columns(
                int(misses),
                set_counts,
                gt_cols,
                window_metrics,
                scope_type="data_object",
                reuse_metrics=reuse_metrics,
            ))
            row.update(gt_cols)
            rows.append(row)
        return pd.DataFrame(rows)

    def _gt_columns_from_replacement_counter(self, pair_key: Tuple[str, str]) -> Dict[str, Any]:
        src_obj, evicted_obj = pair_key
        capacity = int(self.object_replacement_miss_type_counts.get((src_obj, evicted_obj, "capacity"), 0))
        conflict = int(self.object_replacement_miss_type_counts.get((src_obj, evicted_obj, "conflict"), 0))
        compulsory = int(self.object_replacement_miss_type_counts.get((src_obj, evicted_obj, "compulsory"), 0))
        unknown = int(self.object_replacement_miss_type_counts.get((src_obj, evicted_obj, "unknown"), 0))
        gt_total = capacity + conflict + compulsory + unknown
        cap_conf = capacity + conflict
        return {
            "gt_capacity_misses": capacity,
            "gt_conflict_misses": conflict,
            "gt_compulsory_misses": compulsory,
            "gt_unknown_misses": unknown,
            "gt_capacity_pct": safe_div(capacity, cap_conf) * 100.0,
            "gt_conflict_pct": safe_div(conflict, cap_conf) * 100.0,
            "gt_signed": safe_div(capacity - conflict, cap_conf),
            "gt_known_miss_types": gt_total,
        }

    def _gt_columns_from_line_replacement_counter(self, line_pair_key: Tuple[int, str, str]) -> Dict[str, Any]:
        line_num, src_obj, evicted_obj = line_pair_key
        capacity = int(self.line_replacement_miss_type_counts.get((line_num, src_obj, evicted_obj, "capacity"), 0))
        conflict = int(self.line_replacement_miss_type_counts.get((line_num, src_obj, evicted_obj, "conflict"), 0))
        compulsory = int(self.line_replacement_miss_type_counts.get((line_num, src_obj, evicted_obj, "compulsory"), 0))
        unknown = int(self.line_replacement_miss_type_counts.get((line_num, src_obj, evicted_obj, "unknown"), 0))
        gt_total = capacity + conflict + compulsory + unknown
        cap_conf = capacity + conflict
        return {
            "gt_capacity_misses": capacity,
            "gt_conflict_misses": conflict,
            "gt_compulsory_misses": compulsory,
            "gt_unknown_misses": unknown,
            "gt_capacity_pct": safe_div(capacity, cap_conf) * 100.0,
            "gt_conflict_pct": safe_div(conflict, cap_conf) * 100.0,
            "gt_signed": safe_div(capacity - conflict, cap_conf),
            "gt_known_miss_types": gt_total,
        }

    def replacement_summary_dataframe(self) -> pd.DataFrame:
        """Summarize which data-object misses evicted which data-object lines."""
        rows = []
        total = max(1, int(sum(self.object_replacement_counts.values()) or self.total_misses))
        for pair_key, misses in self.object_replacement_counts.most_common():
            src_obj, evicted_obj = pair_key
            set_counts = Counter({
                s: cnt
                for (src, ev, s), cnt in self.object_replacement_set_counts.items()
                if src == src_obj and ev == evicted_obj
            })
            line_counts = Counter({
                ln: cnt
                for (src, ev, ln), cnt in self.object_replacement_line_counts.items()
                if src == src_obj and ev == evicted_obj
            })
            counter_counts = Counter({
                counter_num: cnt
                for (src, ev, counter_num), cnt in self.object_replacement_counter_counts.items()
                if src == src_obj and ev == evicted_obj
            })
            window_metrics = self._scope_window_signal_stats(
                pair_key,
                self._diag_replacement_windows,
                self.replacement_window_signal_count,
                self.replacement_window_signal_event_count,
                self.replacement_window_signal_sums,
                self.replacement_window_signal_sumsq,
                self.replacement_window_signal_max,
                joint_lines_by_set=self._diag_window_lines_by_set,
                record_joint_pressure=True,
            )
            counts_full = self._counts_full_from_counter(set_counts)
            top_line = ""
            if line_counts:
                ln, cnt = line_counts.most_common(1)[0]
                top_line = f"{int(ln)} ({int(cnt)})"
            top_counter = ""
            if counter_counts:
                cn, cnt = counter_counts.most_common(1)[0]
                top_counter = f"{int(cn)} ({int(cnt)})"
            gt_cols = self._gt_columns_from_replacement_counter(pair_key)
            row = {
                "source_object": src_obj,
                "evicted_object": evicted_obj,
                "relationship": f"{src_obj} replaced {evicted_obj}",
                "self_replacement": int(src_obj == evicted_obj),
                "misses": int(misses),
                "miss_pct": safe_div(misses, total) * 100.0,
                "unique_sets": len(set_counts),
                "set_coverage": safe_div(len(set_counts), self.cache_sets),
                "overfill": set_concentration_overfill(counts_full) if misses else 1.0,
                "set_cv": safe_div(float(np.std(counts_full)), float(np.mean(counts_full))) if np.mean(counts_full) > 0 else 0.0,
                "hot_set_top1_fraction": safe_div(set_counts.most_common(1)[0][1], misses) if set_counts else 0.0,
                "hot_set_top4_fraction": safe_div(sum(cnt for _s, cnt in set_counts.most_common(4)), misses),
                "top_source_line": top_line,
                "top_counter_number": top_counter,
            }
            row.update(window_metrics)
            row["counter_count"] = row.get("window_count", 0)
            row["counter_event_count"] = row.get("window_event_count", 0)
            row.update(self._cheap_scope_prediction_columns(int(misses), set_counts, gt_cols, window_metrics, scope_type="replacement_pair"))
            row["pred_family_based_on_signals"] = row.get("cheap_pred_family", "")
            row["pred_signed_based_on_signals"] = row.get("cheap_pred_signed_score", np.nan)
            row.update(gt_cols)
            rows.append(row)
        return pd.DataFrame(rows)

    def line_replacement_summary_dataframe(self) -> pd.DataFrame:
        """Summarize replacement relationships for each source line.

        This table is the exported version of the GUI "line replacement story":
        it keeps the object arrows tied to a specific source line while still
        comparing the trace-only prediction with independent GT miss_type.
        """
        rows = []
        total_replacements = max(1, int(sum(self.line_replacement_counts.values()) or self.total_misses))
        for line_pair_key, misses in self.line_replacement_counts.most_common():
            line_num, src_obj, evicted_obj = line_pair_key
            set_counts = Counter({
                s: cnt
                for (ln, src, ev, s), cnt in self.line_replacement_set_counts.items()
                if ln == line_num and src == src_obj and ev == evicted_obj
            })
            counter_counts = Counter({
                counter_num: cnt
                for (ln, src, ev, counter_num), cnt in self.line_replacement_counter_counts.items()
                if ln == line_num and src == src_obj and ev == evicted_obj
            })
            window_metrics = self._scope_window_signal_stats(
                line_num,
                self._diag_line_windows,
                self.line_window_signal_count,
                self.line_window_signal_event_count,
                self.line_window_signal_sums,
                self.line_window_signal_sumsq,
                self.line_window_signal_max,
                joint_lines_by_set=self._diag_window_lines_by_set,
                record_joint_pressure=True,
            )
            counts_full = self._counts_full_from_counter(set_counts)
            top_counter = ""
            if counter_counts:
                cn, cnt = counter_counts.most_common(1)[0]
                top_counter = f"{int(cn)} ({int(cnt)})"
            gt_cols = self._gt_columns_from_line_replacement_counter(line_pair_key)
            line_total = int(self.line_counts.get(line_num, 0) or 0)
            top1 = set_counts.most_common(1)[0][1] if set_counts else 0
            top4 = sum(cnt for _s, cnt in set_counts.most_common(4))
            row = {
                "line_num": int(line_num),
                "source_object": src_obj,
                "evicted_object": evicted_obj,
                "relationship": f"line {int(line_num)}: {src_obj} replaced {evicted_obj}",
                "self_replacement": int(src_obj == evicted_obj),
                "misses": int(misses),
                "miss_pct": safe_div(misses, total_replacements) * 100.0,
                "line_total_misses": line_total,
                "line_replacement_share_pct": safe_div(misses, line_total) * 100.0,
                "unique_sets": len(set_counts),
                "set_coverage": safe_div(len(set_counts), self.cache_sets),
                "overfill": set_concentration_overfill(counts_full) if misses else 1.0,
                "set_cv": safe_div(float(np.std(counts_full)), float(np.mean(counts_full))) if np.mean(counts_full) > 0 else 0.0,
                "hot_set_top1_fraction": safe_div(top1, misses),
                "hot_set_top4_fraction": safe_div(top4, misses),
                "top_counter_number": top_counter,
            }
            row.update(window_metrics)
            row["counter_count"] = row.get("window_count", 0)
            row["counter_event_count"] = row.get("window_event_count", 0)
            row.update(self._cheap_scope_prediction_columns(int(misses), set_counts, gt_cols, window_metrics, scope_type="replacement_pair"))
            row["pred_family_based_on_signals"] = row.get("cheap_pred_family", "")
            row["pred_signed_based_on_signals"] = row.get("cheap_pred_signed_score", np.nan)
            row.update(gt_cols)
            rows.append(row)
        return pd.DataFrame(rows)

    def counter_summary_dataframe(self) -> pd.DataFrame:
        if not self.counter_summary_rows:
            return pd.DataFrame()
        return pd.DataFrame(self.counter_summary_rows)

    def replacement_address_samples_dataframe(self) -> pd.DataFrame:
        if not self.replacement_sample_records:
            return pd.DataFrame()
        df = pd.DataFrame(self.replacement_sample_records)
        for col in ["miss_addr", "evicted_addr"]:
            if col in df.columns:
                df[f"{col}_hex"] = df[col].apply(lambda v: hex(int(v)) if pd.notna(v) and int(v) >= 0 else "")
        return df

    def phase_summary_dataframe(self) -> pd.DataFrame:
        rows = []
        total = max(1, self.total_misses)
        for phase in sorted(self.phase_counts):
            misses = self.phase_counts[phase]
            set_counts = Counter({s: cnt for (s, p), cnt in self.set_phase_counts.items() if p == phase})
            counts_full = self._counts_full_from_counter(set_counts)
            line_counts = Counter({ln: cnt for (ln, p), cnt in self.line_phase_counts.items() if p == phase})
            object_counts = Counter({obj: cnt for (obj, p), cnt in self.object_phase_counts.items() if p == phase})
            rows.append({
                "phase": int(phase),
                "seq_start": int(self.phase_seq_min.get(phase, 0)),
                "seq_end": int(self.phase_seq_max.get(phase, 0)),
                "misses": int(misses),
                "miss_pct": safe_div(misses, total) * 100.0,
                "unique_sets": len(set_counts),
                "set_coverage": safe_div(len(set_counts), self.cache_sets),
                "overfill": set_concentration_overfill(counts_full) if misses else 1.0,
                "set_cv": safe_div(float(np.std(counts_full)), float(np.mean(counts_full))) if np.mean(counts_full) > 0 else 0.0,
                "top_line": line_counts.most_common(1)[0][0] if line_counts else "",
                "top_object": object_counts.most_common(1)[0][0] if object_counts else "",
            })
        return pd.DataFrame(rows)

    def counter_pivot_dataframe(self, counter: Counter, row_name: str, col_name: str) -> pd.DataFrame:
        if not counter:
            return pd.DataFrame()
        rows = [{row_name: r, col_name: c, "misses": int(v)} for (r, c), v in counter.items()]
        return pd.DataFrame(rows)

    def finalize_open_counters(self) -> None:
        """Flush any partially filled counter period before exporting tables."""
        if self._assoc_window_events > 0:
            self._record_assoc_window(reset=True)
        if self._diag_window_events > 0:
            self._record_scope_diagnostic_windows(
                self._diag_line_windows,
                self.line_window_signal_count,
                self.line_window_signal_event_count,
                self.line_window_signal_sums,
                self.line_window_signal_sumsq,
                self.line_window_signal_max,
                joint_lines_by_set=self._diag_window_lines_by_set,
                record_joint_pressure=True,
                reset=True,
            )
            self._record_scope_diagnostic_windows(
                self._diag_object_windows,
                self.object_window_signal_count,
                self.object_window_signal_event_count,
                self.object_window_signal_sums,
                self.object_window_signal_sumsq,
                self.object_window_signal_max,
                joint_lines_by_set=self._diag_window_lines_by_set,
                record_joint_pressure=True,
                reset=True,
            )
            self._record_scope_diagnostic_windows(
                self._diag_replacement_windows,
                self.replacement_window_signal_count,
                self.replacement_window_signal_event_count,
                self.replacement_window_signal_sums,
                self.replacement_window_signal_sumsq,
                self.replacement_window_signal_max,
                joint_lines_by_set=self._diag_window_lines_by_set,
                record_joint_pressure=True,
                reset=True,
            )
            self._record_diagnostic_window(reset=True)

    def write_outputs(self, output_dir: str, prefix: str = "online_trace", include_detail_tables: bool = True) -> Dict[str, str]:
        os.makedirs(output_dir, exist_ok=True)
        paths = {}
        self.finalize_open_counters()

        def write_df(name: str, df: pd.DataFrame):
            path = os.path.join(output_dir, f"{prefix}_{name}.csv")
            df.to_csv(path, index=False)
            paths[name] = path

        write_df("metrics", self.summary_metrics_dataframe())
        write_df("line_summary", self.line_summary_dataframe())
        write_df("object_summary", self.object_summary_dataframe())
        write_df("counter_summary", self.counter_summary_dataframe())
        write_df("replacement_summary", self.replacement_summary_dataframe())
        write_df("line_replacement_summary", self.line_replacement_summary_dataframe())
        write_df("phase_summary", self.phase_summary_dataframe())
        if include_detail_tables:
            write_df("line_phase", self.counter_pivot_dataframe(self.line_phase_counts, "line_num", "phase"))
            write_df("set_phase", self.counter_pivot_dataframe(self.set_phase_counts, "set", "phase"))
        sample_df = self.sample_dataframe()
        if not sample_df.empty:
            write_df("sample_events", sample_df)
        replacement_samples = self.replacement_address_samples_dataframe()
        if not replacement_samples.empty:
            write_df("replacement_address_samples", replacement_samples)
        return paths


def parse_var_addrs_and_matrix_range(var_addr_text, matrix_base, matrix_end, matrix_fill_base, matrix_fill_end):
    var_addrs = {}
    for line in var_addr_text.splitlines():
        s = line.strip()
        if not s:
            continue
        m = RE_VAR_ADDR1.match(s) or RE_VAR_ADDR2.match(s)
        if m:
            var_addrs[m.group(1).strip()] = align_addr(int(m.group(2), 16))

    ranges = {}
    def add_range(name, b_txt, e_txt):
        if not b_txt or not e_txt:
            return
        b_txt, e_txt = b_txt.strip().lower(), e_txt.strip().lower()
        if b_txt.startswith("0x") and e_txt.startswith("0x"):
            b, e = align_addr(int(b_txt, 16)), align_addr(int(e_txt, 16))
            if e < b:
                b, e = e, b
            ranges[name] = (b, e)

    add_range("matrix", matrix_base, matrix_end)
    add_range("matrix_fill", matrix_fill_base, matrix_fill_end)
    return var_addrs, ranges


def filter_df_replacement(df, selected_line=None, selected_data=None, var_addrs=None, matrix_ranges=None, data_regions=None, role="either"):
    if df is None or df.empty:
        return pd.DataFrame()

    sub = df.copy()
    if selected_line is not None and "line_num" in sub.columns:
        sub = sub[sub["line_num"] == selected_line]
    if sub.empty:
        return sub

    if selected_data is not None:
        src_mask = ev_mask = None
        if data_regions and selected_data in data_regions:
            if "data_object" in sub.columns and "evicted_data_object" in sub.columns:
                src_mask = sub["data_object"].astype(str) == str(selected_data)
                ev_mask = sub["evicted_data_object"].astype(str) == str(selected_data)
            else:
                src_mask = _object_region_mask(sub, data_regions[selected_data], "miss_addr")
                ev_mask = _object_region_mask(sub, data_regions[selected_data], "evicted_addr")
        elif var_addrs and selected_data in var_addrs:
            base = align_addr(var_addrs[selected_data])
            if "miss_aligned" in sub.columns:
                src_mask = sub["miss_aligned"] == base
            if "evicted_aligned" in sub.columns:
                ev_mask = sub["evicted_aligned"] == base
        elif matrix_ranges and selected_data in matrix_ranges:
            start_b, end_b = matrix_ranges[selected_data]
            if "miss_aligned" in sub.columns:
                src_mask = (sub["miss_aligned"] >= start_b) & (sub["miss_aligned"] <= end_b)
            if "evicted_aligned" in sub.columns:
                ev_mask = (sub["evicted_aligned"] >= start_b) & (sub["evicted_aligned"] <= end_b)

        if src_mask is not None:
            if role == "src":
                sub = sub[src_mask]
            elif role == "evicted" and ev_mask is not None:
                sub = sub[ev_mask]
            elif ev_mask is not None:
                sub = sub[src_mask | ev_mask]
            else:
                sub = sub[src_mask]

    return sub


def _hit_miss_scope_summary(
    scope_df: pd.DataFrame,
    total_misses: int,
    cache_sets: int,
    cache_ways: int,
    label: str,
    note: str,
) -> Dict[str, Any]:
    """Summarize exact miss rows plus estimated hit-gap context for one scope.

    The trace is miss-oriented. Miss counts are exact for the scope, while hit
    counts are estimated from hits_since_last attached to the misses in that
    scope. For filtered source-line or data-structure views, this is execution
    context around those misses, not proof that every intervening hit belongs to
    the same line or data object.
    """
    empty = {
        "label": label,
        "note": note,
        "available": False,
        "misses": 0,
        "estimated_hits": 0.0,
        "estimated_accesses": 0.0,
        "hit_ratio": 0.0,
        "miss_density": 0.0,
        "miss_share_of_program": 0.0,
        "seq_span": 0,
        "misses_per_1k_seq": 0.0,
        "mean_hits_since_last": np.nan,
        "median_hits_since_last": np.nan,
        "miss_burstiness_cv": 0.0,
        "unique_lines": 0,
        "footprint_ratio": 0.0,
        "set_coverage": 0.0,
        "overfill": 1.0,
        "set_cv": 0.0,
        "assoc_pressure_p95": 0.0,
        "assoc_overfull_set_ratio_avg": 0.0,
        "balanced_conflict_score": 0.0,
        "dominant_stride_bytes": np.nan,
        "dominant_stride_ratio": 0.0,
        "stride_interpretation": "unavailable",
        "spatial_utilization": 1.0,
        "hot_set_top1_fraction": 0.0,
        "hot_set_top4_fraction": 0.0,
        "long_exec_reuse_ratio": 0.0,
        "long_reuse_ratio": 0.0,
        "repeated_line_ratio": 0.0,
        "repeated_event_ratio": 0.0,
    }
    if scope_df is None or scope_df.empty:
        return empty

    g = add_derived_columns(scope_df)
    metrics = compute_enhanced_metrics_for_slice(g, cache_sets, cache_ways)
    misses = int(len(g))
    hits = float(metrics.get("estimated_hits_since_last_sum", 0.0) or 0.0)
    accesses = float(metrics.get("estimated_accesses_from_hit_gaps", misses + hits) or (misses + hits))
    seq_span = int(metrics.get("seq_span", 0) or 0)

    out = dict(empty)
    out.update({
        "available": True,
        "misses": misses,
        "estimated_hits": hits,
        "estimated_accesses": accesses,
        "hit_ratio": safe_div(hits, accesses),
        "miss_density": safe_div(misses, accesses),
        "miss_share_of_program": safe_div(misses, total_misses),
        "seq_span": seq_span,
        "misses_per_1k_seq": safe_div(misses, max(1, seq_span)) * 1000.0,
        "mean_hits_since_last": metrics.get("mean_hits_since_last", np.nan),
        "median_hits_since_last": metrics.get("median_hits_since_last", np.nan),
        "miss_burstiness_cv": metrics.get("miss_burstiness_cv", 0.0),
        "unique_lines": int(metrics.get("unique_lines", 0) or 0),
        "footprint_ratio": float(metrics.get("footprint_ratio", 0.0) or 0.0),
        "set_coverage": float(metrics.get("set_coverage", 0.0) or 0.0),
        "overfill": float(metrics.get("overfill", 1.0) or 1.0),
        "set_cv": float(metrics.get("set_cv", 0.0) or 0.0),
        "assoc_pressure_p95": float(metrics.get("assoc_pressure_p95", 0.0) or 0.0),
        "assoc_overfull_set_ratio_avg": float(metrics.get("assoc_overfull_set_ratio_avg", 0.0) or 0.0),
        "balanced_conflict_score": float(metrics.get("balanced_conflict_score", 0.0) or 0.0),
        "dominant_stride_bytes": metrics.get("dominant_stride_bytes", np.nan),
        "dominant_stride_ratio": float(metrics.get("dominant_stride_ratio", 0.0) or 0.0),
        "stride_interpretation": metrics.get("stride_interpretation", "unavailable"),
        "spatial_utilization": float(metrics.get("spatial_utilization", 1.0) or 1.0),
        "hot_set_top1_fraction": float(metrics.get("hot_set_top1_fraction", 0.0) or 0.0),
        "hot_set_top4_fraction": float(metrics.get("hot_set_top4_fraction", 0.0) or 0.0),
        "long_exec_reuse_ratio": float(metrics.get("long_exec_reuse_ratio", 0.0) or 0.0),
        "long_reuse_ratio": float(metrics.get("long_reuse_ratio", 0.0) or 0.0),
        "repeated_line_ratio": float(metrics.get("repeated_line_ratio", 0.0) or 0.0),
        "repeated_event_ratio": float(metrics.get("repeated_event_ratio", 0.0) or 0.0),
    })
    return out


def compute_hit_miss_context(
    df: pd.DataFrame,
    selected_line: Optional[int] = None,
    selected_data: Optional[str] = None,
    var_addrs: Optional[Dict[str, int]] = None,
    matrix_ranges: Optional[Dict[str, Tuple[int, int]]] = None,
    data_regions: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    cache_sets: int = 64,
    cache_ways: int = 12,
) -> Dict[str, Any]:
    """Build whole-program and filtered hit/miss context summaries."""
    if df is None or df.empty:
        return {"sections": [], "notes": ["No trace data loaded."]}

    full = add_derived_columns(df)
    total_misses = int(len(full))
    sections: List[Dict[str, Any]] = []

    sections.append(_hit_miss_scope_summary(
        full, total_misses, cache_sets, cache_ways,
        "Whole program",
        "Misses are exact. Hits are estimated from the sum of hits_since_last across the full miss trace.",
    ))

    if selected_line is not None:
        line_df = filter_df_replacement(full, selected_line=selected_line, role="either")
        sections.append(_hit_miss_scope_summary(
            line_df, total_misses, cache_sets, cache_ways,
            f"Source line {selected_line}",
            "Line misses are exact. Hit count is hit-gap context around misses on this line, not exact line-owned hits.",
        ))
    else:
        sections.append(_hit_miss_scope_summary(
            pd.DataFrame(), total_misses, cache_sets, cache_ways,
            "Source line",
            "No source line is selected. Click a source line to estimate hit/miss context for that line.",
        ))

    if selected_data is not None:
        data_df = filter_df_replacement(
            full, selected_line=None, selected_data=selected_data,
            var_addrs=var_addrs, matrix_ranges=matrix_ranges, data_regions=data_regions, role="src",
        )
        sections.append(_hit_miss_scope_summary(
            data_df, total_misses, cache_sets, cache_ways,
            f"Data structure {selected_data}",
            "Data-structure misses are exact for matching miss addresses. Hit count is hit-gap context around those misses.",
        ))
    else:
        sections.append(_hit_miss_scope_summary(
            pd.DataFrame(), total_misses, cache_sets, cache_ways,
            "Data structure",
            "No data structure is selected. Select one from the Data Structures panel to estimate its hit/miss context.",
        ))

    if selected_line is not None or selected_data is not None:
        current_df = filter_df_replacement(
            full, selected_line=selected_line, selected_data=selected_data,
            var_addrs=var_addrs, matrix_ranges=matrix_ranges,
            data_regions=data_regions,
            role="src" if selected_data else "either",
        )
        label_bits = []
        if selected_line is not None:
            label_bits.append(f"line {selected_line}")
        if selected_data is not None:
            label_bits.append(str(selected_data))
        sections.append(_hit_miss_scope_summary(
            current_df, total_misses, cache_sets, cache_ways,
            "Current filter: " + " + ".join(label_bits),
            "Current-filter misses are exact. Hit count is contextual and should be interpreted as local execution density.",
        ))

    return {
        "sections": sections,
        "notes": [
            "This is a miss-oriented trace. Miss counts are exact rows in the trace.",
            "Estimated hits are derived from hits_since_last. For filtered scopes, this is execution context around matching misses, not exact hit attribution.",
            "For exact per-line or per-data hit rates, Cachegrind should emit aggregate hit counters by line/data region.",
        ],
    }


# =============================================================================
# MISS DISTANCE - Based on set reuse
# =============================================================================
def compute_miss_distance_by_set(
    sets: List[int],
    miss_ids: List[int],
    cache_capacity: int,
    cache_ways: int,
) -> Dict[str, Any]:
    """
    Compute miss distance based on when a SET was last accessed.

    For CONFLICT: same sets accessed repeatedly with short intervals
    For CAPACITY: sets accessed with long intervals
    """
    n = len(sets)
    if n < 2:
        return {
            "set_distances": [],
            "line_distances": [],
            "long_pct": 50.0,
            "short_pct": 50.0,
            "threshold": cache_ways * 2,
            "classification": "unknown",
            "avg_set_distance": 0,
            "avg_line_distance": 0,
            "no_reuse": True,
        }

    last_set_access: Dict[int, int] = {}
    set_distances: List[int] = []

    last_line_access: Dict[int, int] = {}
    line_distances: List[int] = []

    for t in range(n):
        s = sets[t]
        line_id = miss_ids[t] if t < len(miss_ids) else -1

        if s in last_set_access:
            dist = t - last_set_access[s]
            set_distances.append(dist)
        last_set_access[s] = t

        if line_id >= 0 and line_id in last_line_access:
            dist = t - last_line_access[line_id]
            line_distances.append(dist)
        if line_id >= 0:
            last_line_access[line_id] = t

    distances = set_distances if set_distances else line_distances

    if not distances:
        return {
            "set_distances": [],
            "line_distances": [],
            "long_pct": 80.0,
            "short_pct": 20.0,
            "threshold": cache_ways * 2,
            "classification": "capacity",
            "avg_set_distance": 0,
            "avg_line_distance": 0,
            "no_reuse": True,
        }

    threshold = cache_ways * 2

    short_count = sum(1 for d in distances if d <= threshold)
    long_count = sum(1 for d in distances if d > threshold)
    total = len(distances)

    short_pct = 100.0 * short_count / total
    long_pct = 100.0 * long_count / total

    if short_pct >= 60:
        classification = "conflict"
    elif long_pct >= 60:
        classification = "capacity"
    else:
        classification = "mixed"

    return {
        "set_distances": set_distances,
        "line_distances": line_distances,
        "long_pct": long_pct,
        "short_pct": short_pct,
        "threshold": threshold,
        "classification": classification,
        "avg_set_distance": float(np.mean(set_distances)) if set_distances else 0,
        "avg_line_distance": float(np.mean(line_distances)) if line_distances else 0,
        "no_reuse": False,
    }


# =============================================================================
# CORE SIGNAL COMPUTATION
# =============================================================================
def compute_all_window_stats(
    sets: List[int],
    miss_ids: List[int],
    evicted_ids: List[int],
    cache_sets: int,
    cache_ways: int,
    window_size: int,
    addresses: List[int] = None,  # NEW PARAMETER
    cache_line_size: int = 64
) -> Tuple[List[Dict], Dict]:
    """
    Compute windowed statistics with CORRECT footprint calculation.

    Parameters:
        sets: List of cache set numbers for each miss
        miss_ids: List of miss IDs (sequential counter)
        evicted_ids: List of evicted line IDs
        cache_sets: Number of cache sets
        cache_ways: Cache associativity
        window_size: Size of analysis window
        addresses: List of memory addresses (IMPORTANT for footprint!)
        cache_line_size: Size of cache line in bytes (default 64)

    Returns:
        window_stats: List of per-window statistics
        agg: Aggregated statistics
    """

    _EMPTY_AGG = {
        "num_windows": 0,
        "avg_setcov": 0, "std_setcov": 0,
        "avg_footprint": 0, "std_footprint": 0,
        "avg_overfill": 1, "std_overfill": 0,
        "avg_cv": 0, "std_cv": 0,
        "avg_self_rate": 0, "avg_young_rate": 0,
        "max_footprint": 0, "max_overfill": 1,
        "p95_setcov": 0, "p95_footprint": 0, "p95_overfill": 1, "p95_cv": 0,
        "diag_setcov": 0, "diag_footprint": 0, "diag_overfill": 1, "diag_cv": 0,
        "diag_self_rate": 0, "diag_young_rate": 0,
        "global_footprint": 0, "global_setcov": 0, "global_overfill": 1, "global_cv": 0,
        "global_self_rate": 0, "global_young_rate": 0,
        "total_unique_lines": 0,
        **_empty_assoc_pressure_metrics(window_size),
    }
    n = len(sets)
    if n == 0:
        return [], dict(_EMPTY_AGG)

    cache_capacity = cache_sets * cache_ways
    window_stats = []

    # Process each window
    for start in range(0, n, window_size):
        end = min(start + window_size, n)

        window_sets = sets[start:end]
        window_miss_ids = miss_ids[start:end] if miss_ids else []
        window_evicted_ids = evicted_ids[start:end] if evicted_ids else []
        window_addrs = addresses[start:end] if addresses else []

        # === SET COVERAGE ===
        unique_sets = len(set(window_sets))
        setcov = unique_sets / cache_sets if cache_sets > 0 else 0

        # === FOOTPRINT (FIXED!) ===
        if window_addrs and len(window_addrs) > 0:
            # CORRECT: Use actual addresses to count unique cache lines
            cache_lines = [addr // cache_line_size for addr in window_addrs if addr != 0]
            unique_lines = len(set(cache_lines)) if cache_lines else 0
        else:
            # FALLBACK: Estimate from unique sets (not ideal but better than miss_id)
            # Assume each set has ~cache_ways unique lines on average
            unique_lines = unique_sets * min(cache_ways, len(window_sets) // max(unique_sets, 1))

        # Second fallback: use miss_ids (miss_addr // cache_line_size) when addresses produce 0
        if unique_lines == 0 and window_miss_ids:
            unique_lines = len(set(mid for mid in window_miss_ids if mid != 0))

        footprint = unique_lines / cache_capacity if cache_capacity > 0 else 0

        if window_addrs:
            assoc_window_lines = [int(addr) // cache_line_size if int(addr) >= 0 else -1 for addr in window_addrs]
        else:
            assoc_window_lines = [int(mid) if int(mid) >= 0 else -1 for mid in window_miss_ids]
        assoc_window = compute_windowed_associativity_pressure(
            window_sets,
            assoc_window_lines,
            cache_sets,
            cache_ways,
            max(1, len(window_sets)),
        )

        # === OVERFILL + SET CV ===
        # Overfill is a relative set-imbalance factor, not raw events per way.
        # Balanced capacity pressure should be near 1.0 even on long traces.
        # Include all sets (including zeros) for both overfill and CV.  The
        # overfill helper uses p95 for broad distributions, but falls back to
        # max/expected when a tiny number of sets are hot and p95 would be zero.
        if cache_sets > 0 and len(window_sets) > 0:
            counts_full = np.zeros(cache_sets, dtype=float)
            for s in window_sets:
                if 0 <= s < cache_sets:
                    counts_full[s] += 1
            overfill = set_concentration_overfill(counts_full)
            mean_count = float(np.mean(counts_full))
            std_dev = float(np.std(counts_full))
            cv = std_dev / mean_count if mean_count > 0 else 0.0
        else:
            overfill = 1.0
            cv = 0.0

        # === SELF-EVICTION & YOUNG-EVICTION ===
        self_evicts = 0
        young_evicts = 0
        total_evicts = 0

        if window_miss_ids and window_evicted_ids:
            # Rolling sequential approach: update the recent-access map as we go,
            # so age is measured from the most recent access BEFORE the eviction.
            # This correctly identifies young evictions in conflict patterns
            # (where evicted lines were loaded just 1-2 events ago) while
            # correctly giving near-zero for capacity patterns (age >> cache_ways).
            recent_access = {}
            for i in range(len(window_miss_ids)):
                mid = window_miss_ids[i]
                evicted = window_evicted_ids[i] if i < len(window_evicted_ids) else None

                if evicted is not None and evicted > 0:
                    total_evicts += 1

                    # Self-eviction: evicted line is same as current miss
                    if evicted == mid:
                        self_evicts += 1

                    # Young eviction: evicted line was accessed recently before this event.
                    # Threshold cache_ways * 2 captures tight-cycling conflict patterns
                    # (evicted within one or two full-set replacements) while excluding
                    # capacity patterns where lines are evicted after hundreds of events.
                    if evicted in recent_access:
                        age = i - recent_access[evicted]
                        if 0 < age <= cache_ways * 2:
                            young_evicts += 1

                # Update recent access AFTER checking eviction so age is computed
                # from the previous access, not the current one.
                recent_access[mid] = i

        self_rate = self_evicts / total_evicts if total_evicts > 0 else 0
        young_rate = young_evicts / total_evicts if total_evicts > 0 else 0
        window_signed = _window_calibrated_primary_scores(
            setcov=setcov,
            footprint=footprint,
            overfill=overfill,
            setcv=cv,
            miss_dist_long_pct=50.0,
            window_size=window_size,
            cache_sets=cache_sets,
            cache_ways=cache_ways,
            window_event_count=len(window_sets),
        )

        window_stats.append({
            "start": start,
            "end": end,
            "setcov": setcov,
            "footprint": footprint,
            "overfill": overfill,
            "cv": cv,
            "self_rate": self_rate,
            "young_rate": young_rate,
            "unique_lines": unique_lines,
            "unique_sets": unique_sets,
            "assoc_pressure": assoc_window.get("assoc_pressure_p95", 0.0),
            "assoc_overfull_set_ratio": assoc_window.get("assoc_overfull_set_ratio_avg", 0.0),
            "assoc_excess_line_ratio": assoc_window.get("assoc_excess_line_ratio_avg", 0.0),
            "signed_setcov": float(window_signed.get("setcov", 0.0)),
            "signed_footprint": float(window_signed.get("footprint", 0.0)),
            "signed_overfill": float(window_signed.get("overfill", 0.0)),
            "signed_cv": float(window_signed.get("setcv", 0.0)),
        })

    # === AGGREGATE STATISTICS ===
    if window_stats:
        num_windows = len(window_stats)

        fp_vals = [w["footprint"] for w in window_stats]
        of_vals = [w["overfill"] for w in window_stats]
        sc_vals = [w["setcov"] for w in window_stats]
        cv_vals = [w["cv"] for w in window_stats]
        assoc_vals = [w.get("assoc_pressure", 0.0) for w in window_stats]

        def _std(vals):
            if len(vals) < 2:
                return 0.0
            mean = sum(vals) / len(vals)
            return (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5

        agg = {
            "num_windows": num_windows,
            "avg_setcov": sum(sc_vals) / num_windows,
            "std_setcov": _std(sc_vals),
            "avg_footprint": sum(fp_vals) / num_windows,
            "std_footprint": _std(fp_vals),
            "avg_overfill": sum(of_vals) / num_windows,
            "std_overfill": _std(of_vals),
            "avg_cv": sum(cv_vals) / num_windows,
            "std_cv": _std(cv_vals),
            "avg_self_rate": sum(w["self_rate"] for w in window_stats) / num_windows,
            "avg_young_rate": sum(w["young_rate"] for w in window_stats) / num_windows,
            "max_footprint": max(fp_vals),
            "max_overfill": max(of_vals),
            "p95_setcov": float(np.percentile(sc_vals, 95)),
            "p95_footprint": float(np.percentile(fp_vals, 95)),
            "p95_overfill": float(np.percentile(of_vals, 95)),
            "p95_cv": float(np.percentile(cv_vals, 95)),
            "avg_assoc_pressure": sum(assoc_vals) / num_windows if num_windows else 0.0,
            "max_assoc_pressure": max(assoc_vals) if assoc_vals else 0.0,
        }

        # Global footprint (across entire trace, using the union of all unique cache lines).
        # Try addresses first, then miss_ids (= miss_addr // cache_line_size), then fall back
        # to the per-window average so the caller always has a usable value.
        all_cache_lines: set = set()
        if addresses:
            all_cache_lines = set(addr // cache_line_size for addr in addresses if addr != 0)
        if not all_cache_lines and miss_ids:
            # miss_ids are miss_addr // cache_line_size — equivalent to cache line IDs
            all_cache_lines = set(mid for mid in miss_ids if mid > 0)
        if all_cache_lines:
            agg["total_unique_lines"] = len(all_cache_lines)
            agg["global_footprint"] = len(all_cache_lines) / cache_capacity if cache_capacity > 0 else 0
        else:
            # No valid address data: fall back to per-window average, and estimate
            # the unique-line count from the footprint so downstream remedy evidence
            # does not incorrectly report a zero working set.
            agg["global_footprint"] = agg["avg_footprint"]
            agg["total_unique_lines"] = int(round(agg["global_footprint"] * cache_capacity)) if cache_capacity > 0 else 0

        # Global set coverage
        all_sets_global = set(sets)
        agg["global_setcov"] = len(all_sets_global) / cache_sets if cache_sets > 0 else 0

        # Global overfill and CV over all sets, including zero-count sets.
        if cache_sets > 0 and len(sets) > 0:
            counts_full_global = np.zeros(cache_sets, dtype=float)
            for s in sets:
                if 0 <= s < cache_sets:
                    counts_full_global[s] += 1
            agg["global_overfill"] = set_concentration_overfill(counts_full_global)
            mean_c = float(np.mean(counts_full_global))
            std_c = float(np.std(counts_full_global))
            agg["global_cv"] = std_c / mean_c if mean_c > 0 else 0.0
        else:
            agg["global_overfill"] = 1.0
            agg["global_cv"] = 0.0
        agg["num_unique_sets"] = int(len(set(s for s in sets if 0 <= s < cache_sets))) if cache_sets > 0 else len(set(sets))

        assoc_source_lines = []
        if addresses:
            assoc_source_lines = [int(addr) // cache_line_size if int(addr) >= 0 else -1 for addr in addresses]
        elif miss_ids:
            assoc_source_lines = [int(mid) if int(mid) >= 0 else -1 for mid in miss_ids]
        assoc_metrics = compute_windowed_associativity_pressure(
            sets,
            assoc_source_lines,
            cache_sets,
            cache_ways,
            window_size,
        )
        agg.update(assoc_metrics)

        # Global self-eviction and young-eviction rates (computed over the entire trace so that
        # per-phase proportions are naturally weighted by the number of eviction events, not by
        # the number of windows).
        total_evicts_global = 0
        self_evicts_global = 0
        young_evicts_global = 0
        if miss_ids and evicted_ids:
            recent_access_global: dict = {}
            for i in range(len(miss_ids)):
                mid = miss_ids[i]
                evicted = evicted_ids[i] if i < len(evicted_ids) else None
                if evicted is not None and evicted > 0:
                    total_evicts_global += 1
                    if evicted == mid:
                        self_evicts_global += 1
                    if evicted in recent_access_global:
                        age = i - recent_access_global[evicted]
                        if 0 < age <= cache_ways * 2:
                            young_evicts_global += 1
                recent_access_global[mid] = i
        agg["global_self_rate"] = self_evicts_global / total_evicts_global if total_evicts_global > 0 else 0
        agg["global_young_rate"] = young_evicts_global / total_evicts_global if total_evicts_global > 0 else 0

        # Signed score views for both window-averaged and global metrics.
        agg["signed_avg_setcov"] = float(np.mean([w["signed_setcov"] for w in window_stats])) if window_stats else 0.0
        agg["signed_avg_footprint"] = float(np.mean([w["signed_footprint"] for w in window_stats])) if window_stats else 0.0
        agg["signed_avg_overfill"] = float(np.mean([w["signed_overfill"] for w in window_stats])) if window_stats else 0.0
        agg["signed_avg_cv"] = float(np.mean([w["signed_cv"] for w in window_stats])) if window_stats else 0.0

        # Primary diagnosis is now window-first.  Global values remain useful
        # descriptive context, but they can hide phase-local conflicts.
        agg["diag_setcov"] = agg["avg_setcov"]
        agg["diag_footprint"] = agg["p95_footprint"]
        agg["diag_overfill"] = agg["p95_overfill"]
        agg["diag_cv"] = agg["p95_cv"]
        agg["diag_self_rate"] = agg["avg_self_rate"]
        agg["diag_young_rate"] = agg["avg_young_rate"]
        diag_signed = _window_calibrated_primary_scores(
            setcov=agg["diag_setcov"],
            footprint=agg["diag_footprint"],
            overfill=agg["diag_overfill"],
            setcv=agg["diag_cv"],
            miss_dist_long_pct=50.0,
            window_size=window_size,
            cache_sets=cache_sets,
            cache_ways=cache_ways,
            window_event_count=window_size,
        )
        agg["signed_diag_setcov"] = float(diag_signed.get("setcov", 0.0))
        agg["signed_diag_footprint"] = float(diag_signed.get("footprint", 0.0))
        agg["signed_diag_overfill"] = float(diag_signed.get("overfill", 0.0))
        agg["signed_diag_cv"] = float(diag_signed.get("setcv", 0.0))
        agg["score_calibration"] = str(diag_signed.get("score_calibration", "counter_window"))
        agg["score_window_max_footprint"] = float(diag_signed.get("window_max_observable_footprint", np.nan))
        agg["score_balanced_overfill_limit"] = float(diag_signed.get("window_balanced_overfill_limit", np.nan))
        agg["score_balanced_setcv_limit"] = float(diag_signed.get("window_balanced_setcv_limit", np.nan))

        agg["signed_global_setcov"] = map_linear_signed(agg["global_setcov"], center=0.45, half_range=0.35, reverse=False)
        agg["signed_global_footprint"] = map_linear_signed(agg["global_footprint"], center=1.00, half_range=1.00, reverse=False)
        agg["signed_global_overfill"] = map_log_signed(agg["global_overfill"], center=2.0, half_range_log2=1.5, reverse=True)
        agg["signed_global_cv"] = map_log_signed(max(agg["global_cv"], 1e-9), center=1.0, half_range_log2=1.5, reverse=True)
    else:
        agg = dict(_EMPTY_AGG)

    return window_stats, agg


def get_outlier_windows(window_stats, top_n=5, method="anomaly"):
    if not window_stats:
        return []
    if method == "conflict":
        scored = [(ws, ws.overfill_zscore + ws.set_cv_zscore) for ws in window_stats]
    elif method == "capacity":
        scored = [(ws, ws.footprint_zscore + ws.setcov_zscore) for ws in window_stats]
    else:
        scored = [(ws, ws.anomaly_score) for ws in window_stats]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [ws for ws, _ in scored[:top_n]]


def window_indicator_windows(sets, cache_sets, window_size):
    windows = []
    n = len(sets)
    if window_size <= 0 or n == 0 or cache_sets <= 0:
        return windows
    w = max(1, window_size)
    for i in range(0, n, w):
        j = min(i + w, n)
        sub = sets[i:j]
        uniq = len(set(sub))
        cov = uniq / cache_sets
        label = "capacity" if cov >= 0.8 else "conflict" if cov < 0.3 else "mixed"
        windows.append(WindowResult(idx=len(windows), start=i, end=j, unique_sets=uniq, coverage=cov, label=label))
    return windows


def setcoverage_avg(sets, cache_sets, K):
    wins = window_indicator_windows(sets, cache_sets, K)
    return float(np.mean([w.coverage for w in wins])) if wins else 0.0


def compute_windowed_miss_distance(line_ids, window_size, cache_capacity):
    return compute_miss_distance_by_set([], line_ids, cache_capacity, 8)


# =============================================================================
# COMBINED SCORE - EQUAL PRIMARY-SIGNAL MEAN
# =============================================================================


def compute_combined_score(
    setcov: float,
    footprint: float,
    overfill: float,
    setcv: float,
    miss_dist_long_pct: float,
    self_evict_rate: float,
    young_evict_rate: float,
    window_size: int,
    cache_ways: int,
    cache_sets: Optional[int] = None,
    window_event_count: Optional[float] = None,
    score_mode: str = "global",
) -> Tuple[float, Dict[str, float]]:
    """
    Compute a signed capacity-vs-conflict score in [-1, 1].

    +1  => strongly capacity-like
     0  => mixed / uncertain
    -1  => strongly conflict-like

    The final numeric score is the arithmetic mean of the 5 primary signals:
    setcov, footprint, overfill, setcv, and miss_dist. Equal weighting keeps the
    combination transparent and avoids introducing empirical weight parameters.

    self_evict and young_evict are kept as supporting indicators only.
    """
    scores: Dict[str, Any] = {}

    use_window_calibration = (
        str(score_mode or "").lower() in {"window", "windowed", "counter", "counter_window"} and
        cache_sets is not None and
        int(cache_sets or 0) > 0 and
        int(cache_ways or 0) > 0
    )

    if use_window_calibration:
        scores.update(_window_calibrated_primary_scores(
            setcov=setcov,
            footprint=footprint,
            overfill=overfill,
            setcv=setcv,
            miss_dist_long_pct=miss_dist_long_pct,
            window_size=window_size,
            cache_sets=int(cache_sets or 1),
            cache_ways=int(cache_ways or 1),
            window_event_count=window_event_count,
        ))
    else:
        # Direct raw-to-signed mappings for global/non-windowed analysis.
        scores["setcov"] = map_linear_signed(setcov, center=0.45, half_range=0.35, reverse=False)
        scores["footprint"] = map_linear_signed(footprint, center=1.00, half_range=1.00, reverse=False)
        scores["overfill"] = map_log_signed(overfill, center=2.0, half_range_log2=1.5, reverse=True)
        scores["setcv"] = map_log_signed(max(setcv, 1e-9), center=1.0, half_range_log2=1.5, reverse=True)
        scores["miss_dist"] = map_linear_signed(miss_dist_long_pct, center=50.0, half_range=30.0, reverse=False)
        scores["score_calibration"] = "global"

    # Supporting indicators only
    scores["self_evict"] = map_linear_signed(self_evict_rate, center=0.05, half_range=0.05, reverse=False)
    scores["young_evict"] = map_linear_signed(young_evict_rate, center=0.05, half_range=0.05, reverse=True)

    primary_signal_names = ["setcov", "footprint", "overfill", "setcv", "miss_dist"]
    combined = clip_signed(
        sum(float(scores[name]) for name in primary_signal_names) /
        float(len(primary_signal_names))
    )

    reasons = []
    if footprint >= 2.0:
        reasons.append(f"footprint {footprint:.2f}x cache")
    if setcov <= 0.15:
        reasons.append(f"very low set coverage {setcov:.3f}")
    if overfill >= 6.0:
        reasons.append(f"high overfill {overfill:.2f}x")
    if setcv >= 2.0:
        reasons.append(f"high setCV {setcv:.2f}")
    if miss_dist_long_pct >= 70:
        reasons.append(f"long miss-distance recurrence {miss_dist_long_pct:.1f}%")
    elif miss_dist_long_pct <= 30:
        reasons.append(f"short miss-distance recurrence {miss_dist_long_pct:.1f}%")
    if self_evict_rate > 0:
        reasons.append(f"self-evict {self_evict_rate:.4f} (supporting)")
    if young_evict_rate > 0:
        reasons.append(f"young-evict {young_evict_rate:.4f} (supporting)")

    scores["weights"] = {name: 1.0 for name in primary_signal_names}
    scores["combination_method"] = "arithmetic_mean"
    scores["combined_final"] = combined
    scores["combined_label"] = signed_score_label(combined)
    if reasons:
        scores["reason"] = "; ".join(reasons)

    return combined, scores


def compute_signal_agreement_detailed(
    setcov: float,
    footprint: float,
    overfill: float,
    setcv: float,
    miss_dist_long_pct: float,
    self_evict_rate: float,
    young_evict_rate: float,
    cache_sets: Optional[int] = None,
    cache_ways: Optional[int] = None,
    window_size: Optional[int] = None,
    window_event_count: Optional[float] = None,
    score_mode: str = "global",
) -> Dict:
    """
    Analyze signal agreement with detailed interpretation.
    """

    signals = {
        "setcov": setcov,
        "footprint": footprint,
        "overfill": overfill,
        "setcv": setcv,
        "miss_dist": miss_dist_long_pct,
        "self_evict": self_evict_rate * 100,
        "young_evict": young_evict_rate * 100,
    }

    if (
        str(score_mode or "").lower() in {"window", "windowed", "counter", "counter_window"} and
        cache_sets is not None and cache_ways is not None and window_size is not None
    ):
        combined, signed_scores = compute_combined_score(
            setcov=setcov,
            footprint=footprint,
            overfill=overfill,
            setcv=setcv,
            miss_dist_long_pct=miss_dist_long_pct,
            self_evict_rate=self_evict_rate,
            young_evict_rate=young_evict_rate,
            window_size=int(window_size),
            cache_ways=int(cache_ways),
            cache_sets=int(cache_sets),
            window_event_count=window_event_count,
            score_mode="counter",
        )
        interpretations = []
        capacity_votes = 0
        conflict_votes = 0
        capacity_strong = 0
        conflict_strong = 0

        def add_signed(name: str, raw_text: str, score: float) -> None:
            nonlocal capacity_votes, conflict_votes, capacity_strong, conflict_strong
            score = float(score)
            if score >= 0.6:
                interpretations.append((name, "CAPACITY", "strong", f"{raw_text}; signed={score:+.2f}"))
                capacity_votes += 1
                capacity_strong += 1
            elif score >= 0.2:
                interpretations.append((name, "CAPACITY", "weak", f"{raw_text}; signed={score:+.2f}"))
                capacity_votes += 1
            elif score <= -0.6:
                interpretations.append((name, "CONFLICT", "strong", f"{raw_text}; signed={score:+.2f}"))
                conflict_votes += 1
                conflict_strong += 1
            elif score <= -0.2:
                interpretations.append((name, "CONFLICT", "weak", f"{raw_text}; signed={score:+.2f}"))
                conflict_votes += 1
            else:
                interpretations.append((name, "NEUTRAL", "weak", f"{raw_text}; signed={score:+.2f}"))

        add_signed("SetCov", f"{setcov:.2f} set coverage", signed_scores.get("setcov", 0.0))
        add_signed("Footprint", f"{footprint:.2f}x cache in the counter window", signed_scores.get("footprint", 0.0))
        add_signed("Overfill", f"{overfill:.2f}x set concentration", signed_scores.get("overfill", 0.0))
        add_signed("SetCV", f"{setcv:.2f} set-count CV", signed_scores.get("setcv", 0.0))
        add_signed("MissDist", f"{miss_dist_long_pct:.0f}% long miss-stream recurrence", signed_scores.get("miss_dist", 0.0))

        if self_evict_rate * 100 >= 5.0:
            interpretations.append(("SelfEvict", "CAPACITY", "supporting", f"{self_evict_rate*100:.1f}% supporting only"))
        else:
            interpretations.append(("SelfEvict", "NEUTRAL", "supporting", f"{self_evict_rate*100:.1f}% supporting only"))
        if young_evict_rate * 100 >= 5.0:
            interpretations.append(("YoungEvict", "CONFLICT", "supporting", f"{young_evict_rate*100:.1f}% supporting only"))
        else:
            interpretations.append(("YoungEvict", "NEUTRAL", "supporting", f"{young_evict_rate*100:.1f}% supporting only"))

        overall = "CAPACITY" if combined >= 0.2 else "CONFLICT" if combined <= -0.2 else "MIXED"
        confidence = "HIGH" if abs(float(combined)) >= 0.6 else "MODERATE" if abs(float(combined)) >= 0.2 else "LOW"
        recommendation = (
            "Use the calibrated signed score and Remedy Engine for the concrete action"
            if overall == "MIXED"
            else "Capacity-like evidence dominates" if overall == "CAPACITY"
            else "Conflict-like evidence dominates"
        )
        return {
            "interpretations": interpretations,
            "capacity_votes": capacity_votes,
            "conflict_votes": conflict_votes,
            "capacity_strong": capacity_strong,
            "conflict_strong": conflict_strong,
            "overall": overall,
            "confidence": confidence,
            "recommendation": recommendation,
            "signals": signals,
            "signed_scores": {k: float(signed_scores.get(k, 0.0)) for k in ["setcov", "footprint", "overfill", "setcv", "miss_dist"]},
            "combined_signed": float(combined),
            "score_calibration": signed_scores.get("score_calibration", ""),
        }

    interpretations = []
    capacity_votes = 0
    conflict_votes = 0
    capacity_strong = 0
    conflict_strong = 0

    # SetCov interpretation
    if setcov >= 0.7:
        interpretations.append(("SetCov", "CAPACITY", "strong", f"{setcov:.2f} → uniform access"))
        capacity_votes += 1
        capacity_strong += 1
    elif setcov >= 0.4:
        interpretations.append(("SetCov", "CAPACITY", "weak", f"{setcov:.2f} → moderate spread"))
        capacity_votes += 1
    elif setcov >= 0.15:
        interpretations.append(("SetCov", "CONFLICT", "weak", f"{setcov:.2f} → some concentration"))
        conflict_votes += 1
    else:
        interpretations.append(("SetCov", "CONFLICT", "strong", f"{setcov:.2f} → severe concentration"))
        conflict_votes += 1
        conflict_strong += 1

    # Footprint interpretation
    if footprint >= 3.0:
        interpretations.append(("Footprint", "CAPACITY", "strong", f"{footprint:.1f}× cache → large working set"))
        capacity_votes += 1
        capacity_strong += 1
    elif footprint >= 1.5:
        interpretations.append(("Footprint", "CAPACITY", "moderate", f"{footprint:.1f}× cache → exceeds cache"))
        capacity_votes += 1
    elif footprint >= 0.8:
        interpretations.append(("Footprint", "NEUTRAL", "weak", f"{footprint:.1f}× cache → borderline"))
    else:
        interpretations.append(("Footprint", "CONFLICT", "moderate", f"{footprint:.1f}× cache → fits in cache"))
        conflict_votes += 1

    # Overfill interpretation
    if overfill >= 20.0:
        interpretations.append(("Overfill", "CONFLICT", "strong", f"{overfill:.1f}× → extreme concentration"))
        conflict_votes += 1
        conflict_strong += 1
    elif overfill >= 5.0:
        interpretations.append(("Overfill", "CONFLICT", "moderate", f"{overfill:.1f}× → high concentration"))
        conflict_votes += 1
    elif overfill >= 2.0:
        interpretations.append(("Overfill", "CONFLICT", "weak", f"{overfill:.1f}× → some concentration"))
        conflict_votes += 1
    else:
        interpretations.append(("Overfill", "CAPACITY", "moderate", f"{overfill:.1f}× → uniform"))
        capacity_votes += 1

    # SetCV interpretation
    if setcv >= 5.0:
        interpretations.append(("SetCV", "CONFLICT", "strong", f"{setcv:.1f} → highly non-uniform"))
        conflict_votes += 1
        conflict_strong += 1
    elif setcv >= 2.0:
        interpretations.append(("SetCV", "CONFLICT", "moderate", f"{setcv:.1f} → non-uniform"))
        conflict_votes += 1
    elif setcv >= 1.0:
        interpretations.append(("SetCV", "NEUTRAL", "weak", f"{setcv:.1f} → moderate variation"))
    else:
        interpretations.append(("SetCV", "CAPACITY", "moderate", f"{setcv:.1f} → uniform"))
        capacity_votes += 1

    # Miss Distance interpretation
    if miss_dist_long_pct >= 70:
        interpretations.append(("MissDist", "CAPACITY", "strong", f"{miss_dist_long_pct:.0f}% long → capacity eviction"))
        capacity_votes += 1
        capacity_strong += 1
    elif miss_dist_long_pct >= 50:
        interpretations.append(("MissDist", "CAPACITY", "weak", f"{miss_dist_long_pct:.0f}% long → moderate"))
        capacity_votes += 1
    elif miss_dist_long_pct >= 30:
        interpretations.append(("MissDist", "CONFLICT", "weak", f"{miss_dist_long_pct:.0f}% long → some thrashing"))
        conflict_votes += 1
    else:
        interpretations.append(("MissDist", "CONFLICT", "strong", f"{miss_dist_long_pct:.0f}% long → conflict thrashing"))
        conflict_votes += 1
        conflict_strong += 1

    # Self-eviction interpretation
    if self_evict_rate * 100 >= 5.0:
        interpretations.append(("SelfEvict", "CAPACITY", "strong", f"{self_evict_rate*100:.1f}% → data cycling"))
        capacity_votes += 1
        capacity_strong += 1
    elif self_evict_rate * 100 >= 2.0:
        interpretations.append(("SelfEvict", "CAPACITY", "weak", f"{self_evict_rate*100:.1f}% → some cycling"))
        capacity_votes += 1
    else:
        interpretations.append(("SelfEvict", "NEUTRAL", "weak", f"{self_evict_rate*100:.1f}% → no strong signal"))

    # Young eviction interpretation
    if young_evict_rate * 100 >= 15.0:
        interpretations.append(("YoungEvict", "CONFLICT", "strong", f"{young_evict_rate*100:.1f}% → severe thrashing"))
        conflict_votes += 1
        conflict_strong += 1
    elif young_evict_rate * 100 >= 5.0:
        interpretations.append(("YoungEvict", "CONFLICT", "moderate", f"{young_evict_rate*100:.1f}% → thrashing"))
        conflict_votes += 1
    else:
        interpretations.append(("YoungEvict", "CAPACITY", "weak", f"{young_evict_rate*100:.1f}% → normal LRU"))
        capacity_votes += 1

    # Determine overall classification
    if conflict_strong >= 2 or (conflict_votes >= 4 and capacity_strong == 0):
        overall = "CONFLICT"
        confidence = "HIGH"
        recommendation = "Apply PADDING or LEADING DIMENSION CHANGE to redistribute set mapping"
    elif capacity_strong >= 2 or (capacity_votes >= 4 and conflict_strong == 0):
        overall = "CAPACITY"
        confidence = "HIGH"
        recommendation = "Apply LOOP TILING / BLOCKING to reduce working set per iteration"
    elif conflict_votes >= capacity_votes + 2:
        overall = "CONFLICT"
        confidence = "MODERATE"
        recommendation = "Consider array padding or alignment changes"
    elif capacity_votes >= conflict_votes + 2:
        overall = "CAPACITY"
        confidence = "MODERATE"
        recommendation = "Consider loop tiling or blocking"
    else:
        overall = "MIXED"
        confidence = "LOW"
        recommendation = "Apply BOTH tiling and padding; profile after each"

    return {
        "interpretations": interpretations,
        "capacity_votes": capacity_votes,
        "conflict_votes": conflict_votes,
        "capacity_strong": capacity_strong,
        "conflict_strong": conflict_strong,
        "overall": overall,
        "confidence": confidence,
        "recommendation": recommendation,
        "signals": signals,
    }


# =============================================================================
# CLASSIFICATION
# =============================================================================

def classify_and_recommend(
    df: pd.DataFrame,
    sets: List[int],
    miss_ids: List[int],
    evicted_ids: List[int],
    cache_sets: int,
    cache_ways: int,
    K: int,
    selected_line: Optional[int] = None,
    selected_data: Optional[str] = None,
    var_addrs: Optional[Dict[str, int]] = None,
    matrix_ranges: Optional[Dict[str, Tuple[int, int]]] = None,
    data_regions: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    source_line_text: Optional[str] = None,
    source_context_text: Optional[str] = None,
) -> ClassificationResult:

    result = ClassificationResult()

    sig_df = filter_df_replacement(df, selected_line, selected_data, var_addrs, matrix_ranges, data_regions=data_regions, role="either")
    if sig_df is None or sig_df.empty:
        sig_df = df

    try:
        gt_conf, gt_cap = count_ground_truth_misses(df, selected_line, selected_data, var_addrs, matrix_ranges, data_regions)
    except Exception:
        gt_conf, gt_cap = 0, 0

    total_gt = gt_cap + gt_conf
    gt_cap_pct = (gt_cap / total_gt) * 100.0 if total_gt > 0 else 0.0
    gt_conf_pct = (gt_conf / total_gt) * 100.0 if total_gt > 0 else 0.0
    gt_signed = ((gt_cap - gt_conf) / total_gt) if total_gt > 0 else 0.0

    if gt_cap > gt_conf:
        gt_dom = "capacity"
    elif gt_conf > gt_cap:
        gt_dom = "conflict"
    else:
        gt_dom = "mixed" if total_gt > 0 else "unknown"

    result.gt_capacity_count = int(gt_cap)
    result.gt_conflict_count = int(gt_conf)
    result.gt_capacity_pct = float(gt_cap_pct)
    result.gt_conflict_pct = float(gt_conf_pct)
    result.gt_dominant = str(gt_dom)

    sets, miss_ids, evicted_ids, addresses, _mode, addr_info = get_line_id_lists_from_df(
        sig_df, cache_sets=cache_sets, cache_line_size=CACHE_LINE_SIZE
    )

    window_stats, agg = compute_all_window_stats(
        sets, miss_ids, evicted_ids, cache_sets, cache_ways, K, addresses=addresses
    )

    cache_capacity = cache_sets * cache_ways
    md_result = compute_miss_distance_by_set(sets, miss_ids, cache_capacity, cache_ways)

    # Robust filtered miss-working-set count for the Remedy Engine.  This must be
    # computed from the same filtered scope used for the recommendation.  Using
    # agg["total_unique_lines"] alone can fail if an older aggregate path did not
    # populate that field, which caused the UI to report 0 unique lines even when
    # footprint was high.
    try:
        filtered_unique_lines = len(set(int(mid) for mid in miss_ids if int(mid) > 0))
    except Exception:
        filtered_unique_lines = 0

    # Whole-program miss working-set size is used only as extra remedy evidence.
    # It lets the recommendation tab show whether the selected line/data structure
    # accounts for a small or large share of the program's miss-observed footprint.
    try:
        _full_sets, full_miss_ids, _full_evicted_ids, _full_addresses, _full_mode, _full_info = get_line_id_lists_from_df(
            df, cache_sets=cache_sets, cache_line_size=CACHE_LINE_SIZE
        )
        program_unique_lines = len(set(mid for mid in full_miss_ids if mid != 0))
    except Exception:
        program_unique_lines = 0

    # ------------------------------------------------------------------
    # Extra raw features for remedy specificity.
    # These are intentionally separate from the signed [-1,+1] diagnostic scores.
    # The signed scores identify capacity/conflict direction; the raw features help
    # distinguish specific remedies such as blocking vs generic working-set reduction
    # or padding vs stride/indexing changes.
    # ------------------------------------------------------------------
    try:
        miss_id_counts = Counter(int(mid) for mid in miss_ids if int(mid) > 0)
        unique_positive_lines = len(miss_id_counts)
        repeated_unique_lines = sum(1 for _mid, cnt in miss_id_counts.items() if cnt > 1)
        repeated_line_ratio = (repeated_unique_lines / unique_positive_lines) if unique_positive_lines > 0 else 0.0
        total_miss_events_for_reuse = sum(miss_id_counts.values())
        repeated_event_ratio = (max(total_miss_events_for_reuse - unique_positive_lines, 0) / total_miss_events_for_reuse) if total_miss_events_for_reuse > 0 else 0.0
    except Exception:
        repeated_line_ratio = 0.0
        repeated_event_ratio = 0.0

    try:
        set_counts_for_hot = Counter(int(st) for st in sets if int(st) >= 0)
        total_set_events = sum(set_counts_for_hot.values())
        top_set_counts = [cnt for _set, cnt in set_counts_for_hot.most_common()]
        hot_set_top1_fraction = (top_set_counts[0] / total_set_events) if total_set_events > 0 and top_set_counts else 0.0
        hot_set_top4_fraction = (sum(top_set_counts[:4]) / total_set_events) if total_set_events > 0 and top_set_counts else 0.0
    except Exception:
        hot_set_top1_fraction = 0.0
        hot_set_top4_fraction = 0.0

    try:
        # Use cache-line deltas for stride regularity; this works even when byte
        # addresses are not available, because miss_ids are line identifiers.
        line_seq = [int(mid) for mid in miss_ids if int(mid) > 0]
        deltas = [line_seq[i] - line_seq[i-1] for i in range(1, len(line_seq)) if line_seq[i] != line_seq[i-1]]
        if deltas:
            delta_counts = Counter(deltas)
            dominant_stride_delta, dominant_stride_count = delta_counts.most_common(1)[0]
            dominant_stride_ratio = dominant_stride_count / len(deltas)
        else:
            dominant_stride_delta, dominant_stride_ratio = 0, 0.0
    except Exception:
        dominant_stride_delta, dominant_stride_ratio = 0, 0.0

    try:
        if "size" in sig_df.columns:
            _sizes = pd.to_numeric(sig_df["size"], errors="coerce").dropna()
            access_size_bytes = float(_sizes.median()) if len(_sizes) else 0.0
        else:
            access_size_bytes = 0.0
    except Exception:
        access_size_bytes = 0.0

    global_setcov = agg.get("global_setcov", agg.get("avg_setcov", 0.0))
    global_footprint = agg.get("global_footprint", agg.get("avg_footprint", 0.0))
    global_overfill = agg.get("global_overfill", agg.get("avg_overfill", 1.0))
    global_cv = agg.get("global_cv", agg.get("avg_cv", 0.0))
    global_self_rate = agg.get("global_self_rate", agg.get("avg_self_rate", 0.0))
    global_young_rate = agg.get("global_young_rate", agg.get("avg_young_rate", 0.0))

    diag_setcov = agg.get("diag_setcov", agg.get("avg_setcov", global_setcov))
    diag_footprint = agg.get("diag_footprint", agg.get("p95_footprint", agg.get("avg_footprint", global_footprint)))
    diag_overfill = agg.get("diag_overfill", agg.get("p95_overfill", agg.get("avg_overfill", global_overfill)))
    diag_cv = agg.get("diag_cv", agg.get("p95_cv", agg.get("avg_cv", global_cv)))
    diag_self_rate = agg.get("diag_self_rate", agg.get("avg_self_rate", global_self_rate))
    diag_young_rate = agg.get("diag_young_rate", agg.get("avg_young_rate", global_young_rate))
    md_long_pct = md_result.get("long_pct", 50.0)
    md_short_pct = md_result.get("short_pct", 50.0)

    combined, scores = compute_combined_score(
        diag_setcov, diag_footprint, diag_overfill, diag_cv,
        md_long_pct, diag_self_rate, diag_young_rate, K, cache_ways,
        cache_sets=cache_sets,
        window_event_count=K,
        score_mode="counter",
    )

    signal_keys = ["setcov", "footprint", "overfill", "setcv", "miss_dist"]
    result.signal_scores = {k: float(scores.get(k, 0.0)) for k in signal_keys}
    result.pred_combined_score = float(combined)
    result.pred_capacity_score = max(0.0, float(combined))
    result.pred_conflict_score = max(0.0, -float(combined))
    result.pred_confidence = abs(float(combined))

    result.raw_signals = {
        "diagnostic_basis": "windowed",
        "setcov": diag_setcov,
        "avg_setcov": agg.get("avg_setcov", 0.0),
        "global_setcov": global_setcov,
        "diag_setcov": diag_setcov,
        "p95_setcov": agg.get("p95_setcov", 0.0),
        "signed_diag_setcov": agg.get("signed_diag_setcov", scores.get("setcov", 0.0)),
        "signed_avg_setcov": agg.get("signed_avg_setcov", 0.0),
        "signed_global_setcov": agg.get("signed_global_setcov", 0.0),

        "footprint": diag_footprint,
        "avg_footprint": agg.get("avg_footprint", 0.0),
        "global_footprint": global_footprint,
        "diag_footprint": diag_footprint,
        "p95_footprint": agg.get("p95_footprint", 0.0),
        "signed_diag_footprint": agg.get("signed_diag_footprint", scores.get("footprint", 0.0)),
        "signed_avg_footprint": agg.get("signed_avg_footprint", 0.0),
        "signed_global_footprint": agg.get("signed_global_footprint", 0.0),

        "overfill": diag_overfill,
        "avg_overfill": agg.get("avg_overfill", 1.0),
        "global_overfill": global_overfill,
        "diag_overfill": diag_overfill,
        "p95_overfill": agg.get("p95_overfill", 1.0),
        "signed_diag_overfill": agg.get("signed_diag_overfill", scores.get("overfill", 0.0)),
        "signed_avg_overfill": agg.get("signed_avg_overfill", 0.0),
        "signed_global_overfill": agg.get("signed_global_overfill", 0.0),

        "setcv": diag_cv,
        "avg_cv": agg.get("avg_cv", 0.0),
        "global_cv": global_cv,
        "diag_cv": diag_cv,
        "p95_cv": agg.get("p95_cv", 0.0),
        "signed_diag_cv": agg.get("signed_diag_cv", scores.get("setcv", 0.0)),
        "signed_avg_cv": agg.get("signed_avg_cv", 0.0),
        "signed_global_cv": agg.get("signed_global_cv", 0.0),

        "miss_dist_long_pct": md_long_pct,
        "miss_dist_short_pct": md_short_pct,
        "signed_miss_dist": float(scores.get("miss_dist", 0.0)),

        "self_evict_rate": diag_self_rate,
        "young_evict_rate": diag_young_rate,
        "global_self_evict_rate": global_self_rate,
        "global_young_evict_rate": global_young_rate,
        "signed_self_evict": float(scores.get("self_evict", 0.0)),
        "signed_young_evict": float(scores.get("young_evict", 0.0)),

        "total_unique_lines": int(filtered_unique_lines or agg.get("total_unique_lines", 0) or round(global_footprint * cache_capacity)),
        "filtered_unique_lines": int(filtered_unique_lines or agg.get("total_unique_lines", 0) or round(global_footprint * cache_capacity)),
        "program_unique_lines": program_unique_lines,
        "filtered_working_set_bytes": int(filtered_unique_lines or agg.get("total_unique_lines", 0) or round(global_footprint * cache_capacity)) * CACHE_LINE_SIZE,
        "program_working_set_bytes": int(program_unique_lines or 0) * CACHE_LINE_SIZE,
        "num_unique_sets": agg.get("num_unique_sets", 0),
        "cache_capacity": cache_capacity,
        "num_windows": agg.get("num_windows", 0),
        "window_size": K,
        "score_calibration": scores.get("score_calibration", ""),
        "score_window_max_footprint": float(scores.get("window_max_observable_footprint", np.nan)),
        "score_balanced_overfill_limit": float(scores.get("window_balanced_overfill_limit", np.nan)),
        "score_balanced_setcv_limit": float(scores.get("window_balanced_setcv_limit", np.nan)),
        "addr_mode": addr_info.get("mode") if isinstance(addr_info, dict) else _mode,
        "gt_signed": gt_signed,
        "source_line_text": source_line_text or "",
        "source_context_text": source_context_text or "",

        # Extra raw remedy-specific features.
        "repeated_line_ratio": float(repeated_line_ratio),
        "repeated_event_ratio": float(repeated_event_ratio),
        "hot_set_top1_fraction": float(hot_set_top1_fraction),
        "hot_set_top4_fraction": float(hot_set_top4_fraction),
        "dominant_stride_delta_lines": int(dominant_stride_delta),
        "dominant_stride_abs_lines": int(abs(dominant_stride_delta)),
        "dominant_stride_bytes": int(abs(dominant_stride_delta) * CACHE_LINE_SIZE),
        "dominant_stride_ratio": float(dominant_stride_ratio),
        "access_size_bytes": float(access_size_bytes),
        "spatial_line_utilization": float(clip01(access_size_bytes / float(CACHE_LINE_SIZE)) if access_size_bytes > 0 else 0.0),
    }

    # Enhanced new-trace diagnosis/remedy layer using seq, hits_since_last, raw addr stride,
    # execution-aware reuse distance, hot-set concentration, and phase-aware derived fields.
    try:
        enhanced_metrics = compute_enhanced_metrics_for_slice(sig_df, cache_sets, cache_ways, window_size=K)

        # Source-context hints are passed only into the remedy layer. The
        # capacity/conflict diagnosis remains trace-signal based.
        _src_line = str(source_line_text or "")
        _src_context = str(source_context_text or "")
        _source_hints = detect_source_hints(_src_line, _src_context)
        enhanced_metrics.update(_source_hints)
        enhanced_metrics["source_line_text"] = _src_line

        enhanced_diag = diagnose_from_enhanced_metrics(enhanced_metrics, cache_sets, cache_ways)
        result.raw_signals.update({f"new_{k}": v for k, v in enhanced_metrics.items()})
        result.raw_signals.update({f"evidence_{k}": v for k, v in enhanced_diag.evidence.items()})
        for k in [
            "dominant_stride_bytes", "dominant_stride_lines", "dominant_stride_delta_lines",
            "dominant_stride_delta_bytes", "dominant_stride_ratio",
            "power2_stride_ratio", "large_stride_ratio", "access_size_bytes",
            "small_stride_ratio", "stride_severity", "distinct_stride_count",
            "stride_entropy", "stride_entropy_norm", "stride_interpretation",
            "spatial_utilization", "spatial_line_utilization",
            "median_reuse_seq_distance", "median_reuse_miss_distance",
            "mean_reuse_seq_distance", "mean_reuse_miss_distance",
            "no_reuse_event_ratio", "repeated_line_ratio", "repeated_event_ratio",
            "long_reuse_ratio", "short_reuse_ratio",
            "long_exec_reuse_ratio", "short_exec_reuse_ratio",
            "miss_density", "miss_density_from_hits", "miss_burstiness_cv",
            "mean_hits_since_last", "median_hits_since_last",
            "phase_count", "miss_phase_count", "hot_set_top1_fraction",
            "hot_set_top4_fraction", "matrix_mult_hint", "blocked_matrix_hint",
            "stride_traversal_hint",
            "assoc_window_size", "assoc_pressure_avg", "assoc_pressure_p95",
            "assoc_pressure_max", "assoc_max_pressure_avg",
            "assoc_overfull_set_ratio_avg", "assoc_overfull_window_ratio",
            "assoc_excess_line_ratio_avg", "window_footprint_avg",
            "window_footprint_p95", "assoc_pressure_strength",
            "broad_balanced_set_use", "dense_miss_window_score",
            "dense_interleaved_miss_score", "irregular_large_stride_score", "trace_balanced_conflict_score",
            "gt_balanced_conflict_score", "balanced_conflict_score",
        ]:
            if k in enhanced_metrics:
                result.raw_signals[k] = enhanced_metrics[k]
        balanced_conflict_signed = -clip01(float(enhanced_metrics.get("balanced_conflict_score", 0.0) or 0.0))
        result.raw_signals["signed_balanced_conflict_supporting"] = float(balanced_conflict_signed)
        result.raw_signals["remedy_evidence_score"] = float(enhanced_diag.score)
        # Enhanced trace and source features select a specific remedy only. They
        # must not replace or adjust the five-primary-signal diagnosis.
        enhanced_primary = enhanced_diag.primary_remedy
        enhanced_category = "capacity" if combined > 0.2 else "conflict" if combined < -0.2 else "mixed"
        pretty_names = {
            "blocking_tiling": "Blocking / tiling",
            "working_set_reduction": "Working-set reduction / phase splitting",
            "loop_reordering": "Loop reordering / traversal change",
            "padding": "Padding / leading-dimension adjustment",
            "stride_indexing_change": "Stride / indexing change",
            "data_layout_change": "Data layout transformation",
            "prefetch_or_streaming_handling": "Prefetch / streaming handling",
        }
        enhanced_reason = enhanced_diag.recommendation
        enhanced_actions = list(enhanced_diag.actions)
        if enhanced_primary == "blocking_tiling" and float(enhanced_metrics.get("blocked_matrix_hint", 0.0) or 0.0) >= 0.75:
            pretty_names["blocking_tiling"] = "Tune block size / tile working set"
            enhanced_reason = (
                "The source already appears to use blocked matrix multiplication. The remaining misses look capacity-like, "
                "so the next step is to tune tile size and active tile working set rather than simply adding blocking again."
            )
            enhanced_actions = [
                "Check whether the active A/B/C tile footprint fits in L1D for the configured cache.",
                "Sweep block size and re-profile; watch total misses, footprint, and long reuse distance.",
                "Reduce active arrays or split phases if the tile still exceeds cache capacity.",
            ]
        if enhanced_primary == "loop_reordering" and float(enhanced_metrics.get("stride_traversal_hint", 0.0) or 0.0) >= 0.75:
            enhanced_actions = [
                "Move the contiguous dimension into the inner loop so consecutive iterations use adjacent elements.",
                "For the stride benchmark pattern, prefer: for (i) { for (s) { temp += matrix[i * stride + s]; } }.",
                "Re-run and check that dominant_stride_bytes drops below one cache line and spatial utilization improves.",
            ]
        result.remedy_recommendation = {
            "primary": pretty_names.get(enhanced_primary, enhanced_primary),
            "category": enhanced_category,
            "confidence": enhanced_diag.confidence,
            "reason": enhanced_reason,
            "actions": enhanced_actions,
            "working_set_notes": [
                f"Classifier score (five-signal mean): {combined:+.3f} ({signed_score_label(combined)})",
                f"Remedy evidence only: score={enhanced_diag.score:+.3f}, capacity={enhanced_diag.capacity_score:.3f}, conflict={enhanced_diag.conflict_score:.3f}",
                f"Footprint={enhanced_metrics.get('footprint_ratio', 0.0):.3f}x cache, SetCoverage={enhanced_metrics.get('set_coverage', 0.0):.3f}, SetCV={enhanced_metrics.get('set_cv', 0.0):.3f}, Overfill={enhanced_metrics.get('overfill', 0.0):.3f}",
                f"Dominant stride={enhanced_metrics.get('dominant_stride_bytes', np.nan)} bytes, ratio={enhanced_metrics.get('dominant_stride_ratio', 0.0):.3f}, power2_stride_ratio={enhanced_metrics.get('power2_stride_ratio', 0.0):.3f}",
                f"Stride interpretation={enhanced_metrics.get('stride_interpretation', 'unknown')}, small/large stride ratio={enhanced_metrics.get('small_stride_ratio', 0.0):.3f}/{enhanced_metrics.get('large_stride_ratio', 0.0):.3f}, entropy={enhanced_metrics.get('stride_entropy_norm', 0.0):.3f}",
                f"Access size={enhanced_metrics.get('access_size_bytes', 0.0):.0f} bytes, spatial utilization={enhanced_metrics.get('spatial_utilization', 1.0)*100:.1f}%",
                f"Execution reuse: long={enhanced_metrics.get('long_exec_reuse_ratio', 0.0):.3f}, mean={enhanced_metrics.get('mean_reuse_seq_distance', np.nan)}, median={enhanced_metrics.get('median_reuse_seq_distance', np.nan)}",
                f"Miss-stream reuse: long={enhanced_metrics.get('long_reuse_ratio', 0.0):.3f}, mean={enhanced_metrics.get('mean_reuse_miss_distance', np.nan)}, median={enhanced_metrics.get('median_reuse_miss_distance', np.nan)}, no_reuse_event_ratio={enhanced_metrics.get('no_reuse_event_ratio', 0.0):.3f}",
                f"Hit-gap context: miss_density={enhanced_metrics.get('miss_density', 0.0):.4f}, mean_hits_since_last={enhanced_metrics.get('mean_hits_since_last', np.nan)}, burstiness_cv={enhanced_metrics.get('miss_burstiness_cv', 0.0):.3f}",
                f"Hot set top1/top4 share={enhanced_metrics.get('hot_set_top1_fraction', 0.0):.3f}/{enhanced_metrics.get('hot_set_top4_fraction', 0.0):.3f}, phase_count={enhanced_metrics.get('phase_count', 0)}",
                f"Window method: K={enhanced_metrics.get('assoc_window_size', K)} misses, K/cache_capacity={enhanced_metrics.get('window_capacity_ratio', 0.0):.2f}, reliability={enhanced_metrics.get('window_reliability_score', 0.0):.2f}",
                f"Window associativity pressure: p95={enhanced_metrics.get('assoc_pressure_p95', 0.0):.3f}x ways, avg={enhanced_metrics.get('assoc_pressure_avg', 0.0):.3f}x, overfull_set_ratio={enhanced_metrics.get('assoc_overfull_set_ratio_avg', 0.0):.3f}",
                f"Supporting associativity-pressure score (remedy only)={enhanced_metrics.get('balanced_conflict_score', 0.0):.3f} (trace={enhanced_metrics.get('trace_balanced_conflict_score', 0.0):.3f}, GT check only={enhanced_metrics.get('gt_balanced_conflict_score', 0.0):.3f})",
                f"Source hints: matrix_mult_hint={enhanced_metrics.get('matrix_mult_hint', 0.0):.2f}, blocked_matrix_hint={enhanced_metrics.get('blocked_matrix_hint', 0.0):.2f}, stride_traversal_hint={enhanced_metrics.get('stride_traversal_hint', 0.0):.2f}",
                f"Source line: {_src_line}" if _src_line else "Source line: not provided",
            ],
            "blocking_score": enhanced_diag.remedy_scores.get("blocking_tiling", 0.0),
            "workset_score": enhanced_diag.remedy_scores.get("working_set_reduction", 0.0),
            "reorder_score": enhanced_diag.remedy_scores.get("loop_reordering", 0.0),
            "padding_score": enhanced_diag.remedy_scores.get("padding", 0.0),
            "stride_score": enhanced_diag.remedy_scores.get("stride_indexing_change", 0.0),
            "layout_score": enhanced_diag.remedy_scores.get("data_layout_change", 0.0),
            "prefetch_score": enhanced_diag.remedy_scores.get("prefetch_or_streaming_handling", 0.0),
        }
        result.remedy_scores = {
            "blocking": enhanced_diag.remedy_scores.get("blocking_tiling", 0.0),
            "working_set_reduction": enhanced_diag.remedy_scores.get("working_set_reduction", 0.0),
            "loop_reordering": enhanced_diag.remedy_scores.get("loop_reordering", 0.0),
            "padding": enhanced_diag.remedy_scores.get("padding", 0.0),
            "stride_indexing": enhanced_diag.remedy_scores.get("stride_indexing_change", 0.0),
            "data_layout": enhanced_diag.remedy_scores.get("data_layout_change", 0.0),
            "prefetch_streaming": enhanced_diag.remedy_scores.get("prefetch_or_streaming_handling", 0.0),
        }
    except Exception as _enhanced_error:
        remedy = recommend_specific_remedies_signed(result.signal_scores, result.raw_signals)
        result.remedy_recommendation = remedy
        result.remedy_scores = dict(remedy.get("scores_by_remedy", {}))
        if not result.remedy_scores:
            result.remedy_scores = {
                "blocking": float(remedy.get("blocking_score", 0.0)),
                "working_set_reduction": float(remedy.get("workset_score", 0.0)),
                "loop_reordering": float(remedy.get("reorder_score", 0.0)),
                "padding": float(remedy.get("padding_score", 0.0)),
                "stride_indexing": float(remedy.get("stride_score", 0.0)),
                "data_layout": float(remedy.get("layout_score", 0.0)),
            }
        result.raw_signals["enhanced_error"] = str(_enhanced_error)

    result.signal_interpretations = {
        "setcov": f"Set coverage uses the miss distribution across all {cache_sets} sets. Raw={global_setcov:.3f}, signed={scores.get('setcov', 0.0):+.3f} → {signed_score_label(scores.get('setcov', 0.0))}.",
        "footprint": f"Footprint estimates how many distinct miss lines appear relative to cache capacity. Raw={global_footprint:.3f}x cache, signed={scores.get('footprint', 0.0):+.3f} → {signed_score_label(scores.get('footprint', 0.0))}.",
        "overfill": f"Overfill compares a high-pressure set count against the expected count under uniform set use. It uses p95 normally, with a max-set fallback for sparse hot-set conflicts. Raw={global_overfill:.3f}x, signed={scores.get('overfill', 0.0):+.3f} → {signed_score_label(scores.get('overfill', 0.0))}.",
        "setcv": f"SetCV measures imbalance across the full vector of per-set miss counts, including zero-count sets. Raw={global_cv:.3f}, signed={scores.get('setcv', 0.0):+.3f} → {signed_score_label(scores.get('setcv', 0.0))}.",
        "miss_dist": f"Miss distance is based on miss-stream recurrence. Raw={md_long_pct:.1f}% long recurrences, signed={scores.get('miss_dist', 0.0):+.3f} → {signed_score_label(scores.get('miss_dist', 0.0))}.",
        "self_evict": f"Supporting only. Raw={global_self_rate:.4f}, signed={scores.get('self_evict', 0.0):+.3f}.",
        "young_evict": f"Supporting only. Raw={global_young_rate:.4f}, signed={scores.get('young_evict', 0.0):+.3f}.",
    }
    result.signal_interpretations = {
        "setcov": f"Set coverage is diagnosed from miss windows; global coverage is context only. Window raw={diag_setcov:.3f}, global={global_setcov:.3f}, signed={scores.get('setcov', 0.0):+.3f} -> {signed_score_label(scores.get('setcov', 0.0))}.",
        "footprint": f"Footprint uses the high-pressure miss window (p95) and is calibrated to the maximum footprint observable in one K-miss counter. Window p95={diag_footprint:.3f}x cache, max observable={scores.get('window_max_observable_footprint', np.nan):.3f}x, global={global_footprint:.3f}x, signed={scores.get('footprint', 0.0):+.3f} -> {signed_score_label(scores.get('footprint', 0.0))}.",
        "overfill": f"Overfill uses window p95 set concentration with a counter-size sampling allowance. Window p95={diag_overfill:.3f}x, balanced limit={scores.get('window_balanced_overfill_limit', np.nan):.3f}x, global={global_overfill:.3f}x, signed={scores.get('overfill', 0.0):+.3f} -> {signed_score_label(scores.get('overfill', 0.0))}.",
        "setcv": f"SetCV uses window p95 imbalance across all sets, including zero-count sets, with a counter-size sampling allowance. Window p95={diag_cv:.3f}, balanced limit={scores.get('window_balanced_setcv_limit', np.nan):.3f}, global={global_cv:.3f}, signed={scores.get('setcv', 0.0):+.3f} -> {signed_score_label(scores.get('setcv', 0.0))}.",
        "miss_dist": f"Miss distance is based on miss-stream recurrence. Raw={md_long_pct:.1f}% long recurrences, signed={scores.get('miss_dist', 0.0):+.3f} -> {signed_score_label(scores.get('miss_dist', 0.0))}.",
        "self_evict": f"Supporting only. Window avg={diag_self_rate:.4f}, global={global_self_rate:.4f}, signed={scores.get('self_evict', 0.0):+.3f}.",
        "young_evict": f"Supporting only. Window avg={diag_young_rate:.4f}, global={global_young_rate:.4f}, signed={scores.get('young_evict', 0.0):+.3f}.",
    }
    # Signed interpretation bands use only the five-primary-signal mean.
    final_combined = float(result.pred_combined_score)
    if final_combined >= 0.2:
        result.pred_dominant = "capacity"
    elif final_combined <= -0.2:
        result.pred_dominant = "conflict"
    else:
        result.pred_dominant = "mixed"

    if result.pred_capacity_score == 0.0 and result.pred_conflict_score == 0.0:
        result.pred_capacity_score = max(0.0, final_combined)
        result.pred_conflict_score = max(0.0, -final_combined)
    if result.pred_confidence == 0.0:
        result.pred_confidence = abs(final_combined)

    # Behaviour diagnosis is separate from the specific remedy recommendation.
    # The primary recommendation below is based on the remedy engine, not only on
    # the combined capacity/conflict score.
    remedy = result.remedy_recommendation or {}
    result.primary_recommendation = remedy.get("primary", "No single remedy is dominant")
    result.secondary_recommendation = (
        f"Specific remedy confidence: {float(remedy.get('confidence', 0.0)):.2f}. "
        f"Blocking={float(remedy.get('blocking_score', 0.0)):.2f}, "
        f"Padding={float(remedy.get('padding_score', 0.0)):.2f}."
    )
    result.detailed_actions = [
        f"Behaviour diagnosis: {result.pred_dominant} (signed combined score {float(result.pred_combined_score):+.3f}; {signed_score_label(float(result.pred_combined_score))}).",
        f"Specific remedy selected: {result.primary_recommendation}",
        f"Reason: {remedy.get('reason', 'No remedy-specific reason available.')}",
        "",
        "Remedy evidence:",
    ]
    result.detailed_actions.extend(remedy.get("working_set_notes", []))
    result.detailed_actions.append("")
    result.detailed_actions.append("Suggested actions:")
    result.detailed_actions.extend(remedy.get("actions", []))

    if "reason" in scores:
        result.detailed_actions.append(f"Signal notes: {scores['reason']}")

    if result.gt_dominant != "unknown":
        result.prediction_correct = result.pred_dominant == result.gt_dominant
        result.error_magnitude = abs(float(result.pred_combined_score) - gt_signed)

    return result


# =============================================================================
# PHASE DETECTION
# =============================================================================
def detect_phases(sets, cache_sets, min_phase_length=200, smoothing_window=50, change_threshold=0.15):
    if not sets or len(sets) < min_phase_length:
        avg = len(set(sets)) / cache_sets if cache_sets > 0 and sets else 0
        pt = "capacity" if avg >= 0.6 else "conflict" if avg < 0.3 else "mixed"
        return [Phase(0, len(sets), len(sets), len(set(sets)) if sets else 0, avg, pt)]

    coverages = [len(set(sets[i:i + smoothing_window])) / cache_sets for i in range(len(sets) - smoothing_window + 1)]
    coverages = np.array(coverages)
    kernel = min(10, len(coverages))
    smoothed = np.convolve(coverages, np.ones(kernel) / kernel, mode="valid")

    if len(smoothed) < 2:
        avg = float(np.mean(coverages))
        pt = "capacity" if avg >= 0.6 else "conflict" if avg < 0.3 else "mixed"
        return [Phase(0, len(sets), len(sets), len(set(sets)), avg, pt)]

    diff = np.abs(np.diff(smoothed))
    change_points = [0]
    for i, d in enumerate(diff):
        if d > change_threshold and (i - change_points[-1]) >= min_phase_length:
            change_points.append(i)
    change_points.append(len(sets))

    phases = []
    for i in range(len(change_points) - 1):
        start, end = change_points[i], change_points[i + 1]
        ps = sets[start:end]
        if not ps:
            continue
        uniq = len(set(ps))
        avg = uniq / cache_sets
        pt = "capacity" if avg >= 0.6 else "conflict" if avg < 0.3 else "mixed"
        phases.append(Phase(start, end, end - start, uniq, avg, pt))

    return phases if phases else [Phase(0, len(sets), len(sets), len(set(sets)), len(set(sets)) / cache_sets, "mixed")]


# =============================================================================
# GROUND TRUTH & UTILITIES
# =============================================================================
def count_ground_truth_misses(df, selected_line=None, selected_data=None, var_addrs=None, matrix_ranges=None, data_regions=None):
    sub = filter_df_replacement(df, selected_line, selected_data, var_addrs, matrix_ranges, data_regions=data_regions, role="src" if selected_data else "either")
    if sub is None or sub.empty or "miss_type" not in sub.columns:
        return 0, 0
    return int((sub["miss_type"] == "conflict").sum()), int((sub["miss_type"] == "capacity").sum())


def ds_names_available(var_addrs, matrix_ranges, data_regions=None):
    names = set()
    if var_addrs:
        names.update(var_addrs.keys())
    if matrix_ranges:
        names.update(matrix_ranges.keys())
    if data_regions:
        names.update(data_regions.keys())
    ordered = [n for n in ["matrix", "matrix_fill"] if n in names]
    return ordered + sorted(names - set(ordered))


def export_analysis_results(app, output_dir="./exports"):
    """Export both legacy metadata and the enhanced new-trace analysis tables."""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    from constants import APP_VERSION

    df = getattr(app, "df", None)
    if df is None or df.empty:
        json_path = os.path.join(output_dir, f"analysis_{timestamp}.json")
        csv_path = os.path.join(output_dir, f"summary_{timestamp}.csv")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"timestamp": timestamp, "version": APP_VERSION, "note": "no data"}, f, indent=2)
        pd.DataFrame([{"note": "no data"}]).to_csv(csv_path, index=False)
        return json_path, csv_path

    try:
        cache_sets = int(app.chunk_cache_sets.get())
        cache_ways = int(app.chunk_cache_ways.get())
        window_size = int(app.chunk_window_size.get())
    except Exception:
        cache_sets, cache_ways = 64, 12
        window_size = 1000

    try:
        sub = app._get_current_selection()
        if sub is None or sub.empty:
            sub = df
    except Exception:
        sub = df

    sub = add_derived_columns(sub)
    metrics, diag = compute_enhanced_analysis(sub, cache_sets, cache_ways, window_size=window_size)
    line_df = source_line_summary_enhanced(
        sub,
        cache_sets,
        cache_ways,
        window_size=window_size,
    )
    phase_df = phase_summary_enhanced(
        sub,
        cache_sets,
        cache_ways,
        window_size=window_size,
    )
    data_regions = getattr(app, "data_object_regions", None)
    object_df = data_object_trace_summary(df, data_regions, cache_sets, cache_ways) if data_regions else pd.DataFrame()

    derived_path = os.path.join(output_dir, f"derived_trace_{timestamp}.csv")
    line_path = os.path.join(output_dir, f"source_line_summary_{timestamp}.csv")
    phase_path = os.path.join(output_dir, f"phase_summary_{timestamp}.csv")
    object_path = os.path.join(output_dir, f"data_object_summary_{timestamp}.csv")
    report_path = os.path.join(output_dir, f"analysis_report_{timestamp}.txt")
    json_path = os.path.join(output_dir, f"analysis_{timestamp}.json")

    sub.to_csv(derived_path, index=False)
    line_df.to_csv(line_path, index=False)
    phase_df.to_csv(phase_path, index=False)
    if not object_df.empty:
        object_df.to_csv(object_path, index=False)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(make_enhanced_text_report(metrics, diag))
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": timestamp,
            "version": APP_VERSION,
            "metrics": metrics,
            "diagnosis": {
                "score": diag.score,
                "label": diag.label,
                "capacity_score": diag.capacity_score,
                "conflict_score": diag.conflict_score,
                "confidence": diag.confidence,
                "primary_remedy": diag.primary_remedy,
                "recommendation": diag.recommendation,
                "remedy_scores": diag.remedy_scores,
                "evidence": diag.evidence,
                "actions": diag.actions,
            },
            "exported_files": {
                "derived_trace": derived_path,
                "source_line_summary": line_path,
                "phase_summary": phase_path,
                "data_object_summary": object_path if not object_df.empty else "",
                "report": report_path,
            }
        }, f, indent=2, default=str)

    # Return two paths to preserve the existing GUI message format.
    return json_path, report_path

def build_cache_heatmap_for_slice(sub, cache_sets, cache_ways, start, end):
    if sub is None or sub.empty or cache_sets <= 0 or cache_ways <= 0:
        return np.zeros((max(1, cache_sets), max(1, cache_ways)), dtype=int)
    start, end = max(0, int(start)), min(len(sub), int(end))
    if end <= start:
        return np.zeros((cache_sets, cache_ways), dtype=int)
    part = sub.iloc[start:end]
    mat = np.zeros((cache_sets, cache_ways), dtype=int)
    if "set" not in part.columns or "way" not in part.columns:
        return mat
    for s, w in zip(part["set"].fillna(-1).astype(int), part["way"].fillna(-1).astype(int)):
        if 0 <= s < cache_sets and 0 <= w < cache_ways:
            mat[s, w] += 1
    return mat
# =============================================================================
# NEW TRACE ANALYSIS EXTENSIONS (integrated into the existing tool)
# =============================================================================
@dataclass
class EnhancedDiagnosis:
    score: float
    label: str
    capacity_score: float
    conflict_score: float
    confidence: float
    primary_remedy: str
    recommendation: str
    remedy_scores: Dict[str, float] = field(default_factory=dict)
    evidence: Dict[str, float] = field(default_factory=dict)
    actions: List[str] = field(default_factory=list)


def is_power_of_two_int(x: Any) -> bool:
    try:
        x = abs(int(x))
    except Exception:
        return False
    return x > 0 and (x & (x - 1)) == 0


def dominant_value(series: pd.Series) -> Tuple[Any, float]:
    s = series.dropna()
    if s.empty:
        return None, 0.0
    vc = s.value_counts(dropna=True)
    return vc.index[0], float(vc.iloc[0] / len(s))


def _enhanced_set_stats(g: pd.DataFrame, cache_sets: int, cache_ways: int) -> Dict[str, float]:
    """
    Set-distribution statistics for the enhanced/new-trace view.

    IMPORTANT FIX:
    The previous version computed overfill as p95(miss events per active set) / cache_ways.
    On a long capacity benchmark this can become hundreds even when the misses are perfectly
    spread over all sets. That number is not conflict overfill; it is just total traffic.

    Here overfill means *set concentration*: how much hotter a high-pressure set is
    compared with a uniform distribution over all cache sets. It uses p95 for broad
    distributions, with a max-set fallback for sparse one/few-set conflicts where p95
    would otherwise be zero. Therefore:
      - broad, balanced capacity pressure -> overfill around 1.0
      - narrow/hot-set conflict pressure  -> overfill > 1.0

    Footprint_ratio remains the metric that says the working set is bigger than cache.
    """
    empty = {
        "set_coverage": 0.0, "set_cv": 0.0, "overfill": 1.0,
        "hot_set_top1_fraction": 0.0, "hot_set_top4_fraction": 0.0,
        "unique_sets": 0.0, "event_pressure_per_way_p95": 0.0,
    }
    if g is None or g.empty or "set" not in g.columns or cache_sets <= 0:
        return empty

    set_series = g["set"].dropna().astype(int)
    set_series = set_series[(set_series >= 0) & (set_series < cache_sets)]
    if set_series.empty:
        return empty

    active_counts = set_series.value_counts().sort_index()
    counts_full = np.zeros(int(cache_sets), dtype=float)
    for set_id, count in active_counts.items():
        counts_full[int(set_id)] = float(count)

    total = float(counts_full.sum())
    unique_sets = int((counts_full > 0).sum())
    mean_all = total / float(cache_sets) if cache_sets > 0 else 0.0
    std_all = float(np.std(counts_full)) if cache_sets > 0 else 0.0

    # Conflict-oriented set concentration. Balanced full-cache capacity traffic -> ~1.
    p95_all = float(np.quantile(counts_full, 0.95)) if len(counts_full) else 0.0
    concentration_overfill = set_concentration_overfill(counts_full)

    sorted_counts = sorted([float(x) for x in counts_full if x > 0], reverse=True)
    top1 = sorted_counts[0] if sorted_counts else 0.0
    top4 = sum(sorted_counts[:4]) if sorted_counts else 0.0

    # Kept as a separate diagnostic only; do not use this as conflict evidence.
    # It can be very large on a pure capacity benchmark simply because the trace is long.
    event_pressure_per_way_p95 = safe_div(p95_all, float(cache_ways), default=0.0) if cache_ways > 0 else 0.0

    return {
        "set_coverage": safe_div(unique_sets, cache_sets),
        "set_cv": safe_div(std_all, mean_all),
        "overfill": float(concentration_overfill),
        "hot_set_top1_fraction": safe_div(top1, total),
        "hot_set_top4_fraction": safe_div(top4, total),
        "unique_sets": float(unique_sets),
        "event_pressure_per_way_p95": float(event_pressure_per_way_p95),
    }


def _enhanced_reuse_stats(g: pd.DataFrame, cache_capacity_lines: int) -> Dict[str, float]:
    distances_seq = g["reuse_seq_distance"].dropna() if "reuse_seq_distance" in g.columns else pd.Series(dtype=float)
    distances_miss = g["reuse_miss_distance"].dropna() if "reuse_miss_distance" in g.columns else pd.Series(dtype=float)
    distances_seq = distances_seq[distances_seq > 0]
    distances_miss = distances_miss[distances_miss > 0]
    repeated_event_ratio = safe_div(len(distances_miss), len(g))
    no_reuse_event_ratio = 1.0 - repeated_event_ratio
    miss_reuse_threshold = max(1, int(cache_capacity_lines))
    exec_reuse_threshold = max(1, int(cache_capacity_lines))
    long_reuse_ratio = safe_div(int((distances_miss > miss_reuse_threshold).sum()), len(distances_miss)) if len(distances_miss) else 0.0
    short_reuse_ratio = safe_div(int((distances_miss <= miss_reuse_threshold).sum()), len(distances_miss)) if len(distances_miss) else 0.0
    long_exec_reuse_ratio = safe_div(int((distances_seq > exec_reuse_threshold).sum()), len(distances_seq)) if len(distances_seq) else 0.0
    short_exec_reuse_ratio = safe_div(int((distances_seq <= exec_reuse_threshold).sum()), len(distances_seq)) if len(distances_seq) else 0.0
    if "cache_line" in g.columns and len(g):
        line_counts = g["cache_line"].dropna().astype("int64").value_counts()
    elif "miss_id" in g.columns and len(g):
        line_counts = g["miss_id"].dropna().astype("int64").value_counts()
    else:
        line_counts = pd.Series(dtype=int)
    unique_lines = int(len(line_counts))
    repeated_lines = int((line_counts > 1).sum()) if unique_lines else 0
    return {
        "repeated_event_ratio": float(repeated_event_ratio),
        "repeated_line_ratio": safe_div(repeated_lines, unique_lines),
        "no_reuse_event_ratio": float(no_reuse_event_ratio),
        "long_reuse_ratio": float(long_reuse_ratio),
        "short_reuse_ratio": float(short_reuse_ratio),
        "long_exec_reuse_ratio": float(long_exec_reuse_ratio),
        "short_exec_reuse_ratio": float(short_exec_reuse_ratio),
        "mean_reuse_seq_distance": float(distances_seq.mean()) if len(distances_seq) else np.nan,
        "median_reuse_seq_distance": float(distances_seq.median()) if len(distances_seq) else np.nan,
        "mean_reuse_miss_distance": float(distances_miss.mean()) if len(distances_miss) else np.nan,
        "median_reuse_miss_distance": float(distances_miss.median()) if len(distances_miss) else np.nan,
        "p95_reuse_seq_distance": float(distances_seq.quantile(0.95)) if len(distances_seq) else np.nan,
        "p95_reuse_miss_distance": float(distances_miss.quantile(0.95)) if len(distances_miss) else np.nan,
        "miss_reuse_threshold": float(miss_reuse_threshold),
        "exec_reuse_threshold": float(exec_reuse_threshold),
    }


def _enhanced_stride_stats(g: pd.DataFrame) -> Dict[str, float]:
    # Prefer raw byte-address deltas. Cache-line deltas are a fallback for older
    # traces that only carried line IDs.
    def _entropy_stats(values: pd.Series) -> Tuple[int, float, float]:
        vals = values.dropna()
        if vals.empty:
            return 0, 0.0, 0.0
        vc = vals.round().astype("Int64").value_counts()
        probs = vc / float(vc.sum())
        entropy = float(-(probs * np.log2(probs)).sum()) if len(probs) else 0.0
        norm = safe_div(entropy, np.log2(len(vc)), default=0.0) if len(vc) > 1 else 0.0
        return int(len(vc)), entropy, float(norm)

    stride_bytes = g["line_local_addr_delta"].dropna() if "line_local_addr_delta" in g.columns else pd.Series(dtype=float)
    stride_bytes = stride_bytes[stride_bytes != 0]
    if stride_bytes.empty:
        stride_bytes = g["addr_delta"].dropna() if "addr_delta" in g.columns else pd.Series(dtype=float)
        stride_bytes = stride_bytes[stride_bytes != 0]

    if stride_bytes.empty:
        stride_lines = g["line_local_line_delta"].dropna() if "line_local_line_delta" in g.columns else pd.Series(dtype=float)
        stride_lines = stride_lines[stride_lines != 0]
        if stride_lines.empty:
            stride_lines = g["line_delta"].dropna() if "line_delta" in g.columns else pd.Series(dtype=float)
            stride_lines = stride_lines[stride_lines != 0]
        if stride_lines.empty:
            return {
                "dominant_stride_lines": np.nan, "dominant_stride_bytes": np.nan,
                "dominant_stride_delta_bytes": np.nan, "dominant_stride_delta_lines": np.nan,
                "dominant_stride_ratio": 0.0, "power2_stride_ratio": 0.0,
                "median_abs_stride_lines": np.nan, "median_abs_stride_bytes": np.nan,
                "small_stride_ratio": 0.0, "large_stride_ratio": 0.0, "unit_stride_ratio": 0.0,
                "stride_severity": 0.0, "distinct_stride_count": 0.0,
                "stride_entropy": 0.0, "stride_entropy_norm": 0.0,
            }
        dom_line, frac = dominant_value(stride_lines.round().astype("Int64").abs())
        abs_line = stride_lines.abs()
        distinct_count, entropy, entropy_norm = _entropy_stats(abs_line)
        dom_line_float = float(dom_line) if dom_line is not None and not pd.isna(dom_line) else np.nan
        dom_bytes_float = dom_line_float * CACHE_LINE_SIZE if np.isfinite(dom_line_float) else np.nan
        return {
            "dominant_stride_lines": dom_line_float,
            "dominant_stride_bytes": dom_bytes_float,
            "dominant_stride_delta_bytes": dom_bytes_float,
            "dominant_stride_delta_lines": dom_line_float,
            "dominant_stride_ratio": float(frac),
            "power2_stride_ratio": float(abs_line.dropna().apply(is_power_of_two_int).mean()) if len(abs_line) else 0.0,
            "median_abs_stride_lines": float(abs_line.median()),
            "median_abs_stride_bytes": float(abs_line.median() * CACHE_LINE_SIZE),
            "small_stride_ratio": float((abs_line < 1).mean()) if len(abs_line) else 0.0,
            "large_stride_ratio": float((abs_line >= 1).mean()) if len(abs_line) else 0.0,
            "unit_stride_ratio": float((abs_line == 1).mean()) if len(abs_line) else 0.0,
            "stride_severity": float(clip01(dom_line_float / 8.0)) if np.isfinite(dom_line_float) else 0.0,
            "distinct_stride_count": float(distinct_count),
            "stride_entropy": float(entropy),
            "stride_entropy_norm": float(entropy_norm),
        }

    abs_bytes = stride_bytes.abs()
    if abs_bytes.empty:
        return {
            "dominant_stride_lines": np.nan, "dominant_stride_bytes": np.nan,
            "dominant_stride_delta_bytes": np.nan, "dominant_stride_delta_lines": np.nan,
            "dominant_stride_ratio": 0.0, "power2_stride_ratio": 0.0,
            "median_abs_stride_lines": np.nan, "median_abs_stride_bytes": np.nan,
            "small_stride_ratio": 0.0, "large_stride_ratio": 0.0, "unit_stride_ratio": 0.0,
            "stride_severity": 0.0, "distinct_stride_count": 0.0,
            "stride_entropy": 0.0, "stride_entropy_norm": 0.0,
        }
    dom, frac = dominant_value(abs_bytes.round().astype("Int64"))
    power2_ratio = float(abs_bytes.dropna().apply(is_power_of_two_int).mean()) if len(abs_bytes) else 0.0
    small_stride_ratio = float((abs_bytes < CACHE_LINE_SIZE).mean()) if len(abs_bytes) else 0.0
    large_stride_ratio = float((abs_bytes >= CACHE_LINE_SIZE).mean()) if len(abs_bytes) else 0.0
    unit_stride_ratio = float((abs_bytes <= CACHE_LINE_SIZE).mean()) if len(abs_bytes) else 0.0
    distinct_count, entropy, entropy_norm = _entropy_stats(abs_bytes)
    dom_bytes = float(dom) if dom is not None and not pd.isna(dom) else np.nan
    dom_lines = dom_bytes / CACHE_LINE_SIZE if np.isfinite(dom_bytes) else np.nan
    return {
        "dominant_stride_lines": dom_lines,
        "dominant_stride_bytes": dom_bytes,
        "dominant_stride_delta_bytes": dom_bytes,
        "dominant_stride_delta_lines": dom_lines,
        "dominant_stride_ratio": float(frac),
        "power2_stride_ratio": power2_ratio,
        "median_abs_stride_lines": float(abs_bytes.median() / CACHE_LINE_SIZE),
        "median_abs_stride_bytes": float(abs_bytes.median()),
        "small_stride_ratio": small_stride_ratio,
        "large_stride_ratio": large_stride_ratio,
        "unit_stride_ratio": unit_stride_ratio,
        "stride_severity": float(clip01(dom_lines / 8.0)) if np.isfinite(dom_lines) else 0.0,
        "distinct_stride_count": float(distinct_count),
        "stride_entropy": float(entropy),
        "stride_entropy_norm": float(entropy_norm),
    }


def compute_enhanced_metrics_for_slice(
    g: pd.DataFrame,
    cache_sets: int = 64,
    cache_ways: int = 12,
    window_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute useful calculations from new trace fields for a selected slice."""
    cache_capacity_lines = max(1, int(cache_sets) * int(cache_ways))
    if g is None or g.empty:
        return {}
    g = add_derived_columns(g)
    unique_lines = int(g["cache_line"].nunique()) if "cache_line" in g.columns else int(g["miss_id"].nunique())
    seq_span = int(g["seq"].max() - g["seq"].min() + 1) if "seq" in g.columns and len(g) else len(g)
    size_values = pd.to_numeric(g["size"], errors="coerce") if "size" in g.columns else pd.Series(dtype=float)
    positive_sizes = size_values[size_values > 0].dropna()
    access_size = float(positive_sizes.median()) if len(positive_sizes) else 0.0
    hits = pd.to_numeric(g["hits_since_last"], errors="coerce").fillna(0).clip(lower=0) if "hits_since_last" in g.columns else pd.Series([0] * len(g))
    estimated_hits = float(hits.sum()) if len(hits) else 0.0
    estimated_accesses = float(len(g) + estimated_hits)
    miss_density = safe_div(float(len(g)), estimated_accesses)
    hits_mean = float(hits.mean()) if len(hits) else np.nan
    hits_std = float(hits.std(ddof=0)) if len(hits) else np.nan
    metrics: Dict[str, Any] = {
        "misses": int(len(g)),
        "seq_start": int(g["seq"].min()) if "seq" in g.columns else 0,
        "seq_end": int(g["seq"].max()) if "seq" in g.columns else 0,
        "seq_span": seq_span,
        "unique_lines": unique_lines,
        "bytes_touched": int(unique_lines * CACHE_LINE_SIZE),
        "footprint_ratio": safe_div(unique_lines, cache_capacity_lines),
        "miss_density_per_1k_accesses": safe_div(len(g), max(1, seq_span)) * 1000.0,
        "estimated_hits_since_last_sum": estimated_hits,
        "estimated_accesses_from_hit_gaps": estimated_accesses,
        "miss_density": float(miss_density),
        "miss_density_from_hits": float(miss_density),
        "mean_hits_since_last": hits_mean,
        "median_hits_since_last": float(hits.median()) if len(hits) else np.nan,
        "miss_burstiness_cv": safe_div(hits_std, hits_mean) if np.isfinite(hits_mean) and hits_mean > 0 else 0.0,
        "access_size_bytes": access_size,
        "capacity_gt_ratio": float((g["miss_type"].astype(str).str.contains("cap", na=False)).mean()) if "miss_type" in g.columns else 0.0,
        "conflict_gt_ratio": float((g["miss_type"].astype(str).str.contains("conf", na=False)).mean()) if "miss_type" in g.columns else 0.0,
        "phase_count": int(g["phase_id"].nunique()) if "phase_id" in g.columns else 0,
        "miss_phase_count": int(g["miss_phase_id"].nunique()) if "miss_phase_id" in g.columns else 0,
    }
    assoc_window_size = max(1, int(window_size or max(1000, cache_capacity_lines)))
    global_set_metrics = _enhanced_set_stats(g, cache_sets, cache_ways)
    metrics.update(global_set_metrics)
    metrics["global_footprint_ratio"] = metrics["footprint_ratio"]
    metrics["global_set_coverage"] = global_set_metrics.get("set_coverage", 0.0)
    metrics["global_set_cv"] = global_set_metrics.get("set_cv", 0.0)
    metrics["global_overfill"] = global_set_metrics.get("overfill", 1.0)
    try:
        win_sets, win_miss_ids, win_evicted_ids, win_addresses, _win_mode, _win_info = get_line_id_lists_from_df(
            g, cache_sets=cache_sets, cache_line_size=CACHE_LINE_SIZE
        )
        _window_stats, window_agg = compute_all_window_stats(
            win_sets,
            win_miss_ids,
            win_evicted_ids,
            cache_sets,
            cache_ways,
            assoc_window_size,
            addresses=win_addresses,
            cache_line_size=CACHE_LINE_SIZE,
        )
        metrics["diagnostic_basis"] = "windowed"
        metrics["window_count"] = int(window_agg.get("num_windows", 0) or 0)
        metrics["assoc_window_size"] = int(assoc_window_size)
        metrics["window_capacity_ratio"] = safe_div(float(assoc_window_size), float(cache_capacity_lines))
        metrics["window_trace_coverage"] = 1.0
        metrics["window_reliability_score"] = clip01(
            0.45 * clip01(float(metrics["window_count"]) / 20.0) +
            0.35 +
            0.20 * (1.0 if assoc_window_size >= cache_capacity_lines else safe_div(float(assoc_window_size), float(cache_capacity_lines)))
        )
        metrics["window_avg_set_coverage"] = float(window_agg.get("avg_setcov", global_set_metrics.get("set_coverage", 0.0)) or 0.0)
        metrics["window_avg_footprint_ratio"] = float(window_agg.get("avg_footprint", metrics["footprint_ratio"]) or 0.0)
        metrics["window_p95_footprint_ratio"] = float(window_agg.get("diag_footprint", window_agg.get("p95_footprint", metrics["footprint_ratio"])) or 0.0)
        metrics["window_avg_overfill"] = float(window_agg.get("avg_overfill", global_set_metrics.get("overfill", 1.0)) or 1.0)
        metrics["window_p95_overfill"] = float(window_agg.get("diag_overfill", window_agg.get("p95_overfill", global_set_metrics.get("overfill", 1.0))) or 1.0)
        metrics["window_avg_set_cv"] = float(window_agg.get("avg_cv", global_set_metrics.get("set_cv", 0.0)) or 0.0)
        metrics["window_p95_set_cv"] = float(window_agg.get("diag_cv", window_agg.get("p95_cv", global_set_metrics.get("set_cv", 0.0))) or 0.0)
        metrics["set_coverage"] = float(window_agg.get("diag_setcov", metrics["window_avg_set_coverage"]) or 0.0)
        metrics["footprint_ratio"] = float(window_agg.get("diag_footprint", metrics["window_p95_footprint_ratio"]) or 0.0)
        metrics["overfill"] = float(window_agg.get("diag_overfill", metrics["window_p95_overfill"]) or 1.0)
        metrics["set_cv"] = float(window_agg.get("diag_cv", metrics["window_p95_set_cv"]) or 0.0)
    except Exception as _window_metric_error:
        metrics["diagnostic_basis"] = "global_fallback"
        metrics["window_metric_error"] = str(_window_metric_error)
    try:
        assoc_sets = pd.to_numeric(g["set"], errors="coerce").fillna(-1).astype("int64").tolist()
        if "cache_line" in g.columns:
            assoc_lines = pd.to_numeric(g["cache_line"], errors="coerce").fillna(-1).astype("int64").tolist()
        elif "miss_id" in g.columns:
            assoc_lines = pd.to_numeric(g["miss_id"], errors="coerce").fillna(-1).astype("int64").tolist()
        else:
            assoc_lines = (pd.to_numeric(g["miss_addr"], errors="coerce").fillna(-1).astype("int64") // CACHE_LINE_SIZE).tolist()
        metrics.update(compute_windowed_associativity_pressure(
            assoc_sets,
            assoc_lines,
            cache_sets,
            cache_ways,
            assoc_window_size,
        ))
    except Exception:
        metrics.update(_empty_assoc_pressure_metrics(assoc_window_size))
    metrics.update(_enhanced_reuse_stats(g, cache_capacity_lines))
    metrics.update(_enhanced_stride_stats(g))
    dominant_stride_bytes = abs(float(metrics.get("dominant_stride_bytes", 0.0) or 0.0))
    if dominant_stride_bytes >= CACHE_LINE_SIZE and access_size > 0:
        spatial_utilization = clip01(access_size / float(CACHE_LINE_SIZE))
    else:
        spatial_utilization = 1.0
    metrics["spatial_utilization"] = float(spatial_utilization)
    metrics["spatial_line_utilization"] = float(spatial_utilization)
    dom_ratio = float(metrics.get("dominant_stride_ratio", 0.0) or 0.0)
    if not np.isfinite(dominant_stride_bytes) or dominant_stride_bytes <= 0 or dom_ratio < 0.2:
        stride_interpretation = "irregular or weak stride"
    elif dominant_stride_bytes < CACHE_LINE_SIZE:
        stride_interpretation = "contiguous/sub-line stride"
    elif abs(dominant_stride_bytes - CACHE_LINE_SIZE) < 1e-9:
        stride_interpretation = "cache-line stride / poor spatial locality"
    else:
        stride_interpretation = "large stride / poor spatial locality"
    metrics["stride_interpretation"] = stride_interpretation

    assoc_pressure = float(metrics.get("assoc_pressure_p95", 0.0) or 0.0)
    assoc_overfull = float(metrics.get("assoc_overfull_set_ratio_avg", 0.0) or 0.0)
    assoc_excess = float(metrics.get("assoc_excess_line_ratio_avg", 0.0) or 0.0)
    setcov = float(metrics.get("set_coverage", 0.0) or 0.0)
    setcv = float(metrics.get("set_cv", 0.0) or 0.0)
    overfill = float(metrics.get("overfill", 1.0) or 1.0)
    large_stride_ratio = float(metrics.get("large_stride_ratio", 0.0) or 0.0)
    dominant_stride_ratio = float(metrics.get("dominant_stride_ratio", 0.0) or 0.0)
    conflict_gt_ratio = float(metrics.get("conflict_gt_ratio", 0.0) or 0.0)

    assoc_strength = max(
        clip01((assoc_pressure - 1.0) / 0.75),
        clip01(assoc_overfull / 0.60),
        clip01(assoc_excess / 0.25),
    )
    broad_balanced_sets = (
        clip01((setcov - 0.70) / 0.30) *
        (1.0 - clip01(setcv / 0.60)) *
        (1.0 - clip01(max(0.0, overfill - 1.0) / 1.25))
    )
    dense_misses = clip01((float(miss_density) - 0.05) / 0.20)
    irregular_large_stride = clip01(large_stride_ratio * (1.0 - dominant_stride_ratio))
    dense_interleaved_misses = clip01(dense_misses * max(0.25, 1.0 - dominant_stride_ratio))
    trace_balanced_conflict = clip01(
        assoc_strength *
        broad_balanced_sets *
        max(dense_interleaved_misses, 0.65 * irregular_large_stride)
    )
    # GT is exposed only as a calibration/evaluation warning.  It must not feed
    # the model score, otherwise prediction-vs-ground-truth is no longer
    # independent.
    gt_balanced_conflict = clip01((conflict_gt_ratio - 0.55) / 0.40) * assoc_strength * clip01((setcov - 0.70) / 0.30)
    metrics["assoc_pressure_strength"] = float(assoc_strength)
    metrics["broad_balanced_set_use"] = float(broad_balanced_sets)
    metrics["dense_miss_window_score"] = float(dense_misses)
    metrics["dense_interleaved_miss_score"] = float(dense_interleaved_misses)
    metrics["irregular_large_stride_score"] = float(irregular_large_stride)
    metrics["trace_balanced_conflict_score"] = float(trace_balanced_conflict)
    metrics["gt_balanced_conflict_score"] = float(gt_balanced_conflict)
    metrics["balanced_conflict_score"] = float(trace_balanced_conflict)
    return metrics


def enhanced_remedy_text(primary: str) -> Tuple[str, List[str]]:
    if primary == "blocking_tiling":
        return "Use blocking/tiling first. The selected region shows reusable working-set pressure and/or long reuse distance.", [
            "Tile the hot loop nest so the active rows/columns/arrays fit closer to L1D capacity.",
            "After the change, footprint_ratio and long_reuse_ratio should decrease.",
            "Check that SetCV/overfill do not increase; otherwise add padding too.",
        ]
    if primary == "working_set_reduction":
        return "Reduce the active working set or split the computation into smaller phases.", [
            "Separate hot data from cold data and avoid keeping unnecessary arrays active in the same phase.",
            "Fuse or split loops based on which option reduces bytes_touched during each phase.",
            "Re-run and check unique_lines, bytes_touched, and footprint_ratio.",
        ]
    if primary == "loop_reordering":
        return "Change loop/traversal order. Raw-address stride suggests poor spatial locality.", [
            "Move the unit-stride dimension into the inner loop where possible.",
            "For row-major C/C++, prefer inner loops where j changes fastest for a[i][j].",
            "Re-run and check dominant_stride_bytes and large_stride_ratio.",
        ]
    if primary == "padding":
        return "Try padding or leading-dimension adjustment. The set-level evidence suggests concentrated or distributed associativity pressure.", [
            "Add a small padding column/element to break repeated mapping of same-shaped arrays to the same cache sets.",
            "Avoid leading dimensions that are powers of two or exact cache-related multiples.",
            "Re-run and check overfill, SetCV, hot_set_top4_fraction, and balanced_conflict_score.",
        ]
    if primary == "stride_indexing_change":
        return "Change stride/indexing pattern. The analysis suggests stride-induced set aliasing.", [
            "Inspect index expressions on the hot source line, especially i*stride, i*width, or fixed pointer steps.",
            "Change traversal order or dimensions to distribute accesses across more sets.",
            "Re-run and check power2_stride_ratio, dominant_stride_ratio, and set_coverage.",
        ]
    if primary == "data_layout_change":
        return "Consider a data-layout transformation. Both locality and set-distribution evidence are present.", [
            "Consider SoA vs AoS depending on which fields are accessed together.",
            "Group hot fields and separate rarely used fields.",
            "Use line×set and line×phase heatmaps to confirm the new layout reduces hot-line concentration.",
        ]
    return "Likely streaming or low-reuse behaviour. Cache retention may not help much if lines are used once.", [
        "Check no_reuse_event_ratio and median reuse distances.",
        "Use prefetching only if the stream is regular and predictable.",
        "Focus on reducing memory traffic if there is genuinely no future reuse.",
    ]


def diagnose_from_enhanced_metrics(metrics: Dict[str, Any], cache_sets: int, cache_ways: int) -> EnhancedDiagnosis:
    fp = float(metrics.get("footprint_ratio", 0.0) or 0.0)
    setcov = float(metrics.get("set_coverage", 0.0) or 0.0)
    setcv = float(metrics.get("set_cv", 0.0) or 0.0)
    overfill = float(metrics.get("overfill", 0.0) or 0.0)
    long_reuse = max(
        float(metrics.get("long_reuse_ratio", 0.0) or 0.0),
        float(metrics.get("long_exec_reuse_ratio", 0.0) or 0.0),
    )
    short_reuse = float(metrics.get("short_reuse_ratio", 0.0) or 0.0)
    no_reuse = float(metrics.get("no_reuse_event_ratio", 0.0) or 0.0)
    dom_stride_ratio = float(metrics.get("dominant_stride_ratio", 0.0) or 0.0)
    power2_stride = float(metrics.get("power2_stride_ratio", 0.0) or 0.0)
    large_stride = float(metrics.get("large_stride_ratio", 0.0) or 0.0)
    hot1 = float(metrics.get("hot_set_top1_fraction", 0.0) or 0.0)
    hot4 = float(metrics.get("hot_set_top4_fraction", 0.0) or 0.0)
    access_size_bytes = float(metrics.get("access_size_bytes", 0.0) or 0.0)
    spatial_utilization = clip01(float(metrics.get("spatial_utilization", 0.0) or 0.0))
    if spatial_utilization <= 0.0 and access_size_bytes > 0:
        spatial_utilization = clip01(access_size_bytes / float(CACHE_LINE_SIZE))
    spatial_waste = clip01(1.0 - spatial_utilization) if access_size_bytes > 0 else 0.0
    matrix_mult_hint = clip01(float(metrics.get("matrix_mult_hint", 0.0) or 0.0))
    blocked_matrix_hint = clip01(float(metrics.get("blocked_matrix_hint", 0.0) or 0.0))
    stride_traversal_hint = clip01(float(metrics.get("stride_traversal_hint", 0.0) or 0.0))
    balanced_conflict = clip01(float(metrics.get("balanced_conflict_score", 0.0) or 0.0))
    trace_balanced_conflict = clip01(float(metrics.get("trace_balanced_conflict_score", 0.0) or 0.0))
    gt_balanced_conflict = clip01(float(metrics.get("gt_balanced_conflict_score", 0.0) or 0.0))

    # Capacity: large/broad working set, long reuse distance, no reuse/streaming.
    e_footprint = clip01((fp - 0.8) / 2.2)
    e_broad_sets = clip01((setcov - 0.45) / 0.45)
    e_long_reuse = clip01(long_reuse)
    e_no_reuse_streaming = clip01(no_reuse * e_footprint)
    e_density_capacity = clip01(float(metrics.get("miss_density_per_1k_accesses", 0.0) or 0.0) / 80.0) * e_broad_sets
    capacity_score = clip01(0.32 * e_footprint + 0.23 * e_broad_sets + 0.20 * e_long_reuse + 0.15 * e_no_reuse_streaming + 0.10 * e_density_capacity)

    # Conflict: few/hot sets, high SetCV/overfill, power-of-two or large regular stride, short recurrence.
    e_low_setcov = clip01((0.55 - setcov) / 0.55)
    e_setcv = clip01(setcv / 2.5)
    # Overfill is now a set-concentration factor. Around 1.0 is balanced;
    # values above ~2 mean a small group of sets is much hotter than expected.
    e_overfill = clip01((overfill - 1.15) / 2.85)
    e_hotsets = clip01(0.45 * hot1 + 0.55 * hot4)
    # A one-line stride with an 8-byte access is not a conflict indicator by
    # itself; it is a spatial-locality/access-order indicator. Treat it as
    # strong when the stride is regular and each access uses only a small part of
    # the 64-byte cache line.
    one_line_or_larger_stride = 1.0 if abs(float(metrics.get("dominant_stride_lines", 0.0) or 0.0)) >= 1.0 else 0.0
    e_spatial_locality_stride = clip01(dom_stride_ratio * one_line_or_larger_stride * spatial_waste)
    e_stride_alias_raw = clip01(0.35 * dom_stride_ratio + 0.35 * power2_stride + 0.30 * large_stride)
    # A regular stride alone does not prove conflict. It becomes conflict evidence
    # only when set distribution is also narrow/imbalanced/hot. This prevents
    # matrix-multiplication capacity cases from being diagnosed as conflict just
    # because B[k][j] has a regular large stride.
    set_concentration_gate = clip01(0.40 * e_low_setcov + 0.35 * e_setcv + 0.25 * e_overfill)
    e_stride_alias = clip01(e_stride_alias_raw * (0.25 + 0.75 * set_concentration_gate))
    e_short_reuse = clip01(short_reuse * (0.35 + 0.65 * set_concentration_gate))
    conflict_score = clip01(0.26 * e_low_setcov + 0.26 * e_setcv + 0.24 * e_overfill + 0.14 * e_hotsets + 0.07 * e_stride_alias + 0.03 * e_short_reuse)

    if balanced_conflict >= 0.20:
        # Distributed conflict: SetCoverage can be high and SetCV/Overfill can
        # look benign, yet short windows show more distinct lines per set than
        # associativity can hold. This catches Himeno-style same-shape array
        # aliasing without treating every large stride as conflict.
        conflict_score = max(conflict_score, clip01(0.20 + 0.80 * balanced_conflict))
        capacity_score = clip01(capacity_score * (1.0 - 0.75 * balanced_conflict))

    total = capacity_score + conflict_score
    signed = 0.0 if total < 1e-12 else clip_signed((capacity_score - conflict_score) / total)
    confidence = clip01(abs(signed) * 0.65 + max(capacity_score, conflict_score) * 0.35)
    label = signed_score_label(signed)

    # Broad, balanced, large-footprint pressure is the classic capacity/tiling case.
    # Use it as a tie-breaker against access-order/conflict remedies.
    broad_capacity_clean = clip01(e_footprint * e_broad_sets * (1.0 - e_setcv) * (1.0 - e_overfill) * (1.0 - 0.85 * balanced_conflict))
    no_set_contention = clip01((1.0 - e_setcv) * (1.0 - e_overfill) * e_broad_sets * (1.0 - 0.90 * balanced_conflict))
    # Matrix multiplication has a real large stride on B[k][j], but it is part of
    # a reusable three-array nested-loop kernel. Do not treat that stride as a
    # standalone traversal-order problem unless the source context is not matrix-like.
    spatial_access_order_case = clip01(
        e_spatial_locality_stride *
        no_set_contention *
        max(0.70, stride_traversal_hint) *
        (1.0 - 0.90 * matrix_mult_hint)
    )
    matrix_blocking_case = clip01(matrix_mult_hint * e_footprint * e_broad_sets * no_set_contention)

    blocking_raw = clip01(
        0.34 * e_footprint +
        0.24 * e_long_reuse +
        0.20 * e_broad_sets +
        0.12 * (1.0 - e_overfill) +
        0.10 * (1.0 - e_stride_alias_raw) +
        0.20 * broad_capacity_clean +
        0.35 * matrix_blocking_case
    )
    # Do not let generic capacity/footprint pressure hide a clear access-order
    # problem. For stride=8 over int64_t, dominant_stride=64 B and utilization=12.5%,
    # so loop reordering / traversal change should be the first remedy.
    blocking_raw = clip01(blocking_raw * (1.0 - 0.75 * spatial_access_order_case))
    blocking_raw = clip01(blocking_raw * (1.0 - 0.80 * balanced_conflict))
    loop_reorder_raw = clip01((
        0.42 * e_spatial_locality_stride +
        0.20 * dom_stride_ratio +
        0.16 * (1.0 - e_overfill) +
        0.10 * e_footprint +
        0.08 * e_broad_sets +
        0.04 * (1.0 - e_setcv)
    ) * (1.0 - 0.85 * matrix_mult_hint))

    loop_reordering_score = clip01(loop_reorder_raw * (0.70 + 0.30 * no_set_contention))
    if spatial_access_order_case >= 0.55:
        loop_reordering_score = max(loop_reordering_score, clip01(0.75 + 0.20 * spatial_access_order_case))

    if matrix_blocking_case >= 0.45:
        blocking_raw = max(blocking_raw, clip01(0.78 + 0.15 * matrix_blocking_case))
        loop_reordering_score *= 0.35

    if stride_traversal_hint >= 0.75 and spatial_access_order_case >= 0.35 and matrix_mult_hint < 0.5:
        loop_reordering_score = max(loop_reordering_score, clip01(0.78 + 0.17 * spatial_access_order_case))
        blocking_raw *= 0.45

    padding_score = clip01((0.34 * e_overfill + 0.28 * e_setcv + 0.20 * e_low_setcov + 0.10 * power2_stride + 0.08 * e_hotsets) * (1.0 - 0.65 * broad_capacity_clean))
    stride_indexing_score = clip01(max((0.34 * e_stride_alias + 0.24 * e_overfill + 0.20 * e_setcv + 0.12 * e_short_reuse + 0.10 * e_low_setcov) * (1.0 - 0.55 * broad_capacity_clean), 0.55 * spatial_access_order_case))
    data_layout_score = clip01((0.30 * e_setcv + 0.24 * e_overfill + 0.16 * large_stride + 0.17 * e_footprint + 0.13 * e_hotsets) * (1.0 - 0.45 * broad_capacity_clean))
    if balanced_conflict >= 0.20:
        padding_score = max(padding_score, clip01(0.30 + 0.58 * balanced_conflict))
        stride_indexing_score = max(stride_indexing_score, clip01(0.22 + 0.48 * balanced_conflict))
        data_layout_score = max(data_layout_score, clip01(0.25 + 0.52 * balanced_conflict))
    if max(padding_score, stride_indexing_score) >= 0.70:
        data_layout_score = min(data_layout_score, max(padding_score, stride_indexing_score) - 0.08)

    workset_reduction_score = clip01((0.45 * e_footprint + 0.22 * e_no_reuse_streaming + 0.18 * e_broad_sets + 0.15 * e_density_capacity) * (1.0 - 0.45 * spatial_access_order_case))
    if matrix_mult_hint >= 0.75:
        workset_reduction_score = min(workset_reduction_score * 0.70, max(0.0, blocking_raw - 0.06))

    prefetch_score = clip01(0.45 * no_reuse + 0.25 * e_footprint + 0.20 * e_broad_sets + 0.10 * dom_stride_ratio)
    prefetch_score = clip01(prefetch_score * (1.0 - 0.70 * matrix_mult_hint) * (1.0 - 0.65 * spatial_access_order_case))

    remedy_scores = {
        "blocking_tiling": blocking_raw,
        "working_set_reduction": workset_reduction_score,
        "loop_reordering": loop_reordering_score,
        "padding": padding_score,
        "stride_indexing_change": stride_indexing_score,
        "data_layout_change": data_layout_score,
        "prefetch_or_streaming_handling": prefetch_score,
    }
    primary = max(remedy_scores, key=remedy_scores.get)
    recommendation, actions = enhanced_remedy_text(primary)
    evidence = {
        "footprint_pressure": e_footprint,
        "broad_set_use": e_broad_sets,
        "long_reuse": e_long_reuse,
        "streaming_or_no_reuse": e_no_reuse_streaming,
        "low_set_coverage": e_low_setcov,
        "set_imbalance_cv": e_setcv,
        "set_concentration_overfill": e_overfill,
        "hot_set_focus": e_hotsets,
        "stride_aliasing_raw": e_stride_alias_raw,
        "stride_aliasing_gated_by_set_concentration": e_stride_alias,
        "broad_capacity_clean": broad_capacity_clean,
        "matrix_mult_hint": matrix_mult_hint,
        "blocked_matrix_hint": blocked_matrix_hint,
        "matrix_blocking_case": matrix_blocking_case,
        "stride_traversal_hint": stride_traversal_hint,
        "balanced_conflict_score": balanced_conflict,
        "trace_balanced_conflict_score": trace_balanced_conflict,
        "gt_balanced_conflict_score": gt_balanced_conflict,
        "assoc_pressure_strength": clip01(float(metrics.get("assoc_pressure_strength", 0.0) or 0.0)),
        "assoc_pressure_p95": clip01((float(metrics.get("assoc_pressure_p95", 0.0) or 0.0)) / 2.0),
        "assoc_overfull_set_ratio": clip01(float(metrics.get("assoc_overfull_set_ratio_avg", 0.0) or 0.0)),
        "dense_interleaved_misses": clip01(float(metrics.get("dense_interleaved_miss_score", 0.0) or 0.0)),
        "spatial_locality_stride": e_spatial_locality_stride,
        "spatial_access_order_case": spatial_access_order_case,
        "spatial_line_utilization": spatial_utilization,
        "short_reuse": e_short_reuse,
    }
    return EnhancedDiagnosis(float(signed), label, float(capacity_score), float(conflict_score), float(confidence), primary, recommendation, {k: float(v) for k, v in remedy_scores.items()}, {k: float(v) for k, v in evidence.items()}, actions)


def compute_enhanced_analysis(
    df: pd.DataFrame,
    cache_sets: int = 64,
    cache_ways: int = 12,
    window_size: Optional[int] = None,
) -> Tuple[Dict[str, Any], EnhancedDiagnosis]:
    g = add_derived_columns(df) if df is not None and not df.empty else pd.DataFrame()
    metrics = compute_enhanced_metrics_for_slice(g, cache_sets, cache_ways, window_size=window_size)
    remedy_diag = diagnose_from_enhanced_metrics(metrics, cache_sets, cache_ways)

    effective_window = max(
        1,
        int(window_size or metrics.get("assoc_window_size", 1000) or 1000),
    )
    try:
        sets, miss_ids, _evicted_ids, _addresses, _mode, _addr_info = get_line_id_lists_from_df(
            g,
            cache_sets=cache_sets,
            cache_line_size=CACHE_LINE_SIZE,
        )
        miss_distance = compute_miss_distance_by_set(
            sets,
            miss_ids,
            max(1, int(cache_sets) * int(cache_ways)),
            int(cache_ways),
        )
        miss_dist_long_pct = float(miss_distance.get("long_pct", 50.0) or 0.0)
    except Exception:
        miss_dist_long_pct = 50.0

    classifier_score, classifier_signals = compute_combined_score(
        float(metrics.get("set_coverage", 0.0) or 0.0),
        float(metrics.get("footprint_ratio", 0.0) or 0.0),
        float(metrics.get("overfill", 1.0) or 1.0),
        float(metrics.get("set_cv", 0.0) or 0.0),
        miss_dist_long_pct,
        0.0,
        0.0,
        effective_window,
        int(cache_ways),
        cache_sets=int(cache_sets),
        window_event_count=effective_window,
        score_mode="counter",
    )
    primary_names = ("setcov", "footprint", "overfill", "setcv", "miss_dist")
    metrics["classifier_score"] = float(classifier_score)
    metrics["classifier_label"] = signed_score_label(classifier_score)
    metrics["classifier_confidence"] = abs(float(classifier_score))
    metrics["classifier_combination_method"] = "arithmetic_mean"
    metrics["classifier_miss_dist_long_pct"] = float(miss_dist_long_pct)
    for name in primary_names:
        metrics[f"classifier_signed_{name}"] = float(classifier_signals.get(name, 0.0))
    metrics["remedy_evidence_score"] = float(remedy_diag.score)
    metrics["remedy_capacity_evidence"] = float(remedy_diag.capacity_score)
    metrics["remedy_conflict_evidence"] = float(remedy_diag.conflict_score)

    diag = EnhancedDiagnosis(
        score=float(classifier_score),
        label=signed_score_label(classifier_score),
        capacity_score=max(0.0, float(classifier_score)),
        conflict_score=max(0.0, -float(classifier_score)),
        confidence=abs(float(classifier_score)),
        primary_remedy=remedy_diag.primary_remedy,
        recommendation=remedy_diag.recommendation,
        remedy_scores=dict(remedy_diag.remedy_scores),
        evidence=dict(remedy_diag.evidence),
        actions=list(remedy_diag.actions),
    )
    return metrics, diag


def source_line_summary_enhanced(
    df: pd.DataFrame,
    cache_sets: int = 64,
    cache_ways: int = 12,
    max_rows: Optional[int] = None,
    window_size: Optional[int] = None,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if df is None or df.empty or "line_num" not in df.columns:
        return pd.DataFrame()
    gdf = add_derived_columns(df)
    for line_num, g in gdf.groupby("line_num", dropna=False):
        metrics, diag = compute_enhanced_analysis(
            g,
            cache_sets,
            cache_ways,
            window_size=window_size,
        )
        rows.append({
            "line_num": int(line_num) if not pd.isna(line_num) else -1,
            "misses": metrics.get("misses", 0),
            "score_-1_conflict_+1_capacity": round(diag.score, 3),
            "label": diag.label,
            "primary_remedy": diag.primary_remedy,
            "confidence": round(diag.confidence, 3),
            "footprint_ratio": round(metrics.get("footprint_ratio", 0.0), 3),
            "set_coverage": round(metrics.get("set_coverage", 0.0), 3),
            "set_cv": round(metrics.get("set_cv", 0.0), 3),
            "overfill": round(metrics.get("overfill", 0.0), 3),
            "assoc_pressure_p95": round(metrics.get("assoc_pressure_p95", 0.0), 3),
            "overfull_set_ratio": round(metrics.get("assoc_overfull_set_ratio_avg", 0.0), 3),
            "balanced_conflict_score": round(metrics.get("balanced_conflict_score", 0.0), 3),
            "dominant_stride_bytes": metrics.get("dominant_stride_bytes", np.nan),
            "dominant_stride_ratio": round(metrics.get("dominant_stride_ratio", 0.0), 3),
            "power2_stride_ratio": round(metrics.get("power2_stride_ratio", 0.0), 3),
            "long_reuse_ratio": round(metrics.get("long_reuse_ratio", 0.0), 3),
            "no_reuse_event_ratio": round(metrics.get("no_reuse_event_ratio", 0.0), 3),
            "capacity_gt_ratio": round(metrics.get("capacity_gt_ratio", 0.0), 3),
            "conflict_gt_ratio": round(metrics.get("conflict_gt_ratio", 0.0), 3),
        })
    out = pd.DataFrame(rows).sort_values("misses", ascending=False).reset_index(drop=True)
    return out.head(max_rows) if max_rows is not None else out


def phase_summary_enhanced(
    df: pd.DataFrame,
    cache_sets: int = 64,
    cache_ways: int = 12,
    phase_col: str = "phase_id",
    window_size: Optional[int] = None,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if df is None or df.empty:
        return pd.DataFrame()
    gdf = add_derived_columns(df)
    if phase_col not in gdf.columns:
        return pd.DataFrame()
    for phase, g in gdf.groupby(phase_col, dropna=False):
        metrics, diag = compute_enhanced_analysis(
            g,
            cache_sets,
            cache_ways,
            window_size=window_size,
        )
        rows.append({
            "phase": int(phase),
            "seq_start": metrics.get("seq_start", 0),
            "seq_end": metrics.get("seq_end", 0),
            "misses": metrics.get("misses", 0),
            "estimated_hits": round(metrics.get("estimated_hits_since_last_sum", 0.0), 1),
            "miss_density": round(metrics.get("miss_density", 0.0), 5),
            "miss_density_per_1k": round(metrics.get("miss_density_per_1k_accesses", 0.0), 3),
            "score_-1_conflict_+1_capacity": round(diag.score, 3),
            "label": diag.label,
            "primary_remedy": diag.primary_remedy,
            "confidence": round(diag.confidence, 3),
            "footprint_ratio": round(metrics.get("footprint_ratio", 0.0), 3),
            "set_coverage": round(metrics.get("set_coverage", 0.0), 3),
            "set_cv": round(metrics.get("set_cv", 0.0), 3),
            "overfill": round(metrics.get("overfill", 0.0), 3),
            "assoc_pressure_p95": round(metrics.get("assoc_pressure_p95", 0.0), 3),
            "overfull_set_ratio": round(metrics.get("assoc_overfull_set_ratio_avg", 0.0), 3),
            "balanced_conflict_score": round(metrics.get("balanced_conflict_score", 0.0), 3),
            "long_reuse_ratio": round(metrics.get("long_reuse_ratio", 0.0), 3),
            "long_exec_reuse_ratio": round(metrics.get("long_exec_reuse_ratio", 0.0), 3),
            "median_exec_reuse": metrics.get("median_reuse_seq_distance", np.nan),
            "dominant_stride_bytes": metrics.get("dominant_stride_bytes", np.nan),
            "dominant_stride_ratio": round(metrics.get("dominant_stride_ratio", 0.0), 3),
            "large_stride_ratio": round(metrics.get("large_stride_ratio", 0.0), 3),
            "stride_interpretation": metrics.get("stride_interpretation", ""),
            "hot_set_top1_fraction": round(metrics.get("hot_set_top1_fraction", 0.0), 3),
            "hot_set_top4_fraction": round(metrics.get("hot_set_top4_fraction", 0.0), 3),
            "capacity_gt_ratio": round(metrics.get("capacity_gt_ratio", 0.0), 3),
            "conflict_gt_ratio": round(metrics.get("conflict_gt_ratio", 0.0), 3),
        })
    return pd.DataFrame(rows).sort_values("phase").reset_index(drop=True)


def _reindex_numeric_phase_columns(table: pd.DataFrame, max_extra_columns: int = 10000) -> pd.DataFrame:
    """Keep heatmap X positions aligned with actual numeric phase IDs."""
    if table is None or table.empty:
        return table

    cols = pd.to_numeric(pd.Index(table.columns), errors="coerce")
    numeric_cols = cols[~pd.isna(cols)].astype(int)
    if len(numeric_cols) == 0:
        return table

    min_phase = int(numeric_cols.min())
    max_phase = int(numeric_cols.max())
    if max_phase < min_phase:
        return table

    # Reindexing is the most honest display because it leaves empty execution
    # phases visibly empty.  Keep a guard so an unusually sparse trace cannot
    # allocate a huge heatmap.
    if (max_phase - min_phase + 1) > max_extra_columns:
        return table

    out = table.copy()
    out.columns = pd.to_numeric(pd.Index(out.columns), errors="coerce").fillna(min_phase).astype(int)
    out = out.T.groupby(level=0).sum().T
    start = min(0, min_phase)
    return out.reindex(columns=range(start, max_phase + 1), fill_value=0)


def set_phase_heatmap_enhanced(df: pd.DataFrame, cache_sets: int, phase_col: str = "phase_id") -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    gdf = add_derived_columns(df)
    table = gdf.pivot_table(index="set", columns=phase_col, values="addr", aggfunc="count", fill_value=0)
    table = table.reindex(range(cache_sets), fill_value=0)
    return _reindex_numeric_phase_columns(table)


def _prepare_source_line_heatmap(
    table: pd.DataFrame,
    max_source_line: Optional[int] = None,
    selected_line: Optional[int] = None,
) -> pd.DataFrame:
    """Prepare source-line heatmaps without inventing thousands of rows.

    The GUI knows the loaded source-file length, so whole-program views are
    limited to that file.  When a line is selected, the heatmap should collapse
    to that single line.  Without GUI context we only densify small ranges and
    otherwise keep a sparse table with real line-number labels.
    """
    if table is None or table.empty:
        return table

    out = table.copy()
    out.index = pd.to_numeric(pd.Index(out.index), errors="coerce").fillna(-1).astype(int)
    out = out.groupby(level=0).sum()
    out = out[out.index >= 0].sort_index()
    if out.empty:
        return out

    if selected_line is not None:
        return out.reindex([int(selected_line)], fill_value=0)

    if max_source_line is not None and int(max_source_line) > 0:
        max_line = int(max_source_line)
        out = out[(out.index >= 1) & (out.index <= max_line)]
        return out.reindex(range(1, max_line + 1), fill_value=0)

    min_line = int(out.index.min())
    max_line = int(out.index.max())
    if 0 <= min_line <= max_line and (max_line - min_line + 1) <= 300:
        return out.reindex(range(min_line, max_line + 1), fill_value=0)

    return out


def line_phase_heatmap_enhanced(
    df: pd.DataFrame,
    phase_col: str = "phase_id",
    max_source_line: Optional[int] = None,
    selected_line: Optional[int] = None,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    gdf = add_derived_columns(df)
    table = gdf.pivot_table(index="line_num", columns=phase_col, values="addr", aggfunc="count", fill_value=0)
    table = _prepare_source_line_heatmap(table, max_source_line=max_source_line, selected_line=selected_line)
    return _reindex_numeric_phase_columns(table)


def line_set_heatmap_enhanced(
    df: pd.DataFrame,
    cache_sets: int,
    max_source_line: Optional[int] = None,
    selected_line: Optional[int] = None,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    gdf = add_derived_columns(df)
    table = gdf.pivot_table(index="line_num", columns="set", values="addr", aggfunc="count", fill_value=0)
    table = _prepare_source_line_heatmap(table, max_source_line=max_source_line, selected_line=selected_line)
    return table.reindex(columns=range(cache_sets), fill_value=0)


def stride_phase_heatmap_enhanced(df: pd.DataFrame, phase_col: str = "phase_id") -> pd.DataFrame:
    """Frequency of stride-size bins across execution phases."""
    if df is None or df.empty:
        return pd.DataFrame()
    gdf = add_derived_columns(df)
    if "abs_addr_delta" in gdf.columns:
        stride_bytes = pd.to_numeric(gdf["abs_addr_delta"], errors="coerce")
    elif "abs_line_delta" in gdf.columns:
        stride_bytes = pd.to_numeric(gdf["abs_line_delta"], errors="coerce") * CACHE_LINE_SIZE
    else:
        return pd.DataFrame()
    gdf = gdf.copy()
    gdf["_stride_bytes"] = stride_bytes
    gdf = gdf[(gdf["_stride_bytes"].notna()) & (gdf["_stride_bytes"] > 0)]
    if gdf.empty or phase_col not in gdf.columns:
        return pd.DataFrame()

    bins = [-1, CACHE_LINE_SIZE - 1, CACHE_LINE_SIZE, 4 * CACHE_LINE_SIZE, 16 * CACHE_LINE_SIZE, np.inf]
    labels = [
        f"<{CACHE_LINE_SIZE}B",
        f"{CACHE_LINE_SIZE}B",
        f"{CACHE_LINE_SIZE + 1}-{4 * CACHE_LINE_SIZE}B",
        f">{4 * CACHE_LINE_SIZE}-{16 * CACHE_LINE_SIZE}B",
        f">{16 * CACHE_LINE_SIZE}B",
    ]
    gdf["stride_bin"] = pd.cut(gdf["_stride_bytes"], bins=bins, labels=labels)
    table = gdf.pivot_table(index="stride_bin", columns=phase_col, values="addr", aggfunc="count", fill_value=0, observed=False)
    table = table.reindex(labels, fill_value=0)
    return _reindex_numeric_phase_columns(table)


def set_assoc_pressure_heatmap_enhanced(
    df: pd.DataFrame,
    cache_sets: int,
    cache_ways: int,
    window_size: int,
) -> pd.DataFrame:
    """Set x diagnostic-window associativity pressure.

    Cell value = unique miss-observed cache lines for a set inside a K-sized
    miss window, divided by associativity. Values above 1.0 mean that window
    observed more distinct lines for that set than the set can hold.
    """
    if df is None or df.empty or cache_sets <= 0 or cache_ways <= 0:
        return pd.DataFrame()
    gdf = add_derived_columns(df)
    if "set" not in gdf.columns or "cache_line" not in gdf.columns:
        return pd.DataFrame()

    wsize = max(1, int(window_size or 1000))
    gdf = gdf.copy()
    gdf["_diag_window"] = (pd.to_numeric(gdf["miss_index"], errors="coerce").fillna(0).astype("int64") // wsize).astype("int64")
    valid = gdf[
        (pd.to_numeric(gdf["set"], errors="coerce").between(0, cache_sets - 1)) &
        (pd.to_numeric(gdf["cache_line"], errors="coerce") >= 0)
    ]
    if valid.empty:
        return pd.DataFrame()

    table = valid.pivot_table(
        index="set",
        columns="_diag_window",
        values="cache_line",
        aggfunc=pd.Series.nunique,
        fill_value=0,
    )
    table = table.reindex(index=range(cache_sets), fill_value=0)
    table = table.reindex(columns=range(int(table.columns.min()), int(table.columns.max()) + 1), fill_value=0)
    return table.astype(float) / float(cache_ways)


def make_enhanced_text_report(metrics: Dict[str, Any], diag: EnhancedDiagnosis) -> str:
    lines = []
    lines.append("CACHE MISS SIGNAL ANALYZER - ENHANCED NEW TRACE REPORT")
    lines.append("=" * 72)
    lines.append(f"Classifier score, five-signal mean (-1 conflict, 0 uncertain, +1 capacity): {diag.score:+.3f}")
    lines.append(f"Label: {diag.label}")
    lines.append(f"Classifier confidence: {diag.confidence:.3f}")
    lines.append(f"Capacity-side classifier component: {diag.capacity_score:.3f}")
    lines.append(f"Conflict-side classifier component: {diag.conflict_score:.3f}")
    lines.append(f"Remedy evidence score (not classifier): {float(metrics.get('remedy_evidence_score', 0.0)):+.3f}")
    lines.append(f"Primary remedy: {diag.primary_remedy}")
    lines.append("")
    lines.append("Recommendation")
    lines.append("-" * 72)
    lines.append(diag.recommendation)
    lines.append("")
    lines.append("Concrete actions")
    lines.append("-" * 72)
    for i, action in enumerate(diag.actions, 1):
        lines.append(f"{i}. {action}")
    lines.append("")
    lines.append("Useful calculations")
    lines.append("-" * 72)
    for k in ["misses", "seq_span", "estimated_hits_since_last_sum", "miss_density", "miss_density_per_1k_accesses", "miss_burstiness_cv", "unique_lines", "bytes_touched", "footprint_ratio", "set_coverage", "set_cv", "overfill", "assoc_window_size", "window_capacity_ratio", "window_reliability_score", "assoc_pressure_avg", "assoc_pressure_p95", "assoc_pressure_max", "assoc_overfull_set_ratio_avg", "assoc_overfull_window_ratio", "assoc_excess_line_ratio_avg", "balanced_conflict_score", "trace_balanced_conflict_score", "gt_balanced_conflict_score", "dense_interleaved_miss_score", "hot_set_top1_fraction", "hot_set_top4_fraction", "dominant_stride_bytes", "dominant_stride_ratio", "stride_interpretation", "small_stride_ratio", "large_stride_ratio", "stride_entropy_norm", "power2_stride_ratio", "repeated_line_ratio", "repeated_event_ratio", "no_reuse_event_ratio", "long_reuse_ratio", "long_exec_reuse_ratio", "short_reuse_ratio", "mean_reuse_seq_distance", "median_reuse_seq_distance", "mean_reuse_miss_distance", "median_reuse_miss_distance", "capacity_gt_ratio", "conflict_gt_ratio"]:
        if k in metrics:
            v = metrics[k]
            if isinstance(v, float):
                lines.append(f"{k}: {v:.4f}")
            else:
                lines.append(f"{k}: {v}")
    lines.append("")
    lines.append("Evidence terms used by remedy engine")
    lines.append("-" * 72)
    for k, v in diag.evidence.items():
        lines.append(f"{k}: {v:.3f}")
    lines.append("")
    lines.append("Remedy scores")
    lines.append("-" * 72)
    for k, v in sorted(diag.remedy_scores.items(), key=lambda kv: kv[1], reverse=True):
        lines.append(f"{k}: {v:.3f}")
    return "\n".join(lines)
