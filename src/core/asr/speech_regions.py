"""Speech-region planning and bounded gain for optional quality ASR.

Uses speech activity from a supplied segmentation model, not transcript gaps.
The activity value is the maximum speaker marginal, not a calibrated speech
probability. Keep original ASR mode as the default until qualified.
"""
from __future__ import annotations

import math

import numpy as np


def speech_regions(
    probabilities: np.ndarray,
    window_starts: np.ndarray,
    frame_step: float,
    duration: float,
    *,
    threshold: float = 0.45,
    min_active: float = 0.18,
    padding: float = 0.20,
    merge_gap: float = 0.35,
) -> list[tuple[float, float]]:
    """Convert overlapping speaker activity windows into bounded speech regions.

    Parameters match the ONNX segmentation result. No model initialization
    or audio decoding is performed by this function.
    """
    p = np.asarray(probabilities)
    starts = np.asarray(window_starts)
    if p.ndim != 3 or p.shape[2] == 0 or starts.shape != (p.shape[0],):
        raise ValueError("invalid segmentation shape")
    if not math.isfinite(frame_step) or frame_step <= 0 or not math.isfinite(duration) or duration < 0:
        raise ValueError("invalid timeline")
    if (not math.isfinite(threshold) or not 0 < threshold <= 1
            or any(not math.isfinite(x) or x < 0 for x in (min_active, padding, merge_gap))):
        raise ValueError("invalid region policy")
    if not np.isfinite(p).all() or not np.isfinite(starts).all() or np.any(starts < 0):
        raise ValueError("invalid segmentation values")
    if duration == 0 or not p.size:
        return []
    grid = np.zeros(math.ceil(duration / frame_step) + 1, dtype=np.float32)
    for start, window in zip(starts, p, strict=True):
        offset = round(float(start) / frame_step)
        if offset >= len(grid):
            continue
        count = min(len(window), len(grid) - offset)
        grid[offset:offset + count] = np.maximum(grid[offset:offset + count], window[:count].max(1))
    active = grid >= threshold
    changes = np.flatnonzero(np.diff(np.r_[False, active, False].astype(np.int8)))
    regions = []
    for a, b in zip(changes[::2], changes[1::2], strict=True):
        if (b - a) * frame_step < min_active:
            continue
        lo = max(0.0, float(a) * frame_step - padding)
        hi = min(duration, float(b) * frame_step + padding)
        if hi <= lo:
            continue
        if regions and lo - regions[-1][1] < merge_gap:
            regions[-1] = (regions[-1][0], max(regions[-1][1], hi))
        else:
            regions.append((lo, hi))
    return regions


def local_gain(audio: np.ndarray, *, target_rms: float = 0.07, max_gain: float = 30.0) -> np.ndarray:
    """Return bounded-gain mono float32 without modifying the input.

    Gain is uniform within each window. It does not improve the input SNR;
    peak limiting prevents clipping. The gain cap protects quiet/noisy input.
    """
    if not math.isfinite(target_rms) or not 0 < target_rms <= 0.95:
        raise ValueError("invalid target RMS")
    if not math.isfinite(max_gain) or max_gain < 1:
        raise ValueError("invalid gain cap")
    x = np.array(audio, dtype=np.float32, copy=True)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("expected finite mono audio")
    if not len(x):
        return x
    rms = float(np.sqrt(np.mean(x*x, dtype=np.float64)))
    peak = float(np.max(np.abs(x)))
    x *= min(max_gain, target_rms / max(rms, 1e-7), 0.95 / max(peak, 1e-7))
    return x
