"""Experimental recovery of energetic intervals omitted by speech detection.

Energy is not speech probability. Apply the existing full-coverage fallback
to the original VAD regions before trying this experimental augmentation.
"""
from __future__ import annotations

import math

import numpy as np


def augment_speech_regions(
    audio: np.ndarray,
    regions: list[tuple[float, float]],
    *,
    relative_rms: float = 0.03,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Return merged regions and additional coverage at 16 kHz.

    Uses 100 ms RMS frames, a minimum 200 ms active run and 200 ms padding.
    The input is not modified. No speech claim is made for added regions.
    """
    if audio.ndim != 1 or audio.dtype != np.float32 or not np.isfinite(audio).all():
        raise ValueError("expected finite float32 mono audio")
    if not math.isfinite(relative_rms) or not 0 < relative_rms <= 1:
        raise ValueError("invalid relative RMS threshold")
    duration = len(audio) / 16000
    previous = 0.0
    for start, end in regions:
        if not (math.isfinite(start) and math.isfinite(end)
                and previous <= start < end <= duration):
            raise ValueError("invalid speech regions")
        previous = end
    if not len(audio):
        return [], []
    step = 1600
    padded = np.pad(audio, (0, (-len(audio)) % step))
    rms = np.sqrt(np.mean(padded.reshape(-1, step)**2, axis=1, dtype=np.float64))
    threshold = max(1e-4, float(np.percentile(rms, 90)) * relative_rms)
    edges = np.flatnonzero(np.diff(np.r_[False, rms >= threshold, False].astype(np.int8)))
    added = []
    region_index = 0
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if b - a < 2:
            continue
        lo = max(0.0, float(a) * .1 - .2)
        hi = min(duration, float(b) * .1 + .2)
        # Padding can overlap adjacent active runs. Coalesce before reporting.
        while region_index < len(regions) and regions[region_index][1] <= lo:
            region_index += 1
        cursor = lo
        for i in range(region_index, len(regions)):
            start, end = regions[i]
            if end <= cursor:
                continue
            if start >= hi:
                break
            if start > cursor and min(start, hi) - cursor >= .2:
                added.append((cursor, min(start, hi)))
            cursor = max(cursor, end)
            if cursor >= hi:
                break
        if hi - cursor >= .2:
            added.append((cursor, hi))

    unique = []
    for a, b in sorted(added):
        if unique and a <= unique[-1][1]:
            unique[-1] = (unique[-1][0], max(b, unique[-1][1]))
        else:
            unique.append((a, b))
    merged = []
    for a, b in sorted(regions + unique):
        if merged and a - merged[-1][1] < .35:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged, unique
