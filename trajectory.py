"""Offline visual trajectories for pixel-stable MT5 order-line exports."""

import math

import numpy as np


def fill_missing_linear(values):
    data = np.asarray(values, dtype=np.float64).copy()
    valid = np.isfinite(data)
    if not np.any(valid):
        return data
    indices = np.arange(len(data), dtype=np.float64)
    data[~valid] = np.interp(indices[~valid], indices[valid], data[valid])
    return data


def zero_phase_smooth(values, radius=16):
    """Centered triangular smoothing with no temporal phase delay."""
    data = fill_missing_linear(values)
    if len(data) < 3 or not np.all(np.isfinite(data)):
        return data
    radius = max(1, min(int(radius), max(1, (len(data) - 1) // 2)))
    ramp = np.arange(1, radius + 2, dtype=np.float64)
    kernel = np.concatenate((ramp, ramp[-2::-1]))
    kernel /= kernel.sum()
    padded = np.pad(data, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def subframe_y(current_y, next_y, subframe_index, subframe_count):
    count = max(1, int(subframe_count))
    phase = max(0.0, min(1.0, int(subframe_index) / count))
    return float(current_y) + (float(next_y) - float(current_y)) * phase
