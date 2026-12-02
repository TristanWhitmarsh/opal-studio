"""How a channel is displayed: its intensity range and starting limits, as the
GUI's viewer sets them. Qt-free, shared by the GUI and the MCP server's renderer."""

from __future__ import annotations

import numpy as np

# A channel's limits start at these intensity percentiles. IMC channels are
# mostly zero or near it and carry saturated hot pixels, so the maximum (a hot
# pixel) renders almost black and a low percentile renders every cell at full
# brightness; the 99.9th percentile clips only the brightest pixels.
DISPLAY_PERCENTILES = (1.0, 99.9)

# Pixels a pyramid level needs before its percentiles are used for the range.
DISPLAY_RANGE_MIN_PIXELS = 2_000_000


def _finite_values(data: np.ndarray) -> np.ndarray:
    values = np.asarray(data).ravel()
    if np.issubdtype(values.dtype, np.floating):
        values = values[np.isfinite(values)]
    return values


def display_range(data: np.ndarray) -> tuple[float, float, float, float]:
    """(data_min, data_max, range_min, range_max) for rendering a channel.

    The data range is the full intensity range, so the limits slider reaches
    every value; the limits start at the DISPLAY_PERCENTILES, as fractions of
    it. Very large arrays are subsampled for the percentiles. When almost every
    pixel is at the lower percentile (a near-empty channel), the upper one comes
    from the pixels above it, so its few signal pixels still show.
    """
    values = _finite_values(data)
    if values.size == 0:
        return 0.0, 1.0, 0.0, 1.0
    data_min, data_max = float(values.min()), float(values.max())
    if data_max <= data_min:
        return data_min, data_min + 1.0, 0.0, 1.0
    sample = np.asarray(data)
    if sample.size > 4 * DISPLAY_RANGE_MIN_PIXELS and sample.ndim >= 2:
        step = int(np.ceil(np.sqrt(sample.size / (4 * DISPLAY_RANGE_MIN_PIXELS))))
        sample = sample[::step, ::step]
    sample = _finite_values(sample)
    low, high = (float(v) for v in np.percentile(sample, DISPLAY_PERCENTILES))
    if high <= low:
        above = sample[sample > low]
        high = float(np.percentile(above, DISPLAY_PERCENTILES[1])) if above.size else data_max
    span = data_max - data_min
    return data_min, data_max, (low - data_min) / span, (high - data_min) / span
