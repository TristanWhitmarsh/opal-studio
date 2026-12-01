"""Segmentation steps shared by the GUI and the MCP server.

Qt-free. The GUI's Segmentation panel and the server's ``segment`` tool both
call these, so a method gives the same labels whichever of them runs it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def normalize_channel(raw: np.ndarray) -> np.ndarray:
    """Scale a channel to 0..1 between its 1st and 99.8th percentiles.

    Every segmentation method gets its input channels scaled like this. Large
    images are subsampled for the percentiles.
    """
    # Normalize for deep learning models to prevent NMS hangs or junk results
    # Subsample for percentile calculation if image is large
    if raw.size > 1000000:
        subsample = raw[::int(np.sqrt(raw.size/1000000)), ::int(np.sqrt(raw.size/1000000))]
        p = np.percentile(subsample, (1, 99.8))
    else:
        p = np.percentile(raw, (1, 99.8))
    return np.clip((raw - p[0]) / (p[1] - p[0] + 1e-6), 0, 1)


def watershed(x: np.ndarray, labeller: str = "voronoi", spot_sigma: float = 2,
              outline_sigma: float = 2, threshold: float = 1,
              min_mean_intensity: float = 0) -> np.ndarray:
    """Classical seeded watershed on a normalised image (see normalize_channel).

    Label IDs are not consecutive when min_mean_intensity removes objects: the
    removed objects' IDs are left unused.
    """
    import scipy.ndimage as ndi
    from opal_studio.watershed import _voronoi_otsu_labeling, _gauss_otsu_labeling

    if labeller not in ("voronoi", "gauss"):
        raise ValueError(f"labeller must be 'voronoi' or 'gauss', not {labeller!r}")

    # Pre-process: Gaussian blur + Laplacian edge enhancement
    nuclei_gauss = ndi.gaussian_filter(x, sigma=1.5)
    nuclei_gauss = ndi.convolve(
        nuclei_gauss, np.asarray([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
    )

    if labeller == "voronoi":
        labels = _voronoi_otsu_labeling(
            nuclei_gauss,
            spot_sigma=spot_sigma,
            outline_sigma=outline_sigma,
            threshold=threshold,
        )
    elif labeller == "gauss":
        labels = _gauss_otsu_labeling(
            nuclei_gauss,
            outline_sigma=outline_sigma,
            threshold=threshold,
        )

    if min_mean_intensity > x.min():
        cell_ids = np.unique(labels)
        cell_ids = cell_ids[cell_ids > 0]
        if len(cell_ids) > 0:
            means = ndi.mean(x, labels=labels, index=cell_ids)
            if not isinstance(means, (list, np.ndarray)):
                means = [means]
            mapping = np.zeros(int(labels.max()) + 1, dtype=labels.dtype)
            for cid, mean_val in zip(cell_ids, means):
                if mean_val >= min_mean_intensity:
                    mapping[cid] = cid
            labels = mapping[labels]
    return labels


# ──────────────────────────────────────────────────────────────────────────────
# Parameters of each method: one place for defaults, ranges and help, used to
# check a caller's parameters and to describe them (the MCP tool schema).
# The defaults are the GUI's.
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Param:
    name: str
    type: type
    default: Any
    help: str
    min: float | None = None
    max: float | None = None
    choices: tuple | None = None

    def describe(self) -> str:
        if self.choices:
            allowed = " | ".join(repr(c) for c in self.choices)
        elif self.min is not None or self.max is not None:
            lo = "" if self.min is None else f"{self.min:g}"
            hi = "" if self.max is None else f"{self.max:g}"
            allowed = f"{self.type.__name__} in [{lo}, {hi}]"
        else:
            allowed = self.type.__name__
        return f"{self.name} ({allowed}, default {self.default!r}): {self.help}"

    def check(self, value):
        if self.type is float and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = float(value)
        elif self.type is int and isinstance(value, float) and value.is_integer():
            value = int(value)
        if not isinstance(value, self.type) or isinstance(value, bool) and self.type is not bool:
            raise ValueError(f"{self.name} must be {self.type.__name__}, not {value!r}")
        if self.choices and value not in self.choices:
            raise ValueError(f"{self.name} must be one of {list(self.choices)}, not {value!r}")
        if self.min is not None and value < self.min:
            raise ValueError(f"{self.name} must be >= {self.min:g}, not {value!r}")
        if self.max is not None and value > self.max:
            raise ValueError(f"{self.name} must be <= {self.max:g}, not {value!r}")
        return value


@dataclass(frozen=True)
class MethodSpec:
    name: str
    summary: str
    channels: str          # what the method takes as input channels
    params: tuple[Param, ...]

    def resolve(self, given: dict | None) -> dict:
        """The method's full parameter set: defaults overlaid with *given*, checked."""
        given = dict(given or {})
        known = {p.name: p for p in self.params}
        unknown = sorted(set(given) - set(known))
        if unknown:
            raise ValueError(
                f"{self.name} has no parameter(s) {', '.join(unknown)}. "
                f"Valid: {', '.join(known) or 'none'}.")
        return {p.name: p.check(given[p.name]) if p.name in given else p.default
                for p in self.params}

    def describe(self) -> str:
        lines = [f"{self.name}: {self.summary} Channels: {self.channels}"]
        lines += [f"  - {p.describe()}" for p in self.params]
        return "\n".join(lines)


METHODS: dict[str, MethodSpec] = {
    "watershed": MethodSpec(
        "watershed",
        "classical seeded watershed (CPU, no model; fast).",
        "one channel, or several summed after each is normalised.",
        (
            Param("labeller", str, "voronoi",
                  "seeding: 'voronoi' uses local maxima; 'gauss' uses global Otsu thresholding.",
                  choices=("voronoi", "gauss")),
            Param("spot_sigma", float, 2.0,
                  "smoothing for seed detection; higher merges nearby seeds (less over-segmentation).",
                  min=0.1, max=100.0),
            Param("outline_sigma", float, 2.0,
                  "smoothing for boundary detection; higher gives smoother outlines.",
                  min=0.1, max=100.0),
            Param("threshold", float, 1.0,
                  "detection sensitivity: voronoi, offset from the local threshold; gauss, "
                  "multiplier on the Otsu threshold. >1 is stricter, <1 more permissive.",
                  min=0.01, max=100.0),
            Param("min_mean_intensity", float, 0.2,
                  "drop objects whose mean normalised (0..1) intensity is below this.",
                  min=-1e6, max=1e6),
        ),
    ),
}


def describe_methods() -> str:
    return "\n".join(spec.describe() for spec in METHODS.values())
