"""Datasets and layers: the analysis state, without Qt.

A *dataset* is a window on a source (see source.py) plus the layers derived from
it. Image channels are read from the source on demand, only the window's
pixels, so opening or cropping a whole-slide image reads nothing; masks are
label arrays in the dataset's own coordinates.

Kept apart from where the data came from: a dataset over a file, a SpatialData
store or arrays in memory behaves the same.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from opal_studio.core.source import ChannelSource

Progress = Callable[[str], None]


@dataclass
class Layer:
    name: str
    kind: str                           # "channel" or "mask"
    channel: Optional[int] = None       # source channel index (kind "channel")
    data: Optional[np.ndarray] = None   # label map (kind "mask"), dataset coordinates
    active: bool = True                 # channels: included in positivity (later)
    origin: str = ""                    # how it was made, for summaries
    id: str = ""                        # assigned by whoever registers it


@dataclass
class Dataset:
    source: ChannelSource
    y0: int
    y1: int
    x0: int
    x1: int
    pixel_size: Optional[float] = None
    layers: list[Layer] = field(default_factory=list)
    origin: str = ""

    # ── Construction ────────────────────────────────────────────────────────
    @classmethod
    def from_source(cls, source: ChannelSource) -> "Dataset":
        from opal_studio.core.channels import default_active
        ds = cls(source, 0, source.height, 0, source.width,
                 pixel_size=source.pixel_size, origin=f"opened {source.description}")
        active = default_active(source.channel_names) if source.channel_names else []
        for i, name in enumerate(source.channel_names):
            ds.layers.append(Layer(name, "channel", channel=i, active=active[i]))
        return ds

    # ── Geometry ────────────────────────────────────────────────────────────
    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    def crop(self, y0: int, y1: int, x0: int, x1: int, include_masks: bool = True) -> "Dataset":
        """A new dataset over part of this one (dataset coordinates, end exclusive).

        Reads no pixels: channels stay on the source, read later for this window
        only. Masks are cut to the window; an object cut by the edge keeps the
        part inside.
        """
        y0, y1 = max(0, int(y0)), min(self.height, int(y1))
        x0, x1 = max(0, int(x0)), min(self.width, int(x1))
        if y1 <= y0 or x1 <= x0:
            raise ValueError(f"the crop is empty or outside the {self.width}x{self.height} image")
        out = Dataset(self.source, self.y0 + y0, self.y0 + y1, self.x0 + x0, self.x0 + x1,
                      pixel_size=self.pixel_size,
                      origin=f"crop x[{x0}:{x1}] y[{y0}:{y1}] of {self.origin}")
        for layer in self.layers:
            if layer.kind == "channel":
                out.layers.append(Layer(layer.name, "channel", channel=layer.channel,
                                        active=layer.active, origin=layer.origin))
            elif include_masks and layer.data is not None:
                out.layers.append(Layer(layer.name, layer.kind,
                                        data=np.ascontiguousarray(layer.data[y0:y1, x0:x1]),
                                        origin=f"{layer.origin} (cropped)"))
        return out

    # ── Layers ──────────────────────────────────────────────────────────────
    def unique_name(self, base: str) -> str:
        names = {layer.name for layer in self.layers}
        if base not in names:
            return base
        i = 1
        while f"{base}{i}" in names:
            i += 1
        return f"{base}{i}"

    def read_channel(self, layer: Layer) -> np.ndarray:
        """The channel's raw values over this dataset's window, as float32."""
        if layer.kind != "channel" or layer.channel is None:
            raise ValueError(f"{layer.name} is not an image channel")
        raw = self.source.read(layer.channel, slice(self.y0, self.y1), slice(self.x0, self.x1))
        return np.asarray(raw).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Operations
# ──────────────────────────────────────────────────────────────────────────────

def segment(ds: Dataset, channels: list[Layer], method: str, params: dict | None = None,
            progress: Progress | None = None) -> tuple[np.ndarray, dict]:
    """Label map of *method* on *channels* of *ds*, and the parameters used.

    Each channel is normalised and the channels are summed, as in the GUI.
    """
    from opal_studio.core import segment as seg

    spec = seg.METHODS.get(method)
    if spec is None:
        raise ValueError(f"unknown method {method!r}; available: {', '.join(seg.METHODS)}")
    used = spec.resolve(params)
    if not channels:
        raise ValueError("no channels given")
    x = None
    for layer in channels:
        if progress:
            progress(f"reading {layer.name} ({ds.width}x{ds.height})")
        data = seg.normalize_channel(ds.read_channel(layer))
        x = data if x is None else x + data
    if progress:
        progress(f"running {method}")
    if method == "watershed":
        labels = seg.watershed(x, **used)
    else:                                  # pragma: no cover - METHODS guards this
        raise ValueError(f"{method} is not implemented")
    return np.asarray(labels).astype(np.int32, copy=False), used


EXPAND_MODES = ("watershed", "labelmap")


def expand(labels: np.ndarray, pixels: int, mode: str = "watershed") -> np.ndarray:
    """Grow each object by *pixels*, keeping its ID.

    "watershed" leaves a one-pixel line between touching objects (the GUI's
    Binary Mask mode, whose label map is kept); "labelmap" lets touching objects
    meet (Label Map mode).
    """
    from opal_studio.core.masks import expand_labels_labelmap, expand_labels_watershed
    if mode == "watershed":
        return np.asarray(expand_labels_watershed(labels, pixels)).astype(np.int32)
    if mode == "labelmap":
        return np.asarray(expand_labels_labelmap(labels, pixels)).astype(np.int32)
    raise ValueError(f"mode must be one of {EXPAND_MODES}, not {mode!r}")


def label_stats(labels: np.ndarray, pixel_size: Optional[float] = None) -> dict:
    """Object count and area statistics of a label map.

    Counts distinct labels: IDs need not be consecutive (filters leave gaps).
    """
    labels = np.asarray(labels)
    counts = np.bincount(labels.ravel().astype(np.int64))
    areas = counts[1:][counts[1:] > 0]
    stats = {"objects": int(areas.size), "max_id": int(labels.max()) if labels.size else 0,
             "covered_fraction": float((labels > 0).mean()) if labels.size else 0.0}
    if areas.size:
        stats["area_px"] = {"min": int(areas.min()), "median": float(np.median(areas)),
                            "mean": float(areas.mean()), "max": int(areas.max())}
        if pixel_size:
            a = pixel_size ** 2
            stats["area_um2"] = {k: v * a for k, v in stats["area_px"].items()}
    return stats
