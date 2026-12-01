"""Datasets and layers: the analysis state, without Qt.

A *dataset* is a window on a source (see source.py) plus the layers derived from
it. Image channels are read from the source on demand, only the window's
pixels, so opening or cropping a whole-slide image reads nothing; masks are
label arrays in the dataset's own coordinates.

Kept apart from where the data came from: a dataset over a file, a SpatialData
store or arrays in memory behaves the same.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from opal_studio.core.source import ChannelSource

Progress = Callable[[str], None]


#: Layer kinds. "channel" is read from the source; the others hold arrays in
#: the dataset's coordinates.
LAYER_KINDS = ("channel", "derived", "mask", "positivity", "type", "region")


@dataclass
class Layer:
    """One row of the GUI's channel list, without Qt.

    channel     image channel read from the source (index ``channel``)
    derived     image computed from channels (preprocessing): ``data`` float
    mask        segmentation: ``data`` is the label map; or, for the GUI's
                binary expanded masks, ``data`` binary and ``aux`` the labels
    positivity  per-marker positivity: ``data`` the cell label map, ``pos_lut``
                the call per label (0 background, 1 negative, 2 positive),
                ``source_marker`` the marker
    type        cell type / cluster: ``data`` a binary mask
    region      drawn or imported outline: ``rings`` {id: [(N, 2) x,y arrays]}
    """
    name: str
    kind: str
    channel: Optional[int] = None
    data: Optional[np.ndarray] = None
    aux: Optional[np.ndarray] = None
    pos_lut: Optional[np.ndarray] = None
    source_marker: str = ""
    rings: Optional[dict] = None
    color: Optional[tuple] = None
    display: dict = field(default_factory=dict)   # GUI display state, kept on round trip
    active: bool = True                 # image channels: included in positivity
    origin: str = ""                    # how it was made, for summaries
    id: str = ""                        # assigned by whoever registers it

    @property
    def is_image(self) -> bool:
        return self.kind in ("channel", "derived")

    def labels(self) -> np.ndarray:
        """The label map of a mask-like layer: one integer ID per object.

        As the GUI's instance_labels: the kept label map of an expanded mask,
        else the map itself, else a binary mask split into 4-connected objects.
        """
        from opal_studio.core.masks import instance_labels
        if self.data is None:
            raise ValueError(f"{self.name} has no label map")
        return instance_labels(_LabelView(self.data, self.aux))


class _LabelView:
    """What core.masks.instance_labels expects of a channel."""
    def __init__(self, mask_data, processed_data):
        self.mask_data, self.processed_data = mask_data, processed_data


@dataclass
class Clustering:
    """A clustering result (the GUI keeps these on MainWindow and the heatmap tab)."""
    cell_ids: np.ndarray
    labels: np.ndarray
    working_labels: Optional[np.ndarray] = None
    names: dict = field(default_factory=dict)       # cluster id -> name
    heatmap: Optional[np.ndarray] = None            # clusters x channels, mean intensity
    heatmap_cluster_ids: list = field(default_factory=list)
    heatmap_channels: list = field(default_factory=list)
    metrics: str = ""
    embedding: dict = field(default_factory=dict)   # "tsne"/"umap" -> (n, 2)


@dataclass
class Measurements:
    """Per-cell means of a mask (the GUI's Thresholds tab keeps these)."""
    mask: str                                       # name of the mask they were taken on
    labels: np.ndarray                              # the cell label map used
    cell_ids: np.ndarray                            # the cells in the measured area
    means: dict = field(default_factory=dict)       # channel name -> LUT by label
    thresholds: dict = field(default_factory=dict)  # channel name -> threshold
    method: str = ""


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
    phenotypes: dict = field(default_factory=lambda: {"cell_types": [], "states": []})
    clustering: Optional[Clustering] = None
    measurements: Optional[Measurements] = None
    brightfield: Optional[np.ndarray] = None        # virtual brightfield RGB (H, W, 3)
    brightness: float = 1.0
    project_path: Optional[str] = None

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
                      origin=f"crop x[{x0}:{x1}] y[{y0}:{y1}] of {self.origin}",
                      phenotypes=copy.deepcopy(self.phenotypes))

        def cut(a):
            return None if a is None else np.ascontiguousarray(a[y0:y1, x0:x1])

        for layer in self.layers:
            if layer.kind == "channel":
                out.layers.append(Layer(layer.name, "channel", channel=layer.channel,
                                        active=layer.active, origin=layer.origin,
                                        color=layer.color, display=dict(layer.display)))
            elif layer.kind == "derived":
                out.layers.append(Layer(layer.name, "derived", data=cut(layer.data),
                                        active=layer.active, origin=f"{layer.origin} (cropped)",
                                        color=layer.color, display=dict(layer.display)))
            elif not include_masks:
                continue
            elif layer.kind == "region":
                shifted = {sid: [np.asarray(r, dtype=np.float64) - (x0, y0) for r in rings]
                           for sid, rings in (layer.rings or {}).items()}
                out.layers.append(Layer(layer.name, "region", rings=shifted, color=layer.color,
                                        display=dict(layer.display), origin=layer.origin))
            elif layer.data is not None:
                out.layers.append(Layer(layer.name, layer.kind, data=cut(layer.data), aux=cut(layer.aux),
                                        pos_lut=layer.pos_lut, source_marker=layer.source_marker,
                                        color=layer.color, display=dict(layer.display),
                                        origin=f"{layer.origin} (cropped)"))
        return out

    # ── Layers ──────────────────────────────────────────────────────────────
    def unique_name(self, base: str, always_suffix: bool = False) -> str:
        """As the GUI's ChannelListModel.get_unique_name."""
        names = {layer.name for layer in self.layers}
        if not always_suffix and base not in names:
            return base
        i = 1
        while f"{base}{i}" in names:
            i += 1
        return f"{base}{i}"

    def layers_of(self, *kinds: str) -> list[Layer]:
        return [l for l in self.layers if l.kind in kinds]

    def read_channel(self, layer: Layer) -> np.ndarray:
        """An image layer's values over this dataset's window, as float32.

        A source channel is read from the file (this window only); a derived
        channel is the array it holds.
        """
        if layer.kind == "derived" and layer.data is not None:
            return np.asarray(layer.data).astype(np.float32)
        if layer.kind != "channel" or layer.channel is None:
            raise ValueError(f"{layer.name} is not an image channel")
        raw = self.source.read(layer.channel, slice(self.y0, self.y1), slice(self.x0, self.x1))
        return np.asarray(raw).astype(np.float32)

    def read_raw(self, layer: Layer) -> np.ndarray:
        """As read_channel, but in the channel's own dtype (for positivity)."""
        if layer.kind == "derived":
            return np.asarray(layer.data)
        return np.asarray(self.source.read(layer.channel, slice(self.y0, self.y1),
                                           slice(self.x0, self.x1)))

    @property
    def is_full_image(self) -> bool:
        return (self.y0, self.x0, self.y1, self.x1) == (0, 0, self.source.height, self.source.width)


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
