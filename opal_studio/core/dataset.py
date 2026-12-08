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
        if source.is_rgb:
            ds.layers.append(stain_layer())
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

    def window(self, window=None) -> tuple[int, int, int, int]:
        """(y0, y1, x0, x1) in source coordinates of a window in dataset coordinates."""
        if window is None:
            return self.y0, self.y1, self.x0, self.x1
        y0, y1, x0, x1 = window
        return self.y0 + y0, self.y0 + y1, self.x0 + x0, self.x0 + x1

    def read_channel(self, layer: Layer, window=None) -> np.ndarray:
        """An image layer's values over this dataset (or a window of it, in
        dataset coordinates), as float32.

        A source channel is read from the file (this window only); a derived
        channel is the array it holds; a stain channel is separated out of the
        brightfield RGB (optical density).
        """
        if layer.kind == "derived" and layer.data is not None:
            data = np.asarray(layer.data)
            if window is not None:
                y0, y1, x0, x1 = window
                data = data[y0:y1, x0:x1]
            return data.astype(np.float32)
        if layer.kind != "channel" or layer.channel is None:
            raise ValueError(f"{layer.name} is not an image channel")
        y0, y1, x0, x1 = self.window(window)
        if layer.channel < 0:
            from opal_studio.deconvolution import separate
            return separate(self.source.read_rgb(slice(y0, y1), slice(x0, x1)),
                            layer.display.get("deconvolution", "hematoxylin")).astype(np.float32)
        raw = self.source.read(layer.channel, slice(y0, y1), slice(x0, x1))
        return np.asarray(raw).astype(np.float32)

    def read_rgb(self, window=None) -> np.ndarray:
        y0, y1, x0, x1 = self.window(window)
        return self.source.read_rgb(slice(y0, y1), slice(x0, x1))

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

def stain_layer(stain: str = "hematoxylin") -> Layer:
    """The channel a brightfield scan offers: a stain separated out of its RGB,
    as the GUI's Hematoxylin channel (computed on demand, no pixels of its own)."""
    return Layer(stain.capitalize(), "channel", channel=-1, display={"deconvolution": stain},
                 origin="separated from the brightfield RGB")


def is_stain(layer: Layer) -> bool:
    return layer.kind == "channel" and layer.channel is not None and layer.channel < 0


@dataclass
class Area:
    """Where a run looks, in dataset coordinates (the GUI's region modes).

    mode "full"; "box" (x, y, width, height), as the GUI's "visible" mode (cells
    cut by the box's edge are dropped); "region" / "regions": polygons (lists of
    (x, y)), only cells whose centre is inside one are kept.
    """
    mode: str = "full"
    box: Optional[tuple] = None
    polygons: Optional[list] = None
    gui_mode: str = "full"

    @classmethod
    def full(cls):
        return cls("full", gui_mode="full")

    @classmethod
    def of_box(cls, x, y, width, height):
        return cls("box", box=(float(x), float(y), float(width), float(height)), gui_mode="visible")

    @classmethod
    def of_regions(cls, polygons, one_region: bool):
        polys = [[(float(px), float(py)) for px, py in p] for p in polygons if len(p) >= 3]
        if not polys:
            raise ValueError("the region has no outline with at least three points")
        return cls("region" if one_region else "regions", polygons=polys,
                   gui_mode="selected_region" if one_region else "regions")

    def bounds(self, height: int, width: int) -> tuple[int, int, int, int]:
        """(top, bottom, left, right): the window a run reads, as the GUI computes it."""
        import math
        if self.mode == "full":
            return 0, height, 0, width
        if self.mode == "box":
            x, y, w, h = self.box
            top, left = int(max(0, y)), int(max(0, x))
            bottom, right = int(min(height, y + h)), int(min(width, x + w))
            if top >= bottom or left >= right:
                raise ValueError("The box is completely outside the image.")
            return top, bottom, left, right
        ys = [p[1] for poly in self.polygons for p in poly]
        xs = [p[0] for poly in self.polygons for p in poly]
        top, bottom = int(math.floor(min(ys))), int(math.ceil(max(ys)))
        left, right = int(math.floor(min(xs))), int(math.ceil(max(xs)))
        top, left = int(max(0, top)), int(max(0, left))
        bottom, right = int(min(height, bottom)), int(min(width, right))
        if top >= bottom or left >= right:
            raise ValueError("The region bounding box is outside the image.")
        return top, bottom, left, right


def model_entry(method: str, model: Optional[str]):
    """(name, data) of a model in the method's catalogue (core.models)."""
    from opal_studio.core.models import catalog
    from opal_studio.core.segment import DEFAULT_MODELS
    name = model or DEFAULT_MODELS.get(method)
    entries = catalog(method)
    for test in (lambda n: n == name, lambda n: n.casefold() == str(name).casefold()):
        hits = [e for e in entries if test(e[0])]
        if hits:
            return hits[0]
    raise ValueError(f"{method} has no model {name!r}; available: {', '.join(n for n, _ in entries)}")


def _worker_params(method, model_name, model_data, used, rgb):
    """What the GUI's tab sends for this run (minus what the run adds)."""
    if method == "stardist":
        return dict(model_name=model_name, model_folder=model_data or model_name,
                    use_default_thresh=used["prob_thresh"] is None,
                    prob_thresh=used["prob_thresh"] if used["prob_thresh"] is not None else 0.5,
                    nms_thresh=used["nms_thresh"])
    if method == "cellpose":
        return dict(model_name=model_name, model_path=model_data, diameter=used["diameter"],
                    cellprob_threshold=used["cellprob_threshold"], flow_threshold=used["flow_threshold"])
    if method == "omnipose":
        return dict(model_name=model_name, model_path=model_data, diameter=used["diameter"],
                    mask_threshold=used["mask_threshold"], flow_threshold=used["flow_threshold"])
    if method == "instanseg":
        return dict(model_name=model_name, model_path=model_data, pixel_size=used["pixel_size"],
                    fill_holes=used["fill_holes"], keep_largest=used["keep_largest"])
    if method == "mesmer":
        ws = ("radius", "maxima_threshold", "maxima_smooth", "interior_threshold", "interior_smooth",
              "small_objects_threshold", "fill_holes_threshold", "exclude_border")
        return dict(model_path=model_data, api_key=used["api_key"], pixel_size=used["pixel_size"],
                    compartment=used["compartment"], watershed_kwargs={k: used[k] for k in ws})
    if method == "maskrcnn":
        return dict(model_name=model_name, model_path=model_data, pixel_size=used["pixel_size"],
                    diameter=used["diameter"], smoothing=used["smoothing"], confidence=used["confidence"],
                    nms_threshold=used["nms_threshold"], fill_holes=used["fill_holes"],
                    keep_largest=used["keep_largest"])
    if method == "hoverfast":
        return dict(model_name=model_name, model_path=model_data, pixel_size=used["pixel_size"],
                    stain=used["stain"], min_area=used["min_area"], fill_holes=used["fill_holes"],
                    keep_largest=used["keep_largest"])
    raise ValueError(f"unknown method {method!r}")


def check_inputs(method: str, model: Optional[str], channels: list, rgb: bool) -> None:
    """The GUI tabs' rules on what each model takes, as errors."""
    from opal_studio.core import models as M
    n = len(channels)
    if rgb and n:
        raise ValueError("use either the brightfield RGB scan or channels, not both")
    if not rgb and not n:
        raise ValueError("no input: give channels, or the RGB scan")
    if method == "watershed":
        if rgb:
            raise ValueError("watershed takes channels (for a brightfield scan, its Hematoxylin channel)")
        return
    if method == "hoverfast":
        if not rgb:
            raise ValueError("HoverFast takes the brightfield RGB scan (channels=['rgb'])")
        return
    rgb_only = model in M.RGB_MODELS.get(method, set())
    if rgb_only and not rgb:
        raise ValueError(f"{model} takes the brightfield RGB scan (channels=['rgb'])")
    if rgb and model in M.CHANNEL_ONLY_MODELS.get(method, set()):
        raise ValueError(f"{model} takes fluorescence channels, not the RGB scan")
    if rgb and method in ("omnipose", "mesmer"):
        raise ValueError(f"{method} takes channels, not the RGB scan")
    if rgb:
        return
    if method == "cellpose":
        limit = 2 if model in M.CELLPOSE_TWO_CHANNEL else 1
        if n > limit:
            raise ValueError(f"cellpose {model} takes {'a membrane and an optional nuclear channel' if limit == 2 else 'one channel'}")
    elif method == "instanseg":
        if n > 1 and model not in M.INSTANSEG_MULTICHANNEL:
            raise ValueError(f"InstanSeg {model} takes one channel; fluorescence_nuclei_and_cells takes several")
    elif method == "mesmer":
        limit = 2 if model in (None, "Default (DeepCell)") else 1
        if n > limit:
            raise ValueError("Mesmer takes a nuclear and an optional membrane channel"
                             if limit == 2 else "a trained Mesmer model takes the nuclear channel only")
    elif method == "maskrcnn":
        limit = 2 if model == "Fluorescent cytoplasm" else 1
        if n > limit:
            raise ValueError("Mask R-CNN takes one channel (Fluorescent cytoplasm: cytoplasm, then nuclear)")
    elif n > 1:
        raise ValueError(f"{method} takes one channel")


def run_segmentation(ds: Dataset, channels: list[Layer], method: str, params: dict | None = None, *,
                     model: Optional[str] = None, rgb: bool = False, area: Optional[Area] = None,
                     existing: Optional[np.ndarray] = None, progress: Progress | None = None,
                     on_start=None, cancelled=lambda: False):
    """Segment *ds*, as the GUI's Segmentation panel does.

    channels: image layers (normalised and, for watershed, summed); or rgb=True
    for the brightfield scan itself. area: where to look (default the whole
    dataset). existing: a label map to merge into (the GUI's "overwrite
    selected mask"), changed in place. Returns ([(labels, name, is_cell)], the
    parameters used, details).
    """
    from opal_studio.cell_area import PolygonArea
    from opal_studio.core import segment as seg

    spec = seg.METHODS.get(method)
    if spec is None:
        raise ValueError(f"unknown method {method!r}; available: {', '.join(seg.METHODS)}")
    area = area or Area.full()
    model_name, model_data = (None, None) if method == "watershed" else model_entry(method, model)
    check_inputs(method, model_name, channels, rgb)
    used = spec.resolve(params, {"model": model_name, "rgb": rgb, "local": False})
    H, W = ds.height, ds.width
    top, bottom, left, right = area.bounds(H, W)
    window = (top, bottom, left, right)
    say = progress or (lambda m: None)

    # ── Inputs, as the GUI reads them ───────────────────────────────────────
    stains = [l.display.get("deconvolution", "hematoxylin") for l in channels if is_stain(l)]
    inputs, x = [], None
    if rgb or stains:
        megapixels = (bottom - top) * (right - left) / 1e6
        if megapixels > seg.BRIGHTFIELD_MAX_MEGAPIXELS:
            raise ValueError(
                f"The requested area is {megapixels:.0f} megapixels, over the "
                f"{seg.BRIGHTFIELD_MAX_MEGAPIXELS:.0f} MP limit for one run. Crop the dataset, "
                f"or segment a box or region of it.")
        say(f"reading the brightfield RGB ({megapixels:.1f} MP)")
        inputs = seg.brightfield_inputs(ds.read_rgb(window), stains, ds.source.dtype)
        x = inputs[0]
    else:
        for layer in channels:
            say(f"reading {layer.name} ({right - left}x{bottom - top})")
            data = seg.normalize_channel(ds.read_channel(layer, window))
            inputs.append(data)
            x = data if x is None else x + data

    # ── Run ─────────────────────────────────────────────────────────────────
    raw = []
    if method == "watershed":
        say("running watershed")
        raw.append((np.asarray(seg.watershed(x, **used)), seg.METHOD_NAMES["watershed"], False))
    else:
        from opal_studio import model_store
        data = model_data
        if model_store.is_ref(data):
            key = data[len(model_store.STORE_PREFIX):]
            if model_store.find(key) is None:
                say(f"downloading model {key}")
            data = model_store.resolve(data)
        wp = _worker_params(method, model_name, data, used, rgb)
        wp.update(method=method, override_name=seg.METHOD_NAMES.get(method, "Mask"),
                  crop_offset_y=top if area.mode != "full" else 0,
                  crop_offset_x=left if area.mode != "full" else 0,
                  full_shape=[H, W], target_mode="new", target_mask_index=None)
        say(f"running {method} ({model_name}) in a worker process")
        state = {"tiles": 0}

        def on_tile(msg):
            state["tiles"] += 1
            if state["tiles"] % 10 == 1 or msg.get("tile_idx", 0) + 1 == msg.get("n_tiles"):
                say(f"tile {msg.get('tile_idx', 0) + 1}/{msg.get('n_tiles', '?')}")

        seg.run_worker(wp, inputs, on_tile=on_tile,
                       on_result=lambda labels, name, is_cell: raw.append((labels, name, is_cell)),
                       on_start=on_start, cancelled=cancelled)

    # ── Place each result, as the GUI does ──────────────────────────────────
    region_area = PolygonArea(area.polygons) if area.polygons else None
    results = []
    for labels, name, is_cell in raw:
        if labels is None:
            continue
        target = existing.copy() if existing is not None else None
        final = seg.place_result(np.asarray(labels), region_mode=area.gui_mode, full_shape=(H, W),
                                 existing_labels=target, box=window, region_area=region_area)
        results.append((np.asarray(final), name, bool(is_cell)))
    info = {"model": model_name, "window": window, "inputs": len(inputs), "rgb": rgb}
    return results, used, info


def segment(ds: Dataset, channels: list[Layer], method: str, params: dict | None = None,
            progress: Progress | None = None) -> tuple[np.ndarray, dict]:
    """The first label map of run_segmentation over the whole dataset, and the
    parameters used."""
    results, used, _ = run_segmentation(ds, channels, method, params, progress=progress)
    if not results:
        raise ValueError(f"{method} returned no result")
    return np.asarray(results[0][0]).astype(np.int32, copy=False), used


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
