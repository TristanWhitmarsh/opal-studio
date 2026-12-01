"""Building and reading Opal Studio project documents, without Qt.

The GUI and the MCP server both save through these functions, so a project the
server writes opens in the GUI exactly as one the GUI wrote, and vice versa.
The file format itself is project_io's.

Channels are passed in as objects with the GUI Channel's attributes (name,
is_region, is_type_mask, is_cell_mask, is_mask, is_processed, mask_data,
processed_data, pos_lut); how a channel's display state and region outlines are
serialised is up to the caller (entry_fn, rings_fn), since those involve Qt
types in the GUI.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional

import numpy as np


def unique_key(existing: dict, name: str) -> str:
    """Return a key based on *name* that is not already present in *existing*."""
    if name not in existing:
        return name
    i = 1
    while f"{name}_{i}" in existing:
        i += 1
    return f"{name}_{i}"


def add_channels(doc, channels: Iterable, entry_fn: Callable, rings_fn: Callable):
    """Write every channel's display state and data into *doc*.

    Returns (channel_entries, first_cell_mask_key). A label map shared by several
    layers (the positivity layers of one mask) is written once.
    """
    channel_entries: list[dict] = []
    derived_arrays: list[np.ndarray] = []
    derived_labels: list[str] = []
    first_cell_mask_key: str | None = None
    # Every positivity layer shares the label map of the mask it was made
    # from, so each map is written once and the layers refer to it.
    saved_maps: dict[int, str] = {}     # id(label map) -> its key in doc.labels
    layer_keys: dict[str, bool] = {}    # names the per-layer aux arrays

    for ch in channels:
        entry = entry_fn(ch)

        if getattr(ch, "is_region", False):
            entry["kind"] = "region"
            rings = rings_fn(ch)
            if rings:
                key = unique_key(doc.shapes, ch.name)
                doc.shapes[key] = rings
                entry["data_ref"] = ["regions", key]
        elif ch.is_type_mask or ch.is_cell_mask or ch.is_mask:
            entry["kind"] = ("type_mask" if ch.is_type_mask else
                             "cell_mask" if ch.is_cell_mask else "mask")
            if ch.mask_data is not None:
                key = saved_maps.get(id(ch.mask_data))
                if key is None:
                    key = unique_key(doc.labels, ch.name)
                    doc.labels[key] = np.asarray(ch.mask_data)
                    saved_maps[id(ch.mask_data)] = key
                entry["data_ref"] = ["labels", key]
                if ch.is_cell_mask and first_cell_mask_key is None:
                    first_cell_mask_key = key
                # Named after the layer, not the label map, which several
                # layers can share.
                layer = unique_key(layer_keys, ch.name)
                layer_keys[layer] = True
                if ch.is_cell_mask and ch.pos_lut is not None:
                    entry["pos_lut_key"] = f"pos_lut__{layer}"
                    doc.aux[entry["pos_lut_key"]] = np.asarray(ch.pos_lut)
                    entry["has_pos_lut"] = True
                if ch.processed_data is not None:
                    entry["aux_key"] = f"auxlabels__{layer}"
                    doc.aux[entry["aux_key"]] = np.asarray(ch.processed_data)
                    entry["has_aux"] = True
        elif ch.is_processed and ch.processed_data is not None:
            entry["kind"] = "derived"
            entry["data_ref"] = ["derived", len(derived_arrays)]
            derived_arrays.append(np.asarray(ch.processed_data))
            derived_labels.append(ch.name)
        else:
            entry["kind"] = "original"
            entry["data_ref"] = None

        channel_entries.append(entry)

    if derived_arrays:
        doc.images["derived"] = {
            "data": np.stack(derived_arrays, axis=0),
            "channel_labels": derived_labels,
        }
    return channel_entries, first_cell_mask_key


def add_brightfield(doc, rgb: Optional[np.ndarray]) -> None:
    """Store a virtual brightfield image (H, W, 3) as its own image element."""
    if rgb is not None:
        doc.images["brightfield"] = {
            "data": np.transpose(np.asarray(rgb), (2, 0, 1)),  # (H,W,3)->(3,H,W)
            "channel_labels": ["R", "G", "B"],
        }


def add_clustering(doc, *, cell_ids=None, cluster_labels=None, working_labels=None,
                   names: Callable[[], dict] | None = None,
                   heatmap: Optional[tuple] = None) -> dict:
    """Store clustering state; returns the session's clustering block.

    names is called only when there is a clustering result. heatmap is
    (data, cluster_ids, channel_names) or None.
    """
    clustering: dict = {}
    if cell_ids is not None and cluster_labels is not None:
        doc.aux["cluster_cell_ids"] = np.asarray(cell_ids)
        doc.aux["cluster_labels"] = np.asarray(cluster_labels)
        if working_labels is not None:
            doc.aux["cluster_working_labels"] = np.asarray(working_labels)
            clustering["working_labels_key"] = "cluster_working_labels"
        clustering["names"] = {str(k): v for k, v in (names() if names else {}).items()}

    if heatmap is not None and heatmap[0] is not None:
        data, cluster_ids, channel_names = heatmap
        doc.aux["heatmap_data"] = np.asarray(data)
        clustering["heatmap"] = {
            "cluster_ids": [int(c) for c in cluster_ids],
            "channel_names": list(channel_names),
        }
    return clustering


def make_session(*, pixel_size: float, brightness: float, channels: list,
                 clustering: dict, phenotyping: dict) -> dict:
    return {
        "pixel_size": float(pixel_size),
        "brightness": float(brightness),
        "channels": channels,
        "clustering": clustering,
        "phenotyping": phenotyping,
    }


def element_count(doc) -> int:
    return (len(doc.images) + len(doc.labels) + len(doc.shapes)
            + (1 if doc.table is not None else 0))


# ──────────────────────────────────────────────────────────────────────────────
# Reading
# ──────────────────────────────────────────────────────────────────────────────

def channel_specs(doc) -> list[dict]:
    """The saved channels, in order, with their data looked up.

    Each spec has "entry" (the saved display state), "kind", and per kind:
    "processed_data" (derived), "mask_data" / "pos_lut" / "aux" (masks; pos_lut
    and aux only when saved), "rings" (regions). A mask whose labels are missing
    from the store is left out.
    """
    derived = doc.images.get("derived", {}).get("data")
    specs = []
    for entry in doc.session.get("channels", []):
        kind = entry.get("kind", "original")
        ref_ = entry.get("data_ref")
        spec = {"entry": entry, "kind": kind}
        if kind == "derived" and derived is not None and ref_:
            spec["processed_data"] = derived[int(ref_[1])]
        elif kind in ("cell_mask", "mask", "type_mask") and ref_:
            key = ref_[1]
            mask = doc.labels.get(key)
            if mask is None:
                continue
            spec["mask_data"] = np.asarray(mask)
            # Projects before schema 3 name these after the label map key.
            if entry.get("has_pos_lut"):
                spec["pos_lut"] = doc.aux.get(entry.get("pos_lut_key", f"pos_lut__{key}"))
            if entry.get("has_aux"):
                spec["aux"] = doc.aux.get(entry.get("aux_key", f"auxlabels__{key}"))
        elif kind == "region" and ref_:
            spec["rings"] = doc.shapes.get(ref_[1], {})
        specs.append(spec)
    return specs


# ──────────────────────────────────────────────────────────────────────────────
# Datasets (core.dataset) <-> projects
# ──────────────────────────────────────────────────────────────────────────────

_MASK_KINDS = {"mask": "mask", "cell_mask": "positivity", "type_mask": "type"}


class _ChannelView:
    """A dataset layer seen as the GUI Channel that add_channels expects."""

    def __init__(self, layer, pad):
        k = layer.kind
        self.name = layer.name
        self.is_region = k == "region"
        self.is_type_mask = k == "type"
        self.is_cell_mask = k == "positivity"
        self.is_mask = k == "mask"
        self.is_processed = k == "derived"
        self.mask_data = pad(layer.data) if k in ("mask", "positivity", "type") else None
        self.processed_data = (pad(layer.data) if k == "derived" else
                               pad(layer.aux) if k in ("mask", "positivity", "type") else None)
        self.pos_lut = layer.pos_lut
        self.layer = layer


def _default_entry(layer, index_colors) -> dict:
    """Display state for a layer the server made: what the GUI gives a new one."""
    if layer.color is not None:
        color = list(layer.color)
    elif layer.kind == "channel" and layer.channel is not None and layer.channel >= 0:
        color = list(index_colors[layer.channel % len(index_colors)])
    else:
        color = [255, 255, 255]
    return {
        "name": layer.name, "color": [int(c) for c in color], "visible": True,
        "active": bool(layer.active), "selected": False,
        # No "range_basis": the GUI then starts the limits at its default percentiles.
        "range_min": 0.0, "range_max": 1.0, "data_min": 0.0, "data_max": 1.0,
        "alpha": 1.0, "contour_visible": False, "random_contour_colors": True,
        "source_marker": layer.source_marker or "",
        "index": int(layer.channel if layer.kind == "channel" and layer.channel is not None else -1),
    }


def working_labels_of(ds, pad=None):
    """The cell label map the cell table uses, as the GUI chooses it: the
    clustering's, else the first positivity layer's. None if there is none."""
    pad = pad or (lambda a: a)
    cl = ds.clustering
    if cl is not None and cl.working_labels is not None:
        return np.asarray(pad(cl.working_labels)).astype(np.int32)
    first = next((l for l in ds.layers if l.kind == "positivity" and l.data is not None), None)
    if first is None:
        return None
    return np.asarray(pad(first.labels())).astype(np.int32)


def dataset_cell_table(ds, pad=None):
    """(df, metadata) of the per-cell table for *ds*, as the GUI's cell export."""
    from opal_studio.core.cell_table import build_cell_dataframe
    pad = pad or (lambda a: a)
    cl, meas = ds.clustering, ds.measurements
    pos_luts = {}
    for l in ds.layers:
        if l.kind == "positivity" and l.pos_lut is not None:
            pos_luts[l.source_marker or l.name] = l.pos_lut
    markers = []
    for l in ds.layers:
        if l.kind in ("channel", "derived"):
            mean = meas.means.get(l.name) if meas is not None else None
            markers.append((l.name, mean, pos_luts.get(l.name)))
    return build_cell_dataframe(
        working_labels_of(ds, pad), float(ds.pixel_size) if ds.pixel_size else 1.0,
        cluster_cell_ids=cl.cell_ids if cl else None, cluster_labels=cl.labels if cl else None,
        cluster_names=cl.names if cl else None,
        type_masks=[(l.name, pad(l.data)) for l in ds.layers if l.kind == "type" and l.data is not None],
        markers=markers, thresholds=dict(meas.thresholds) if meas else {})


def dataset_to_document(ds, store_path):
    """A ProjectDocument for *ds*, as the GUI would save the same state.

    A cropped dataset's results are put back in place: every array is full-image
    size with the crop at its position, as the GUI's region modes leave them.
    """
    from opal_studio import project_io
    from opal_studio.core.cell_table import build_cells_anndata
    from opal_studio.core.channels import generate_spaced_colors

    H, W = ds.source.height, ds.source.width
    full = ds.is_full_image

    def pad(a):
        if a is None or full:
            return a
        a = np.asarray(a)
        out = np.zeros((H, W) + a.shape[2:], dtype=a.dtype)
        out[ds.y0:ds.y1, ds.x0:ds.x1] = a
        return out

    doc = project_io.ProjectDocument()
    doc.source_image = ds.source.reference(store_path)
    palette = generate_spaced_colors(max(1, len(ds.source.channel_names)))
    views = [_ChannelView(l, pad) for l in ds.layers]

    def entry_fn(view):
        layer = view.layer
        if layer.display:
            entry = dict(layer.display)
            entry.update(name=layer.name, active=bool(layer.active),
                         source_marker=layer.source_marker or "")
            for k in ("kind", "data_ref", "pos_lut_key", "has_pos_lut", "aux_key", "has_aux"):
                entry.pop(k, None)
            return entry
        return _default_entry(layer, palette)

    def rings_fn(view):
        rings = view.layer.rings or {}
        return {str(sid): [(np.asarray(r, dtype=np.float64) + (ds.x0, ds.y0)).tolist() for r in rs]
                for sid, rs in rings.items()}

    entries, first_cell_mask_key = add_channels(doc, views, entry_fn, rings_fn)
    add_brightfield(doc, pad(ds.brightfield))

    try:
        df, metadata = dataset_cell_table(ds, pad)
        if df is not None:
            doc.table = build_cells_anndata(df, metadata, region_name=first_cell_mask_key or "cell_masks")
    except Exception:
        import logging
        logging.getLogger("opal_studio.core.project").exception("could not build the cell table")

    cl = ds.clustering
    clustering = add_clustering(
        doc, cell_ids=cl.cell_ids if cl else None, cluster_labels=cl.labels if cl else None,
        working_labels=pad(cl.working_labels) if cl is not None else None,
        names=(lambda: cl.names) if cl else None,
        heatmap=(cl.heatmap, cl.heatmap_cluster_ids, cl.heatmap_channels) if cl and cl.heatmap is not None else None)
    doc.session = make_session(pixel_size=float(ds.pixel_size) if ds.pixel_size else 1.0,
                               brightness=ds.brightness, channels=entries,
                               clustering=clustering, phenotyping=ds.phenotypes)
    return doc


def save_dataset(ds, store_path) -> int:
    """Save *ds* as a project at *store_path*; returns the element count."""
    from opal_studio import project_io
    doc = dataset_to_document(ds, store_path)
    project_io.save_project(store_path, doc)
    return element_count(doc)


def dataset_from_project(store_path, source_path=None):
    """Open a project as a dataset over the image it refers to; (dataset, doc).

    The image is opened lazily, as open_path does. source_path overrides the
    saved location (for a project whose image has moved).
    """
    import logging
    from pathlib import Path

    from opal_studio import project_io
    from opal_studio.core.dataset import Clustering, Dataset, Layer
    from opal_studio.core.source import open_path

    store_path = Path(store_path)
    doc = project_io.load_project(store_path)
    ref = doc.source_image or {}
    src = Path(source_path) if source_path else project_io.resolve_source_path(ref, store_path)
    if src is None:
        raise FileNotFoundError(
            f"the project's image is not at {ref.get('uri', '(unknown)')}"
            + (f" or {ref.get('relpath')}" if ref.get("relpath") else "")
            + "; give its current location as source")
    slice_index = ref.get("slice_index") if ref.get("backend") == "spatialdata" else None
    source, _ = open_path(src, slice_index)
    ds = Dataset(source, 0, source.height, 0, source.width, origin=f"project {store_path.name}")
    ds.project_path = str(store_path)

    for spec in channel_specs(doc):
        entry, kind = spec["entry"], spec["kind"]
        common = dict(name=entry.get("name", ""), display=dict(entry),
                      color=tuple(entry.get("color", [255, 255, 255])),
                      active=bool(entry.get("active", kind != "derived")),
                      source_marker=entry.get("source_marker", ""))
        if kind == "derived" and "processed_data" in spec:
            ds.layers.append(Layer(kind="derived", data=np.asarray(spec["processed_data"]),
                                   origin="from project", **common))
        elif kind in _MASK_KINDS and "mask_data" in spec:
            ds.layers.append(Layer(kind=_MASK_KINDS[kind], data=spec["mask_data"], aux=spec.get("aux"),
                                   pos_lut=spec.get("pos_lut"), origin="from project", **common))
        elif kind == "region":
            rings = {}
            for sid, rs in (spec.get("rings") or {}).items():
                try:
                    key = int(sid)
                except (TypeError, ValueError):
                    key = sid
                rings[key] = [np.asarray(r, dtype=np.float64) for r in rs]
            ds.layers.append(Layer(kind="region", rings=rings, origin="from project", **common))
        else:
            index = int(entry.get("index", -1))
            if 0 <= index < len(source.channel_names):
                ds.layers.append(Layer(kind="channel", channel=index, **common))

    session = doc.session or {}
    if session.get("pixel_size"):
        ds.pixel_size = float(session["pixel_size"])
    ds.brightness = float(session.get("brightness", 1.0))
    if session.get("phenotyping"):
        ds.phenotypes = {"cell_types": list(session["phenotyping"].get("cell_types", [])),
                         "states": [list(s) for s in session["phenotyping"].get("states", [])]}
    clustering = session.get("clustering", {})
    if doc.aux.get("cluster_cell_ids") is not None and doc.aux.get("cluster_labels") is not None:
        heat = clustering.get("heatmap") or {}
        ds.clustering = Clustering(
            cell_ids=np.asarray(doc.aux["cluster_cell_ids"]), labels=np.asarray(doc.aux["cluster_labels"]),
            working_labels=doc.aux.get("cluster_working_labels"),
            names={int(k): v for k, v in clustering.get("names", {}).items()},
            heatmap=doc.aux.get("heatmap_data"), heatmap_cluster_ids=heat.get("cluster_ids", []),
            heatmap_channels=heat.get("channel_names", []))
    bf = doc.images.get("brightfield", {}).get("data")
    if bf is not None:
        ds.brightfield = np.ascontiguousarray(np.transpose(np.asarray(bf), (1, 2, 0))).astype(np.uint8, copy=False)
    ds.measurements = measurements_from_table(doc.table)
    saved_shape = ref.get("base_shape")
    if saved_shape and [int(v) for v in saved_shape] != [int(v) for v in source._img.base_shape]:
        logging.getLogger("opal_studio.core.project").warning(
            "the image's shape %s differs from the project's %s", source._img.base_shape, saved_shape)
    return ds, doc


def measurements_from_table(table):
    """The per-cell marker means a project's cell table holds, as Measurements.

    The GUI keeps these in its Thresholds tab and saves them only into the table;
    reading them back lets a re-saved project keep its mean columns.
    """
    from opal_studio.core.dataset import Measurements
    if table is None or table.n_vars == 0 or "cell_id" not in table.obs:
        return None
    ids = np.asarray(table.obs["cell_id"]).astype(np.int64)
    if ids.size == 0:
        return None
    X = np.asarray(table.X, dtype=np.float32)
    size = int(ids.max()) + 1
    means = {}
    for j, marker in enumerate(table.var_names):
        lut = np.zeros(size, dtype=np.float32)
        lut[ids] = X[:, j]
        means[str(marker)] = lut
    uns = dict(table.uns.get("opal_studio", {}) or {})
    attrs = dict(table.uns.get("spatialdata_attrs", {}) or {})
    return Measurements(mask=str(attrs.get("region", "")), labels=None, cell_ids=ids,
                        means=means, thresholds={str(k): float(v) for k, v in
                                                 dict(uns.get("thresholds", {}) or {}).items()},
                        method="from project table")
