"""Cell positivity: per-cell means and thresholds, and the AI model's calls.

Qt-free; moved out of MainWindow (_run_threshold_compute,
_apply_threshold_positivity, _run_cell_positivity) so the GUI and the MCP server
classify cells the same way.

A positivity call per label ID: 0 = background or not classified (outside the
area), 1 = negative, 2 = positive.
"""

from __future__ import annotations

import math
import os
from typing import Callable, Optional

import numpy as np

#: How an area is named in messages.
AREA_NAMES = {"full": "the image", "visible": "the visible area",
              "selected_region": "the selected region", "regions": "the regions"}

#: Automatic threshold methods (the GUI's Thresholds tab).
THRESHOLD_METHODS = ("otsu", "triangle", "li", "yen", "isodata")


class NoCellsInArea(ValueError):
    """No cell of the mask is in the chosen area."""


def _threshold_fn(method: str):
    from skimage.filters import (
        threshold_otsu, threshold_triangle, threshold_li,
        threshold_yen, threshold_isodata,
    )
    THRESH_METHODS = {
        "otsu":     threshold_otsu,
        "triangle": threshold_triangle,
        "li":       threshold_li,
        "yen":      threshold_yen,
        "isodata":  threshold_isodata,
    }
    return THRESH_METHODS.get(method, threshold_otsu)


def measure_means(working_labels: np.ndarray, channels: list, *, image_hw: tuple,
                  area_mode: str = "full", viewport=None, polygons=None,
                  method: str = "otsu", mask_name: str = "the mask",
                  progress: Optional[Callable[[int, int], None]] = None, log=print):
    """Per-cell mean intensity of each channel, and an automatic threshold.

    channels: [(key, read)] where read() returns the channel's full array.
    Only the cells in the area are measured; their means are reduced over the
    box holding all their pixels, in parallel across cores, one channel at a
    time so only one full-resolution image is held in memory.

    Returns (cell_ids, {key: mean LUT by label}, {key: threshold}).
    Raises NoCellsInArea when the area holds no cell.
    """
    from concurrent.futures import ThreadPoolExecutor
    from opal_studio.cell_area import cells_in_area

    thresh_fn = _threshold_fn(method)
    max_label = int(working_labels.max())
    h, w = image_hw

    # Only the cells in the chosen area are measured, classified and
    # used to find the automatic threshold; the means are reduced
    # over the box holding all their pixels.
    lh, lw = working_labels.shape[:2]
    crop_h, crop_w = min(h, lh), min(w, lw)
    cell_ids, box = cells_in_area(working_labels[:crop_h, :crop_w], area_mode,
                                  viewport, polygons)
    if box is None:
        raise NoCellsInArea(
            f"No cells of {mask_name} are in "
            f"{AREA_NAMES.get(area_mode, 'the area')}.")
    y0, y1, x0, x1 = box
    in_area = np.zeros(max_label + 1, dtype=bool)
    in_area[cell_ids] = True
    log(f"[Thresholds] {len(cell_ids)} cells in "
        f"{AREA_NAMES.get(area_mode)}, box y[{y0}:{y1}] x[{x0}:{x1}]")

    # ── Precompute label geometry ONCE. The foreground (cell) pixels
    #    and per-cell pixel counts depend only on the label map, so they
    #    are computed a single time and reused for every channel. The
    #    image is split into contiguous strips; for each strip we keep
    #    the foreground mask and the matching label ids, so the per-cell
    #    sum reduction for every channel runs fully in parallel across
    #    cores (np.bincount releases the GIL and each strip writes its
    #    own partial histogram — no contention, no single-threaded gather,
    #    and the foreground mask is never recomputed per channel). ───────
    flat_lbl = np.ascontiguousarray(working_labels[y0:y1, x0:x1]).ravel()
    N = flat_lbl.size

    n_threads = max(1, (os.cpu_count() or 4))
    edges = np.linspace(0, N, n_threads + 1).astype(np.int64)
    seg_bounds = [(int(edges[k]), int(edges[k + 1]))
                  for k in range(n_threads) if edges[k + 1] > edges[k]]
    seg_mask = [flat_lbl[a:b] > 0 for (a, b) in seg_bounds]          # cell pixels
    seg_lbl = [flat_lbl[a:b][m] for (a, b), m in zip(seg_bounds, seg_mask)]

    counts = np.zeros(max_label + 1, dtype=np.int64)
    for sl in seg_lbl:
        counts += np.bincount(sl, minlength=max_label + 1)
    safe_counts = np.where(counts > 0, counts, 1).astype(np.float64)
    zero_count = counts == 0

    def _cell_means(flat_dat, pool):
        """Per-cell mean LUT for one channel, reduced in parallel by strip."""
        def _sum_strip(k):
            a, b = seg_bounds[k]
            vals = flat_dat[a:b][seg_mask[k]].astype(np.float64)
            return np.bincount(seg_lbl[k], weights=vals, minlength=max_label + 1)
        if len(seg_bounds) <= 1:
            sums = _sum_strip(0)
        else:
            sums = np.sum(list(pool.map(_sum_strip, range(len(seg_bounds)))), axis=0)
        means_lut = (sums / safe_counts).astype(np.float32)
        means_lut[zero_count] = 0.0
        return means_lut

    cell_means: dict = {}
    thresholds: dict = {}

    # One progress step per channel; advances as each threshold is found.
    total = len(channels)
    if progress:
        progress(0, total)

    # Process channels sequentially — only one full-resolution image is
    # held in memory at a time, so peak RAM stays bounded for very large
    # datasets (e.g. a whole mouse embryo). The per-cell reduction inside
    # each channel is what uses all the cores.
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        for done, (ci, read) in enumerate(channels, start=1):
            data = read()                          # load whole channel
            dh, dw = data.shape[:2]

            if dh >= y1 and dw >= x1:
                flat_dat = np.ascontiguousarray(data[y0:y1, x0:x1]).ravel()
                means_lut = _cell_means(flat_dat, pool)
            else:
                # Rare: channel smaller than the box — self-contained.
                cy1, cx1 = min(y1, dh), min(x1, dw)
                fl = np.ascontiguousarray(working_labels[y0:cy1, x0:cx1]).ravel()
                fd = np.ascontiguousarray(data[y0:cy1, x0:cx1]).ravel().astype(np.float64)
                s = np.bincount(fl, weights=fd, minlength=max_label + 1)
                c = np.bincount(fl, minlength=max_label + 1)
                with np.errstate(invalid="ignore"):
                    means_lut = np.where(c > 0, s / np.where(c > 0, c, 1), 0.0).astype(np.float32)
            # Cells outside the area have no mean (the box can hold
            # parts of them), so nothing downstream reads a partial one.
            means_lut[~in_area] = 0.0

            valid_means = means_lut[cell_ids]
            valid_means = valid_means[valid_means > 0]
            if valid_means.size > 1:
                try:
                    val = thresh_fn(valid_means)
                    if not np.isnan(val):
                        thresholds[ci] = float(val)
                except Exception:
                    pass

            cell_means[ci] = means_lut
            data = None                            # free before next read
            if progress:
                progress(done, total)

    return cell_ids, cell_means, thresholds


def threshold_calls(means_lut: Optional[np.ndarray], cell_ids, threshold: Optional[float],
                    inactive: bool = False, n_labels: Optional[int] = None) -> Optional[np.ndarray]:
    """The positivity calls of a threshold on per-cell means.

    Every real cell in the measured area is classified — including cells whose
    mean is exactly 0 (no signal, common for a sparse marker on IMC ion
    counts), which are negative. An inactive channel was not measured: all its
    cells are negative. Returns None when there are no means.
    """
    if inactive:
        # No means were measured: no threshold is reached, so all are negative.
        means_lut = np.zeros(int(n_labels), dtype=np.float32)
        threshold = np.inf
    if means_lut is None:
        return None
    pos_lut = np.zeros(len(means_lut), dtype=np.int16)
    if cell_ids is None:                      # fallback for pre-existing state
        cell_ids = np.flatnonzero(means_lut > 0)
    cell_ids = np.asarray(cell_ids)
    cell_ids = cell_ids[cell_ids < len(means_lut)]
    if len(cell_ids):
        pos_lut[cell_ids] = np.where(means_lut[cell_ids] >= threshold, 2, 1).astype(np.int16)
    return pos_lut


def run_ai_positivity(labels: np.ndarray, channels: list, params: dict, *, image_hw: tuple,
                      image_dtype, area_mode: str = "full", viewport=None, polygons=None,
                      mask_name: str = "the mask",
                      on_result: Callable[[int, np.ndarray, float], None],
                      on_progress: Optional[Callable[[int, int], None]] = None,
                      on_start=None, on_area=None, log=print):
    """Run the positivity CNN on the active channels; returns (area_ids, max_id).

    channels: [(read, is_processed)] in channel order, read() returning the
    channel's full array. params: the worker's (model_path, cell_ids when the
    area is not the whole image...). Only the cells in the area are
    classified: the worker gets the box around them plus a margin wider than
    the model's crop, so every cell sees the same surroundings as in a
    full-image run. on_area(area_ids, max_id) once the area's cells are known;
    on_result(z, pos_lut, fraction positive) per channel, in order;
    on_progress(value, 10000).
    """
    import multiprocessing
    from multiprocessing import shared_memory
    from queue import Empty

    from opal_studio.cell_area import cells_in_area
    from opal_studio.segmentation_engine import run_positivity_task

    S = len(channels)
    shm_blocks = []
    markers = shared_labels = None
    try:
        h, w = image_hw
        area_ids, box = cells_in_area(labels, area_mode, viewport, polygons)
        if box is None:
            raise NoCellsInArea(f"No cells of {mask_name} are in "
                                f"{AREA_NAMES.get(area_mode, 'the area')}.")
        if on_area is not None:
            on_area(area_ids, int(np.max(labels)))
        margin = 128
        lh, lw = min(h, labels.shape[0]), min(w, labels.shape[1])
        y0, y1 = max(0, box[0] - margin), min(lh, box[1] + margin)
        x0, x1 = max(0, box[2] - margin), min(lw, box[3] + margin)
        if area_mode != "full":
            params["cell_ids"] = area_ids.astype(np.int32)
        log(f"[AI] {len(area_ids)} cells in {AREA_NAMES.get(area_mode)}, "
            f"box y[{y0}:{y1}] x[{x0}:{x1}]")
        h, w = y1 - y0, x1 - x0

        # The marker stack and label map go to the worker through shared
        # memory: pickling them through the spawn pipe fails on Windows
        # for large images (50 channels of a whole slide is tens of GB).
        # Markers keep the image's own integer type when it has one (the
        # worker casts each crop to float32, so the values are unchanged)
        # instead of doubling the stack to float32 up front.
        img_dtype = np.dtype(image_dtype)
        marker_dtype = (img_dtype if img_dtype.kind in "ui" and img_dtype.itemsize <= 2
                        and not any(is_processed for _, is_processed in channels)
                        else np.dtype(np.float32))

        def _shared_array(shape, dtype):
            dtype = np.dtype(dtype)
            # math.prod, not np.prod: numpy's default int is 32-bit on
            # Windows and overflows for a whole-slide stack.
            nbytes = max(1, math.prod(int(s) for s in shape) * dtype.itemsize)
            shm = shared_memory.SharedMemory(create=True, size=nbytes)
            shm_blocks.append(shm)
            arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
            ref = {"name": shm.name, "shape": list(shape), "dtype": dtype.str}
            return arr, ref

        markers, markers_ref = _shared_array((h, w, S), marker_dtype)
        markers[...] = 0
        for z, (read, is_processed) in enumerate(channels):
            data = read()
            if not is_processed and not np.can_cast(data.dtype, marker_dtype, casting="safe"):
                raise ValueError(f"Channel {z} is {data.dtype}, expected {marker_dtype}")
            part = data[y0:y1, x0:x1]
            markers[:part.shape[0], :part.shape[1], z] = part
            data = part = None

        shared_labels, labels_ref = _shared_array((h, w), np.int32)
        shared_labels[...] = labels[y0:y1, x0:x1]
        markers = shared_labels = None   # the worker reads its own views

        # Run in worker process
        ctx = multiprocessing.get_context("spawn")
        queue = multiprocessing.Queue()
        proc = ctx.Process(target=run_positivity_task,
                           args=(queue, params, {"labels": labels_ref, "markers": markers_ref}))
        proc.start()
        if on_start is not None:
            on_start(proc)

        max_id = int(np.max(labels))
        if on_progress:
            on_progress(0, 10000)

        # Batch progress updates the bar; channel messages deliver results.
        # Scale large cell counts to fit Qt's signed 32-bit progress values.
        done = 0
        missing = 0
        try:
            while True:
                try:
                    msg = queue.get(timeout=1.0)
                except Empty:
                    if proc.is_alive():
                        continue
                    # A dead worker can still have a message in flight,
                    # so only give up once nothing more arrives.
                    missing += 1
                    if missing >= 3:
                        raise Exception(
                            f"Worker process died after {done}/{S} channels "
                            f"(exit code {proc.exitcode}).")
                    continue

                missing = 0
                kind = msg.get("type")
                if kind == "error":
                    raise Exception(f"Worker Error: {msg.get('error')}\n{msg.get('traceback')}")
                if kind == "done":
                    break
                if kind == "progress":
                    total = max(1, int(msg["total"]))
                    value = min(10000, max(0, int(msg["completed"]) * 10000 // total))
                    if on_progress:
                        on_progress(value, 10000)
                    continue

                z_idx = msg["z"]
                # The worker returns the call per label ID (0 = background,
                # 1 = negative, 2 = positive), sized to the largest ID.
                pos_lut = np.zeros(max_id + 1, dtype=np.int16)
                lut = msg["lut"]
                n = min(len(lut), len(pos_lut))
                pos_lut[:n] = lut[:n]
                on_result(z_idx, pos_lut, msg["positive"])
                done += 1
        finally:
            # A worker abandoned on error must not keep the GPU.
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        if on_progress:
            on_progress(10000, 10000)
        return area_ids, max_id
    finally:
        markers = shared_labels = None   # views must go before close()
        for shm in shm_blocks:
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass


# ──────────────────────────────────────────────────────────────────────────────
# On a dataset (core.dataset): what the GUI's Cell positivity panel does
# ──────────────────────────────────────────────────────────────────────────────

def can_be_active(layer) -> bool:
    """An original or added image channel: what positivity can be detected for
    (the GUI Channel.can_be_active)."""
    return layer.kind == "derived" or (layer.kind == "channel" and layer.channel is not None
                                       and layer.channel >= 0)


def area_args(area):
    """(area_mode, viewport, polygons) of a core.dataset.Area, as the GUI passes them."""
    if area is None or area.mode == "full":
        return "full", None, None
    if area.mode == "box":
        x, y, w, h = area.box
        return "visible", (x, y, x + w, y + h), None
    return area.gui_mode, None, area.polygons


def _clear_positivity(ds):
    removed = [l for l in ds.layers if l.kind == "positivity"]
    ds.layers[:] = [l for l in ds.layers if l.kind != "positivity"]
    return removed


def _positivity_layer(ds, channel, labels, pos_lut, register):
    from opal_studio.core.dataset import Layer
    layer = Layer(channel.name, "positivity", data=labels, pos_lut=pos_lut, source_marker=channel.name,
                  color=channel.color, origin="")
    return register(layer)


def threshold_positivity(ds, mask_layer, *, method="otsu", area=None, register=None,
                         progress=None, log=print) -> dict:
    """Threshold positivity on a dataset: per-cell means of the active channels
    in the area, an automatic threshold each, and a positivity layer per marker
    (inactive original channels: every cell negative). Replaces every existing
    positivity layer, as the GUI does. Returns a summary dict.
    """
    from opal_studio.core.dataset import Measurements
    register = register or (lambda layer: ds.layers.append(layer) or layer)
    if not any(can_be_active(l) and l.active for l in ds.layers):
        raise ValueError("No channel is active. Make the channels to detect positivity for active "
                         "(edit_layers).")
    mode, viewport, polygons = area_args(area)
    _clear_positivity(ds)
    working = mask_layer.labels()
    rows = [l for l in ds.layers if can_be_active(l)]
    active = [l for l in rows if l.active]
    inactive = [l for l in rows if not l.active and l.kind != "derived"]
    cell_ids, means, thresholds = measure_means(
        working, [(l.name, (lambda l=l: ds.read_channel(l))) for l in active],
        image_hw=(ds.height, ds.width), area_mode=mode, viewport=viewport, polygons=polygons,
        method=method, mask_name=mask_layer.name, progress=progress, log=log)
    ds.measurements = Measurements(mask=mask_layer.name, labels=working, cell_ids=cell_ids,
                                   means=means, thresholds=dict(thresholds), method=method)
    made = []
    n_labels = int(working.max()) + 1
    wanted = {l.name for l in inactive} | set(thresholds)
    for layer in rows:                     # channel order, as the GUI's sorted channel rows
        if layer.name not in wanted:
            continue
        is_inactive = layer in inactive
        lut = threshold_calls(means.get(layer.name), cell_ids, thresholds.get(layer.name),
                              inactive=is_inactive, n_labels=n_labels)
        if lut is not None:
            made.append(_positivity_layer(ds, layer, working, lut, register))
    return {"cells": len(cell_ids), "layers": made, "thresholds": thresholds,
            "unthresholded": [l.name for l in active if l.name not in thresholds],
            "inactive": [l.name for l in inactive]}


def set_threshold(ds, marker: str, value: float):
    """Re-classify one marker at a new threshold (the Thresholds tab's slider)."""
    meas = ds.measurements
    if meas is None or meas.labels is None:
        raise ValueError("no measured means: run positivity with method='threshold' first")
    if marker not in meas.means:
        raise ValueError(f"{marker} was not measured; measured: {', '.join(meas.means)}")
    lut = threshold_calls(meas.means[marker], meas.cell_ids, float(value))
    layer = next((l for l in ds.layers if l.kind == "positivity" and l.source_marker == marker), None)
    if layer is None:
        from opal_studio.core.dataset import Layer
        channel = next(l for l in ds.layers if l.name == marker)
        layer = Layer(marker, "positivity", data=meas.labels, pos_lut=lut, source_marker=marker,
                      color=channel.color)
        ds.layers.append(layer)
    else:
        layer.name, layer.data, layer.pos_lut = marker, meas.labels, lut
    meas.thresholds[marker] = float(value)
    return layer


def ai_positivity(ds, mask_layer, model_path: str, *, area=None, register=None, on_progress=None,
                  on_start=None, log=print, params: Optional[dict] = None) -> dict:
    """The positivity CNN on a dataset, as the GUI's AI tab: the active channels,
    in channel order, classified by the model; inactive original channels get
    every cell negative. Replaces every existing positivity layer."""
    register = register or (lambda layer: ds.layers.append(layer) or layer)
    if not any(can_be_active(l) and l.active for l in ds.layers):
        raise ValueError("No channel is active. Make the channels to detect positivity for active "
                         "(edit_layers).")
    mode, viewport, polygons = area_args(area)
    _clear_positivity(ds)
    ds.measurements = None
    labels = mask_layer.labels()
    target, inactive_before = [], [[]]
    for l in ds.layers:
        if not can_be_active(l):
            continue
        if l.active:
            target.append(l)
            inactive_before.append([])
        elif l.kind != "derived":
            inactive_before[-1].append(l)
    state = {"area_ids": None, "max_id": int(labels.max())}
    made, fractions = [], {}

    def deliver_inactive(channels, area_ids):
        for ch in channels:
            lut = np.zeros(state["max_id"] + 1, dtype=np.int16)
            lut[area_ids] = 1
            made.append(_positivity_layer(ds, ch, labels, lut, register))

    pending = []

    def on_result(z, pos_lut, positive):
        pending.append((z, pos_lut, positive))

    run_params = dict(params or {})
    run_params["model_path"] = model_path
    area_ids, max_id = run_ai_positivity(
        labels, [((lambda l=l: ds.read_raw(l)), l.kind == "derived") for l in target], run_params,
        image_hw=(ds.height, ds.width), image_dtype=ds.source.dtype, area_mode=mode, viewport=viewport,
        polygons=polygons, mask_name=mask_layer.name, on_result=on_result, on_progress=on_progress,
        on_start=on_start, log=log)
    state["max_id"] = max_id
    for z, pos_lut, positive in pending:
        deliver_inactive(inactive_before[z], area_ids)
        made.append(_positivity_layer(ds, target[z], labels, pos_lut, register))
        fractions[target[z].name] = positive
    deliver_inactive(inactive_before[len(target)], area_ids)
    return {"cells": len(area_ids), "layers": made, "fractions": fractions,
            "inactive": [l.name for chs in inactive_before for l in chs]}
