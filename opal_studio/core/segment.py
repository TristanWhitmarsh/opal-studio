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
    """One parameter of a method. ``default`` may be a function of the run's
    context ({"model": name, "rgb": bool, "local": bool}), for defaults that
    depend on the model, as the GUI resets its fields when the model changes;
    ``default_text`` then says what it is. ``optional`` lets the value be None
    (for "auto")."""
    name: str
    type: type
    default: Any
    help: str
    min: float | None = None
    max: float | None = None
    choices: tuple | None = None
    optional: bool = False
    default_text: str | None = None

    def default_for(self, context: dict):
        return self.default(context) if callable(self.default) else self.default

    def describe(self) -> str:
        if self.choices:
            allowed = " | ".join(repr(c) for c in self.choices)
        elif self.min is not None or self.max is not None:
            lo = "" if self.min is None else f"{self.min:g}"
            hi = "" if self.max is None else f"{self.max:g}"
            allowed = f"{self.type.__name__} in [{lo}, {hi}]"
        else:
            allowed = self.type.__name__
        if self.optional:
            allowed += " or null"
        default = self.default_text or repr(self.default)
        return f"{self.name} ({allowed}, default {default}): {self.help}"

    def check(self, value):
        if value is None and self.optional:
            return None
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
    models: str = ""       # how to pick a model, for the description

    def resolve(self, given: dict | None, context: dict | None = None) -> dict:
        """The method's full parameter set: defaults overlaid with *given*, checked."""
        given = dict(given or {})
        context = context or {}
        known = {p.name: p for p in self.params}
        unknown = sorted(set(given) - set(known))
        if unknown:
            raise ValueError(
                f"{self.name} has no parameter(s) {', '.join(unknown)}. "
                f"Valid: {', '.join(known) or 'none'}.")
        return {p.name: p.check(given[p.name]) if p.name in given else p.default_for(context)
                for p in self.params}

    def describe(self) -> str:
        lines = [f"{self.name}: {self.summary}", f"  Channels: {self.channels}"]
        if self.models:
            lines.append(f"  Models: {self.models}")
        lines += [f"  - {p.describe()}" for p in self.params]
        return "\n".join(lines)


#: The DeepCell access token the GUI's Mesmer tab starts with.
MESMER_DEFAULT_TOKEN = "0eJIjCpR.fYenvVnMb4ZAKCjxYnjZ1R2V6kvLdq5V"

#: Largest area, in megapixels, that a brightfield segmentation run will read at
#: full resolution in one go. A whole-slide scan is orders of magnitude bigger;
#: above this the run stops and points at the region modes instead.
BRIGHTFIELD_MAX_MEGAPIXELS = 120.0


def _cellpose_diameter(ctx):
    model = ctx.get("model")
    if ctx.get("local"):
        return 6.5
    from opal_studio.core.models import CELLPOSE_DEFAULTS
    return float(CELLPOSE_DEFAULTS.get(model, ("6.5",))[0])


def _mesmer(local_value, default_value):
    return lambda ctx: local_value if ctx.get("model") not in (None, "Default (DeepCell)") else default_value


def _is_cytoplasm(ctx):
    return ctx.get("model") == "Fluorescent cytoplasm"


_FILL = Param("fill_holes", bool, False, "fill holes inside each object.")
_LARGEST = Param("keep_largest", bool, False,
                 "if an object is split into pieces, keep only its largest piece.")

METHODS: dict[str, MethodSpec] = {
    "watershed": MethodSpec(
        "watershed",
        "classical seeded watershed (CPU, no model; fast).",
        "one channel, or several summed after each is normalised; or the Hematoxylin "
        "channel of a brightfield scan.",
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
    "stardist": MethodSpec(
        "stardist",
        "StarDist star-convex nuclei (TensorFlow).",
        "one channel; '2D_versatile_he' takes the brightfield RGB scan instead.",
        (
            Param("prob_thresh", float, None, "detection probability threshold; null = the model's own. "
                  "Higher gives fewer, surer nuclei.", min=0.01, max=1.0, optional=True, default_text="null (model's)"),
            Param("nms_thresh", float, 0.3, "how much detected shapes may overlap; higher keeps more.",
                  min=0.01, max=1.0),
        ),
        models="2D_versatile_fluo (default), 2D_paper_dsb2018, 2D_versatile_he (H&E RGB), and "
               "Opal Studio's General / IMC; see list_models.",
    ),
    "cellpose": MethodSpec(
        "cellpose",
        "Cellpose cells or nuclei (PyTorch).",
        "'nuclei' and trained models: one channel. 'cyto', 'cyto2', 'cyto3': a membrane (or "
        "cytoplasm) channel first, then an optional nuclear channel. Any model: or the "
        "brightfield RGB scan alone.",
        (
            Param("diameter", float, _cellpose_diameter,
                  "typical object diameter in pixels; null = estimate it.",
                  min=0.1, max=10000.0, optional=True,
                  default_text="6.5 for nuclei and trained models, 30 for the cyto models"),
            Param("cellprob_threshold", float, 0.0, "cell probability threshold; lower finds more.",
                  min=-6.0, max=6.0),
            Param("flow_threshold", float, 0.4, "flow error threshold; higher keeps more, less regular, "
                  "shapes.", min=0.0, max=10.0),
        ),
        models="nuclei (default), cyto, cyto2, cyto3, and Opal Studio's General / IMC; see list_models.",
    ),
    "omnipose": MethodSpec(
        "omnipose",
        "Omnipose, for bacteria and elongated or irregular shapes (PyTorch).",
        "one channel.",
        (
            Param("diameter", float, 0.0, "typical object diameter in pixels; 0 = estimate it.",
                  min=0.0, max=10000.0),
            Param("mask_threshold", float, 0.0, "mask threshold; lower grows objects.", min=-6.0, max=6.0),
            Param("flow_threshold", float, 0.4, "flow error threshold.", min=0.0, max=10.0),
        ),
        models="bact_phase_omni (default), bact_fluor_omni, worm_omni, worm_bact_omni, "
               "worm_high_res_omni, cyto2_omni, plant_omni; see list_models.",
    ),
    "instanseg": MethodSpec(
        "instanseg",
        "InstanSeg nuclei and cells (PyTorch).",
        "'fluorescence_nuclei_and_cells': any number of channels as one image (e.g. nuclear + "
        "membrane), giving separate nuclei and cell masks. 'brightfield_nuclei': the brightfield "
        "RGB scan. Other models: one channel.",
        (
            Param("pixel_size", float, 1.0, "image resolution in µm per pixel.", min=0.001, max=1000.0),
            _FILL, _LARGEST,
        ),
        models="single_channel_nuclei (default), fluorescence_nuclei_and_cells, brightfield_nuclei, "
               "and Opal Studio's IMC; see list_models.",
    ),
    "mesmer": MethodSpec(
        "mesmer",
        "Mesmer (DeepCell) nuclear or whole-cell segmentation (TensorFlow).",
        "the DeepCell model: a nuclear channel, then an optional membrane channel. Trained "
        "models (e.g. IMC): the nuclear channel only.",
        (
            Param("compartment", str, "nuclear", "'nuclear' or 'whole-cell' (DeepCell model).",
                  choices=("nuclear", "whole-cell")),
            Param("pixel_size", float, 1.0, "image resolution in µm per pixel.", min=0.001, max=1000.0),
            Param("api_key", str, MESMER_DEFAULT_TOKEN, "DeepCell access token for the DeepCell model.",
                  default_text="the GUI's token"),
            Param("radius", int, 2, "watershed: radius for local maxima.", min=1, max=100),
            Param("maxima_threshold", float, 0.1, "watershed: minimum peak height for a seed.",
                  min=0.0, max=1.0),
            Param("maxima_smooth", float, 0.0, "watershed: smoothing before finding peaks.", min=0.0, max=10.0),
            Param("interior_threshold", float, _mesmer(0.15, 0.2),
                  "watershed: pixels below this are background; higher gives smaller cells.",
                  min=0.0, max=1.0, default_text="0.2 (DeepCell model), 0.15 (trained models)"),
            Param("interior_smooth", float, _mesmer(1.0, 2.0), "watershed: smoothing of the interior map.",
                  min=0.0, max=10.0, default_text="2 (DeepCell model), 1 (trained models)"),
            Param("small_objects_threshold", int, 15, "watershed: remove objects smaller than this (px²).",
                  min=0, max=100000),
            Param("fill_holes_threshold", int, 15, "watershed: fill holes smaller than this (px²).",
                  min=0, max=100000),
            Param("exclude_border", bool, False, "watershed: remove objects touching the border."),
        ),
        models="Default (DeepCell) (default; needs internet once), and Opal Studio's IMC; see list_models.",
    ),
    "maskrcnn": MethodSpec(
        "maskrcnn",
        "Mask R-CNN with nucleAIzer's models (TensorFlow).",
        "one channel; 'Fluorescent cytoplasm': a cytoplasm channel, then an optional nuclear "
        "channel; 'Tissue nucleus H&E' / 'Tissue nucleus IHC': the brightfield RGB scan "
        "('General nucleus' takes either).",
        (
            Param("pixel_size", float, 1.0, "image resolution in µm per pixel.", min=0.001, max=1000.0),
            Param("diameter", float, lambda ctx: 40.0 if _is_cytoplasm(ctx) else 7.0,
                  "typical object diameter in µm.", min=0.1, max=10000.0,
                  default_text="7 (nuclei), 40 (Fluorescent cytoplasm)"),
            Param("smoothing", float, lambda ctx: 0.0 if ctx.get("rgb") else 1.0,
                  "Gaussian sigma (px) on channels before segmenting; noisy low-resolution "
                  "channels such as IMC need about 1.", min=0.0, max=20.0,
                  default_text="1 for channels, 0 for the RGB scan"),
            Param("confidence", float, 0.5, "minimum detection score.", min=0.5, max=0.99),
            Param("nms_threshold", float, 0.35, "how much detected boxes may overlap.", min=0.01, max=1.0),
            _FILL, _LARGEST,
        ),
        models="General nucleus (default), Tissue nucleus H&E, Tissue nucleus IHC, Fluorescent "
               "cytoplasm; see list_models.",
    ),
    "hoverfast": MethodSpec(
        "hoverfast",
        "HoverFast nuclei in H&E (and hematoxylin of IHC) scans, at 40x (PyTorch).",
        "the brightfield RGB scan.",
        (
            Param("pixel_size", float, 0.25, "image resolution in µm per pixel; the scan is "
                  "rescaled to HoverFast's 40x (about 0.25).", min=0.001, max=1000.0),
            Param("stain", str, "he", "'he', or 'ihc_dab' to segment the hematoxylin of an "
                  "IHC (DAB) scan.", choices=("he", "ihc_dab")),
            Param("min_area", float, 5.0, "drop nuclei smaller than this (µm²).", min=0.0, max=10000.0),
            _FILL, _LARGEST,
        ),
        models="Cross-tissue H&E (default); see list_models.",
    ),
}

#: The model each method uses when none is given (the GUI tab's first entry).
DEFAULT_MODELS = {"stardist": "2D_versatile_fluo", "cellpose": "nuclei", "omnipose": "bact_phase_omni",
                  "instanseg": "single_channel_nuclei", "mesmer": "Default (DeepCell)",
                  "maskrcnn": "General nucleus", "hoverfast": "Cross-tissue H&E", "watershed": None}


def describe_methods() -> str:
    return "\n".join(spec.describe() for spec in METHODS.values())



# ──────────────────────────────────────────────────────────────────────────────
# Running a segmentation: inputs, the worker process, placing the result
# (moved out of MainWindow._start_segmentation; the GUI and the server share it)
# ──────────────────────────────────────────────────────────────────────────────

#: The name each method's new mask takes.
METHOD_NAMES = {
    "stardist": "StarDist",
    "cellpose": "Cellpose",
    "omnipose": "Omnipose",
    "instanseg": "InstanSeg",
    "watershed": "Watershed",
    "mesmer": "Mesmer",
    "maskrcnn": "Mask R-CNN",
    "hoverfast": "HoverFast",
}


def brightfield_inputs(rgb: np.ndarray, stains, dtype) -> list:
    """The inputs a run gets from a brightfield RGB crop.

    With stains, each stain separated out of the RGB as optical density, scaled
    to 0..1 between its 1st and 99.8th percentiles. Without, the RGB itself,
    scaled by the image dtype's range.
    """
    inputs = []
    if stains:
        # A single-channel model gets the stain on its own. The
        # deconvolution returns optical density, so a stained
        # nucleus is already bright against dark background —
        # which is the polarity these models were trained on, and
        # why nothing is inverted here.
        from opal_studio.deconvolution import separate
        for stain in stains:
            od = separate(rgb, stain)
            p_lo, p_hi = np.percentile(od, (1, 99.8))
            data = np.clip((od - p_lo) / (p_hi - p_lo + 1e-6), 0, 1)
            inputs.append(data.astype(np.float32))
            print(f"[Segmentation] {stain} from RGB: "
                  f"OD {od.min():.4f}-{od.max():.4f}, "
                  f"scaled on p1={p_lo:.4f} p99.8={p_hi:.4f}")
    else:
        # An H&E model takes the RGB itself. Scaled by the dtype's
        # own range rather than per-crop percentiles, which would
        # stretch the stain balance differently for every crop and
        # make the result depend on where you were looking.
        rgbf = rgb.astype(np.float32)
        top = (float(np.iinfo(dtype).max)
               if np.issubdtype(dtype, np.integer)
               else max(float(rgbf.max()), 1e-6))
        inputs.append(np.clip(rgbf / top, 0.0, 1.0))
    return inputs


def keep_cells_in_regions(labels_crop, offset_y, offset_x, region_area):
    """Zero every cell whose centroid is outside the region polygons."""
    from opal_studio.cell_area import label_centroids
    if labels_crop.max() <= 0:
        return labels_crop
    ids, cy, cx = label_centroids(labels_crop)
    inside = region_area.contains(cy + offset_y, cx + offset_x)
    if inside.all():
        return labels_crop
    lut = np.zeros(int(labels_crop.max()) + 1, dtype=labels_crop.dtype)
    lut[ids[inside]] = ids[inside]
    return lut[labels_crop]


def place_result(out_labels, *, region_mode, full_shape=None, existing_labels=None,
                 box=(0, 0, 0, 0), region_area=None):
    """The label map a run leaves, from what the method returned for its window.

    region_mode "full": the result as is. "visible": the window was box =
    (top, bottom, left, right); cells cut by its edge are dropped, and the rest
    go into a new full-size map or, for an overwrite, replace the existing
    cells wholly inside the window. "selected_region" / "regions": the window
    was the box around the regions; cells whose centroid is outside every
    polygon (region_area) are dropped, and the rest go into a new full-size map
    or replace the existing cells whose centroid is inside. existing_labels is
    changed in place.
    """
    from opal_studio.cell_area import label_centroids
    top, bottom, left, right = box
    polygon_mode = region_mode in ("selected_region", "regions")

    if region_mode == "visible":
        v_top, v_bottom, v_left, v_right = top, bottom, left, right
        from skimage.segmentation import clear_border
        if out_labels.max() > 0:
            out_labels = clear_border(out_labels)

        if existing_labels is not None:
            # 1. remove cells in existing_labels that are inside the viewport but don't touch viewport bounds
            viewport_ext = existing_labels[v_top:v_bottom, v_left:v_right]
            if viewport_ext.shape[0] > 0 and viewport_ext.shape[1] > 0:
                top_b = viewport_ext[0, :]
                bot_b = viewport_ext[-1, :]
                left_b = viewport_ext[:, 0]
                right_b = viewport_ext[:, -1]
                border_ids = np.unique(np.concatenate([top_b, bot_b, left_b, right_b]))
                all_ids = np.unique(viewport_ext)
                ids_to_remove = np.setdiff1d(all_ids, border_ids)
                ids_to_remove = ids_to_remove[ids_to_remove > 0]
                if len(ids_to_remove) > 0:
                    mask_to_remove = np.isin(existing_labels, ids_to_remove)
                    existing_labels[mask_to_remove] = 0

            # 2. Add out_labels into existing_labels offsetting IDs
            if out_labels.max() > 0:
                max_id = existing_labels.max()
                mask_new = out_labels > 0
                existing_labels[v_top:v_bottom, v_left:v_right][mask_new] = out_labels[mask_new] + max_id
            final_labels = existing_labels
        else:
            # New mask, apply zeros outside
            full_labels = np.zeros(full_shape, dtype=out_labels.dtype)
            full_labels[v_top:v_bottom, v_left:v_right] = out_labels
            final_labels = full_labels

    elif polygon_mode:
        r_top, r_bottom, r_left, r_right = top, bottom, left, right
        # Keep only cells whose centroid is inside a region polygon
        out_labels = keep_cells_in_regions(out_labels, r_top, r_left, region_area)

        if existing_labels is not None and existing_labels.max() > 0:
            # Remove existing cells whose centroids are inside the regions
            ids, cy, cx = label_centroids(existing_labels)
            inside = region_area.contains(cy, cx)
            if inside.any():
                lut = np.arange(int(existing_labels.max()) + 1,
                                dtype=existing_labels.dtype)
                lut[ids[inside]] = 0
                existing_labels = lut[existing_labels]

        if existing_labels is not None:
            # Merge new detections into existing mask
            if out_labels.max() > 0:
                max_id = existing_labels.max()
                mask_new = out_labels > 0
                existing_labels[r_top:r_bottom, r_left:r_right][mask_new] = out_labels[mask_new] + max_id
            final_labels = existing_labels
        else:
            # New mask: place results at region bounding box, zeros elsewhere
            full_labels = np.zeros(full_shape, dtype=out_labels.dtype)
            if out_labels.max() > 0:
                full_labels[r_top:r_bottom, r_left:r_right] = out_labels
            final_labels = full_labels
    else:
        final_labels = out_labels
    return final_labels


def run_worker(worker_params: dict, input_channels_data: list, *, on_tile=None, on_result=None,
               on_start=None, on_finish=None, cancelled=lambda: False) -> None:
    """Run a deep-learning method in its own process (TensorFlow and PyTorch
    never share one) and deliver what it sends.

    on_tile(msg) for each tile preview; on_result(labels, name, is_cell) for
    each result; on_start(proc, stop_event) once it runs (to cancel it: set
    stop_event, or terminate proc); on_finish() when it is over. cancelled()
    tells a worker that was terminated on purpose from one that died.
    """
    import multiprocessing
    from opal_studio.segmentation_engine import run_segmentation_task_pipe

    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    stop_event = ctx.Event()

    proc = ctx.Process(target=run_segmentation_task_pipe, args=(child_conn, worker_params, input_channels_data, stop_event))
    proc.start()
    child_conn.close()
    if on_start is not None:
        on_start(proc, stop_event)

    try:
        while True:
            try:
                msg = parent_conn.recv()
            except EOFError:
                if not cancelled():
                    raise Exception("Worker process terminated unexpectedly.")
                break
            msg_type = msg.get("type")
            if msg_type == "tile_update":
                if on_tile is not None:
                    on_tile(msg)
            elif msg_type == "result":
                for out_labels, out_name, out_is_cell in msg.get("results", []):
                    if on_result is not None:
                        on_result(out_labels, out_name, out_is_cell)
                break
            elif msg_type == "cancelled":
                break
            elif msg_type == "error":
                raise Exception(f"Worker Error: {msg.get('error')}\n{msg.get('traceback')}")
    finally:
        proc.join(timeout=5)
        parent_conn.close()
        if on_finish is not None:
            on_finish()
