"""Images of a dataset for an agent to look at: channels at a stored pyramid
level, with the GUI's overlays (masks, positivity, cell types, regions) and
coordinates. Qt-free.

Pixels come from the pyramid level the image already has; nothing is
interpolated. When no level is small enough for the size asked for, the
coarsest level is block-averaged, and the result says so. A small crop is
enlarged by whole-pixel replication only. Masks are sampled nearest-neighbour;
outlines are traced at full resolution and drawn scaled.

Intensities, channel colours and overlay colours follow the GUI's viewer
(image_renderer): limits map a channel to 0..1, colours add up scaled by
brightness / number of channels, masks get a colour per label seeded by the
label, positive cells green and negative red, cell types their colour.
"""

from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from opal_studio.core.display import DISPLAY_PERCENTILES, DISPLAY_RANGE_MIN_PIXELS, _finite_values

#: Long side of a rendered image (or of the panel grid), in pixels.
DEFAULT_SIZE = 1024
MAX_SIZE = 1568
#: Largest whole-pixel enlargement of a small crop.
MAX_ENLARGE = 8
#: Objects smaller than this on screen (px across) get no outlines.
MIN_OUTLINE_PX = 3.0
#: Most panels in one image.
MAX_PANELS = 6

COLORS = {
    "red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255), "cyan": (0, 255, 255),
    "magenta": (255, 0, 255), "yellow": (255, 255, 0), "white": (255, 255, 255),
    "orange": (255, 165, 0), "grey": (128, 128, 128), "gray": (128, 128, 128),
}
POSITIVE = (0, 255, 0)      # as the GUI
NEGATIVE = (255, 0, 0)
UNCLASSIFIED = (128, 128, 128)   # positivity not called (outside the area it was run on)


def parse_color(value) -> tuple[int, int, int]:
    if isinstance(value, (tuple, list)) and len(value) >= 3:
        return tuple(int(v) for v in value[:3])
    v = str(value).strip().lower()
    if v in COLORS:
        return COLORS[v]
    if v.startswith("#") and len(v) == 7:
        return tuple(int(v[i:i + 2], 16) for i in (1, 3, 5))
    raise ValueError(f"unknown colour {value!r}: use a name ({', '.join(COLORS)}) or #rrggbb")


def label_color(label_id: int) -> tuple[float, float, float]:
    """The GUI's colour for one label of a mask (seeded by the label)."""
    rng = random.Random()
    rng.seed(int(label_id))
    return rng.random(), rng.random(), rng.random()


# ──────────────────────────────────────────────────────────────────────────────
# Which pixels: the view
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class View:
    """What one render covers and at which scale.

    Coordinates are the dataset's full-resolution pixels. The image comes from
    pyramid *level* (one of its pixels spans *downsample* full-resolution
    pixels), block-averaged by *block* when no level was small enough, then
    enlarged *enlarge* times.
    """
    x0: float
    y0: float
    x1: float
    y1: float
    level: int
    downsample: float
    lx0: int
    ly0: int
    lx1: int
    ly1: int
    block: int = 1
    enlarge: int = 1
    notes: list = field(default_factory=list)

    @property
    def scale(self) -> float:
        """Output pixels per full-resolution pixel."""
        return self.enlarge / (self.downsample * self.block)

    @property
    def grid_shape(self) -> tuple[int, int]:
        """(h, w) after block averaging, before enlarging."""
        return (math.ceil((self.ly1 - self.ly0) / self.block), math.ceil((self.lx1 - self.lx0) / self.block))

    @property
    def out_shape(self) -> tuple[int, int]:
        h, w = self.grid_shape
        return h * self.enlarge, w * self.enlarge


def _levels(source) -> int:
    return int(getattr(source, "n_levels", 1) or 1)


def _downsample(source, level: int) -> float:
    fn = getattr(source, "level_downsample", None)
    return float(fn(level)) if fn else 1.0


def _level_shape(source, level: int) -> tuple[int, int]:
    fn = getattr(source, "level_shape", None)
    return tuple(fn(level)) if fn else (source.height, source.width)


def plan_view(ds, window=None, size: int = DEFAULT_SIZE, level: Optional[int] = None) -> View:
    """The view of *window* ((x, y, width, height) in dataset pixels; None for
    the whole dataset) that fits *size* pixels on its long side."""
    size = int(max(64, min(MAX_SIZE, size)))
    if window is None:
        x, y, w, h = 0, 0, ds.width, ds.height
    else:
        x, y, w, h = (float(v) for v in window)
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(ds.width), x + w), min(float(ds.height), y + h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"the area is outside the {ds.width} x {ds.height} px dataset")
    # In source (full-image) coordinates.
    sx0, sy0, sx1, sy1 = ds.x0 + x0, ds.y0 + y0, ds.x0 + x1, ds.y0 + y1

    def at(lv):
        d = _downsample(ds.source, lv)
        lh, lw = _level_shape(ds.source, lv)
        lx0, ly0 = int(math.floor(sx0 / d)), int(math.floor(sy0 / d))
        lx1, ly1 = min(lw, int(math.ceil(sx1 / d))), min(lh, int(math.ceil(sy1 / d)))
        return d, max(lx0, 0), max(ly0, 0), max(lx1, lx0 + 1), max(ly1, ly0 + 1)

    n = _levels(ds.source)
    if level is not None:
        if not 0 <= level < n:
            raise ValueError(f"level {level} does not exist: the image has {n} level(s), 0..{n - 1}")
        candidates = [level]
    else:
        candidates = list(range(n))
    chosen = None
    for lv in candidates:
        d, lx0, ly0, lx1, ly1 = at(lv)
        if max(lx1 - lx0, ly1 - ly0) <= size:
            chosen = lv
            break
    notes = []
    if chosen is None:
        chosen = candidates[-1]
        d, lx0, ly0, lx1, ly1 = at(chosen)
        block = math.ceil(max(lx1 - lx0, ly1 - ly0) / size)
        why = (f"level {chosen} is too large" if level is not None else
               "the image has no pyramid level small enough" if n > 1 else "the image has no pyramid")
        notes.append(f"RESAMPLED: {why} for {size} px, so level {chosen} pixels were averaged "
                     f"in {block} x {block} blocks (an overview: not for judging single cells)")
    else:
        d, lx0, ly0, lx1, ly1 = at(chosen)
        block = 1
    view = View(x0=lx0 * d - ds.x0, y0=ly0 * d - ds.y0, x1=lx1 * d - ds.x0, y1=ly1 * d - ds.y0,
                level=chosen, downsample=d, lx0=lx0, ly0=ly0, lx1=lx1, ly1=ly1, block=block, notes=notes)
    if block == 1:
        long_side = max(view.grid_shape)
        view.enlarge = int(max(1, min(MAX_ENLARGE, size // max(long_side, 1))))
    return view


# ──────────────────────────────────────────────────────────────────────────────
# Reading pixels for a view
# ──────────────────────────────────────────────────────────────────────────────

def _block_mean(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return a
    h, w = a.shape[:2]
    H, W = math.ceil(h / k) * k, math.ceil(w / k) * k
    pad = np.full((H, W) + a.shape[2:], np.nan, dtype=np.float32)
    pad[:h, :w] = a
    pad = pad.reshape(H // k, k, W // k, k, *a.shape[2:])
    import warnings
    with warnings.catch_warnings():                # all-NaN edge blocks: mean of empty slice
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.nanmean(pad, axis=3), axis=1).astype(np.float32)


def _grid_coords(view: View, ds):
    """The dataset row / column (full resolution) each grid pixel shows.

    As the GUI's viewer samples a mask for a pyramid level (image_renderer's
    _fast_resize): evenly spaced over the full-resolution span the view covers.
    """
    gh, gw = view.grid_shape
    d = view.downsample
    by0, by1 = int(view.ly0 * d), int(view.ly1 * d)
    bx0, bx1 = int(view.lx0 * d), int(view.lx1 * d)
    rows = by0 + np.linspace(0, max(by1 - by0, 1) - 1, gh).astype(np.int32).astype(np.int64)
    cols = bx0 + np.linspace(0, max(bx1 - bx0, 1) - 1, gw).astype(np.int32).astype(np.int64)
    return rows - ds.y0, cols - ds.x0


def sample_nearest(view: View, ds, array: np.ndarray, fill=0) -> np.ndarray:
    """A dataset-sized array (mask, derived channel) at the view's grid,
    nearest-neighbour."""
    rows, cols = _grid_coords(view, ds)
    a = np.asarray(array)
    vr = (rows >= 0) & (rows < a.shape[0])
    vc = (cols >= 0) & (cols < a.shape[1])
    out = np.full((rows.size, cols.size) + a.shape[2:], fill, dtype=a.dtype)
    out[np.ix_(vr, vc)] = a[np.ix_(rows[vr], cols[vc])]
    return out


def read_layer(view: View, ds, layer) -> tuple[np.ndarray, Optional[str]]:
    """An image layer at the view's grid, float32; with a note when it had to
    be sampled from full resolution (a derived channel has no pyramid)."""
    if layer.kind == "derived":
        note = None
        if view.level > 0 or view.block > 1:
            note = f"{layer.name} has no pyramid: sampled from full resolution (nearest)"
        return sample_nearest(view, ds, layer.data).astype(np.float32), note
    if layer.kind != "channel" or layer.channel is None:
        raise ValueError(f"{layer.name} is not an image channel")
    ys, xs = slice(view.ly0, view.ly1), slice(view.lx0, view.lx1)
    if layer.channel < 0:                                      # stain of a brightfield scan
        from opal_studio.deconvolution import separate
        rgb = np.asarray(ds.source.read_rgb(ys, xs, view.level)
                         if view.level else ds.source.read_rgb(ys, xs))
        raw = separate(rgb, layer.display.get("deconvolution", "hematoxylin"))
    elif view.level:
        raw = ds.source.read(layer.channel, ys, xs, view.level)
    else:
        raw = ds.source.read(layer.channel, ys, xs)
    return _block_mean(np.asarray(raw).astype(np.float32), view.block), None


def read_rgb(view: View, ds) -> np.ndarray:
    ys, xs = slice(view.ly0, view.ly1), slice(view.lx0, view.lx1)
    rgb = np.asarray(ds.source.read_rgb(ys, xs, view.level) if view.level else ds.source.read_rgb(ys, xs))
    if view.block > 1:
        rgb = _block_mean(rgb.astype(np.float32), view.block)
    return rgb


# ──────────────────────────────────────────────────────────────────────────────
# Limits
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ImageStats:
    """A channel's values over the whole image, from the level the GUI uses
    for its limits (the smallest with DISPLAY_RANGE_MIN_PIXELS)."""
    minimum: float
    maximum: float
    sample: np.ndarray          # sorted values, subsampled
    level: int

    def percentile(self, p: float) -> float:
        if self.sample.size == 0:
            return 0.0
        return float(np.percentile(self.sample, p))


def image_stats(ds, layer) -> ImageStats:
    """Whole-image values of an image layer (cached on the dataset)."""
    cache = ds.__dict__.setdefault("_render_stats", {})
    key = (layer.kind, layer.channel, id(layer.data) if layer.kind == "derived" else None)
    if key in cache:
        return cache[key]
    if layer.kind == "derived":
        data, lv = np.asarray(layer.data), 0
    else:
        n = _levels(ds.source)
        lv = 0
        for candidate in reversed(range(n)):
            h, w = _level_shape(ds.source, candidate)
            if h * w >= DISPLAY_RANGE_MIN_PIXELS:
                lv = candidate
                break
        h, w = _level_shape(ds.source, lv)
        if layer.channel is not None and layer.channel < 0:
            from opal_studio.deconvolution import separate
            rgb = ds.source.read_rgb(slice(0, h), slice(0, w), lv) if lv else ds.source.read_rgb(slice(0, h), slice(0, w))
            data = separate(np.asarray(rgb), layer.display.get("deconvolution", "hematoxylin"))
        elif lv:
            data = ds.source.read(layer.channel, slice(0, h), slice(0, w), lv)
        else:
            data = ds.source.read(layer.channel, slice(0, h), slice(0, w))
    values = _finite_values(np.asarray(data))
    if values.size == 0:
        stats = ImageStats(0.0, 0.0, np.zeros(0, np.float32), lv)
    else:
        sample = values
        if sample.size > 4 * DISPLAY_RANGE_MIN_PIXELS:
            sample = sample[:: int(math.ceil(sample.size / (4 * DISPLAY_RANGE_MIN_PIXELS)))]
        stats = ImageStats(float(values.min()), float(values.max()),
                           np.sort(sample.astype(np.float32)), lv)
    cache[key] = stats
    return stats


def _parse_limit(value) -> tuple[str, float]:
    """('p', percent) or ('v', value) from '99%', 99.0 or '12.5'."""
    if isinstance(value, str) and value.strip().endswith("%"):
        p = float(value.strip()[:-1])
        if not 0 <= p <= 100:
            raise ValueError(f"percentile {value!r} is outside 0..100%")
        return "p", p
    return "v", float(value)


def resolve_limits(spec, image: ImageStats, crop_values: np.ndarray, basis: str, saved=None):
    """(low, high, how) in intensity units.

    spec None: the project's saved limits if any, else the GUI's default
    percentiles over the whole image. Otherwise [low, high], each a value or a
    percentile ('95%') of the whole image (basis 'image') or of the crop.
    """
    if spec is None:
        if saved is not None:
            return saved[0], saved[1], "the project's display limits"
        spec, basis_used = [f"{DISPLAY_PERCENTILES[0]:g}%", f"{DISPLAY_PERCENTILES[1]:g}%"], "image"
    else:
        basis_used = basis
    if len(spec) != 2:
        raise ValueError("limits are [low, high], e.g. ['1%', '99.5%'] or [0, 40]")
    crop_sorted = np.sort(_finite_values(crop_values)) if basis_used == "crop" else None

    def pct(p):
        if basis_used == "crop":
            return float(np.percentile(crop_sorted, p)) if crop_sorted.size else 0.0
        return image.percentile(p)

    out, how = [], []
    for v in spec:
        kind, x = _parse_limit(v)
        if kind == "p":
            out.append(pct(x))
            how.append(f"{x:g}%")
        else:
            out.append(x)
            how.append(f"{x:g}")
    low, high = out
    note = ""
    if high <= low:
        # As the GUI: a mostly-empty channel takes the upper percentile from the
        # pixels above the lower one, so its few signal pixels still show.
        kind, x = _parse_limit(spec[1])
        pool = crop_sorted if basis_used == "crop" else image.sample
        above = pool[pool > low] if pool is not None and pool.size else np.zeros(0)
        if kind == "p" and above.size:
            high = float(np.percentile(above, x))
            note = " (upper limit from the pixels above the lower one: the channel is mostly empty)"
        if high <= low:
            high = low + 1e-6
    basis_txt = "whole image" if basis_used == "image" else "this crop"
    has_pct = any(_parse_limit(v)[0] == "p" for v in spec)
    return low, high, f"[{', '.join(how)}]" + (f" of {basis_txt}" if has_pct else "") + note


def saved_limits(layer) -> Optional[tuple[float, float]]:
    """A project layer's display limits in intensity units, if it has them."""
    d = layer.display or {}
    if d.get("range_basis") == "full" and "data_min" in d and "data_max" in d:
        lo, hi = float(d["data_min"]), float(d["data_max"])
        span = hi - lo
        return lo + float(d.get("range_min", 0.0)) * span, lo + float(d.get("range_max", 1.0)) * span
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Compositing (the GUI's formulas)
# ──────────────────────────────────────────────────────────────────────────────

def normalise(raw: np.ndarray, low: float, high: float) -> np.ndarray:
    """0..1 coverage of a channel between its limits (the GUI's alpha)."""
    if high > low:
        return np.clip((raw - low) / (high - low), 0.0, 1.0).astype(np.float32)
    return (raw >= high).astype(np.float32)


def keep_hue(canvas: np.ndarray) -> np.ndarray:
    """Bring pixels brighter than full back into range without changing their
    colour: the whole pixel is scaled by its largest component, in place.

    Clipping R, G and B separately would shift the colour of a saturated pixel
    (a dark blue with a little red turns pink as blue stops growing and red
    does not), so a channel would no longer look like its own colour.
    """
    peak = canvas.max(axis=-1, keepdims=True)
    np.divide(canvas, peak, out=canvas, where=peak > 1.0)
    return canvas


def composite(channels: list, brightness: float = 1.0) -> np.ndarray:
    """Additive colour composite, float (h, w, 3) in 0..1.

    channels: [(coverage 0..1, (r, g, b) 0..255, opacity)]; as the GUI, the sum
    is scaled by brightness / number of channels, and pixels past full keep
    their colour (keep_hue).
    """
    h, w = channels[0][0].shape
    canvas = np.zeros((h, w, 3), dtype=np.float32)
    for cov, rgb, opacity in channels:
        col = np.array([c / 255.0 for c in rgb[:3]], dtype=np.float32) * opacity
        for i in range(3):
            if col[i]:
                canvas[..., i] += cov * col[i]
    return keep_hue(canvas * (brightness / len(channels)))


def fill_mask(canvas: np.ndarray, labels: np.ndarray, alpha: float) -> None:
    """A mask's labels in their GUI colours, blended onto canvas in place."""
    active = labels > 0
    if not active.any():
        return
    ids = np.unique(labels[active])
    lut = np.zeros((int(ids.max()) + 1, 3), dtype=np.float32)
    for lid in ids:
        lut[lid] = label_color(lid)
    canvas[active] = (1.0 - alpha) * canvas[active] + alpha * lut[labels[active]]


def fill_positivity(canvas: np.ndarray, labels: np.ndarray, pos_lut, alpha: float) -> None:
    """Positive cells green, negative red (the GUI's cell-mask fill)."""
    if pos_lut is not None:
        lut = np.asarray(pos_lut)
        safe = np.where(labels < lut.size, labels, 0)
        states = lut[safe]
    else:
        states = labels
    for state, rgb in ((1, NEGATIVE), (2, POSITIVE)):
        m = states == state
        if m.any():
            canvas[m] = (1.0 - alpha) * canvas[m] + alpha * np.array([c / 255.0 for c in rgb], np.float32)


def fill_type(canvas: np.ndarray, mask: np.ndarray, rgb, alpha: float) -> None:
    m = mask > 0
    if m.any():
        canvas[m] = (1.0 - alpha) * canvas[m] + alpha * np.array([c / 255.0 for c in rgb[:3]], np.float32)


_FILL_ORDER = {"mask": 2, "positivity": 3, "type": 4}     # the GUI's _composite_order


def apply_fills(canvas: np.ndarray, view: "View", ds, layers, alpha: float) -> None:
    """Filled overlays, as the GUI paints them: from each layer's stored map
    (nearest-neighbour at the view), masks first, then cell masks, then types."""
    for layer in sorted(layers, key=lambda l: _FILL_ORDER[l.kind]):
        grid = sample_nearest(view, ds, np.asarray(layer.data)).astype(np.int32)
        if layer.kind == "mask":
            fill_mask(canvas, grid, alpha)
        elif layer.kind == "positivity":
            fill_positivity(canvas, grid, layer.pos_lut, alpha)
        else:
            fill_type(canvas, grid, layer.color or (255, 255, 255), alpha)


def to_uint8(canvas: np.ndarray) -> np.ndarray:
    """As the GUI: clip to 0..1, then truncate to 0..255."""
    return (np.clip(canvas, 0.0, 1.0) * 255).astype(np.uint8)


def enlarge(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return a
    return np.repeat(np.repeat(a, k, axis=0), k, axis=1)


# ──────────────────────────────────────────────────────────────────────────────
# Overlays: outlines
# ──────────────────────────────────────────────────────────────────────────────

def _window_labels(view: View, ds, labels: np.ndarray):
    """(labels cut to the view at full resolution, its dataset offset (x, y))."""
    x0, y0 = max(0, int(math.floor(view.x0))), max(0, int(math.floor(view.y0)))
    x1, y1 = min(labels.shape[1], int(math.ceil(view.x1))), min(labels.shape[0], int(math.ceil(view.y1)))
    return np.asarray(labels)[y0:y1, x0:x1], (x0, y0)


def to_out(view: View, ds, x, y):
    """Dataset coordinates (continuous) to output pixel coordinates."""
    ox = ((np.asarray(x, dtype=np.float64) + ds.x0) / view.downsample - view.lx0) / view.block * view.enlarge
    oy = ((np.asarray(y, dtype=np.float64) + ds.y0) / view.downsample - view.ly0) / view.block * view.enlarge
    return ox, oy


def object_size_px(view: View, labels_window: np.ndarray) -> float:
    """Median object diameter on screen, in output pixels."""
    ids, counts = np.unique(labels_window[labels_window > 0], return_counts=True)
    if not ids.size:
        return float("inf")
    return math.sqrt(float(np.median(counts))) * view.scale


def outline_paths(view: View, ds, labels: np.ndarray):
    """[(label, [(x, y) output points, ...]), ...] for the objects in view,
    traced at full resolution."""
    from opal_studio.core.io_formats import label_contours
    win, (wx, wy) = _window_labels(view, ds, labels)
    out = []
    for lid, entry in label_contours(win.astype(np.int32, copy=False)).items():
        for ring in entry["polygons"]:
            r = np.asarray(ring, dtype=np.float64)      # pixel corners: along the pixel edges
            ox, oy = to_out(view, ds, r[:, 0] + wx, r[:, 1] + wy)
            out.append((lid, list(zip(ox.tolist(), oy.tolist()))))
    return out, win


# ──────────────────────────────────────────────────────────────────────────────
# Drawing (Pillow)
# ──────────────────────────────────────────────────────────────────────────────

def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                       # Pillow < 10.1
        return ImageFont.load_default()


def _nice_step(span: float, target: int = 6) -> float:
    raw = span / max(target, 1)
    if raw <= 0:
        return 1.0
    p = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * p:
            return m * p
    return 10 * p


def _fmt(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 or float(v).is_integer() else f"{v:.3g}"


MARGIN_LEFT, MARGIN_RIGHT, MARGIN_TOP, MARGIN_BOTTOM, TITLE_H = 56, 22, 18, 30, 18


def draw_panel(panel_rgb: np.ndarray, view: View, ds, title: str, outlines=(), regions=(),
               scale_bar_um: Optional[float] = None, legend=()):
    """A panel: the image with outlines drawn on it, coordinate ticks (dataset
    pixels) on the top and left, a title, a scale bar and a legend."""
    from PIL import Image, ImageDraw
    h, w = panel_rgb.shape[:2]
    legend_h = 16 if legend else 0
    W = MARGIN_LEFT + w + MARGIN_RIGHT
    H = TITLE_H + MARGIN_TOP + h + MARGIN_BOTTOM + legend_h
    img = Image.new("RGB", (W, H), (24, 24, 24))
    img.paste(Image.fromarray(np.ascontiguousarray(panel_rgb)), (MARGIN_LEFT, TITLE_H + MARGIN_TOP))
    dr = ImageDraw.Draw(img)
    f, fs = _font(12), _font(11)
    ox, oy = MARGIN_LEFT, TITLE_H + MARGIN_TOP

    # Outlines and regions, clipped to the image area by drawing on a layer.
    if outlines or regions:
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        for pts, rgb, width, opacity in outlines:
            if len(pts) >= 2:
                ld.line(pts, fill=tuple(rgb) + (int(255 * opacity),), width=width)
        for pts, rgb in regions:
            if len(pts) >= 2:
                ld.line(pts, fill=tuple(rgb) + (255,), width=2)
        img.paste(layer, (ox, oy), layer)

    dr.text((4, 2), title, fill=(235, 235, 235), font=f)
    # Ticks in dataset pixel coordinates.
    tick = _nice_step(view.x1 - view.x0)
    v = math.ceil(view.x0 / tick) * tick
    while v <= view.x1 + 1e-9:
        px = to_out(view, ds, v, 0)[0]
        if 0 <= px <= w:
            dr.line([(ox + px, oy - 4), (ox + px, oy - 1)], fill=(200, 200, 200))
            t = _fmt(v)
            tw = dr.textlength(t, font=fs)
            dr.text((ox + px - tw / 2, oy - 16), t, fill=(200, 200, 200), font=fs)
        v += tick
    tick = _nice_step(view.y1 - view.y0)
    v = math.ceil(view.y0 / tick) * tick
    while v <= view.y1 + 1e-9:
        py = to_out(view, ds, 0, v)[1]
        if 0 <= py <= h:
            dr.line([(ox - 4, oy + py), (ox - 1, oy + py)], fill=(200, 200, 200))
            t = _fmt(v)
            tw = dr.textlength(t, font=fs)
            dr.text((ox - 6 - tw, oy + py - 6), t, fill=(200, 200, 200), font=fs)
        v += tick
    dr.text((2, oy + h + 2), "px", fill=(150, 150, 150), font=fs)
    # Scale bar.
    if scale_bar_um and ds.pixel_size:
        bar_px = scale_bar_um / ds.pixel_size * view.scale
        bx, by = ox + w - bar_px - 4, oy + h + 10
        dr.rectangle([bx, by, bx + bar_px, by + 3], fill=(255, 255, 255))
        t = f"{scale_bar_um:g} um"
        dr.text((bx - dr.textlength(t, font=fs) - 6, by - 5), t, fill=(235, 235, 235), font=fs)
    # Legend.
    if legend:
        x, y = ox, oy + h + MARGIN_BOTTOM - 2
        for name, rgb in legend:
            dr.rectangle([x, y + 2, x + 10, y + 12], fill=tuple(rgb))
            dr.text((x + 14, y), name, fill=(220, 220, 220), font=fs)
            x += 22 + dr.textlength(name, font=fs)
            if x > W - 40:
                break
    return img


def scale_bar_length(view: View, ds, panel_w: int) -> Optional[float]:
    if not ds.pixel_size:
        return None
    um_across = panel_w / view.scale * ds.pixel_size
    return _nice_step(um_across, target=5)


def to_png(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def tile(panels: list, columns: int):
    """Panels in a grid (all the same size)."""
    from PIL import Image
    pw, ph = max(p.width for p in panels), max(p.height for p in panels)
    rows = math.ceil(len(panels) / columns)
    out = Image.new("RGB", (pw * min(columns, len(panels)), ph * rows), (24, 24, 24))
    for i, p in enumerate(panels):
        out.paste(p, ((i % columns) * pw, (i // columns) * ph))
    return out


# ──────────────────────────────────────────────────────────────────────────────
# One render
# ──────────────────────────────────────────────────────────────────────────────

def _stats_line(a: np.ndarray) -> dict:
    v = _finite_values(a)
    if not v.size:
        return dict(min=0.0, p1=0.0, p50=0.0, p99=0.0, max=0.0, mean=0.0)
    p1, p50, p99 = np.percentile(v, [1, 50, 99])
    return dict(min=float(v.min()), p1=float(p1), p50=float(p50), p99=float(p99),
                max=float(v.max()), mean=float(v.mean()))


def _g(v: float) -> str:
    return f"{v:.4g}"


def _rgb_to_float(im: np.ndarray) -> np.ndarray:
    """A brightfield tile as 0..1 floats, as the GUI converts it for display."""
    if im.dtype == np.uint8:
        return im[..., :3].astype(np.float32) / 255.0
    if np.issubdtype(im.dtype, np.floating):
        return np.clip(im[..., :3], 0, 1).astype(np.float32) if im.max() <= 1.0 else \
            np.clip(im[..., :3] / 255.0, 0, 1).astype(np.float32)
    return im[..., :3].astype(np.float32) / float(np.iinfo(im.dtype).max)


def render_image(ds, *, channels=(), rgb: bool = False, mode: str = "panels", overlays=(),
                 style: str = "outline", fill_alpha: float = 0.4, limits=None, basis: str = "image",
                 colors=None, window=None, size: int = DEFAULT_SIZE, level: Optional[int] = None,
                 brightness: float = 1.0):
    """(PNG bytes, text) of a view of *ds*.

    channels: image layers. mode 'panels' draws each in grey in its own panel
    (same view, own limits); 'composite' adds them in colour, as the GUI.
    rgb: the brightfield scan itself as the image. overlays: mask, positivity,
    type and region layers. limits: {channel name or 'default': [low, high]}
    with values or percentiles ('95%') of the whole image (basis 'image') or of
    the crop (basis 'crop'). window: (x, y, width, height) in dataset pixels.
    """
    channels, overlays = list(channels), list(overlays)
    if not channels and not rgb:
        raise ValueError("give channels to show (or rgb for a brightfield scan)")
    if rgb and channels:
        raise ValueError("show either the brightfield RGB or channels, not both")
    if rgb and not getattr(ds.source, "is_rgb", False):
        raise ValueError("this image is not a brightfield RGB scan")
    if mode not in ("panels", "composite"):
        raise ValueError("mode is 'panels' or 'composite'")
    if basis not in ("image", "crop"):
        raise ValueError("basis is 'image' or 'crop'")
    if style not in ("outline", "fill"):
        raise ValueError("style is 'outline' or 'fill'")
    if mode == "panels" and len(channels) > MAX_PANELS:
        raise ValueError(f"at most {MAX_PANELS} panels per image; split the channels over several calls")
    limits = dict(limits or {})
    unknown = set(limits) - {"default"} - {l.name for l in channels}
    if unknown:
        raise ValueError(f"limits for channels not shown: {', '.join(sorted(unknown))}")
    colors = dict(colors or {})

    n_panels = 1 if (rgb or mode == "composite") else len(channels)
    columns = 1 if n_panels == 1 else (2 if n_panels <= 4 else 3)
    panel_size = max(128, int(min(MAX_SIZE, size)) // columns - (MARGIN_LEFT + MARGIN_RIGHT))
    view = plan_view(ds, window, panel_size, level)
    notes = list(view.notes)
    lines = []
    legend = []

    # ── Images ──────────────────────────────────────────────────────────────
    base_panels = []                                  # [(title, float canvas)]
    if rgb:
        base_panels.append(("brightfield RGB", _rgb_to_float(np.asarray(read_rgb(view, ds)))))
        lines.append("Image: the brightfield scan as stored (RGB).")
    else:
        from opal_studio.core.channels import generate_spaced_colors
        names = getattr(ds.source, "channel_names", None) or ["x"]
        palette = generate_spaced_colors(max(1, len(names)))
        covs = []
        for layer in channels:
            raw, note = read_layer(view, ds, layer)
            if note:
                notes.append(note)
            stats = image_stats(ds, layer)
            spec = limits.get(layer.name, limits.get("default"))
            low, high, how = resolve_limits(spec, stats, raw, basis,
                                            saved=saved_limits(layer) if spec is None else None)
            cov = normalise(raw, low, high)
            crop = _stats_line(raw)
            sat = float((raw >= high).mean() * 100) if raw.size else 0.0
            lines.append(
                f"{layer.name}: limits {_g(low)} to {_g(high)} {how}. "
                f"Crop: min {_g(crop['min'])}, median {_g(crop['p50'])}, 99th pct {_g(crop['p99'])}, "
                f"max {_g(crop['max'])}, mean {_g(crop['mean'])}; {sat:.1f}% of pixels at or above the "
                f"upper limit. Whole image (level {stats.level}): min {_g(stats.minimum)}, median "
                f"{_g(stats.percentile(50))}, 99th pct {_g(stats.percentile(99))}, max {_g(stats.maximum)}.")
            if crop["p99"] <= low + 0.05 * (high - low):
                lines.append(f"  -> {layer.name} looks empty here: 99% of the crop is within 5% of "
                             "the lower limit.")
            if layer.name in colors:
                rgbc = parse_color(colors[layer.name])
            elif layer.color is not None:
                rgbc = tuple(int(c) for c in layer.color[:3])
            elif layer.kind == "channel" and layer.channel is not None and layer.channel >= 0:
                rgbc = tuple(int(c) for c in palette[layer.channel % len(palette)])
            else:
                rgbc = (255, 255, 255)
            covs.append((layer, cov, rgbc))
        if mode == "composite":
            canvas = composite([(c, col, 1.0) for _, c, col in covs], brightness)
            base_panels.append(("composite: " + ", ".join(l.name for l, _, _ in covs), canvas))
            legend += [(l.name, col) for l, _, col in covs]
            lines.append("Composite as the GUI: colours add, scaled by brightness "
                         f"{brightness:g} / {len(covs)} channel(s).")
        else:
            for layer, cov, _ in covs:
                base_panels.append((layer.name, composite([(cov, (255, 255, 255), 1.0)], brightness)))

    # ── Overlays ────────────────────────────────────────────────────────────
    outline_draws, region_draws, fills = [], [], []
    width = 1 if view.scale < 2.5 else 2
    for layer in overlays:
        if layer.kind == "region":
            rgbc = tuple(int(c) for c in (layer.color or (255, 255, 0))[:3])
            for rings in (layer.rings or {}).values():
                for r in rings:
                    r = np.asarray(r, dtype=np.float64)
                    if len(r):
                        ox, oy = to_out(view, ds, r[:, 0], r[:, 1])
                        pts = list(zip(ox.tolist(), oy.tolist()))
                        region_draws.append((pts + pts[:1], rgbc))
            legend.append((layer.name, rgbc))
            lines.append(f"Overlay {layer.name}: region outline.")
            continue
        if layer.kind not in ("mask", "positivity", "type") or layer.data is None:
            raise ValueError(f"{layer.name} cannot be overlaid (masks, positivity, cell types, regions)")
        labels = (np.asarray(layer.data) > 0).astype(np.int32) if layer.kind == "type" else layer.labels()
        win, _ = _window_labels(view, ds, labels)
        in_view = np.unique(win[win > 0])
        use_fill = style == "fill"
        if not use_fill and layer.kind != "type":
            size_px = object_size_px(view, win)
            if size_px < MIN_OUTLINE_PX:
                use_fill = True
                notes.append(f"{layer.name}: objects are about {size_px:.1f} px across at this scale, "
                             "too small to outline; filled instead")
        if layer.kind == "type":
            desc = f"Overlay {layer.name} (cell type)"
        else:
            desc = f"Overlay {layer.name} ({layer.kind}): {in_view.size:,} object(s) in view"
        if layer.kind == "positivity" and layer.pos_lut is not None:
            lut = np.asarray(layer.pos_lut)
            states = lut[in_view[in_view < lut.size]]
            desc += (f"; {int((states == 2).sum()):,} positive (green), {int((states == 1).sum()):,} "
                     f"negative (red), {int((states == 0).sum()):,} unclassified")
            legend += [(f"{layer.name}+", POSITIVE), (f"{layer.name}-", NEGATIVE)]
            if (states == 0).any():
                legend.append(("unclassified", UNCLASSIFIED))
        elif layer.kind == "type":
            legend.append((layer.name, tuple(int(c) for c in (layer.color or (255, 255, 255))[:3])))
        lines.append(desc + (", filled." if use_fill else ", outlined."))
        if use_fill:
            fills.append(layer)
            continue
        paths, _ = outline_paths(view, ds, labels)
        lut = np.asarray(layer.pos_lut) if layer.pos_lut is not None else None
        for lid, pts in paths:
            if layer.kind == "mask":
                rgbc = tuple(int(c * 255) for c in label_color(lid))
            elif layer.kind == "positivity":
                state = lut[lid] if lut is not None and lid < lut.size else 0
                rgbc = POSITIVE if state == 2 else NEGATIVE if state == 1 else UNCLASSIFIED
            else:
                rgbc = tuple(int(c) for c in (layer.color or (255, 255, 255))[:3])
            # A mask's many per-label colours would hide faint signal: half see-through.
            outline_draws.append((pts, rgbc, width, 0.55 if layer.kind == "mask" else 1.0))

    for _, canvas in base_panels:
        apply_fills(canvas, view, ds, fills, fill_alpha)

    # ── Assemble ────────────────────────────────────────────────────────────
    panels = []
    for title, canvas in base_panels:
        im = enlarge(to_uint8(canvas), view.enlarge)
        bar = scale_bar_length(view, ds, im.shape[1])
        panels.append(draw_panel(im, view, ds, title, outline_draws, region_draws, bar, legend))
    out = panels[0] if len(panels) == 1 else tile(panels, columns)

    n = _levels(ds.source)
    area = f"Area x {_g(view.x0)} to {_g(view.x1)}, y {_g(view.y0)} to {_g(view.y1)} (dataset px"
    if ds.pixel_size:
        area += (f"; {_g((view.x1 - view.x0) * ds.pixel_size)} x "
                 f"{_g((view.y1 - view.y0) * ds.pixel_size)} um")
    head = (area + "). "
            + f"Pyramid level {view.level} of {n} (1 px = {_g(view.downsample)} full-res px)"
            + (f", block-averaged {view.block} x {view.block}" if view.block > 1 else "")
            + (f", enlarged {view.enlarge}x by pixel replication" if view.enlarge > 1 else "")
            + f"; {out.width} x {out.height} px image"
            + (f", {len(panels)} panels" if len(panels) > 1 else "")
            + ". Ticks are dataset pixel coordinates.")
    text = "\n".join([head] + [f"NOTE: {x}" for x in notes] + lines)
    return to_png(out), text
