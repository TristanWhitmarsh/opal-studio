"""HoverFast nucleus segmentation of brightfield H&E (or IHC) scans.

HoverFast (Liakopoulos, Massonnet et al., JOSS 2024; https://github.com/choosehappy/HoverFast,
BSD-3-Clause) is a small U-Net trained by knowledge distillation from HoVer-Net. It
predicts which pixels are nucleus, and HoVer-Net's horizontal and vertical distance
maps, from which a watershed separates touching nuclei. It segments; it does not
classify nuclei.

What is HoverFast's here: the network (opal_studio.hoverfast, vendored), its
cross-tissue weights (downloaded from HoverFast's repository), the input scaling
(RGB / 255), the stain handling of its IHC mode and the post-processing
(pre_watershed and the per-object watershed, as in hoverfast/wsi/postprocess.py).

What differs, because Opal Studio wants a label map rather than HoverFast's
GeoJSON polygons:

* Each nucleus is kept as the pixels its watershed gave it, holes filled, rather
  than as an outline simplified with approxPolyDP and drawn back. The minimum
  area is applied to that pixel count rather than to the simplified polygon's
  area.
* The image is cut into HoverFast's 1024 px tiles overlapping by 128 px, and each
  nucleus is kept by the one tile whose share of the image holds its centre, so
  nothing is found twice. The image's own edge is mirrored, as HoverFast's tile
  (ROI) mode does.
* HoverFast works at 40x and refuses lower magnifications. Here a 20x (or lower)
  image is magnified to 40x instead, which is outside what HoverFast was tested on.

Runs inside the segmentation worker process (PyTorch).
"""

from __future__ import annotations

import math

import numpy as np

#: The µm/px HoverFast's magnification steps are counted from
#: (hoverfast.wsi.image_utils.magnification_from_mpp: 40x at 0.2425 µm/px).
REFERENCE_MPP = 0.2425

#: Tile side the network sees, and the overlap of neighbouring tiles, in network
#: pixels: HoverFast's defaults (tile_size 1024; kernel_size 256, stride = 128).
REGION = 1024
OVERLAP = 128

#: Tiles per forward pass. HoverFast: "+1 in batch ~ +2GB VRAM".
GPU_BATCH = 2

#: HoverFast's default minimum nucleus area, in µm² (infer_wsi --size_threshold).
DEFAULT_MIN_AREA_UM2 = 5.0

#: HoverFast's default outline simplification (--poly_simplify), used for its
#: minimum-area test: tolerance = SIMPLIFY / 1000 of the outline's length.
SIMPLIFY = 6.0

#: A nucleus mostly covered by nuclei already placed is the same nucleus seen by
#: the neighbouring tile, and is dropped.
MAX_COVERED = 0.5

STAINS = ("he", "ihc_dab")


def downfactor(pixel_size: float) -> float:
    """Image pixels per network pixel.

    As HoverFast: the scan's magnification is the power-of-two step nearest its
    pixel size (40x at 0.2425 µm/px, 20x at 0.485, 80x at 0.121...), and the
    network works at 40x. A 0.25 µm/px scan is used as it is.
    """
    if not pixel_size or pixel_size <= 0:
        raise ValueError(f"pixel size must be positive, not {pixel_size!r}")
    return float(2.0 ** np.round(np.log2(REFERENCE_MPP / float(pixel_size))))


# Colour deconvolution matrices of HoverFast's IHC mode (hoverfast/common/stain_deconv.py).
_RGB_FROM_HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
_HED_FROM_RGB = np.linalg.inv(_RGB_FROM_HED)


def hematoxylin_rgb(rgb: np.ndarray) -> np.ndarray:
    """HoverFast's IHC input: the RGB the hematoxylin stain alone would give.

    rgb (H, W, 3) in 0..1. Computed in float32; HoverFast does it in float16.
    """
    log_adjust = np.log(1e-6)
    od = np.log(np.maximum(rgb, 1e-6)) / log_adjust
    hed = np.maximum(od @ _HED_FROM_RGB, 0.0)
    h_only = np.zeros_like(hed)
    h_only[..., 0] = hed[..., 0]
    return np.clip(np.exp(h_only @ _RGB_FROM_HED * log_adjust), 0.0, 1.0).astype(np.float32)


def pre_watershed(output_mask: np.ndarray, maps: np.ndarray):
    """(dist, marker, opening) for the watershed, or Nones when there is no nucleus.

    HoverFast's pre_watershed (hoverfast/wsi/postprocess.py), unchanged.
    """
    import cv2
    import scipy.ndimage as ndi

    if np.all(output_mask == 0):
        return None, None, None

    h_dir = cv2.normalize(maps[0], None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    v_dir = cv2.normalize(maps[1], None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    sobelh = cv2.Sobel(h_dir, cv2.CV_64F, 1, 0, ksize=5)
    sobelv = cv2.Sobel(v_dir, cv2.CV_64F, 0, 1, ksize=5)
    del h_dir, v_dir

    sobelh = 1 - cv2.normalize(sobelh, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    sobelv = 1 - cv2.normalize(sobelv, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    overall = np.hypot(sobelh, sobelv)
    del sobelh, sobelv

    opening = output_mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opening = cv2.morphologyEx(opening, cv2.MORPH_OPEN, kernel, iterations=2)

    np.subtract(overall, 1 - opening, out=overall)
    np.maximum(overall, 0, out=overall)

    dist = (1.0 - overall) * opening
    dist = -cv2.GaussianBlur(dist, (3, 3), 0)
    overall = (overall >= 0.4).astype(np.int32)

    marker = opening - overall
    np.maximum(marker, 0, out=marker)
    marker = ndi.binary_fill_holes(marker).astype(np.uint8)
    marker, _ = ndi.label(marker)
    del overall

    return dist, marker, opening


def tile_objects(output_mask: np.ndarray, maps: np.ndarray, min_area_px: float):
    """The nuclei of one tile: [(rows, cols, centre_row, centre_col)], tile coordinates.

    HoverFast's region_feature / watershed_object: every connected part of the
    nucleus mask big enough is split by a watershed seeded from the distance
    maps (or kept whole when it has one seed), and each piece is a nucleus if
    its outline, simplified as HoverFast simplifies it, encloses more than the
    minimum area. Here a nucleus is then its pixels: holes filled, and only its
    largest connected part, as HoverFast keeps one outer contour.
    """
    import cv2
    import scipy.ndimage as ndi
    from skimage.measure import regionprops
    from skimage.segmentation import watershed

    dist, marker, opening = pre_watershed(output_mask, maps)
    if marker is None:
        return []
    out = []
    for rg in regionprops(ndi.label(output_mask)[0]):
        if rg.area < min_area_px:
            continue
        ymin, xmin, ymax, xmax = rg.bbox
        submarker = marker[ymin:ymax, xmin:xmax] * rg.image
        vals = np.unique(submarker)
        vals = vals[np.nonzero(vals)]
        if vals.size > 1:
            label = watershed(dist[ymin:ymax, xmin:xmax], markers=submarker,
                              mask=opening[ymin:ymax, xmin:xmax])
        else:
            label = rg.image.astype(np.uint8)
            vals = np.array([1])
        for val in vals:
            cell = label == val
            # HoverFast's size test: the area of the first outer contour,
            # simplified with its default tolerance (6 / 1000 of the perimeter).
            contours = cv2.findContours(cell.astype(np.uint8), cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)[0]
            if not contours:
                continue
            c = contours[0]
            c = cv2.approxPolyDP(c, SIMPLIFY * cv2.arcLength(c, True) / 1000, True)
            if cv2.contourArea(c) <= min_area_px:
                continue
            parts, n = ndi.label(cell, structure=np.ones((3, 3)))
            if n > 1:
                cell = parts == (np.argmax(np.bincount(parts.ravel())[1:]) + 1)
            cell = ndi.binary_fill_holes(cell)
            rows, cols = np.nonzero(cell)
            rows = rows + ymin
            cols = cols + xmin
            out.append((rows, cols, float(rows.mean()), float(cols.mean())))
    return out


def _positions(length: int, tile: int, stride: int) -> list[int]:
    """Tile starts covering [0, length) with whole tiles, the last flush with the end."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _shares(starts: list[int], tile: int) -> list[tuple[float, float]]:
    """The part of the axis each tile owns: split halfway through each overlap,
    so every centre belongs to exactly one tile."""
    bounds = [-math.inf]
    for a, b in zip(starts, starts[1:]):
        bounds.append((b + a + tile) / 2.0)
    bounds.append(math.inf)
    return list(zip(bounds[:-1], bounds[1:]))


def _round_up(n: int, k: int) -> int:
    return -(-n // k) * k


def _predict(model, batch: np.ndarray, device):
    """(nucleus masks (N, H, W) bool, distance maps (N, 2, H, W) float32)."""
    import torch
    x = torch.from_numpy(np.ascontiguousarray(batch)).permute(0, 3, 1, 2)
    if device.type == "cuda":
        # As HoverFast: half precision, channels-last.
        x = x.to(device).half().contiguous(memory_format=torch.channels_last)
    else:
        x = x.to(device)
    with torch.inference_mode():
        logits, maps = model(x)
        mask = logits.argmax(dim=1).bool()
    return mask.cpu().numpy(), maps.float().cpu().numpy()


def segment(rgb: np.ndarray, weights_path: str, pixel_size: float, stain: str = "he",
            min_area_um2: float = DEFAULT_MIN_AREA_UM2, batch_size: int | None = None,
            on_tile=None, should_stop=None, device: str | None = None):
    """Label image of the nuclei in *rgb*.

    rgb — (H, W, 3) in 0..1 (an 8-bit scan divided by 255).
    pixel_size — µm per pixel of the scan; HoverFast works at 40x (≈0.25).
    stain — "he", or "ihc_dab" for HoverFast's hematoxylin-only IHC input.
    min_area_um2 — nuclei smaller than this are dropped.
    on_tile(done, total, y0, x0, y1, x1, labels) — progress after each tile, in
    image coordinates, with the labels found so far in that window.
    should_stop() — return True to abandon the run; segment then returns None.
    """
    import cv2
    import torch
    from opal_studio.hoverfast.model import load

    if stain not in STAINS:
        raise ValueError(f"stain must be one of {STAINS}, not {stain!r}")
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("HoverFast takes a brightfield RGB image")
    rgb = np.clip(rgb[..., :3], 0.0, 1.0)
    H, W = rgb.shape[:2]

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load(weights_path, dev)
    if dev.type == "cuda":
        model = model.half().to(memory_format=torch.channels_last)
    if batch_size is None:
        batch_size = GPU_BATCH if dev.type == "cuda" else 1

    d = downfactor(pixel_size)
    img = hematoxylin_rgb(rgb) if stain == "ihc_dab" else rgb
    if d != 1.0:
        h, w = max(1, int(round(H / d))), max(1, int(round(W / d)))
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if d > 1 else cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    min_area_px = float(min_area_um2) / float(pixel_size) ** 2 / d ** 2

    # Mirror the image's own edge by half an overlap, so edge nuclei have context
    # as inner ones do, then pad to whole tiles (sides a multiple of 4: two 2x
    # poolings and back). "reflect", as HoverFast pads: with "symmetric" the
    # network's mask differs from HoverFast's.
    pad = OVERLAP // 2
    ty = min(REGION, _round_up(h + 2 * pad, 4))
    tx = min(REGION, _round_up(w + 2 * pad, 4))
    PH, PW = max(h + 2 * pad, ty), max(w + 2 * pad, tx)
    padded = np.pad(img, ((pad, PH - h - pad), (pad, PW - w - pad), (0, 0)), mode="reflect")

    ys, xs = _positions(PH, ty, ty - OVERLAP), _positions(PW, tx, tx - OVERLAP)
    ys_share, xs_share = _shares(ys, ty), _shares(xs, tx)
    tiles = [(iy, ix) for iy in range(len(ys)) for ix in range(len(xs))]

    print(f"[HoverFast] {H}x{W} image at {pixel_size:g} µm/px -> "
          f"{'as is' if d == 1 else f'scaled by {1 / d:g}'} to 40x ({h}x{w}); "
          f"{len(tiles)} tile(s) of {ty}x{tx}, on {dev.type.upper()}"
          f"{' (no GPU found — this will be slow)' if dev.type == 'cpu' and device is None else ''}; "
          f"stain {stain}, min area {min_area_um2:g} µm² ({min_area_px:.0f} px at 40x).", flush=True)

    labels = np.zeros((PH, PW), dtype=np.int32)
    next_id = 1
    done = 0
    b0 = 0
    while b0 < len(tiles):
        if should_stop is not None and should_stop():
            return None
        group = tiles[b0:b0 + batch_size]
        batch = np.stack([padded[ys[iy]:ys[iy] + ty, xs[ix]:xs[ix] + tx] for iy, ix in group])
        try:
            masks, maps = _predict(model, batch, dev)
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            torch.cuda.empty_cache()
            print(f"[HoverFast] GPU out of memory; batch {batch_size}", flush=True)
            continue
        b0 += len(group)

        for k, (iy, ix) in enumerate(group):
            y0, x0 = ys[iy], xs[ix]
            (sy0, sy1), (sx0, sx1) = ys_share[iy], xs_share[ix]
            for rows, cols, cy, cx in tile_objects(masks[k], maps[k], min_area_px):
                cy, cx = cy + y0, cx + x0
                if not (sy0 <= cy < sy1 and sx0 <= cx < sx1):
                    continue                    # a neighbouring tile owns it
                if not (pad <= cy < pad + h and pad <= cx < pad + w):
                    continue                    # a reflection in the mirrored edge
                gy, gx = rows + y0, cols + x0
                free = labels[gy, gx] == 0
                if free.mean() < 1.0 - MAX_COVERED:
                    continue
                labels[gy[free], gx[free]] = next_id
                next_id += 1
            done += 1
            if on_tile is not None:
                # The tile's window, back in image coordinates.
                iy0 = int(max(0, math.floor((y0 - pad) * d)))
                ix0 = int(max(0, math.floor((x0 - pad) * d)))
                iy1 = int(min(H, math.ceil((y0 + ty - pad) * d)))
                ix1 = int(min(W, math.ceil((x0 + tx - pad) * d)))
                if iy1 > iy0 and ix1 > ix0:
                    window = _to_image(labels[pad:pad + h, pad:pad + w], H, W, d,
                                       (iy0, iy1, ix0, ix1))
                    on_tile(done, len(tiles), iy0, ix0, iy1, ix1, window)

    out = _to_image(labels[pad:pad + h, pad:pad + w], H, W, d)
    # Consecutive IDs: a nucleus whose pixels all fell outside the image (or,
    # scaled back, between pixels) leaves a gap.
    from skimage.segmentation import relabel_sequential
    out = relabel_sequential(out)[0].astype(np.int32, copy=False)
    print(f"[HoverFast] {int(out.max())} nuclei.", flush=True)
    return out


def _to_image(labels: np.ndarray, H: int, W: int, d: float, window=None) -> np.ndarray:
    """Labels at the network's 40x back at the image's resolution (nearest
    neighbour), optionally only rows y0:y1, cols x0:x1 of the image."""
    y0, y1, x0, x1 = window or (0, H, 0, W)
    if d == 1.0:
        return labels[y0:y1, x0:x1].copy()
    h, w = labels.shape
    rows = np.minimum(((np.arange(y0, y1) + 0.5) * h / H).astype(np.int64), h - 1)
    cols = np.minimum(((np.arange(x0, x1) + 0.5) * w / W).astype(np.int64), w - 1)
    return labels[rows[:, None], cols[None, :]]
