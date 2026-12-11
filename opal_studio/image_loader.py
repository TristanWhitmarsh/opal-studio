"""
Image loader for TIFF / OME-TIFF and SpatialData (Zarr V2 or V3) files with pyramid support.

Uses tifffile with efficient caching and lazy page-level reading to handle
massive multi-channel datasets without exhausting memory.  SpatialData
directories are read without the spatialdata library by manually decoding
Zarr chunks via numcodecs: Zarr V3 (zstd, blosc, gzip) and Zarr V2 (any
numcodecs compressor, e.g. blosc lz4 as written by spatialdata 0.4/0.5).

Public API (consumed by main_window, image_canvas, image_renderer):
  open_image(path)              -> ImageData   (OME-TIFF)
  open_spatialdata(path)        -> ImageData   (SpatialData / Zarr V2 or V3)
  open_spatialdata_collection(path) -> SpatialDataCollection
      .are_slices(), .image_summary(i), .matching_labels(i), .read_label(name)
  read_zarr_array(path)         -> np.ndarray  (whole Zarr V2/V3 array)
  get_tile(img, level, ch, y_slice, x_slice) -> np.ndarray   (unchanged)
  best_level_for_zoom(img, spp) -> int
  get_cached_tile(cache, img, level, ch, tile_row, tile_col, tile_size) -> np.ndarray
  ImageData.get_full_channel_data(ch, level) -> np.ndarray   (unchanged)

Both backends expose an identical ImageData object so all rendering,
segmentation and preprocessing code works without modification.
"""

from __future__ import annotations

import json
import threading
import xml.etree.ElementTree as ET
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile

try:
    import numcodecs as _numcodecs
    _ZSTD_DECODER = _numcodecs.Zstd()
except ImportError:
    _numcodecs = None  # type: ignore
    _ZSTD_DECODER = None


# ──────────────────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class LevelInfo:
    """Metadata for one pyramid resolution level."""
    index: int
    shape: tuple        # full shape of this level
    downsample: float   # relative to level-0
    _pages: list = field(default_factory=list)          # tifffile.TiffPage refs
    _cache: Optional[np.ndarray] = None                 # full-level cache for small levels
    _zarr: Optional[object] = None                      # zarr array (or ZarrV3Array) for lazy reading


@dataclass
class ImageData:
    """
    Wraps an opened OME-TIFF, exposing pyramid levels and channel metadata.

    Backend contract
    ----------------
    Any future image source (OME-Zarr, etc.) must expose:
      - is_rgb: bool
      - channel_names: list[str]
      - levels: list[LevelInfo]
      - dtype: np.dtype
      - base_shape: tuple
      - axes: str
      - get_full_channel_data(channel_idx, level) -> np.ndarray
    and support the same get_tile() / get_cached_tile() helpers below.
    """
    path: Path
    is_rgb: bool = False
    channel_names: list = field(default_factory=list)
    levels: list = field(default_factory=list)
    dtype: np.dtype = np.dtype("uint16")
    base_shape: tuple = ()
    axes: str = ""

    # internal handle kept alive for the life of the ImageData
    _tif: tifffile.TiffFile = field(default=None, repr=False)

    def get_full_channel_data(self, channel_idx: int, level: int = 0) -> np.ndarray:
        """Reads the full image for a single channel at the requested pyramid level."""
        if level >= len(self.levels):
            level = len(self.levels) - 1

        info = self.levels[level]

        # SpatialData backend: _zarr is a ZarrV3Array
        if isinstance(info._zarr, ZarrV3Array):
            _, h, w = info._zarr.shape
            return info._zarr[channel_idx, 0:h, 0:w]

        # One page per channel (OME-TIFF and most plain multi-page TIFFs):
        # a single 2-D plane, or channel + Y + X with nothing else.
        simple = len(info.shape) == 2 or (len(info.shape) == 3 and "S" not in self.axes)
        if (simple and channel_idx < len(info._pages)
                and len(info._pages) == _get_num_channels(info.shape, self.axes)):
            return info._pages[channel_idx].asarray()
        # Anything else -- channels as samples of one page, or extra Z/T planes
        # -- is sliced by axis (the first Z/T plane).
        h, w = _get_yx(info.shape, self.axes, self.is_rgb)
        return np.asarray(get_tile(self, level, channel_idx, slice(0, h), slice(0, w)))


# ──────────────────────────────────────────────────────────────────────────────
# LRU Tile Cache
# ──────────────────────────────────────────────────────────────────────────────

class TileCache:
    """
    Thread-safe LRU cache for decoded raster tiles.

    Key: (level_idx, channel_idx_or_None, tile_row, tile_col, tile_size)
    Value: numpy array [tile_size, tile_size] or [tile_size, tile_size, C]

    Memory budget is approximate (based on array nbytes).
    """

    def __init__(self, max_bytes: int = 4 * 1024 * 1024 * 1024):  # 4 GB default
        self._max_bytes = max_bytes
        self._cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._current_bytes = 0
        self._lock = threading.Lock()

    def get(self, key: tuple) -> Optional[np.ndarray]:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        return None

    def put(self, key: tuple, data: np.ndarray) -> None:
        with self._lock:
            if key in self._cache:
                self._current_bytes -= self._cache[key].nbytes
                del self._cache[key]
            self._cache[key] = data
            self._current_bytes += data.nbytes
            self._cache.move_to_end(key)
            # Evict LRU entries until under budget
            while self._current_bytes > self._max_bytes and self._cache:
                _, evicted = self._cache.popitem(last=False)
                self._current_bytes -= evicted.nbytes

    def invalidate_channel(self, channel_idx: int) -> None:
        """Remove all cached tiles for a specific channel (e.g. after processed_data changes)."""
        with self._lock:
            keys_to_del = [k for k in self._cache if k[1] == channel_idx]
            for k in keys_to_del:
                self._current_bytes -= self._cache[k].nbytes
                del self._cache[k]

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._current_bytes = 0

    @property
    def size_mb(self) -> float:
        return self._current_bytes / (1024 * 1024)


# ──────────────────────────────────────────────────────────────────────────────
# Image opening
# ──────────────────────────────────────────────────────────────────────────────

def open_image(path: str | Path) -> ImageData:
    """Open a TIFF (OME or plain) and return an *ImageData* (lazy — no pixels read yet).

    Other formats Pillow can read (PNG, JPEG, ...) are loaded into memory.
    """
    path = Path(path)
    try:
        tif = tifffile.TiffFile(str(path))
    except tifffile.TiffFileError:
        return _open_plain_image(path)

    series = tif.series[0]
    base_level = series.levels[0]
    base_shape = base_level.shape
    axes = series.axes.upper() if hasattr(series, 'axes') else ""
    dtype = base_level.dtype

    # ── Detect RGB vs multi-channel ──────────────────────────────────────────
    # Samples per pixel (axis S) are a colour image only when there are 3 or 4
    # of them stored as colour. Plain TIFFs from other tools often keep every
    # marker channel as a sample of one page (Y, X, C), which is multi-channel.
    is_rgb = False
    if 'S' in axes:
        samples = base_shape[axes.index('S')]
        photometric = getattr(series.keyframe, 'photometric', None)
        greyscale = photometric in (tifffile.PHOTOMETRIC.MINISBLACK,
                                    tifffile.PHOTOMETRIC.MINISWHITE)
        is_rgb = samples in (3, 4) and (not greyscale or dtype == np.uint8)
    elif not axes and len(base_shape) == 3 and base_shape[-1] in (3, 4):
        is_rgb = True

    # ── Channel names from OME-XML ───────────────────────────────────────────
    channel_names: list[str] = []
    if not is_rgb:
        channel_names = _extract_channel_names(tif, base_shape, axes)

    # ── Build level list ─────────────────────────────────────────────────────
    levels: list[LevelInfo] = []
    base_y, base_x = _get_yx(base_shape, axes, is_rgb)

    for i, level_series in enumerate(series.levels):
        ly, lx = _get_yx(level_series.shape, axes, is_rgb)
        downsample = base_x / lx if lx > 0 else 1.0

        # Store page references for lazy access.
        # For multi-channel OME-TIFF each page is one channel.
        pages = list(level_series.pages)

        # Try to create a zarr store for fast chunked access
        z_arr = None
        try:
            import zarr
            z_store = level_series.aszarr()
            z_arr = zarr.open(z_store, mode='r')
            if isinstance(z_arr, zarr.hierarchy.Group):
                if '0' in z_arr:
                    z_arr = z_arr['0']
        except Exception:
            pass

        levels.append(LevelInfo(
            index=i,
            shape=level_series.shape,
            downsample=downsample,
            _pages=pages,
            _zarr=z_arr,
        ))

    img = ImageData(
        path=path,
        is_rgb=is_rgb,
        channel_names=channel_names,
        levels=levels,
        dtype=dtype,
        base_shape=base_shape,
        axes=axes,
        _tif=tif,
    )
    return img


def _open_plain_image(path: Path) -> ImageData:
    """Load a non-TIFF image (PNG, JPEG, BMP, ...) into memory with Pillow."""
    from PIL import Image

    with Image.open(str(path)) as im:
        if im.mode in ("RGB", "RGBA", "P", "PA", "CMYK", "YCbCr", "LAB", "HSV"):
            im = im.convert("RGB")
        elif im.mode == "LA":
            im = im.convert("L")
        arr = np.asarray(im)

    is_rgb = arr.ndim == 3
    axes = "YXS" if is_rgb else "YX"
    level = LevelInfo(index=0, shape=arr.shape, downsample=1.0, _cache=arr)
    return ImageData(
        path=path,
        is_rgb=is_rgb,
        channel_names=[] if is_rgb else ["Channel 0"],
        levels=[level],
        dtype=arr.dtype,
        base_shape=arr.shape,
        axes=axes,
        _tif=None,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Zarr metadata, V2 and V3 (no zarr library needed)
# ──────────────────────────────────────────────────────────────────────────────
#
# SpatialData writes Zarr V3 since spatialdata 0.4 and Zarr V2 before it. The
# two formats differ only in their metadata files and chunk names:
#
#   V3: <node>/zarr.json                (attributes under "attributes";
#                                        OME-Zarr 0.5 under attributes["ome"])
#       chunks c/0/1/2                  (zstd, blosc or gzip)
#   V2: <node>/.zgroup / .zarray        (structure)
#       <node>/.zattrs                  (attributes; OME-Zarr 0.4 at the top)
#       chunks 0.1.2 or 0/1/2           (blosc, zstd, gzip, lz4 ...)
#
# Everything below reads either and hands the rest of the loader one shape.

def _read_json(path: Path) -> dict:
    # open(), not Path.read_text(), so tests can patch builtins.open.
    with open(path, 'r') as fh:
        return json.load(fh)


def _is_zarr_node(path: Path) -> bool:
    """True for a Zarr group or array directory in either format."""
    return any((path / name).exists()
               for name in ('zarr.json', '.zgroup', '.zarray', '.zattrs'))


def _node_attributes(path: Path) -> dict:
    """User attributes of a Zarr group or array (V3 zarr.json or V2 .zattrs)."""
    if (path / 'zarr.json').exists():
        return _read_json(path / 'zarr.json').get('attributes', {}) or {}
    if (path / '.zattrs').exists():
        return _read_json(path / '.zattrs') or {}
    return {}


def _array_metadata(path: Path) -> Optional[dict]:
    """The array metadata at *path* (V3 zarr.json or V2 .zarray), or None."""
    if (path / 'zarr.json').exists():
        meta = _read_json(path / 'zarr.json')
        return meta if meta.get('node_type', 'array') == 'array' else None
    if (path / '.zarray').exists():
        meta = _read_json(path / '.zarray')
        meta.setdefault('zarr_format', 2)
        return meta
    return None


def _ome_attributes(attributes: dict) -> dict:
    """OME-Zarr metadata: under "ome" in OME-Zarr 0.5 (Zarr V3), at the top of
    the attributes in OME-Zarr 0.4 (Zarr V2)."""
    ome = attributes.get('ome')
    return ome if isinstance(ome, dict) else attributes


def _coordinate_systems(ome: dict) -> set[str]:
    """Names of the SpatialData coordinate systems an element is placed in.

    SpatialData records them as the ``output`` of the transformations of the
    element's first multiscale (e.g. ``global`` for a Xenium morphology image,
    ``IMC`` for an IMC image registered to it).
    """
    names: set[str] = set()
    for multiscale in ome.get('multiscales', []) or []:
        for transform in multiscale.get('coordinateTransformations', []) or []:
            output = transform.get('output') if isinstance(transform, dict) else None
            name = output.get('name') if isinstance(output, dict) else output
            if name:
                names.add(str(name))
    return names


def _codec(config: dict):
    """A numcodecs decoder for one V2 compressor/filter or V3 bytes codec."""
    if _numcodecs is None:
        raise RuntimeError("numcodecs is required to read compressed Zarr chunks")
    if 'id' in config:                                   # Zarr V2
        return _numcodecs.get_codec(dict(config))
    name = config.get('name', '')
    if name == 'zstd':
        return _ZSTD_DECODER
    if name == 'blosc':
        # Blosc chunks describe their own typesize and shuffle, so decoding
        # needs none of the V3 configuration (which spells them differently).
        return _numcodecs.Blosc()
    if name == 'gzip':
        return _numcodecs.GZip()
    raise ValueError(f"Zarr codec '{name}' is not supported")


class _ChunkFormat:
    """Shape, data type, chunk names and decompression of one Zarr array."""

    def __init__(self, meta: dict):
        self.decoders = []        # applied in order to a chunk file's bytes
        if meta.get('zarr_format') == 2:
            self.shape = tuple(meta['shape'])
            self.chunks = tuple(meta['chunks'])
            self.dtype = np.dtype(meta['dtype'])
            if meta.get('order', 'C') != 'C':
                raise ValueError("Zarr V2 arrays in Fortran order are not supported")
            fill = meta.get('fill_value')
            self.fill_value = 0 if fill is None else fill
            if meta.get('compressor'):
                self.decoders.append(_codec(meta['compressor']))
            # Filters were applied before the compressor, so undo them after it.
            for config in reversed(meta.get('filters') or []):
                self.decoders.append(_codec(config))
            self._prefix = None
            self._separator = meta.get('dimension_separator') or '.'
            return

        self.shape = tuple(meta['shape'])
        self.chunks = tuple(meta['chunk_grid']['configuration']['chunk_shape'])
        self.dtype = np.dtype(meta['data_type'])
        self.fill_value = meta.get('fill_value', 0)
        compressors = []
        for codec in meta.get('codecs', []):
            name = codec.get('name', '')
            if name == 'bytes':
                endian = codec.get('configuration', {}).get('endian')
                if endian == 'little':
                    self.dtype = self.dtype.newbyteorder('<')
                elif endian == 'big':
                    self.dtype = self.dtype.newbyteorder('>')
            elif name == 'crc32c':
                continue          # a checksum appended to the chunk; nothing to undo
            elif name in ('transpose', 'sharding_indexed'):
                raise ValueError(f"Zarr codec '{name}' is not supported")
            else:
                compressors.append(_codec(codec))
        # Codecs are listed in encoding order; decode in reverse.
        self.decoders = [c for c in reversed(compressors) if c is not None]
        key_encoding = meta.get('chunk_key_encoding', {})
        if key_encoding.get('name', 'default') == 'default':
            self._prefix = 'c'
            default_separator = '/'
        else:                     # "v2" key encoding inside a V3 array
            self._prefix = None
            default_separator = '.'
        self._separator = key_encoding.get('configuration', {}).get(
            'separator', default_separator)

    def key(self, index: tuple) -> str:
        """The chunk file of chunk *index*, relative to the array directory."""
        parts = [str(i) for i in index]
        if self._prefix:
            parts.insert(0, self._prefix)
        return self._separator.join(parts)

    def decode(self, raw: bytes):
        for decoder in self.decoders:
            raw = decoder.decode(raw)
        return raw


def read_zarr_array(path: str | Path) -> np.ndarray:
    """Read a whole Zarr array (V2 or V3) from disk into memory.

    Used for label masks, which Opal Studio holds in memory. Chunks are read
    and decompressed in threads (both release the GIL).
    """
    from concurrent.futures import ThreadPoolExecutor
    import itertools

    path = Path(path)
    meta = _array_metadata(path)
    if meta is None:
        raise FileNotFoundError(f"No Zarr array at {path}")
    fmt = _ChunkFormat(meta)
    shape, chunks = fmt.shape, fmt.chunks
    out = np.full(shape, fmt.fill_value, dtype=fmt.dtype)
    grid = [range((s + c - 1) // c) for s, c in zip(shape, chunks)]

    def load(index):
        chunk_path = path / fmt.key(index)
        if not chunk_path.exists():
            return                        # missing chunk = fill value
        with open(chunk_path, 'rb') as fh:
            values = np.frombuffer(fmt.decode(fh.read()), dtype=fmt.dtype)
        starts = [i * c for i, c in zip(index, chunks)]
        actual = tuple(min(c, s - st) for c, s, st in zip(chunks, shape, starts))
        if values.size == int(np.prod(chunks)):
            block = values.reshape(chunks)[tuple(slice(0, a) for a in actual)]
        elif values.size == int(np.prod(actual)):
            block = values.reshape(actual)
        else:
            raise ValueError(f"Unexpected decoded chunk size {values.size} at {chunk_path}")
        out[tuple(slice(st, st + a) for st, a in zip(starts, actual))] = block

    with ThreadPoolExecutor(max_workers=16) as pool:
        for _ in pool.map(load, itertools.product(*grid)):
            pass
    return out


# ──────────────────────────────────────────────────────────────────────────────
# ZarrV3Array — lightweight Zarr chunk reader (no zarr library needed)
# ──────────────────────────────────────────────────────────────────────────────

class ZarrV3Array:
    """
    Minimal numpy-compatible reader for a (C, Y, X) Zarr array stored on disk.

    Despite the name it reads Zarr V2 arrays too (older SpatialData stores);
    the name is kept because the renderer and segmentation code check for it.

    Supports `arr[c, y0:y1, x0:x1]` style indexing which is all that the
    image renderer (via _read_channel_slice) and segmentation engine need.

    Chunk names and compression come from the array's metadata
    (see _ChunkFormat): ``c/y_tile/x_tile`` with zstd for SpatialData V3.

    Thread-safety: multiple threads may call __getitem__ concurrently because
    each call opens files independently (no shared file handles).
    """

    def __init__(self, array_path: Path, meta: dict):
        self._path = array_path
        self._format = _ChunkFormat(meta)
        self._shape = self._format.shape           # (C, Y, X)
        self._chunk_shape = self._format.chunks    # (c_c, c_y, c_x)
        self._dtype = self._format.dtype
        self._fill_value = self._format.fill_value

        # All channels in a SpatialData tile are commonly stored in one chunk.
        # Cache decoded chunks so concurrent per-channel rendering reads and
        # decompresses each physical chunk only once.
        self._decoded_chunks: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()
        self._decoded_chunks_lock = threading.Lock()
        self._chunk_locks: dict[tuple[int, int, int], threading.Lock] = {}
        self._max_decoded_chunks = 16

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    def channel_maxima(self) -> list[float]:
        """Compute maxima for every channel while decoding each chunk once."""
        C, H, W = self._shape
        cc, cy, cx = self._chunk_shape
        maxima = np.full(C, -np.inf, dtype=np.float64)
        for c_chunk in range((C + cc - 1) // cc):
            for y_chunk in range((H + cy - 1) // cy):
                for x_chunk in range((W + cx - 1) // cx):
                    chunk = self._read_chunk(c_chunk, y_chunk, x_chunk)
                    if chunk is None:
                        continue
                    actual_c = min(cc, C - c_chunk * cc)
                    actual_y = min(cy, H - y_chunk * cy)
                    actual_x = min(cx, W - x_chunk * cx)
                    valid = chunk[:actual_c, :actual_y, :actual_x]
                    if np.issubdtype(valid.dtype, np.floating):
                        chunk_maxima = np.nanmax(valid, axis=(1, 2))
                    else:
                        chunk_maxima = np.max(valid, axis=(1, 2))
                    start = c_chunk * cc
                    maxima[start:start + actual_c] = np.maximum(
                        maxima[start:start + actual_c], chunk_maxima
                    )
        return [float(value) if np.isfinite(value) and value > 0 else 1.0
                for value in maxima]

    def __getitem__(self, idx):
        """
        idx must be a 3-tuple: (c_int, y_slice, x_slice)
        Returns a 2-D numpy array of shape (y1-y0, x1-x0).
        """
        if not isinstance(idx, tuple) or len(idx) != 3:
            raise IndexError(f"ZarrV3Array requires 3-element index, got {idx!r}")

        c_idx, y_sl, x_sl = idx
        if not isinstance(y_sl, slice) or not isinstance(x_sl, slice):
            raise IndexError("y and x indices must be slices")

        C, H, W = self._shape
        cc, cy, cx = self._chunk_shape

        y0 = max(0, y_sl.start if y_sl.start is not None else 0)
        y1 = min(H, y_sl.stop  if y_sl.stop  is not None else H)
        x0 = max(0, x_sl.start if x_sl.start is not None else 0)
        x1 = min(W, x_sl.stop  if x_sl.stop  is not None else W)

        if not 0 <= c_idx < C:
            raise IndexError(f"channel index {c_idx} outside array with {C} channels")

        out = np.full((y1 - y0, x1 - x0), self._fill_value, dtype=self._dtype)

        # Which chunk tiles overlap with the requested region?
        c_chunk = c_idx // cc   # c tile index (typically == c_idx since cc=1)
        ty_start = y0 // cy
        ty_end   = (y1 - 1) // cy
        tx_start = x0 // cx
        tx_end   = (x1 - 1) // cx

        for ty in range(ty_start, ty_end + 1):
            for tx in range(tx_start, tx_end + 1):
                chunk = self._read_chunk(c_chunk, ty, tx)
                if chunk is None:
                    continue  # fill_value (0) already in out
                channel_in_chunk = c_idx - c_chunk * cc
                channel_data = chunk[channel_in_chunk]

                # Region of this chunk that overlaps with request
                t_y0 = ty * cy;  t_y1 = t_y0 + cy
                t_x0 = tx * cx;  t_x1 = t_x0 + cx

                # Overlap in global coords
                gy0 = max(y0, t_y0);  gy1 = min(y1, t_y1)
                gx0 = max(x0, t_x0);  gx1 = min(x1, t_x1)
                if gy1 <= gy0 or gx1 <= gx0:
                    continue

                # Clip chunk to valid data size (edge chunks may be smaller)
                cy_real = min(cy, H - t_y0)
                cx_real = min(cx, W - t_x0)

                # Source slice inside chunk array
                sy0 = gy0 - t_y0;  sy1 = gy1 - t_y0
                sx0 = gx0 - t_x0;  sx1 = gx1 - t_x0
                sy1 = min(sy1, cy_real)
                sx1 = min(sx1, cx_real)
                if sy1 <= sy0 or sx1 <= sx0:
                    continue

                # Destination slice inside out array
                dy0 = gy0 - y0;  dy1 = dy0 + (sy1 - sy0)
                dx0 = gx0 - x0;  dx1 = dx0 + (sx1 - sx0)

                out[dy0:dy1, dx0:dx1] = channel_data[sy0:sy1, sx0:sx1]

        # SpatialData stores float32; replace NaN/Inf with 0 for clean rendering
        if np.issubdtype(self._dtype, np.floating):
            np.nan_to_num(out, copy=False)

        return out

    def _chunk_path(self, c_chunk: int, y_chunk: int, x_chunk: int) -> Path:
        return self._path / self._format.key((c_chunk, y_chunk, x_chunk))

    def _read_chunk(self, c_chunk: int, y_chunk: int, x_chunk: int) -> Optional[np.ndarray]:
        key = (c_chunk, y_chunk, x_chunk)
        with self._decoded_chunks_lock:
            cached = self._decoded_chunks.get(key)
            if cached is not None:
                self._decoded_chunks.move_to_end(key)
                return cached
            key_lock = self._chunk_locks.setdefault(key, threading.Lock())

        with key_lock:
            with self._decoded_chunks_lock:
                cached = self._decoded_chunks.get(key)
                if cached is not None:
                    self._decoded_chunks.move_to_end(key)
                    return cached

            chunk_path = self._chunk_path(c_chunk, y_chunk, x_chunk)
            if not chunk_path.exists():
                return None

            with open(chunk_path, 'rb') as fh:
                raw = self._format.decode(fh.read())

            cc, cy, cx = self._chunk_shape
            C, H, W = self._shape
            actual_shape = (
                min(cc, C - c_chunk * cc),
                min(cy, H - y_chunk * cy),
                min(cx, W - x_chunk * cx),
            )
            values = np.frombuffer(raw, dtype=self._dtype)
            full_size = int(np.prod(self._chunk_shape))
            actual_size = int(np.prod(actual_shape))
            if values.size == full_size:
                chunk = values.reshape(self._chunk_shape).copy()
            elif values.size == actual_size:
                chunk = values.reshape(actual_shape).copy()
            else:
                raise ValueError(
                    f"Unexpected decoded chunk size {values.size} at {chunk_path}; "
                    f"expected {full_size} or {actual_size} values"
                )

            with self._decoded_chunks_lock:
                self._decoded_chunks[key] = chunk
                self._decoded_chunks.move_to_end(key)
                while len(self._decoded_chunks) > self._max_decoded_chunks:
                    old_key, _ = self._decoded_chunks.popitem(last=False)
                    self._chunk_locks.pop(old_key, None)
            return chunk


# ──────────────────────────────────────────────────────────────────────────────
# SpatialData directory opener
# ──────────────────────────────────────────────────────────────────────────────

def _parse_mcd_panel(sdata_path: Path) -> dict:
    """
    Parse extras/mcd_schema.xml (Standard BioTools / Fluidigm MCD format) and
    return a dict mapping metal-label -> protein-label.

    Example: {'Ir(191)': 'DNA1', 'Gd(155)': 'PDPN', ...}
    Returns an empty dict if the file is missing or unparseable.
    """
    xml_path = sdata_path / 'extras' / 'mcd_schema.xml'
    if not xml_path.exists():
        return {}
    try:
        import re
        content = xml_path.read_text(encoding='utf-8', errors='replace')
        pattern = r'<AcquisitionChannel\b[^>]*>([\s\S]*?)</AcquisitionChannel>'
        blocks = re.findall(pattern, content)

        def get_tag(block, tag):
            m = re.search(r'<' + tag + r'>(.*?)</' + tag + r'>', block)
            return m.group(1).strip() if m else ''

        panel: dict[str, str] = {}
        for block in blocks:
            metal = get_tag(block, 'ChannelName')
            label = get_tag(block, 'ChannelLabel')
            if metal and label and label not in (metal, ''):
                # Strip the leading mass number prefix (e.g. "141Pr_aSMA" -> "aSMA")
                clean = re.sub(r'^\d+[A-Za-z]+_?', '', label)
                if clean:
                    panel[metal] = clean
        return panel
    except Exception:
        return {}


def spatialdata_channel_maxima(img: 'ImageData') -> list[float]:
    """
    Return a list of per-channel maximum values read from the coarsest pyramid
    level in a single pass.  Uses ZarrV3Array so no additional I/O libraries
    are required.

    Returns a list of floats, length == number of channels.
    All-zero channels get a placeholder max of 1.0 so the slider stays usable.
    """
    if not img.levels:
        return [1.0] * len(img.channel_names)

    coarsest = img.levels[-1]
    z_arr = coarsest._zarr
    if not isinstance(z_arr, ZarrV3Array):
        return [1.0] * len(img.channel_names)

    return z_arr.channel_maxima()


class SpatialDataCollection:
    """Metadata-only view of the image elements in a SpatialData store."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.images_dir = self.path / 'images'
        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"No 'images' directory found in {self.path}")

        # Consolidated metadata of a Zarr V3 store; V2 stores are read node by
        # node (their .zmetadata is optional and not always up to date).
        self._metadata: dict[str, dict] = {}
        root_meta_path = self.path / 'zarr.json'
        if root_meta_path.exists():
            root_meta = _read_json(root_meta_path)
            metadata = root_meta.get('consolidated_metadata', {}).get('metadata', {})
            if isinstance(metadata, dict):
                self._metadata = metadata

        self.image_names = self._element_names('images')
        if 'stitched' in self.image_names:
            self.image_names.remove('stitched')
            self.image_names.insert(0, 'stitched')
        if not self.image_names:
            raise FileNotFoundError(f"No valid image group found inside {self.images_dir}")

        self._panel = _parse_mcd_panel(self.path)
        self._summaries: dict[tuple[str, str], dict] = {}

    def _element_names(self, kind: str) -> list[str]:
        """Names of the groups under images/ or labels/, in natural order."""
        names = []
        for key, meta in self._metadata.items():
            if not key.startswith(kind + '/'):
                continue
            relative = key[len(kind) + 1:]
            if relative and '/' not in relative and meta.get('node_type') == 'group':
                names.append(relative)

        folder = self.path / kind
        if not names and folder.is_dir():
            names = [item.name for item in folder.iterdir()
                     if item.is_dir() and _is_zarr_node(item)]

        def natural_key(value: str):
            import re
            return [int(part) if part.isdigit() else part.lower()
                    for part in re.split(r'(\d+)', value)]

        return sorted(set(names), key=natural_key)

    def __len__(self) -> int:
        return len(self.image_names)

    # ── What each element is, from metadata only ───────────────────────────

    def _summary(self, kind: str, name: str) -> dict:
        """Channels, full-resolution shape and coordinate systems of one image
        or label element. Reads metadata files only."""
        cached = self._summaries.get((kind, name))
        if cached is not None:
            return cached
        group = self.path / kind / name
        group_meta = self._metadata.get(f'{kind}/{name}')
        attributes = (group_meta.get('attributes', {}) if group_meta is not None
                      else _node_attributes(group))
        ome = _ome_attributes(attributes)
        try:
            first = ome['multiscales'][0]['datasets'][0]['path']
        except (KeyError, IndexError, TypeError):
            first = '0'
        level = str(first).strip('/')
        array_meta = self._metadata.get(f'{kind}/{name}/{level}') or _array_metadata(group / level)
        shape = tuple(array_meta['shape']) if array_meta else ()
        try:
            channels = [str(c.get('label', f'Channel {i}'))
                        for i, c in enumerate(ome['omero']['channels'])]
        except (KeyError, TypeError):
            channels = [f'Channel {i}' for i in range(shape[0])] if len(shape) == 3 else []
        summary = {
            'name': name,
            'shape': shape,                      # (C, Y, X) for images, (Y, X) for labels
            'yx': tuple(shape[-2:]) if len(shape) >= 2 else (),
            'channels': channels,
            'coordinate_systems': _coordinate_systems(ome),
            'level': level,
        }
        self._summaries[(kind, name)] = summary
        return summary

    def image_summary(self, image: int | str) -> dict:
        """{name, shape (C, Y, X), yx, channels, coordinate_systems} of an image."""
        name = self.image_names[image] if isinstance(image, int) else image
        return self._summary('images', name)

    def are_slices(self) -> bool:
        """True when the images are slices of one sample (same channels).

        Such stores are browsed with the slice scrollbar. Stores holding
        different images (e.g. a Xenium morphology image beside a registered
        IMC image) are not: the user picks which one to open.
        """
        if len(self.image_names) < 2:
            return True
        try:
            first = self.image_summary(0)['channels']
            return all(self.image_summary(i)['channels'] == first
                       for i in range(1, len(self.image_names)))
        except Exception:
            return True           # unreadable metadata: keep the old behaviour

    # ── Label masks ────────────────────────────────────────────────────────

    @property
    def label_names(self) -> list[str]:
        return self._element_names('labels')

    def matching_labels(self, image: int | str) -> list[str]:
        """The label masks that belong to *image*: the same pixel grid (height
        and width) and, where the store records them, a shared coordinate
        system. A mask of another image (e.g. Xenium cells beside an IMC
        image) is left out."""
        target = self.image_summary(image)
        matches = []
        for name in self.label_names:
            try:
                label = self._summary('labels', name)
            except Exception:
                continue
            if not label['yx'] or label['yx'] != target['yx']:
                continue
            ours, theirs = target['coordinate_systems'], label['coordinate_systems']
            if ours and theirs and not (ours & theirs):
                continue
            matches.append(name)
        return matches

    def read_label(self, name: str) -> np.ndarray:
        """The full-resolution label map of a mask, as a 2-D array."""
        level = self._summary('labels', name)['level']
        labels = read_zarr_array(self.path / 'labels' / name / level)
        while labels.ndim > 2 and labels.shape[0] == 1:
            labels = labels[0]
        if labels.ndim != 2:
            raise ValueError(f"Label mask '{name}' has shape {labels.shape}, expected (Y, X)")
        return labels

    def open_image(self, image: int | str = 0) -> ImageData:
        if isinstance(image, int):
            try:
                image_name = self.image_names[image]
            except IndexError as exc:
                raise IndexError(f"SpatialData image index {image} is out of range") from exc
        else:
            image_name = image
            if image_name not in self.image_names:
                raise KeyError(f"SpatialData image '{image_name}' was not found")
        return open_spatialdata(
            self.path,
            image_name,
            _metadata=self._metadata,
            _panel=self._panel,
        )


def open_spatialdata_collection(path: str | Path) -> SpatialDataCollection:
    """Open a SpatialData store without reading any image pixels."""
    return SpatialDataCollection(path)


def open_spatialdata(
    path: str | Path,
    image_name: str | None = None,
    *,
    _metadata: dict[str, dict] | None = None,
    _panel: dict | None = None,
) -> ImageData:
    """
    Open a SpatialData directory and return an *ImageData* compatible with the
    OME-TIFF backend.

    The directory must contain an ``images/`` sub-directory holding one or more
    OME-Zarr image groups, stored as Zarr V3 (``zarr.json``, OME-Zarr 0.5,
    metadata under ``attributes.ome``) or Zarr V2 (``.zattrs``/``.zarray``,
    OME-Zarr 0.4, ``omero``/``multiscales`` at the top level).

    If ``extras/mcd_schema.xml`` is present (Standard BioTools MCD format),
    channel names are enriched to ``"Metal(mass) / Protein"`` notation.

    Parameters
    ----------
    path:
        Path to the SpatialData root directory (contains ``images/``).
    image_name:
        Name of the image sub-group inside ``images/`` to open.  If *None*,
        the function picks the first group it finds that is a Zarr group.

    Returns
    -------
    ImageData
        Fully populated with pyramid levels backed by *ZarrV3Array* objects.
        The ``_tif`` field is *None* (SpatialData has no TiffFile).
    """
    sdata_path = Path(path)
    images_dir = sdata_path / 'images'
    if not images_dir.is_dir():
        raise FileNotFoundError(f"No 'images' directory found in {sdata_path}")

    # ── Discover image group ────────────────────────────────────────────────
    if image_name is None:
        # Try 'stitched' first (common SpatialData convention), then any group
        candidates = ['stitched'] + sorted(
            d.name for d in images_dir.iterdir()
            if d.is_dir() and d.name != 'stitched' and _is_zarr_node(d)
        )
        image_name = next(
            (c for c in candidates if _is_zarr_node(images_dir / c)),
            None
        )
        if image_name is None:
            raise FileNotFoundError(f"No valid image group found inside {images_dir}")

    img_root = images_dir / image_name
    group_meta = (_metadata or {}).get(f'images/{image_name}')
    if group_meta is not None:
        attributes = group_meta.get('attributes', {}) or {}
    else:
        if not _is_zarr_node(img_root):
            raise FileNotFoundError(f"No zarr.json or .zattrs found in {img_root}")
        attributes = _node_attributes(img_root)
    # OME-Zarr 0.5 (Zarr V3) nests under "ome"; 0.4 (Zarr V2) does not.
    ome = _ome_attributes(attributes)

    # ── Channel names from OME-Zarr metadata ───────────────────────────────
    try:
        ch_defs = ome['omero']['channels']
        metal_names = [str(c.get('label', f'Channel {i}')) for i, c in enumerate(ch_defs)]
    except (KeyError, TypeError):
        metal_names = []

    # ── Enrich names with protein labels from MCD panel ────────────────────
    panel = _panel if _panel is not None else _parse_mcd_panel(sdata_path)
    if panel:
        channel_names = [
            f"{m} / {panel[m]}" if m in panel else m
            for m in metal_names
        ]
    else:
        channel_names = metal_names

    # ── Multiscale paths & downsamples ──────────────────────────────────────
    try:
        multiscales = ome['multiscales'][0]
        datasets = multiscales['datasets']  # list of {path, coordinateTransformations}
    except (KeyError, TypeError, IndexError):
        # Fallback: list numeric sub-directories as levels
        datasets = [
            {'path': str(d.name), 'coordinateTransformations': [{'type': 'scale', 'scale': [1.0, 1.0, 1.0]}]}
            for d in sorted(img_root.iterdir(), key=lambda d: int(d.name) if d.name.isdigit() else -1)
            if d.is_dir() and d.name.isdigit() and _is_zarr_node(d)
        ]

    # ── Build LevelInfo list ────────────────────────────────────────────────
    levels: list[LevelInfo] = []
    base_shape = None
    base_x = None

    for i, ds_entry in enumerate(datasets):
        lvl_path = img_root / ds_entry['path']
        level_name = str(ds_entry['path']).strip('/')
        arr_meta = (_metadata or {}).get(f'images/{image_name}/{level_name}')
        if arr_meta is None:
            arr_meta = _array_metadata(lvl_path)
            if arr_meta is None:
                continue

        shape = tuple(arr_meta['shape'])  # (C, Y, X)
        if len(shape) != 3:
            continue

        if base_shape is None:
            base_shape = shape
            base_x = shape[2]

        lx = shape[2]
        downsample = base_x / lx if lx > 0 else 1.0

        z_arr = ZarrV3Array(lvl_path, arr_meta)

        levels.append(LevelInfo(
            index=i,
            shape=shape,
            downsample=downsample,
            _pages=[],           # not used for SpatialData
            _zarr=z_arr,
        ))

    if not levels:
        raise RuntimeError(f"No valid pyramid levels found in {img_root}")

    if not channel_names:
        channel_names = [f'Channel {i}' for i in range(base_shape[0])]
    elif len(channel_names) != base_shape[0]:
        # Trim or pad if metadata is inconsistent with actual array size
        n = base_shape[0]
        channel_names = (channel_names + [f'Channel {i}' for i in range(n)])[:n]

    img = ImageData(
        path=sdata_path,
        is_rgb=False,
        channel_names=channel_names,
        levels=levels,
        dtype=levels[0]._zarr.dtype,
        base_shape=base_shape,   # (C, Y, X)
        axes='CYX',
        _tif=None,
    )
    return img


# ──────────────────────────────────────────────────────────────────────────────
# Tile reading — original API (unchanged, used by segmentation/preprocessing)
# ──────────────────────────────────────────────────────────────────────────────

def get_tile(
    img: ImageData,
    level_idx: int,
    channel: int | None,
    y_slice: slice,
    x_slice: slice,
) -> np.ndarray:
    """
    Read a rectangular region from one pyramid level.

    This is the original API; segmentation and preprocessing workflows
    continue to call it directly via get_full_channel_data().
    Supports both the OME-TIFF backend (tifffile + zarr) and the
    SpatialData backend (ZarrV3Array).
    """
    lvl = img.levels[level_idx]

    # 1. Check full-level cache (usually for overview levels)
    if lvl._cache is not None:
        return _slice_array(lvl._cache, img.axes, img.is_rgb, channel, y_slice, x_slice)

    # 2. SpatialData fast-path: ZarrV3Array handles chunked reads directly.
    #    Skip the tifffile level-cache fill (img._tif is None for SpatialData).
    if isinstance(lvl._zarr, ZarrV3Array):
        return lvl._zarr[channel, y_slice, x_slice]

    # 3. If the level is small enough, cache it for future calls (OME-TIFF only)
    n_pixels = 1
    for dim in lvl.shape:
        n_pixels *= dim

    if n_pixels * img.dtype.itemsize < 128 * 1024 * 1024 and img._tif is not None:
        lvl._cache = img._tif.series[0].levels[level_idx].asarray()
        return _slice_array(lvl._cache, img.axes, img.is_rgb, channel, y_slice, x_slice)

    # 4. True lazy access via tifffile-backed zarr store (OME-TIFF only)
    if lvl._zarr is not None:
        try:
            return _slice_array(lvl._zarr, img.axes, img.is_rgb, channel, y_slice, x_slice)
        except Exception as exc:
            print(f"[Opal] Zarr read fallback: {exc}")
            pass  # fallback to full-page read

    # 5. Fallback: full-page read (very slow for large compressed images)
    if img.is_rgb:
        page = lvl._pages[0]
        try:
            return page.asarray(key=None)[y_slice, x_slice]
        except Exception:
            return page.asarray()[y_slice, x_slice]
    else:
        if channel is not None and channel < len(lvl._pages):
            page = lvl._pages[channel]
            return page.asarray()[y_slice, x_slice]
        else:
            return np.zeros(
                (y_slice.stop - y_slice.start, x_slice.stop - x_slice.start),
                dtype=img.dtype,
            )


# ──────────────────────────────────────────────────────────────────────────────
# Cached tile API — NEW, used by the new renderer
# ──────────────────────────────────────────────────────────────────────────────

def get_cached_tile(
    cache: TileCache,
    img: ImageData,
    level_idx: int,
    channel: int | None,
    tile_row: int,
    tile_col: int,
    tile_size: int,
) -> np.ndarray:
    """
    Return a [tile_size, tile_size] (or smaller at edges) decoded array for
    one tile of the image pyramid, using the LRU tile cache.

    channel=None is used for RGB images (returns [H, W, 3/4]).
    """
    key = (level_idx, channel, tile_row, tile_col, tile_size)
    cached = cache.get(key)
    if cached is not None:
        return cached

    lvl = img.levels[level_idx]
    lh, lw = _get_yx(lvl.shape, img.axes, img.is_rgb)

    y0 = tile_row * tile_size
    x0 = tile_col * tile_size
    y1 = min(y0 + tile_size, lh)
    x1 = min(x0 + tile_size, lw)

    data = get_tile(img, level_idx, channel, slice(y0, y1), slice(x0, x1))
    # Ensure contiguous C array for fast numpy ops
    data = np.ascontiguousarray(data)
    cache.put(key, data)
    return data


# ──────────────────────────────────────────────────────────────────────────────
# Pyramid level selection
# ──────────────────────────────────────────────────────────────────────────────

def best_level_for_zoom(img: ImageData, screen_pixels_per_image_pixel: float) -> int:
    """
    Return the COARSEST pyramid level that still provides enough resolution
    for the current screen density.  Using a coarser level when zoomed out
    dramatically reduces how many pixels need to be read and composited.

    "Enough resolution": one level-pixel must cover no more than one
    screen-pixel worth of image data, i.e. (1 / downsample) >= spp.

    We iterate finest → coarsest, keep updating `best` as long as the
    condition holds, and stop as soon as a level is too coarse.  This
    returns the last (coarsest) level that still satisfies the criterion.
    """
    if screen_pixels_per_image_pixel >= 1.0:
        return 0  # Zoomed in past 1:1 — must use full-resolution level.

    best = 0  # fallback: finest level is always acceptable
    for lvl in img.levels:
        # Allow up to 25% sub-sampling before dropping to a coarser level to load faster.
        # This matches QuPath's behavior of favoring render speed during interactions.
        if 1.0 / lvl.downsample >= screen_pixels_per_image_pixel * 0.75:
            best = lvl.index  # still good enough — try the next coarser level
        else:
            break             # this level is too coarse — stop
    return best


# ──────────────────────────────────────────────────────────────────────────────
# Brightfield (RGB) helpers
# ──────────────────────────────────────────────────────────────────────────────

def rgb_display_level(img: ImageData, max_edge: int = 8192) -> int:
    """Finest pyramid level whose longest edge fits within *max_edge*.

    A whole-slide brightfield scan is routinely tens of gigapixels, far too much
    to hold as a single displayable image, so the viewer shows a pyramid level
    instead. Levels run finest → coarsest, so the first that fits is the most
    detailed one that does; if none fit, the coarsest is the best available.
    """
    for lvl in img.levels:
        h, w = _get_yx(lvl.shape, img.axes, img.is_rgb)
        if max(h, w) <= max_edge:
            return lvl.index
    return img.levels[-1].index


def read_rgb(img: ImageData, level: int | None = None,
             max_edge: int = 8192) -> tuple[np.ndarray, int]:
    """Read one whole pyramid level of an RGB image as (H, W, 3) uint8.

    Returns the array and the level it came from, so the caller can relate the
    pixels back to full-resolution coordinates.
    """
    if not img.is_rgb:
        raise ValueError("read_rgb requires an RGB image")
    if level is None:
        level = rgb_display_level(img, max_edge)
    level = max(0, min(level, len(img.levels) - 1))

    h, w = _get_yx(img.levels[level].shape, img.axes, img.is_rgb)
    arr = np.asarray(get_tile(img, level, None, slice(0, h), slice(0, w)))
    return _as_rgb8(arr), level


def _as_rgb8(arr: np.ndarray) -> np.ndarray:
    """Coerce a raster to contiguous (H, W, 3) uint8."""
    arr = np.asarray(arr)
    if arr.ndim == 2:                       # greyscale scan
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim != 3:
        raise ValueError(f"expected a 2-D or 3-D raster, got shape {arr.shape}")
    if arr.shape[-1] > 3:                   # drop alpha / extra samples
        arr = arr[..., :3]
    elif arr.shape[-1] < 3:
        arr = np.repeat(arr[..., :1], 3, axis=-1)

    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        top = float(arr.max())
        # 16-bit scans and float scans both land here; scale by the actual range
        # rather than assuming a fixed bit depth.
        scale = 255.0 / top if top > 0 else 1.0
        arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

def _slice_array(data, axes, is_rgb, channel, y_slice, x_slice):
    """Slice a standard CZYX/YXC array."""
    ax_map = {a: i for i, a in enumerate(axes)}
    full_slice = [slice(None)] * data.ndim
    if 'Y' in ax_map:
        full_slice[ax_map['Y']] = y_slice
    if 'X' in ax_map:
        full_slice[ax_map['X']] = x_slice

    if is_rgb:
        return data[tuple(full_slice)]
    else:
        if 'C' in ax_map:
            full_slice[ax_map['C']] = channel
        elif 'S' in ax_map:
            full_slice[ax_map['S']] = channel
        elif data.ndim == 3:
            return data[channel, y_slice, x_slice]
        res = data[tuple(full_slice)]
        if res.ndim > 2:
            res = np.squeeze(res)
            while res.ndim > 2:
                res = res[0]
        return res


def _get_yx(shape: tuple, axes: str, is_rgb: bool) -> tuple:
    """Return (height, width) from a shape tuple."""
    if axes and "Y" in axes and "X" in axes:
        yi = axes.index("Y")
        xi = axes.index("X")
        return shape[yi], shape[xi]
    if is_rgb:
        return shape[0], shape[1]
    if len(shape) == 2:
        return shape[0], shape[1]
    if len(shape) == 3:
        return shape[1], shape[2]  # Assume CYX
    return shape[-2], shape[-1]


def _extract_channel_names(tif: tifffile.TiffFile, base_shape: tuple, axes: str) -> list:
    """Pull channel names from OME-XML, falling back to Channel 0, 1, …"""
    n_channels = _get_num_channels(base_shape, axes)
    try:
        ome_xml = tif.ome_metadata
        if ome_xml:
            root = ET.fromstring(ome_xml)
            ns = {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}
            channels = root.findall(".//ome:Channel", ns)
            if not channels:
                channels = root.findall(".//{*}Channel")
            names = []
            for ch in channels[:n_channels]:
                name = ch.get("Name") or ch.get("ID") or f"Channel {len(names)}"
                names.append(name)
            if len(names) == n_channels:
                return names
    except Exception:
        pass
    # ImageJ hyperstacks keep a label per slice, channels varying fastest.
    try:
        labels = (tif.imagej_metadata or {}).get("Labels")
        if labels and len(labels) >= n_channels:
            names = [str(x).strip() for x in labels[:n_channels]]
            if all(names):
                return names
    except Exception:
        pass
    # Other tools (e.g. steinbock, MCD exports) name each page.
    try:
        pages = tif.series[0].pages
        if len(pages) == n_channels and n_channels > 1:
            names = []
            for page in pages:
                tag = page.tags.get("PageName") if page is not None else None
                names.append(str(tag.value).strip() if tag is not None else "")
            if all(names):
                return names
    except Exception:
        pass
    return [f"Channel {i}" for i in range(n_channels)]


def _get_num_channels(shape: tuple, axes: str) -> int:
    if axes and "C" in axes:
        return shape[axes.index("C")]
    if axes and "S" in axes:   # channels stored as samples of one page
        return shape[axes.index("S")]
    if len(shape) == 2:
        return 1
    if len(shape) == 3:
        return shape[0]    # assume CYX
    if len(shape) >= 4:
        return shape[1]    # assume TCYX
    return 1
