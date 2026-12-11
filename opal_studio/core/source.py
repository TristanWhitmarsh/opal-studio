"""Where a dataset's pixels come from.

A *source* is anything that can say how big the image is, name its channels and
read a window of one channel at full resolution. The rest of the core works on
that interface only, so it does not care whether the pixels come from a lazily
read OME-TIFF or SpatialData store, or from arrays already in memory (a test, or
a running GUI handing its data over).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional, Protocol

import numpy as np


class ChannelSource(Protocol):
    """Read access to one 2-D multichannel image at full resolution."""

    description: str              # e.g. the file name, for summaries
    height: int
    width: int
    channel_names: list[str]
    dtype: np.dtype
    pixel_size: Optional[float]   # micrometres per pixel, if the file says
    is_rgb: bool                  # a brightfield RGB scan (no marker channels)

    def read(self, channel: int, ys: slice, xs: slice) -> np.ndarray:
        """Raw values of *channel* in the window ys × xs (full-resolution pixels)."""

    def close(self) -> None:
        """Release file handles."""


# ──────────────────────────────────────────────────────────────────────────────
# Opal Studio's image loader (OME-TIFF / TIFF / PNG…, SpatialData)
# ──────────────────────────────────────────────────────────────────────────────

class ImageDataSource:
    """A source backed by ``image_loader.ImageData``: pyramidal and lazy.

    Only the windows asked for are read, from the full-resolution level, through
    the same reader the GUI uses (``image_loader.get_tile``).
    """

    def __init__(self, img, description: str, pixel_size: Optional[float] = None, *,
                 backend: str = "ome-tiff", image_name: Optional[str] = None,
                 slice_index: Optional[int] = None):
        from opal_studio.image_loader import _get_yx
        self._img = img
        self.description = description
        # What a project needs to refer back to this image (see reference()).
        self.path = Path(img.path)
        self.backend = backend
        self.image_name = image_name
        self.slice_index = slice_index
        self.height, self.width = (int(v) for v in _get_yx(img.base_shape, img.axes, img.is_rgb))
        self.is_rgb = bool(img.is_rgb)
        self.channel_names = [] if self.is_rgb else list(img.channel_names)
        self.dtype = np.dtype(img.dtype)
        self.pixel_size = pixel_size

    @property
    def n_levels(self) -> int:
        return len(self._img.levels)

    def level_shape(self, level: int) -> tuple[int, int]:
        from opal_studio.image_loader import _get_yx
        info = self._img.levels[level]
        return tuple(int(v) for v in _get_yx(info.shape, self._img.axes, self._img.is_rgb))

    def level_downsample(self, level: int) -> float:
        """How many full-resolution pixels one pixel of *level* spans."""
        return float(self._img.levels[level].downsample)

    def read(self, channel: int, ys: slice, xs: slice, level: int = 0) -> np.ndarray:
        """Read only the window, from the file's chunked store.

        Not through get_tile: for the viewer, get_tile loads a whole level of up
        to 128 MB into memory on first use and keeps it there. Here only the
        chunks under the window are read. *level* is a pyramid level (0 = full
        resolution); the window is in that level's pixels.
        """
        from opal_studio.image_loader import ZarrV3Array, _slice_array, get_tile
        if self.is_rgb:
            raise ValueError("a brightfield RGB scan has no marker channels to read")
        if not 0 <= channel < len(self.channel_names):
            raise IndexError(f"channel {channel} out of range")
        img = self._img
        if not 0 <= level < len(img.levels):
            raise IndexError(f"level {level} out of range: the image has {len(img.levels)}")
        info = img.levels[level]
        if info._cache is not None:          # already in memory (PNG, JPEG, ...)
            return np.asarray(_slice_array(info._cache, img.axes, img.is_rgb, channel, ys, xs))
        if isinstance(info._zarr, ZarrV3Array):           # SpatialData
            return np.asarray(info._zarr[channel, ys, xs])
        if info._zarr is not None:                        # TIFF through tifffile's zarr store
            try:
                return np.asarray(_slice_array(info._zarr, img.axes, img.is_rgb, channel, ys, xs))
            except Exception:
                pass
        return np.asarray(get_tile(img, level, channel, ys, xs))

    def read_rgb(self, ys: slice, xs: slice, level: int = 0) -> np.ndarray:
        """A window of a brightfield RGB scan, (h, w, 3), at full resolution or
        at pyramid *level* (the window in that level's pixels).

        Only the chunks under the window are read (see read). Values as the
        GUI's get_tile(img, level, None, ...) returns them.
        """
        from opal_studio.image_loader import ZarrV3Array, _slice_array, get_tile
        if not self.is_rgb:
            raise ValueError("not a brightfield RGB scan")
        img = self._img
        if not 0 <= level < len(img.levels):
            raise IndexError(f"level {level} out of range: the image has {len(img.levels)}")
        info = img.levels[level]
        rgb = None
        if info._cache is not None:
            rgb = _slice_array(info._cache, img.axes, True, None, ys, xs)
        elif info._zarr is not None and not isinstance(info._zarr, ZarrV3Array):
            try:
                rgb = _slice_array(info._zarr, img.axes, True, None, ys, xs)
            except Exception:
                rgb = None
        if rgb is None:
            rgb = get_tile(img, level, None, ys, xs)
        rgb = np.asarray(rgb)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=-1)
        return rgb[..., :3]

    def reference(self, store_path) -> dict:
        """The source_image block of a project saved at *store_path*."""
        from opal_studio import project_io
        img = self._img
        return project_io.make_source_reference(
            img.path, Path(store_path), backend=self.backend, base_shape=img.base_shape,
            axes=img.axes, channel_names=img.channel_names,
            image_name=self.image_name, slice_index=self.slice_index)

    def close(self) -> None:
        tif = getattr(self._img, "_tif", None)
        if tif is not None:
            try:
                tif.close()
            except Exception:
                pass


class ArraySource:
    """A source over arrays already in memory, shaped (C, H, W)."""

    def __init__(self, data: np.ndarray, channel_names: list[str] | None = None,
                 description: str = "in-memory image", pixel_size: Optional[float] = None):
        data = np.asarray(data)
        if data.ndim == 2:
            data = data[np.newaxis]
        if data.ndim != 3:
            raise ValueError(f"expected (C, H, W), got shape {data.shape}")
        self._data = data
        self.description = description
        self.height, self.width = int(data.shape[1]), int(data.shape[2])
        self.channel_names = list(channel_names or [f"Channel {i}" for i in range(data.shape[0])])
        self.dtype = data.dtype
        self.pixel_size = pixel_size
        self.is_rgb = False

    n_levels = 1

    def level_shape(self, level: int) -> tuple[int, int]:
        if level != 0:
            raise IndexError("an in-memory image has one level")
        return self.height, self.width

    def level_downsample(self, level: int) -> float:
        return 1.0

    def read(self, channel: int, ys: slice, xs: slice, level: int = 0) -> np.ndarray:
        if level != 0:
            raise IndexError("an in-memory image has one level")
        return self._data[channel, ys, xs]

    def close(self) -> None:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# Opening a path
# ──────────────────────────────────────────────────────────────────────────────

def _zarr_folder_kind(path: Path) -> str | None:
    """'project' for an Opal Studio project, 'spatialdata' for another
    SpatialData folder, None for anything else."""
    import json
    try:
        meta = json.loads((path / "zarr.json").read_text())
        if "opal_studio" in meta.get("attributes", {}):
            return "project"
    except Exception:
        pass
    if (path / "images").is_dir():
        return "spatialdata"
    return None


_UM_PER_UNIT = {"µm": 1.0, "um": 1.0, "micrometer": 1.0, "micron": 1.0,
                "nm": 1e-3, "nanometer": 1e-3, "mm": 1e3, "millimeter": 1e3}


def _ome_pixel_size(img) -> Optional[float]:
    """PhysicalSizeX of an OME-TIFF in micrometres, or None."""
    tif = getattr(img, "_tif", None)
    xml = getattr(tif, "ome_metadata", None) if tif is not None else None
    if not xml:
        return None
    m = re.search(r'PhysicalSizeX="([0-9.eE+-]+)"', xml)
    if not m:
        return None
    unit = re.search(r'PhysicalSizeXUnit="([^"]+)"', xml)
    factor = _UM_PER_UNIT.get(unit.group(1) if unit else "µm")
    try:
        value = float(m.group(1)) * factor if factor else None
    except ValueError:
        return None
    return value if value and value > 0 else None


def open_path(path: str | Path, slice_index: int | str | None = None):
    """Open an image file or a SpatialData folder as a source.

    Returns (source, info) where info says what was opened, e.g. the slice of a
    multi-slice SpatialData store. Nothing but metadata is read.
    """
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"{p} does not exist")
    if p.is_file() and p.name.lower() == "zarr.json":
        p = p.parent
    if p.is_dir():
        kind = _zarr_folder_kind(p)
        if kind == "project":
            raise ValueError(f"{p.name} is an Opal Studio project: open it as a project "
                             f"(core.project.dataset_from_project)")
        if kind != "spatialdata":
            raise ValueError(f"{p.name} is neither an image file nor a SpatialData folder")
        from opal_studio.image_loader import open_spatialdata_collection
        collection = open_spatialdata_collection(p)
        names = list(collection.image_names)
        if slice_index is None:
            index = 0
        elif isinstance(slice_index, str) and not slice_index.isdigit():
            if slice_index not in names:
                raise ValueError(f"no image {slice_index!r} in {p.name}; it has {names}")
            index = names.index(slice_index)
        else:
            index = int(slice_index)
            if not 0 <= index < len(names):
                raise ValueError(f"slice {index} out of range: {p.name} has {len(names)}")
        img = collection.open_image(index)
        source = ImageDataSource(img, f"{p.name} [{names[index]}]", backend="spatialdata",
                                 image_name=names[index], slice_index=index)
        return source, {"kind": "spatialdata", "slice": index, "slices": names}
    if slice_index not in (None, 0, "0"):
        raise ValueError("slice only applies to SpatialData folders")
    from opal_studio.image_loader import open_image
    img = open_image(p)
    return ImageDataSource(img, p.name, _ome_pixel_size(img)), {"kind": "image"}


def spatialdata_image_choices(collection) -> list[str]:
    """One line per image of a SpatialData store: name, channels and size.

    Used to ask which image to open when the store holds different images
    rather than slices of one sample (see SpatialDataCollection.are_slices).
    """
    lines = []
    for i, name in enumerate(collection.image_names):
        try:
            info = collection.image_summary(i)
            n_ch = len(info["channels"]) or (info["shape"][0] if info["shape"] else 0)
            h, w = info["yx"]
            lines.append(f"{name}  ({n_ch} channel{'s' if n_ch != 1 else ''}, {w} x {h})")
        except Exception:
            lines.append(name)
    return lines


def spatialdata_masks(collection, image_name: str):
    """Read the label masks of a SpatialData store that belong to *image_name*
    (same pixel grid and coordinate system), as int32 label maps.

    Returns ([(name, labels)], [error text]); a mask that cannot be read is
    reported rather than stopping the others.
    """
    import numpy as np

    masks, errors = [], []
    for name in collection.matching_labels(image_name):
        try:
            labels = collection.read_label(name)
            # Opal's masks are int32. Label ids below 2**31 are the same bits
            # in uint32, so viewing avoids copying a whole-slide mask.
            if labels.dtype == np.uint32 and (labels.size == 0 or labels.max() < 2**31):
                labels = labels.view(np.int32)
            elif labels.dtype != np.int32:
                labels = labels.astype(np.int32)
            masks.append((name, labels))
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return masks, errors
