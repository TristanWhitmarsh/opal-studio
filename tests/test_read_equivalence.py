"""The server's windowed reader returns exactly what the GUI's readers return.

The GUI reads a channel with ImageData.get_full_channel_data(channel, level) or a
window with image_loader.get_tile; the MCP server reads windows through
core.source.ImageDataSource.read, straight from the file's chunked store. They
must agree on every pixel, at every pyramid level, for every file layout the
loader supports.

Run directly: python tests/test_read_equivalence.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opal_studio.core.source import ImageDataSource, open_path  # noqa: E402
from opal_studio.image_loader import get_tile, open_image  # noqa: E402


def windows(h, w):
    """Full image, corners, edges and odd interior windows."""
    return [(0, h, 0, w), (0, min(h, 37), 0, min(w, 53)), (h - min(h, 41), h, w - min(w, 29), w),
            (h // 3, h // 3 + min(h // 2, 300), w // 4, w // 4 + min(w // 2, 260)),
            (1, h - 1, w // 2, w // 2 + 1), (h // 2, h // 2 + 1, 0, w)]


class ReadEquivalence(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(3)
        cls.data = rng.integers(0, 60000, (3, 700, 900), dtype=np.uint16)

    def compare(self, path, levels=None, channels=None):
        """Every window of every channel at every level: server == GUI readers."""
        gui = open_image(path)                  # opened separately: GUI caches must not
        server, _ = open_path(path)             # make the server's read look right
        self.assertIsInstance(server, ImageDataSource)
        n_levels = server.n_levels if levels is None else levels
        self.assertGreaterEqual(server.n_levels, n_levels)
        checked = 0
        for level in range(n_levels):
            h, w = server.level_shape(level)
            for c in channels or range(len(server.channel_names)):
                whole = np.asarray(gui.get_full_channel_data(c, level=level))
                self.assertEqual(whole.shape, (h, w))
                for y0, y1, x0, x1 in windows(h, w):
                    got = server.read(c, slice(y0, y1), slice(x0, x1), level=level)
                    np.testing.assert_array_equal(got, whole[y0:y1, x0:x1],
                                                  err_msg=f"{path.name} L{level} c{c}")
                    tile = np.asarray(get_tile(gui, level, c, slice(y0, y1), slice(x0, x1)))
                    np.testing.assert_array_equal(got, tile)
                    self.assertEqual(got.dtype, whole.dtype)
                    checked += 1
        server.close()
        if getattr(gui, "_tif", None) is not None:
            gui._tif.close()
        return checked

    def test_pyramidal_ome_tiff(self):
        import tifffile
        path = self.tmp / "pyramid.ome.tif"
        with tifffile.TiffWriter(path, bigtiff=True, ome=True) as tw:
            opts = dict(tile=(128, 128), compression="zlib")
            tw.write(self.data, subifds=2, metadata={"axes": "CYX", "Channel": {"Name": ["A", "B", "C"]}},
                     **opts)
            tw.write(self.data[:, ::2, ::2], subfiletype=1, **opts)
            tw.write(self.data[:, ::4, ::4], subfiletype=1, **opts)
        n = self.compare(path, levels=3)
        self.assertGreater(n, 40)

    def test_flat_ome_tiff(self):
        import tifffile
        path = self.tmp / "flat.ome.tif"
        tifffile.imwrite(path, self.data, ome=True, metadata={"axes": "CYX"})
        self.compare(path)

    def test_plain_multipage_tiff(self):
        import tifffile
        path = self.tmp / "pages.tif"
        tifffile.imwrite(path, self.data, photometric="minisblack")   # one grey page per channel
        self.compare(path)

    def test_channels_as_samples(self):
        import tifffile
        path = self.tmp / "samples.tif"
        five = np.moveaxis(np.concatenate([self.data, self.data[:2] // 2]), 0, -1)   # (Y, X, 5)
        tifffile.imwrite(path, five, photometric="minisblack", planarconfig="contig")
        self.compare(path)

    def test_png(self):
        from PIL import Image
        path = self.tmp / "grey.png"
        Image.fromarray((self.data[0] >> 8).astype(np.uint8)).save(path)
        self.compare(path)

    def test_spatialdata_multiscale(self):
        from numcodecs import Zstd
        root = self.tmp / "sections.zarr"
        group = root / "images" / "s001"
        levels = [self.data, self.data[:, ::2, ::2]]
        chunk = (3, 160, 200)
        (root / "zarr.json").parent.mkdir(parents=True, exist_ok=True)
        (root / "zarr.json").write_text(json.dumps({
            "attributes": {"spatialdata_attrs": {"version": "0.2"}},
            "zarr_format": 3, "node_type": "group"}))
        (root / "images").mkdir(exist_ok=True)
        (root / "images" / "zarr.json").write_text(json.dumps(
            {"attributes": {}, "zarr_format": 3, "node_type": "group"}))
        group.mkdir(parents=True)
        (group / "zarr.json").write_text(json.dumps({
            "attributes": {"ome": {
                "omero": {"channels": [{"label": n} for n in ("A", "B", "C")]},
                "multiscales": [{
                    "axes": [{"name": "c", "type": "channel"}, {"name": "y", "type": "space"},
                             {"name": "x", "type": "space"}],
                    "datasets": [{"path": str(i), "coordinateTransformations": [
                        {"type": "scale", "scale": [1.0, 2.0 ** i, 2.0 ** i]}]}
                        for i in range(len(levels))]}]}},
            "zarr_format": 3, "node_type": "group"}))
        for i, arr in enumerate(levels):
            adir = group / str(i)
            adir.mkdir()
            (adir / "zarr.json").write_text(json.dumps({
                "shape": list(arr.shape), "data_type": "uint16",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(chunk)}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 0,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}},
                           {"name": "zstd", "configuration": {"level": 0, "checksum": False}}],
                "attributes": {}, "zarr_format": 3, "node_type": "array",
                "storage_transformers": []}))
            _, H, W = arr.shape
            for yc in range(-(-H // chunk[1])):
                for xc in range(-(-W // chunk[2])):
                    block = np.zeros(chunk, dtype=np.uint16)
                    part = arr[:, yc * chunk[1]:(yc + 1) * chunk[1], xc * chunk[2]:(xc + 1) * chunk[2]]
                    block[:, :part.shape[1], :part.shape[2]] = part
                    cpath = adir / "c" / "0" / str(yc) / str(xc)
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    cpath.write_bytes(Zstd(level=0).encode(np.ascontiguousarray(block).tobytes()))

        from opal_studio.image_loader import open_spatialdata_collection
        gui = open_spatialdata_collection(root).open_image(0)
        server, info = open_path(root)
        self.assertEqual(info["kind"], "spatialdata")
        self.assertEqual(server.n_levels, 2)
        for level in range(2):
            h, w = server.level_shape(level)
            for c in range(3):
                whole = np.asarray(gui.get_full_channel_data(c, level=level))
                np.testing.assert_array_equal(whole, levels[level][c])
                for y0, y1, x0, x1 in windows(h, w):
                    got = server.read(c, slice(y0, y1), slice(x0, x1), level=level)
                    np.testing.assert_array_equal(got, whole[y0:y1, x0:x1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
