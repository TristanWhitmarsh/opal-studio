"""Rendering for the agent (core.render and the render tool).

The image part must be what the GUI's viewer draws: the same pixels at every
pyramid level, for colour channels, derived channels and filled overlays.

Run directly: python tests/test_render.py
"""

from __future__ import annotations

import asyncio
import base64
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

try:
    import mcp  # noqa: F401
    HAVE_MCP = True
except ImportError:
    HAVE_MCP = False


def _write_pyramid(path, data):
    import tifffile
    with tifffile.TiffWriter(path, bigtiff=True, ome=True) as tw:
        opts = dict(tile=(128, 128), compression="zlib")
        tw.write(data, subifds=2, metadata={"axes": "CYX", "Channel": {"Name": ["A", "B", "C"]}}, **opts)
        tw.write(data[:, ::2, ::2], subfiletype=1, **opts)
        tw.write(data[:, ::4, ::4], subfiletype=1, **opts)


def _labels(h, w, n, rng, size=9):
    lab = np.zeros((h, w), np.int32)
    for i in range(1, n + 1):
        y, x = rng.integers(0, h - size), rng.integers(0, w - size)
        lab[y:y + size, x:x + size] = i
    return lab


class Fixture:
    @classmethod
    def make(cls):
        rng = np.random.default_rng(5)
        cls.tmp = Path(tempfile.mkdtemp())
        cls.data = rng.integers(0, 3000, (3, 700, 900)).astype(np.uint16)
        cls.path = cls.tmp / "pyr.ome.tif"
        _write_pyramid(cls.path, cls.data)
        cls.derived = rng.random((700, 900)).astype(np.float32) * 5
        cls.mask = _labels(700, 900, 300, rng)
        cls.cells = _labels(700, 900, 250, rng, 11)
        cls.pos_lut = rng.integers(0, 3, cls.cells.max() + 1).astype(np.uint8)
        cls.pos_lut[0] = 0
        cls.type_mask = (_labels(700, 900, 80, rng, 15) > 0).astype(np.int32)

    @classmethod
    def dataset(cls):
        from opal_studio.core.dataset import Dataset, Layer
        from opal_studio.core.source import open_path
        src, _ = open_path(cls.path)
        ds = Dataset.from_source(src)
        ds.layers.append(Layer("D", "derived", data=cls.derived))
        ds.layers.append(Layer("M", "mask", data=cls.mask))
        ds.layers.append(Layer("P", "positivity", data=cls.cells, pos_lut=cls.pos_lut, source_marker="A"))
        ds.layers.append(Layer("T", "type", data=cls.type_mask, color=(200, 120, 30)))
        for i, l in enumerate(ds.layers):
            l.id = f"L{i + 1}"
        return ds


class GuiEquivalence(unittest.TestCase, Fixture):
    """core.render's image == image_renderer.render_viewport_tiled's."""

    @classmethod
    def setUpClass(cls):
        import _gui_driver as gui
        gui.app()
        cls.make()

    def test_same_pixels_as_the_gui_at_every_level(self):
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QColor
        from opal_studio.channel_model import Channel
        from opal_studio.core import render as R
        from opal_studio.image_loader import TileCache, open_image
        from opal_studio.image_renderer import render_viewport_tiled

        limits = [(100.0, 2500.0), (0.0, 1800.0), (300.0, 2900.0)]
        colours = [(255, 0, 0), (0, 200, 90), (40, 60, 255)]
        alpha = 0.6
        img = open_image(self.path)
        gui_channels = [Channel(name=n, color=QColor(*c), data_min=lo, data_max=hi, index=i)
                        for i, (n, (lo, hi), c) in enumerate(zip("ABC", limits, colours))]
        gui_channels.append(Channel(name="D", color=QColor(255, 255, 255), data_min=0.5, data_max=4.0,
                                    index=-1, is_processed=True, processed_data=self.derived))
        gui_channels += [
            Channel(name="T", color=QColor(200, 120, 30), is_type_mask=True, mask_data=self.type_mask,
                    range_max=alpha, index=-1),
            Channel(name="M", color=QColor(255, 255, 255), is_mask=True, mask_data=self.mask,
                    range_max=alpha, index=-1),
            Channel(name="P", color=QColor(255, 255, 255), is_cell_mask=True, mask_data=self.cells,
                    pos_lut=self.pos_lut, range_max=alpha, index=-1),
        ]
        ds = self.dataset()
        by = {l.name: l for l in ds.layers}
        checked = 0
        for level, window in ((0, (130, 70, 300, 210)), (1, (0, 0, 900, 700)), (1, (333, 101, 401, 377)),
                              (2, (0, 0, 900, 700)), (2, (17, 251, 600, 300))):
            qimg, _ = render_viewport_tiled(TileCache(), img, gui_channels, level, QRectF(*window), 1.3)
            ptr = qimg.constBits()
            gui_rgb = np.frombuffer(ptr, np.uint8).reshape(qimg.height(), qimg.width(), 4)[..., :3]

            view = R.plan_view(ds, window, size=4096 if level == 0 else 1568, level=level)
            view.enlarge = 1
            covs = []
            for name, (lo, hi), c in zip("ABC", limits, colours):
                raw, _ = R.read_layer(view, ds, by[name])
                covs.append((R.normalise(raw, lo, hi), c, 1.0))
            raw, _ = R.read_layer(view, ds, by["D"])
            covs.append((R.normalise(raw, 0.5, 4.0), (255, 255, 255), 1.0))
            canvas = R.composite(covs, 1.3)
            R.apply_fills(canvas, view, ds, [by["T"], by["M"], by["P"]], alpha)
            ours = R.to_uint8(canvas)
            self.assertEqual(ours.shape, gui_rgb.shape, f"level {level} {window}")
            diff = np.abs(ours.astype(int) - gui_rgb.astype(int))
            self.assertEqual(int(diff.max()), 0,
                             f"level {level} {window}: {int((diff > 0).sum())} values differ")
            checked += 1
        self.assertEqual(checked, 5)


class Views(unittest.TestCase, Fixture):

    @classmethod
    def setUpClass(cls):
        cls.make()

    def test_level_choice_resampling_and_enlarging(self):
        from opal_studio.core import render as R
        from opal_studio.core.dataset import Dataset
        from opal_studio.core.source import ArraySource
        ds = self.dataset()
        v = R.plan_view(ds, None, size=1024)           # 900 px fits level 0
        self.assertEqual((v.level, v.block), (0, 1))
        v = R.plan_view(ds, None, size=300)            # level 2 is 225 x 175
        self.assertEqual((v.level, v.block, v.notes), (2, 1, []))
        v = R.plan_view(ds, None, size=128)            # nothing fits: resample, and say so
        self.assertEqual(v.level, 2)
        self.assertGreater(v.block, 1)
        self.assertIn("RESAMPLED", v.notes[0])
        v = R.plan_view(ds, (10, 10, 100, 60), size=1024)
        self.assertEqual((v.level, v.enlarge), (0, 8))
        self.assertEqual(v.out_shape, (480, 800))
        flat = Dataset.from_source(ArraySource(self.data, ["A", "B", "C"]))
        v = R.plan_view(flat, None, size=300)
        self.assertIn("no pyramid", v.notes[0])

    def test_limits(self):
        from opal_studio.core import render as R
        ds = self.dataset()
        stats = R.image_stats(ds, ds.layers[0])
        crop = np.arange(100, dtype=np.float32)
        lo, hi, how = R.resolve_limits(["0%", "95%"], stats, crop, "crop")
        self.assertAlmostEqual(hi, float(np.percentile(crop, 95)), places=4)
        self.assertIn("this crop", how)
        lo, hi, how = R.resolve_limits(["0%", "95%"], stats, crop, "image")
        self.assertAlmostEqual(hi, stats.percentile(95), places=3)
        lo, hi, how = R.resolve_limits([10, 40], stats, crop, "image")
        self.assertEqual((lo, hi), (10.0, 40.0))
        lo, hi, how = R.resolve_limits(None, stats, crop, "image", saved=(5.0, 50.0))
        self.assertEqual((lo, hi), (5.0, 50.0))
        self.assertIn("project", how)
        with self.assertRaises(ValueError):
            R.resolve_limits(["150%", 1], stats, crop, "image")

    def test_outlines_land_on_their_objects(self):
        from opal_studio.core import render as R
        from opal_studio.core.dataset import Dataset, Layer
        from opal_studio.core.source import ArraySource
        lab = np.zeros((100, 100), np.int32)
        lab[40:50, 20:30] = 7
        ds = Dataset.from_source(ArraySource(np.zeros((1, 100, 100), np.uint16), ["A"]))
        layer = Layer("M", "mask", data=lab)
        view = R.plan_view(ds, (10, 30, 40, 40), size=400)     # enlarged 8x (the most)
        self.assertEqual(view.enlarge, 8)
        paths, _ = R.outline_paths(view, ds, layer.labels())
        (lid, pts), = paths
        xs, ys = zip(*pts)
        # Pixel centres 20.5..29.5 / 40.5..49.5, shifted by the box, times 8.
        self.assertAlmostEqual(min(xs), 84.0)
        self.assertAlmostEqual(max(xs), 156.0)
        self.assertAlmostEqual(min(ys), 84.0)
        self.assertAlmostEqual(max(ys), 156.0)


@unittest.skipUnless(HAVE_MCP, "needs the mcp extra")
class Tool(unittest.TestCase, Fixture):

    @classmethod
    def setUpClass(cls):
        cls.make()

    def test_render_tool(self):
        from mcp import Client
        from PIL import Image
        from opal_studio.mcp_server.server import build_server
        empty = self.tmp / "empty.ome.tif"
        data = self.data.copy()
        data[:, :200, :200] = 0
        _write_pyramid(empty, data)

        async def run():
            async with Client(build_server()) as cl:
                async def call(args, error=False):
                    r = await cl.call_tool("render", args)
                    texts = [c.text for c in r.content if getattr(c, "text", None)]
                    imgs = [c for c in r.content if getattr(c, "data", None)]
                    self.assertEqual(bool(r.is_error), error, texts)
                    return "\n".join(texts), imgs
                await cl.call_tool("open_data", {"path": str(empty)})
                text, imgs = await call({"channels": ["A"]})
                self.assertEqual(len(imgs), 1)
                self.assertEqual(imgs[0].mime_type, "image/png")
                im = Image.open(io.BytesIO(base64.b64decode(imgs[0].data)))
                self.assertLessEqual(max(im.size), 1100)
                self.assertIn("Pyramid level 0 of 3", text)
                text, imgs = await call({"channels": ["A", "B"], "box": [0, 0, 150, 150]})
                self.assertIn("A looks empty here", text)
                self.assertIn("B looks empty here", text)
                text, _ = await call({"channels": ["A"], "box": [400, 300, 100, 100],
                                      "limits": {"A": ["0%", "95%"]}, "basis": "crop"})
                self.assertIn("of this crop", text)
                self.assertIn("enlarged", text)
                text, _ = await call({"channels": ["A"], "size": 200})
                self.assertIn("level 2", text)
                await call({"channels": ["A"], "limits": {"B": [0, 1]}}, error=True)
                await call({"channels": ["A"], "level": 7}, error=True)
                await call({}, error=True)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main(verbosity=2)
