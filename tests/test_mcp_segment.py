"""Segmentation through the MCP server (area 2) against the GUI.

The GUI and the server run the same segmentation code: watershed gives the same
labels in every area and target mode; a deep-learning model gives the same
cells within a tolerance (count within 2%, >= 90% matched at IoU >= 0.5).

Run directly: python tests/test_mcp_segment.py
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import _gui_driver as gui  # noqa: E402
from test_mcp_server import server_env, write_test_image  # noqa: E402

try:
    import mcp  # noqa: F401
    HAVE_MCP = True
except ImportError:
    HAVE_MCP = False

POLY = [(30.2, 20.7), (220.6, 35.1), (260.9, 170.3), (120.4, 260.6), (25.8, 200.2)]
RECT = [(250, 10), (380, 10), (380, 120), (250, 120)]
WS = dict(labeller="voronoi", spot_sigma=2.0, outline_sigma=2.0, threshold=1.0, min_mean_intensity=0.1)


def iou_match(a, b):
    a, b = a.astype(np.int64), b.astype(np.int64)
    both = (a.ravel() > 0) & (b.ravel() > 0)
    pairs, inter = np.unique(np.stack([a.ravel()[both], b.ravel()[both]]), axis=1, return_counts=True)
    aa, bb = np.bincount(a.ravel()), np.bincount(b.ravel())
    iou = inter / (aa[pairs[0]] + bb[pairs[1]] - inter)
    n_a, n_b = int((aa[1:] > 0).sum()), int((bb[1:] > 0).sum())
    return len(set(pairs[0][iou >= 0.5].tolist())) / max(1, n_a), n_a, n_b


class GuiAndServerAgree(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.image = cls.tmp / "nuclei.ome.tif"
        write_test_image(cls.image)

    def gui_run(self, w, params):
        before = w._channel_model.rowCount()
        gui.segment(w, params)
        return w._channel_model.channel(w._channel_model.rowCount() - 1).mask_data, before

    def test_watershed_in_every_area_and_target_mode(self):
        from PySide6.QtCore import QPointF, QRectF
        from opal_studio.core.dataset import Area, Dataset, run_segmentation
        from opal_studio.core.source import open_path

        w = gui.window()
        w._load_image(str(self.image))
        gui.settle()
        d = gui.find(w, "191Ir_DNA", "channel")
        w._on_region_drawn([QPointF(x, y) for x, y in POLY])
        w._on_region_drawn([QPointF(x, y) for x, y in RECT])
        gui.settle()
        r1 = gui.find(w, "Region1", "region")
        for i in range(w._channel_model.rowCount()):
            w._channel_model.channel(i).selected = (i == r1)
        base = dict(method="watershed", channel_indices=[d], **WS)

        src, _ = open_path(self.image)
        ds = Dataset.from_source(src)
        dna = ds.layers[0]

        def server(params, area=None, existing=None):
            out, _, _ = run_segmentation(ds, [dna], "watershed", params, area=area, existing=existing)
            return out[0][0]

        full, _ = self.gui_run(w, base)
        np.testing.assert_array_equal(server(WS), full)
        g, _ = self.gui_run(w, dict(base, region_mode="selected_region", region_channel_index=r1))
        np.testing.assert_array_equal(server(WS, Area.of_regions([POLY], True)), g)
        g, _ = self.gui_run(w, dict(base, region_mode="regions"))
        np.testing.assert_array_equal(server(WS, Area.of_regions([POLY, RECT], False)), g)
        w._canvas._viewport = QRectF(40.3, 55.8, 210.0, 120.0)
        box = Area.of_box(40.3, 55.8, 210.0, 120.0)
        g, _ = self.gui_run(w, dict(base, region_mode="visible"))
        np.testing.assert_array_equal(server(WS, box), g)

        target = gui.find(w, "Watershed", "mask")
        existing = w._channel_model.channel(target).mask_data.copy()
        gui.segment(w, dict(base, spot_sigma=3.0, region_mode="selected_region", region_channel_index=r1,
                            target_mode="overwrite", target_mask_index=target))
        np.testing.assert_array_equal(
            server(dict(WS, spot_sigma=3.0), Area.of_regions([POLY], True), existing=existing.copy()),
            w._channel_model.channel(target).mask_data)
        existing = w._channel_model.channel(target).mask_data.copy()
        gui.segment(w, dict(base, labeller="gauss", region_mode="visible", target_mode="overwrite",
                            target_mask_index=target))
        np.testing.assert_array_equal(
            server(dict(WS, labeller="gauss"), box, existing=existing.copy()),
            w._channel_model.channel(target).mask_data)
        src.close()

    @unittest.skipUnless(HAVE_MCP, "needs the mcp extra")
    def test_stardist_through_the_server_matches_the_gui(self):
        from mcp import Client, StdioServerParameters
        from opal_studio import project_io

        w = gui.window()
        w._load_image(str(self.image))
        gui.settle()
        d = gui.find(w, "191Ir_DNA", "channel")
        ref, _ = self.gui_run(w, dict(method="stardist", channel_indices=[d], model_name="2D_versatile_fluo",
                                      model_folder="2D_versatile_fluo", use_default_thresh=True,
                                      prob_thresh=0.5, nms_thresh=0.3))
        store = self.tmp / "stardist.zarr"
        params = StdioServerParameters(command=sys.executable, args=["-m", "opal_studio.mcp_server"],
                                       env=server_env(), cwd=str(self.tmp))

        async def run():
            async with Client(params) as c:
                r = await c.call_tool("open_data", {"path": str(self.image)})
                self.assertFalse(r.is_error)
                r = await c.call_tool("segment", {"channels": ["DNA"], "method": "stardist",
                                                  "wait_seconds": 0})
                text = r.content[0].text
                self.assertIn("Started job", text)
                job = text.split("job ")[1].split(" ")[0]
                for _ in range(20):
                    r = await c.call_tool("job", {"id": job, "action": "wait", "wait_seconds": 60})
                    if "done" in r.content[0].text or "failed" in r.content[0].text:
                        break
                self.assertIn("Created mask", r.content[0].text, r.content[0].text)
                r = await c.call_tool("save_project", {"path": str(store)})
                self.assertFalse(r.is_error, r.content[0].text)

        asyncio.run(run())
        got = project_io.load_project(store).labels["StarDist"]
        frac, n_ref, n_got = iou_match(ref, got)
        self.assertLessEqual(abs(n_ref - n_got), max(2, 0.02 * n_ref))
        self.assertGreaterEqual(frac, 0.9)

    @unittest.skipUnless(HAVE_MCP, "needs the mcp extra")
    def test_input_rules_models_and_cancel(self):
        from mcp import Client
        from opal_studio.mcp_server.server import build_server

        async def run():
            async with Client(build_server()) as c:
                async def call(tool, args, error=False):
                    r = await c.call_tool(tool, args)
                    body = "\n".join(x.text for x in r.content if getattr(x, "text", None))
                    self.assertEqual(bool(r.is_error), error, body)
                    return body
                await call("open_data", {"path": str(self.image)})
                self.assertIn("brightfield RGB", await call(
                    "segment", {"channels": ["DNA"], "method": "stardist", "model": "2D_versatile_he"}, True))
                self.assertIn("not a brightfield", await call(
                    "segment", {"channels": ["rgb"], "method": "stardist"}, True))
                self.assertIn("one channel", await call(
                    "segment", {"channels": ["DNA", "CD3"], "method": "cellpose"}, True))
                self.assertIn("no model", await call(
                    "segment", {"channels": ["DNA"], "method": "cellpose", "model": "nope"}, True))
                self.assertIn("area='box' needs", await call(
                    "segment", {"channels": ["DNA"], "area": "box"}, True))
                out = await call("list_models", {})
                for m in ("stardist:", "cellpose:", "omnipose:", "instanseg:", "mesmer:", "maskrcnn:",
                          "hoverfast:"):
                    self.assertIn(m, out)
                out = await call("download_models", {"models": ["stardist/IMC"]})
                self.assertIn("installed at", out)
                out = await call("segment", {"channels": ["DNA"], "method": "cellpose", "wait_seconds": 0})
                job = out.split("job ")[1].split(" ")[0]
                await call("job", {"id": job, "action": "cancel"})
                out = await call("job", {"id": job, "action": "wait", "wait_seconds": 60})
                self.assertIn("cancelled", out)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main(verbosity=2)
