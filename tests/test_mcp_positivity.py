"""Regions, measurements and cell positivity through the MCP server (area 4),
against the GUI.

Run directly: python tests/test_mcp_positivity.py
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import _gui_driver as gui  # noqa: E402
from test_mcp_server import write_test_image  # noqa: E402

try:
    import mcp  # noqa: F401
    HAVE_MCP = True
except ImportError:
    HAVE_MCP = False

WS = dict(labeller="voronoi", spot_sigma=2.0, outline_sigma=2.0, threshold=1.0, min_mean_intensity=0.1)
POLY = [[30.2, 20.7], [220.6, 35.1], [260.9, 170.3], [120.4, 260.6], [25.8, 200.2]]


def gui_positivity(w):
    cm = w._channel_model
    return {cm.channel(i).source_marker: cm.channel(i).pos_lut
            for i in range(cm.rowCount()) if cm.channel(i).is_cell_mask}


@unittest.skipUnless(HAVE_MCP, "needs the mcp extra")
class Positivity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.image = cls.tmp / "nuclei.ome.tif"
        write_test_image(cls.image)

    def gui_state(self):
        from PySide6.QtCore import QPointF
        w = gui.window()
        w._load_image(str(self.image))
        gui.settle()
        d = gui.find(w, "191Ir_DNA", "channel")
        gui.segment(w, dict(method="watershed", channel_indices=[d], **WS))
        w._run_mask_expansion(dict(tool="expansion_watershed", mask_index=gui.find(w, "Watershed", "mask"),
                                   expansion_pixels=3))
        gui.settle()
        w._on_region_drawn([QPointF(x, y) for x, y in POLY + [POLY[0]]])
        gui.settle()
        return w

    def server_session(self, steps):
        """Run (tool, args) steps on a fresh server; returns the replies."""
        from mcp import Client
        from opal_studio.mcp_server.server import build_server
        replies = []

        async def run():
            async with Client(build_server()) as c:
                for tool, args, error in steps:
                    r = await c.call_tool(tool, args)
                    body = "\n".join(x.text for x in r.content if getattr(x, "text", None))
                    self.assertEqual(bool(r.is_error), error, f"{tool}: {body}")
                    replies.append(body)
        asyncio.run(run())
        return replies

    def base_steps(self, store):
        return [("open_data", {"path": str(self.image)}, False),
                ("segment", {"channels": ["DNA"], "params": WS}, False),
                ("mask_op", {"op": "expand", "mask": "Watershed", "pixels": 3}, False),
                ("add_region", {"points": POLY}, False)]

    def test_threshold_positivity_in_each_area(self):
        from opal_studio import project_io
        w = self.gui_state()
        cell_mask = gui.find(w, "Watershed_Expand", "mask")
        region = gui.find(w, "Region1", "region")
        for i in range(w._channel_model.rowCount()):
            w._channel_model.channel(i).selected = False
        from PySide6.QtCore import QRectF
        w._canvas._viewport = QRectF(60.5, 40.2, 180.0, 150.0)
        cases = [("full", {}, dict(region_mode="full")),
                 ("box", {"area": "box", "box": [60.5, 40.2, 180.0, 150.0]}, dict(region_mode="visible")),
                 ("region", {"area": "region", "region": "Region1"},
                  dict(region_mode="selected_region", region_channel_index=region))]
        for label, server_area, gui_area in cases:
            w._run_threshold_compute(dict(mask_index=gui.find(w, "Watershed_Expand", "mask"), method="otsu", **gui_area))
            gui.settle()
            want = gui_positivity(w)
            store = self.tmp / f"pos_{label}.zarr"
            self.server_session(self.base_steps(store) + [
                ("positivity", dict({"mask": "Watershed_Expand"}, **server_area), False),
                ("save_project", {"path": str(store)}, False)])
            doc = project_io.load_project(store)
            got = {e["source_marker"]: doc.aux[e["pos_lut_key"]]
                   for e in doc.session["channels"] if e.get("kind") == "cell_mask"}
            self.assertEqual(list(want), list(got), label)
            for marker in want:
                np.testing.assert_array_equal(want[marker], got[marker], err_msg=f"{label} {marker}")

    def test_set_thresholds_measure_and_edit_layers(self):
        replies = self.server_session(self.base_steps(None) + [
            ("measure", {"mask": "Watershed_Expand"}, False),
            ("set_thresholds", {"thresholds": {"DNA": 50.0}}, False),
            ("edit_layers", {"inactive": ["CD3"]}, False),
            ("positivity", {"mask": "Watershed_Expand"}, False),
            ("set_thresholds", {"thresholds": {"191Ir_DNA": 1e9}}, False),
            ("summarize", {}, False),
            ("edit_layers", {"rename": {"Region1": "Lesion"}, "delete": ["Watershed"]}, False),
            ("add_region", {"box": [0, 0, 10, 10], "units": "um"}, False),
            ("positivity", {"mask": "Watershed_Expand", "area": "region", "region": "Lesion"}, False),
        ])
        self.assertIn("Measured", replies[4])
        self.assertIn("191Ir_DNA: threshold 50", replies[5])
        self.assertIn("1 channel(s) inactive", replies[6])
        self.assertIn("152Sm_CD3", replies[7])
        self.assertIn("all negative", replies[7])
        self.assertIn("0/", replies[8])            # nothing reaches 1e9
        self.assertIn("Positivity", replies[9])
        self.assertIn("renamed Region1 to Lesion", replies[10])
        self.assertIn("bounds x[0.0, 20.0]", replies[11])      # 10 µm at 0.5 µm/px

    def test_ai_positivity_matches_the_gui_within_tolerance(self):
        from opal_studio import project_io
        w = self.gui_state()
        w._run_cell_positivity(dict(mask_index=gui.find(w, "Watershed_Expand", "mask"), region_mode="full"))
        gui.settle(timeout=900)
        want = gui_positivity(w)
        store = self.tmp / "ai.zarr"
        replies = self.server_session(self.base_steps(store) + [
            ("positivity", {"mask": "Watershed_Expand", "method": "ai", "wait_seconds": 120}, False),
            ("save_project", {"path": str(store)}, False)])
        self.assertIn("AI positivity", replies[4])
        doc = project_io.load_project(store)
        got = {e["source_marker"]: doc.aux[e["pos_lut_key"]]
               for e in doc.session["channels"] if e.get("kind") == "cell_mask"}
        self.assertEqual(list(want), list(got))
        for marker in want:
            flips = float((want[marker] != got[marker]).mean())
            self.assertLessEqual(flips, 0.01, marker)


if __name__ == "__main__":
    unittest.main(verbosity=2)
