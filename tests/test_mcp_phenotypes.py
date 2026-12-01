"""Phenotypes and cell identification through the MCP server (area 5), against
the GUI. Cluster naming is tested with clustering (test_mcp_clustering.py).

Run directly: python tests/test_mcp_phenotypes.py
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
STATE = {"cell_types": ["Nuclear", "Marked", "DoubleNeg"],
         "states": [["191Ir_DNA", "Nuclear", 1], ["152Sm_CD3", "Marked", 1],
                    ["191Ir_DNA", "DoubleNeg", 2], ["152Sm_CD3", "DoubleNeg", 2]]}


@unittest.skipUnless(HAVE_MCP, "needs the mcp extra")
class Phenotypes(unittest.TestCase):

    def test_gating_and_csv_match_the_gui(self):
        from mcp import Client
        from opal_studio import project_io
        from opal_studio.mcp_server.server import build_server

        tmp = Path(tempfile.mkdtemp())
        image = tmp / "nuclei.ome.tif"
        write_test_image(image)

        w = gui.window()
        w._load_image(str(image))
        gui.settle()
        gui.segment(w, dict(method="watershed", channel_indices=[gui.find(w, "191Ir_DNA", "channel")], **WS))
        w._run_mask_expansion(dict(tool="expansion_watershed", mask_index=gui.find(w, "Watershed", "mask"),
                                   expansion_pixels=3))
        gui.settle()
        w._run_threshold_compute(dict(mask_index=gui.find(w, "Watershed_Expand", "mask"), method="otsu",
                                      region_mode="full"))
        gui.settle()
        w._phenotyping_tab.import_state(STATE)
        w._run_cell_identification()
        gui.settle()
        cm = w._channel_model
        want = [(cm.channel(i).name, cm.channel(i).mask_data, tuple(cm.channel(i).color.getRgb()[:3]))
                for i in range(cm.rowCount()) if cm.channel(i).is_type_mask]
        gui_csv = tmp / "gui.csv"
        w._phenotyping_tab.save_to_csv(str(gui_csv))

        store, server_csv = tmp / "pheno.zarr", tmp / "server.csv"

        async def run():
            async with Client(build_server()) as c:
                async def call(tool, args, error=False):
                    r = await c.call_tool(tool, args)
                    body = "\n".join(x.text for x in r.content if getattr(x, "text", None))
                    self.assertEqual(bool(r.is_error), error, f"{tool}: {body}")
                    return body
                await call("open_data", {"path": str(image)})
                await call("identify_cells", {}, error=True)                   # nothing defined yet
                await call("segment", {"channels": ["DNA"], "params": WS})
                await call("mask_op", {"op": "expand", "mask": "Watershed", "pixels": 3})
                await call("positivity", {"mask": "Watershed_Expand"})
                out = await call("phenotypes", {"define": {"Nuclear": {"DNA": "+"}, "Marked": {"CD3": "+"},
                                                           "DoubleNeg": {"DNA": "-", "CD3": "-"}}})
                self.assertIn("Nuclear: 191Ir_DNA+", out)
                await call("phenotypes", {"define": {"Bad": {"DNA": "maybe"}}}, error=True)
                out = await call("identify_cells", {"by": "gating"})
                self.assertIn("DoubleNeg:", out)
                await call("phenotypes", {"csv_out": str(server_csv)})
                out = await call("phenotypes", {"csv_in": str(gui_csv)})
                self.assertIn("imported 3 cell type(s)", out)
                await call("save_project", {"path": str(store)})

        asyncio.run(run())
        self.assertEqual(server_csv.read_text(), gui_csv.read_text())
        doc = project_io.load_project(store)
        got = [(e["name"], doc.labels[e["data_ref"][1]], tuple(e["color"]))
               for e in doc.session["channels"] if e.get("kind") == "type_mask"]
        self.assertEqual([n for n, _, _ in want], [n for n, _, _ in got])
        for (gn, gd, gc), (sn, sd, sc) in zip(want, got):
            np.testing.assert_array_equal(gd, sd, err_msg=gn)
            self.assertEqual(gc, sc, gn)
        a, b = doc.session["phenotyping"], w._phenotyping_tab.export_state()
        self.assertEqual(a["cell_types"], b["cell_types"])
        self.assertEqual(sorted(map(tuple, a["states"])), sorted(map(tuple, b["states"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
