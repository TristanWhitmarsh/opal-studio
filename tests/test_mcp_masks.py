"""Mask operations through the MCP server (area 3) against the GUI.

Run directly: python tests/test_mcp_masks.py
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


def same_objects(a, b):
    if a.shape != b.shape or not np.array_equal(a > 0, b > 0):
        return False
    pairs = np.unique(np.stack([a.ravel(), b.ravel()]), axis=1)
    return len(np.unique(pairs[0])) == pairs.shape[1] == len(np.unique(pairs[1]))


@unittest.skipUnless(HAVE_MCP, "needs the mcp extra")
class MaskOps(unittest.TestCase):

    def test_gui_and_server_agree(self):
        from mcp import Client
        from opal_studio import project_io
        from opal_studio.mcp_server.server import build_server

        tmp = Path(tempfile.mkdtemp())
        image = tmp / "nuclei.ome.tif"
        write_test_image(image)

        # GUI: three watershed masks, then each mask operation.
        w = gui.window()
        w._load_image(str(image))
        gui.settle()
        d = gui.find(w, "191Ir_DNA", "channel")
        for params in (WS, dict(WS, spot_sigma=3.0), dict(WS, labeller="gauss", outline_sigma=1.0)):
            gui.segment(w, dict(method="watershed", channel_indices=[d], **params))
        cm = w._channel_model
        m0, m1, m2 = (gui.find(w, n, "mask") for n in ("Watershed", "Watershed1", "Watershed2"))
        ops = [dict(tool="filter_size", mask_index=m0, min_size=20, max_size=120),
               dict(tool="expansion_watershed", mask_index=m0, expansion_pixels=3),
               dict(tool="expansion_labelmap", mask_index=m0, expansion_pixels=4)]
        ops += [dict(tool="cell_sampler", mask_indices=[m0, m1, m2], merit=m, nsize=40)
                for m in ("simple", "pop", "j1", "cstd")]
        gui_out = []
        for op in ops:
            w._run_mask_expansion(op)
            gui.settle()
            ch = cm.channel(cm.rowCount() - 1)
            gui_out.append(ch.processed_data if ch.processed_data is not None else ch.mask_data)

        # Server: the same operations through the tool.
        store = tmp / "masks.zarr"

        async def run():
            async with Client(build_server()) as c:
                async def call(tool, args, error=False):
                    r = await c.call_tool(tool, args)
                    body = "\n".join(x.text for x in r.content if getattr(x, "text", None))
                    self.assertEqual(bool(r.is_error), error, body)
                    return body
                await call("open_data", {"path": str(image)})
                for params, name in ((WS, "Watershed"), (dict(WS, spot_sigma=3.0), "Watershed1"),
                                     (dict(WS, labeller="gauss", outline_sigma=1.0), "Watershed2")):
                    out = await call("segment", {"channels": ["DNA"], "params": params})
                    self.assertIn(f"'{name}'", out)
                await call("mask_op", {"op": "filter_size", "mask": "Watershed", "min_size": 20, "max_size": 120})
                await call("mask_op", {"op": "expand", "mask": "Watershed", "pixels": 3})
                await call("mask_op", {"op": "expand", "mask": "Watershed", "pixels": 4, "mode": "labelmap",
                                       "name": "Watershed_Expand_LM"})
                for m in ("simple", "pop", "j1", "cstd"):
                    out = await call("mask_op", {"op": "merge", "masks": ["Watershed", "Watershed1", "Watershed2"],
                                                 "strategy": m})
                    self.assertIn({"simple": "Merged", "pop": "Sampled_Count", "j1": "Sampled_Jac",
                                   "cstd": "Sampled_Var"}[m], out)
                await call("mask_op", {"op": "merge", "masks": ["Watershed"]}, error=True)
                await call("mask_op", {"op": "filter_size"}, error=True)
                await call("save_project", {"path": str(store)})

        asyncio.run(run())
        labels = project_io.load_project(store).labels
        server_out = [labels[k] for k in ("Watershed_Filter", "Watershed_Expand", "Watershed_Expand_LM",
                                          "Merged", "Sampled_Count", "Sampled_Jac", "Sampled_Var")]
        for i, (g, s) in enumerate(zip(gui_out, server_out)):
            if i < 4:
                np.testing.assert_array_equal(g, s, err_msg=f"op {i}")
            else:   # CellSampler numbers its cells at random, in the GUI too
                self.assertTrue(same_objects(np.asarray(g), np.asarray(s)), f"op {i}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
