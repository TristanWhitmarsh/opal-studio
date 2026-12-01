"""Preprocessing and virtual brightfield through the MCP server (area 7),
against the GUI.

Run directly: python tests/test_mcp_preprocess.py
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


@unittest.skipUnless(HAVE_MCP, "needs the mcp extra")
class Preprocess(unittest.TestCase):

    def test_filters_merge_and_brightfield(self):
        from mcp import Client
        from opal_studio import project_io
        from opal_studio.mcp_server.server import build_server

        tmp = Path(tempfile.mkdtemp())
        image = tmp / "nuclei.ome.tif"
        write_test_image(image)

        w = gui.window()
        w._load_image(str(image))
        gui.settle()
        d, c = gui.find(w, "191Ir_DNA", "channel"), gui.find(w, "152Sm_CD3", "channel")
        w._run_preprocessing(dict(is_filter=True, channel_index=d, filter_type="median", filter_value=5))
        gui.settle()
        w._run_preprocessing(dict(is_merge=True, channel1_index=d, channel2_index=c))
        gui.settle()
        cm = w._channel_model
        want = {cm.channel(i).name: cm.channel(i).processed_data for i in range(cm.rowCount())
                if cm.channel(i).is_processed}
        store = tmp / "pre.zarr"

        async def run():
            async with Client(build_server()) as cl:
                async def call(tool, args, error=False):
                    r = await cl.call_tool(tool, args)
                    body = "\n".join(x.text for x in r.content if getattr(x, "text", None))
                    self.assertEqual(bool(r.is_error), error, f"{tool}: {body}")
                    return body
                await call("open_data", {"path": str(image)})
                out = await call("preprocess", {"channels": ["DNA"], "method": "median", "params": {"filter_value": 5}})
                self.assertIn("191Ir_DNA_Median1", out)
                out = await call("preprocess", {"channels": ["DNA", "CD3"], "method": "merge"})
                self.assertIn("191Ir_DNA_152Sm_CD3_Merge1", out)
                await call("preprocess", {"channels": ["DNA"], "method": "median", "params": {"size": 3}}, True)
                await call("preprocess", {"channels": ["DNA", "CD3"], "method": "median"}, True)
                out = await call("segment", {"channels": ["191Ir_DNA_Median1"]})
                self.assertIn("Created mask", out)
                await call("make_brightfield", {"preset": "Nope"}, True)
                out = await call("make_brightfield", {"preset": "H&E", "wait_seconds": 120})
                self.assertIn("virtual brightfield", out)
                await call("save_project", {"path": str(store)})

        asyncio.run(run())
        doc = project_io.load_project(store)
        derived = dict(zip(doc.images["derived"]["channel_labels"], doc.images["derived"]["data"]))
        self.assertEqual(sorted(derived), sorted(want))
        for name in want:
            np.testing.assert_array_equal(derived[name], want[name], err_msg=name)
        self.assertEqual(doc.images["brightfield"]["data"].shape[0], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
