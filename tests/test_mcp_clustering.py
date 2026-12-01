"""Clustering through the MCP server (area 6) against the GUI, and naming
clusters from phenotypes (area 5's cluster path).

Run directly: python tests/test_mcp_clustering.py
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


@unittest.skipUnless(HAVE_MCP, "needs the mcp extra")
class Clustering(unittest.TestCase):

    def test_kmeans_and_hierarchical_match_and_clusters_get_named(self):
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
        cm = w._channel_model
        all_channels = [i for i in range(cm.rowCount()) if cm.channel(i).can_be_active]
        results = {}
        for method, extra in (("hierarchical", dict(n_clusters=3, linkage="ward", metric="euclidean")),
                              ("kmeans", dict(n_clusters=3))):
            w._run_clustering(dict(mask_index=gui.find(w, "Watershed_Expand", "mask"), method=method,
                                   normalization="zscore", use_pca=False, pca_components=None,
                                   selected_channels=all_channels, **extra))
            gui.settle()
            results[method] = (np.asarray(w._cluster_labels_arr),
                               [cm.channel(i).mask_data for i in range(cm.rowCount()) if cm.channel(i).is_type_mask])
        w._phenotyping_tab.import_state({"cell_types": ["Bright", "Dim"],
                                         "states": [["191Ir_DNA", "Bright", 1], ["191Ir_DNA", "Dim", 2]]})
        w._run_cluster_cell_identification(dict(positive_fraction_cutoff=0.6, negative_fraction_cutoff=0.2))
        gui.settle()
        gui_names = w._clustering_heatmap_tab.get_cluster_names()
        store = tmp / "clusters.zarr"

        async def run():
            async with Client(build_server()) as c:
                async def call(tool, args, error=False):
                    r = await c.call_tool(tool, args)
                    body = "\n".join(x.text for x in r.content if getattr(x, "text", None))
                    self.assertEqual(bool(r.is_error), error, f"{tool}: {body}")
                    return body
                await call("open_data", {"path": str(image)})
                await call("segment", {"channels": ["DNA"], "params": WS})
                await call("mask_op", {"op": "expand", "mask": "Watershed", "pixels": 3})
                await call("positivity", {"mask": "Watershed_Expand"})
                await call("cluster", {"mask": "Watershed_Expand", "method": "kmeans", "params": {"k": 3}}, error=True)
                out = await call("cluster", {"mask": "Watershed_Expand", "method": "hierarchical",
                                             "normalization": "zscore", "params": {"n_clusters": 3}})
                self.assertIn("3 clusters", out)
                await call("save_project", {"path": str(tmp / "hier.zarr")})
                out = await call("cluster", {"mask": "Watershed_Expand", "method": "kmeans",
                                             "normalization": "zscore", "params": {"n_clusters": 3},
                                             "embed": True})
                self.assertIn("t-SNE", out)
                await call("phenotypes", {"define": {"Bright": {"DNA": "+"}, "Dim": {"DNA": "-"}}})
                out = await call("identify_cells", {"by": "clusters"})
                self.assertIn("cluster 0", out)
                await call("save_project", {"path": str(store)})
                listing = await call("list_layers", {})
                type_id = next(line.split()[0] for line in listing.splitlines() if " type " in line)
                out = await call("edit_layers", {"rename": {type_id: "Renamed"}})
                self.assertIn("Renamed", out)

        asyncio.run(run())
        for method, path in (("hierarchical", tmp / "hier.zarr"), ("kmeans", store)):
            doc = project_io.load_project(path)
            np.testing.assert_array_equal(doc.aux["cluster_labels"], results[method][0], err_msg=method)
            types = [doc.labels[e["data_ref"][1]] for e in doc.session["channels"] if e.get("kind") == "type_mask"]
            for a, b in zip(results[method][1], types):
                np.testing.assert_array_equal(a, b, err_msg=method)
        doc = project_io.load_project(store)
        self.assertEqual({int(k): v for k, v in doc.session["clustering"]["names"].items()}, gui_names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
