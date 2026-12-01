"""Projects between the GUI and the MCP server (area 1: open, save, set_options).

A project saved by the GUI, opened and re-saved by the server, is the same
project; a project the server saves opens in the GUI with the same layers.

Run directly: python tests/test_mcp_projects.py
"""

from __future__ import annotations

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


def docs_equal(test, a, b):
    """Two ProjectDocuments hold the same project (apart from file locations and
    the table's export time)."""
    test.assertEqual(sorted(a.labels), sorted(b.labels))
    for k in a.labels:
        np.testing.assert_array_equal(a.labels[k], b.labels[k], err_msg=f"labels {k}")
        test.assertEqual(np.asarray(a.labels[k]).dtype, np.asarray(b.labels[k]).dtype)
    test.assertEqual(sorted(a.aux), sorted(b.aux))
    for k in a.aux:
        np.testing.assert_array_equal(a.aux[k], b.aux[k], err_msg=f"aux {k}")
    test.assertEqual(sorted(a.images), sorted(b.images))
    for k in a.images:
        np.testing.assert_array_equal(a.images[k]["data"], b.images[k]["data"])
    test.assertEqual(a.shapes.keys(), b.shapes.keys())
    for k in a.shapes:
        for sid in a.shapes[k]:
            for ra, rb in zip(a.shapes[k][sid], b.shapes[k][sid]):
                np.testing.assert_array_equal(np.asarray(ra), np.asarray(rb))
    test.assertEqual(a.session, b.session)
    sa, sb = dict(a.source_image), dict(b.source_image)
    for k in ("uri", "relpath"):
        sa.pop(k, None), sb.pop(k, None)
    test.assertEqual(sa, sb)
    test.assertEqual(a.table is None, b.table is None)
    if a.table is not None:
        test.assertEqual(list(a.table.obs.columns), list(b.table.obs.columns))
        for c in a.table.obs.columns:
            np.testing.assert_array_equal(a.table.obs[c].astype(str).values, b.table.obs[c].astype(str).values)
        np.testing.assert_array_equal(a.table.X, b.table.X)
        test.assertEqual(sorted(a.table.layers), sorted(b.table.layers))


class Projects(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.image = cls.tmp / "nuclei.ome.tif"
        write_test_image(cls.image)

    def test_gui_project_resaved_by_the_server_is_the_same(self):
        from opal_studio import project_io
        from opal_studio.core.project import dataset_from_project, save_dataset
        w = gui.rich_state(gui.window(), self.image)
        gui_store = self.tmp / "gui.zarr"
        w._save_project(str(gui_store))
        ds, _ = dataset_from_project(gui_store)
        kinds = sorted({l.kind for l in ds.layers})
        self.assertEqual(kinds, ["channel", "mask", "positivity", "region", "type"])
        self.assertIsNotNone(ds.clustering)
        self.assertEqual(ds.phenotypes["cell_types"], ["Nuclear", "Marked"])
        resaved = self.tmp / "resaved.zarr"
        save_dataset(ds, resaved)
        docs_equal(self, project_io.load_project(gui_store), project_io.load_project(resaved))

    def test_server_project_opens_in_the_gui(self):
        from opal_studio.core.dataset import Dataset, Layer, expand, segment
        from opal_studio.core.project import save_dataset
        from opal_studio.core.source import open_path
        src, _ = open_path(self.image)
        ds = Dataset.from_source(src)
        ds.pixel_size = 0.5
        labels, _ = segment(ds, [ds.layers[0]], "watershed", {"min_mean_intensity": 0.1})
        ds.layers.append(Layer("Watershed", "mask", data=labels))
        ds.layers.append(Layer("Cells", "mask", data=expand(labels, 3, "labelmap")))
        ds.layers.append(Layer("Box", "region", rings={1: [np.array([[10., 10.], [90., 10.], [90., 60.], [10., 60.]])]}))
        store = self.tmp / "server.zarr"
        save_dataset(ds, store)
        src.close()

        w = gui.window()
        w._load_project(str(store))
        gui.settle()
        cm = w._channel_model
        names = [cm.channel(i).name for i in range(cm.rowCount())]
        self.assertEqual(names, ["191Ir_DNA", "152Sm_CD3", "Watershed", "Cells", "Box"])
        np.testing.assert_array_equal(cm.channel(2).mask_data, labels)
        self.assertTrue(cm.channel(3).is_mask)
        self.assertTrue(cm.channel(4).is_region)
        self.assertEqual(w._ops_panel.get_pixel_size(), 0.5)
        # Layers the server made get the GUI's default display limits.
        ch = cm.channel(0)
        self.assertLess(ch.range_min, ch.range_max)

    def test_crop_is_saved_in_place_on_the_full_image(self):
        from opal_studio import project_io
        from opal_studio.core.dataset import Dataset, Layer
        from opal_studio.core.project import dataset_from_project, save_dataset
        from opal_studio.core.source import open_path
        src, _ = open_path(self.image)
        crop = Dataset.from_source(src).crop(40, 140, 60, 200)
        mask = np.zeros((100, 140), np.int32)
        mask[10:20, 30:45] = 7
        crop.layers.append(Layer("M", "mask", data=mask))
        crop.layers.append(Layer("R", "region", rings={1: [np.array([[0., 0.], [10., 0.], [10., 5.]])]}))
        store = self.tmp / "crop.zarr"
        save_dataset(crop, store)
        doc = project_io.load_project(store)
        full = doc.labels["M"]
        self.assertEqual(full.shape, (src.height, src.width))
        np.testing.assert_array_equal(full[40:140, 60:200], mask)
        self.assertEqual(int(full.sum()), int(mask.sum()))
        ring = np.asarray(next(iter(doc.shapes["R"].values()))[0])
        # Shifted to full-image coordinates; the store closes rings (first point repeated).
        np.testing.assert_array_equal(ring, [[60., 40.], [70., 40.], [70., 45.], [60., 40.]])
        reopened, _ = dataset_from_project(store)
        self.assertTrue(reopened.is_full_image)
        src.close()

    def test_moved_image_needs_a_source(self):
        import shutil
        from opal_studio.core.dataset import Dataset
        from opal_studio.core.project import dataset_from_project, save_dataset
        from opal_studio.core.source import open_path
        moved = self.tmp / "moved"
        moved.mkdir()
        image = moved / "img.ome.tif"
        shutil.copy(self.image, image)
        src, _ = open_path(image)
        store = self.tmp / "moving.zarr"
        save_dataset(Dataset.from_source(src), store)
        src.close()
        elsewhere = self.tmp / "elsewhere.ome.tif"
        shutil.move(str(image), elsewhere)
        with self.assertRaises(FileNotFoundError) as err:
            dataset_from_project(store)
        self.assertIn("source", str(err.exception))
        ds, _ = dataset_from_project(store, elsewhere)
        self.assertEqual(ds.source.channel_names, ["191Ir_DNA", "152Sm_CD3"])

    @unittest.skipUnless(HAVE_MCP, "needs the mcp extra")
    def test_tools(self):
        import asyncio
        from mcp import Client
        from opal_studio.mcp_server.server import build_server

        w = gui.rich_state(gui.window(), self.image)
        gui_store = self.tmp / "gui_for_tools.zarr"
        w._save_project(str(gui_store))
        out_store = self.tmp / "tools_saved.zarr"

        async def run():
            async with Client(build_server()) as c:
                async def call(tool, args, error=False):
                    r = await c.call_tool(tool, args)
                    body = "\n".join(x.text for x in r.content if getattr(x, "text", None))
                    self.assertEqual(bool(r.is_error), error, body)
                    return body
                out = await call("open_data", {"path": str(gui_store)})
                self.assertIn("From project", out)
                self.assertIn("positivity", out)
                out = await call("summarize", {})
                self.assertIn("Cells per type", out)
                out = await call("set_options", {"pixel_size": 0.25})
                self.assertIn("0.25 µm/px", out)
                out = await call("save_project", {"path": str(out_store)})
                self.assertIn("Saved D1", out)
                await call("save_project", {"path": str(self.tmp / "bad.txt")}, error=True)
                out = await call("open_data", {"path": str(out_store)})
                self.assertIn("Dataset D2", out)
                self.assertIn("0.25 µm/px", out)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main(verbosity=2)
