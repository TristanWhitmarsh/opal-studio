"""File > Import / Export through the MCP server (area 8), against the GUI.

Run directly: python tests/test_mcp_files.py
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


def _tif(path):
    import tifffile
    import xml.etree.ElementTree as ET
    with tifffile.TiffFile(path) as t:
        names = [c.get("Name") for c in ET.fromstring(t.ome_metadata).findall(".//{*}Channel")]
        return t.series[0].asarray(), names


async def _session(test, steps):
    """Run (tool, args) steps on a fresh in-process server; returns the replies."""
    from mcp import Client
    from opal_studio.mcp_server.server import build_server
    replies = []
    async with Client(build_server()) as cl:
        for tool, args in steps:
            r = await cl.call_tool(tool, args)
            body = "\n".join(x.text for x in r.content if getattr(x, "text", None))
            test.assertFalse(r.is_error, f"{tool}: {body}")
            replies.append(body)
    return replies


@unittest.skipUnless(HAVE_MCP, "needs the mcp extra")
class Files(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.image = cls.tmp / "nuclei.ome.tif"
        write_test_image(cls.image)
        cls.w = w = gui.rich_state(gui.window(), cls.image)
        cls.project = cls.tmp / "gui.zarr"
        w._save_project(str(cls.project))
        # The GUI's exports
        cls.gui_dir = cls.tmp / "gui"
        cls.gui_dir.mkdir()
        cm = w._channel_model
        sel = gui.find(w, "Watershed", "mask")
        for i in range(cm.rowCount()):
            cm.channel(i).selected = (i == sel)
        for fn, name in ((lambda: w._on_export_masks("mask"), "masks.ome.tif"),
                         (lambda: w._on_export_masks("cell"), "cells.ome.tif"),
                         (w._on_export_types, "types.ome.tif"),
                         (w._on_export_regions, "regions.geojson"),
                         (w._on_export_contours, "contours.geojson"),
                         (w._on_export_phenotypes, "phenotypes.csv")):
            gui.NEXT_PATH["path"] = str(cls.gui_dir / name)
            fn()
            gui.settle()

    def test_exports_match_the_gui(self):
        out = self.tmp / "server"
        out.mkdir(exist_ok=True)
        steps = [("open_data", {"path": str(self.project)})]
        for kind, name, extra in (("masks", "masks", {}), ("cells", "cells.ome.tif", {}),
                                  ("types", "types.ome.tif", {}), ("regions", "regions", {}),
                                  ("contours", "contours.geojson", {"layers": ["Watershed"]}),
                                  ("phenotypes", "phenotypes.csv", {}),
                                  ("cell_table", "cells.parquet", {}), ("tiff", "dna.tif", {"layers": ["DNA"]})):
            steps.append(("export", dict(kind=kind, path=str(out / name), wait_seconds=120, **extra)))
        replies = asyncio.run(_session(self, steps))
        self.assertIn("masks.ome.tif", replies[1])   # the extension is added
        for name in ("masks.ome.tif", "cells.ome.tif", "types.ome.tif"):
            a, an = _tif(self.gui_dir / name)
            b, bn = _tif(out / name)
            self.assertEqual(an, bn, name)
            self.assertEqual(a.dtype, b.dtype, name)
            np.testing.assert_array_equal(a, b, err_msg=name)
        for name in ("regions.geojson", "contours.geojson", "phenotypes.csv"):
            self.assertEqual((self.gui_dir / name).read_bytes(), (out / name).read_bytes(), name)
        import pandas as pd
        df = pd.read_parquet(out / "cells.parquet")
        self.assertIn("phenotype", df.columns)
        import tifffile
        self.assertEqual(tifffile.imread(out / "dna.tif").shape, (300, 400))

    def test_imports_match_the_gui(self):
        from opal_studio import project_io
        from opal_studio.core.project import channel_specs
        w = gui.window()
        w._load_project(str(self.project))
        gui.settle()
        cm = w._channel_model
        n0 = cm.rowCount()
        files = (("masks", "masks.ome.tif", lambda: w._on_import_masks("mask")),
                 ("cells", "cells.ome.tif", lambda: w._on_import_masks("cell")),
                 ("types", "types.ome.tif", w._on_import_types),
                 ("regions", "regions.geojson", w._on_import_regions),
                 ("contours", "contours.geojson", w._on_import_contours))
        for _, name, fn in files:
            gui.NEXT_PATH["path"] = str(self.gui_dir / name)
            fn()
            gui.settle()
        want = [cm.channel(i) for i in range(n0, cm.rowCount())]

        store = self.tmp / "imported.zarr"
        steps = [("open_data", {"path": str(self.project)})]
        steps += [("import_file", {"kind": kind, "path": str(self.gui_dir / name)}) for kind, name, _ in files]
        steps += [("import_file", {"kind": "phenotypes", "path": str(self.gui_dir / "phenotypes.csv")}),
                  ("save_project", {"path": str(store)})]
        replies = asyncio.run(_session(self, steps))
        self.assertIn("Nuclear, Marked", replies[-2])
        got = channel_specs(project_io.load_project(store))[-len(want):]
        self.assertEqual([s["entry"]["name"] for s in got], [c.name for c in want])
        for spec, ch in zip(got, want):
            self.assertEqual(list(spec["entry"]["color"][:3]), [ch.color.red(), ch.color.green(), ch.color.blue()],
                             ch.name)
            if ch.is_region:
                ring = np.asarray(next(iter(spec["rings"].values()))[0])
                poly = ch.contour_data[1]["polygons"][0]
                np.testing.assert_array_equal(ring, [[poly.at(i).x(), poly.at(i).y()] for i in range(poly.count())])
            else:
                self.assertEqual(spec["kind"], "cell_mask" if ch.is_cell_mask else "type_mask" if ch.is_type_mask else "mask")
                np.testing.assert_array_equal(spec["mask_data"], ch.mask_data, err_msg=ch.name)

    def test_crop_round_trip_in_full_image_coordinates(self):
        out = self.tmp / "crop"
        out.mkdir(exist_ok=True)
        replies = asyncio.run(_session(self, [
            ("open_data", {"path": str(self.project)}),
            ("crop", {"x": 60, "y": 40, "width": 140, "height": 100}),
            ("export", {"kind": "masks", "path": str(out / "m.ome.tif"), "layers": ["Watershed"]}),
            ("export", {"kind": "regions", "path": str(out / "r.geojson")}),
            ("import_file", {"kind": "masks", "path": str(out / "m.ome.tif")}),
            ("import_file", {"kind": "regions", "path": str(out / "r.geojson")}),
            ("export", {"kind": "regions", "path": str(out / "r2.geojson")}),
        ]))
        data, names = _tif(out / "m.ome.tif")
        data = data.reshape(-1, 300, 400)   # a single channel reads back 2-D
        self.assertEqual(data.shape, (1, 300, 400))
        self.assertEqual(names, ["Mask: Watershed"])
        full = self.w._channel_model.channel(gui.find(self.w, "Watershed", "mask")).mask_data
        np.testing.assert_array_equal(data[0, 40:140, 60:200], full[40:140, 60:200])
        self.assertFalse(data[0, :40].any())
        self.assertIn("Imported 1 layer", replies[4])
        # Regions survive the crop's shift and back.
        import json
        a = json.loads((out / "r.geojson").read_text())
        b = json.loads((out / "r2.geojson").read_text())
        self.assertEqual(a["features"][0]["geometry"], b["features"][-1]["geometry"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
