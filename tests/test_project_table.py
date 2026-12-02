"""The project's cell table (tables/cells, anndata encoding in Zarr v3) reads
back as it was written.

Run directly: python tests/test_project_table.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def _table(n=50, n_vars=3):
    import anndata as ad
    import pandas as pd
    rng = np.random.default_rng(1)
    obs = pd.DataFrame({
        "cell_id": np.arange(1, n + 1, dtype=np.int32),
        "x_px": rng.random(n).astype(np.float32),
        "area_px": rng.integers(5, 400, n).astype(np.int32),
        "flag": rng.random(n) > 0.5,
        "phenotype": pd.Categorical(rng.choice(["T cell", "Tumour", "Unknown"], n)),
        "note": [f"cell {i}" for i in range(n)],
    }, index=[str(i) for i in range(1, n + 1)])
    obs["region"] = pd.Categorical(["cells"] * n)
    var = pd.DataFrame(index=[f"M{i}" for i in range(n_vars)])
    X = rng.random((n, n_vars)).astype(np.float32)
    a = ad.AnnData(X=X, obs=obs, var=var)
    a.obsm["spatial"] = rng.random((n, 2))
    if n_vars:
        a.layers["positive"] = (X > 0.5).astype(np.uint8)
    a.uns["opal_studio"] = {"export_date": "2026-12-02", "pixel_size_um": 0.5,
                            "thresholds": {f"M{i}": float(i) + 0.25 for i in range(n_vars)}}
    a.uns["spatialdata_attrs"] = {"region": "cells", "region_key": "region", "instance_key": "cell_id"}
    return a


class ProjectTable(unittest.TestCase):

    def _round_trip(self, table):
        from opal_studio import project_io
        store = Path(tempfile.mkdtemp()) / "p.zarr"
        doc = project_io.ProjectDocument(source_image={}, session={})
        doc.table = table
        project_io.save_project(store, doc)
        back = project_io.load_project(store).table
        self.assertIsNotNone(back, "the table did not load")
        return back

    def test_table_reads_back(self):
        a = _table()
        b = self._round_trip(a)
        self.assertEqual(b.shape, a.shape)
        np.testing.assert_array_equal(b.X, a.X)
        self.assertEqual(list(b.var_names), list(a.var_names))
        self.assertEqual(list(b.obs_names), list(a.obs_names))
        self.assertEqual(list(b.obs.columns), list(a.obs.columns))
        for c in a.obs.columns:
            self.assertEqual(str(b.obs[c].dtype), str(a.obs[c].dtype), c)
            np.testing.assert_array_equal(np.asarray(b.obs[c]), np.asarray(a.obs[c]), err_msg=c)
        np.testing.assert_array_equal(b.obsm["spatial"], a.obsm["spatial"])
        np.testing.assert_array_equal(b.layers["positive"], a.layers["positive"])
        self.assertEqual(b.uns["opal_studio"]["thresholds"], a.uns["opal_studio"]["thresholds"])
        self.assertEqual(b.uns["opal_studio"]["pixel_size_um"], 0.5)
        self.assertEqual(b.uns["spatialdata_attrs"]["region"], "cells")

    def test_table_without_markers(self):
        # AI positivity alone measures no means: a table with no variables.
        b = self._round_trip(_table(n_vars=0))
        self.assertEqual(b.shape, (50, 0))
        self.assertEqual(b.obs["phenotype"].dtype.name, "category")

    def test_chunk_sizes_follow_the_zarr_spec(self):
        import json
        from opal_studio import project_io
        store = Path(tempfile.mkdtemp()) / "p.zarr"
        doc = project_io.ProjectDocument(source_image={}, session={})
        doc.table = _table(n_vars=0)
        project_io.save_project(store, doc)
        for zj in (store / "tables").rglob("zarr.json"):
            meta = json.loads(zj.read_text())
            if meta.get("node_type") == "array":
                chunks = meta["chunk_grid"]["configuration"]["chunk_shape"]
                self.assertTrue(all(c >= 1 for c in chunks), f"{zj.parent.name}: {chunks}")

    def test_unreadable_table_is_logged_not_fatal(self):
        from opal_studio import project_io
        store = Path(tempfile.mkdtemp()) / "p.zarr"
        doc = project_io.ProjectDocument(source_image={}, session={})
        doc.table = _table()
        project_io.save_project(store, doc)
        (store / "tables" / "cells" / "obs" / "zarr.json").write_text("{not json")
        with self.assertLogs("opal_studio.project_io", level="WARNING"):
            self.assertIsNone(project_io.load_project(store).table)


if __name__ == "__main__":
    unittest.main(verbosity=2)
