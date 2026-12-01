"""cell_area's point-in-polygon test gives Qt's answer, without Qt.

PolygonArea used to ask QPolygonF.containsPoint for centroids near an outline;
it now uses contains_odd_even, a port of that function, so the MCP server can
run region modes without PySide6. These tests compare the port with Qt itself.

Run directly: python tests/test_cell_area_qt.py
"""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opal_studio.cell_area import PolygonArea, contains_odd_even, label_centroids  # noqa: E402


def qt_contains(polygon, px, py):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QPolygonF
    q = QPolygonF([QPointF(float(x), float(y)) for x, y in polygon])
    return np.array([q.containsPoint(QPointF(float(x), float(y)), Qt.FillRule.OddEvenFill)
                     for x, y in zip(px, py)])


def tricky_points(polygon, rng, n_random=400):
    p = np.asarray(polygon, dtype=np.float64)
    mids = (p + np.roll(p, -1, axis=0)) / 2
    xs = [p[:, 0], mids[:, 0], p[:, 0] + 1e-9, p[:, 0] - 0.25]
    ys = [p[:, 1], mids[:, 1], p[:, 1], p[:, 1]]
    lo, hi = p.min(axis=0) - 2, p.max(axis=0) + 2
    rx = rng.uniform(lo[0], hi[0], n_random)
    ry = rng.uniform(lo[1], hi[1], n_random)
    gx, gy = np.meshgrid(np.arange(np.floor(lo[0]), np.ceil(hi[0])) + 0.5,
                         np.arange(np.floor(lo[1]), np.ceil(hi[1])) + 0.5)
    # Points level with each vertex, across the whole width.
    lx = np.tile(np.linspace(lo[0], hi[0], 23), len(p))
    ly = np.repeat(p[:, 1], 23)
    return (np.concatenate(xs + [rx, gx.ravel()[:2000], lx]),
            np.concatenate(ys + [ry, gy.ravel()[:2000], ly]))


class MatchesQt(unittest.TestCase):

    def test_random_and_degenerate_polygons(self):
        rng = np.random.default_rng(7)
        polygons = [
            [(0, 0), (10, 0), (10, 10), (0, 10)],                       # axis-aligned square
            [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)],               # explicitly closed
            [(5, 0), (10, 10), (0, 10)],                                # triangle
            [(0, 0), (10, 10), (10, 0), (0, 10)],                       # self-intersecting bow tie
            [(0, 0), (8, 0), (8, 8), (4, 2), (0, 8)],                   # concave
            [(1.5, 2.25), (7.75, 2.25), (7.75, 2.25), (3.1, 9.9)],      # repeated vertex
            [(60.3, 40.7), (250.2, 55.5), (300.9, 200.1), (180.4, 310.6), (40.8, 220.2), (60.3, 40.7)],
        ]
        for _ in range(25):
            n = rng.integers(3, 12)
            polygons.append([tuple(v) for v in rng.uniform(0, 50, (n, 2))])
            polygons.append([tuple(v) for v in rng.integers(0, 30, (n, 2)).astype(float)])
        for poly in polygons:
            px, py = tricky_points(poly, rng)
            ours = contains_odd_even(poly, px, py)
            theirs = qt_contains(poly, px, py)
            bad = np.flatnonzero(ours != theirs)
            self.assertEqual(len(bad), 0, f"{poly}: differs at {list(zip(px[bad][:5], py[bad][:5]))}")

    def test_polygon_area_matches_the_qt_version(self):
        """PolygonArea.contains as before (Qt for the unsure points) and now."""
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtGui import QPolygonF
        rng = np.random.default_rng(11)
        labels = rng.integers(0, 400, (300, 320)).astype(np.int32)
        ids, cy, cx = label_centroids(labels)
        cy = np.concatenate([cy, rng.uniform(0, 300, 3000), np.repeat(np.arange(0, 300, 7.0), 3)])
        cx = np.concatenate([cx, rng.uniform(0, 320, 3000), np.tile([10.2, 99.5, 250.0], 43)])
        polys = [[(60.3, 40.7), (250.2, 55.5), (300.9, 200.1), (180.4, 310.6), (40.8, 220.2)],
                 [(200, 20), (310, 20), (310, 150), (200, 150), (200, 20)]]
        area = PolygonArea(polys)
        ours = area.contains(cy, cx)
        qpolys = [QPolygonF([QPointF(x, y) for x, y in p]) for p in polys]
        theirs = np.array([any(q.containsPoint(QPointF(float(x) + 0.5, float(y) + 0.5),
                                                Qt.FillRule.OddEvenFill) for q in qpolys)
                           for y, x in zip(cy, cx)])
        np.testing.assert_array_equal(ours, theirs)

    def test_no_qt_imported(self):
        import subprocess
        code = ("import sys; from opal_studio.cell_area import PolygonArea; import numpy as np;"
                "a = PolygonArea([[(0,0),(10,0),(10,10),(0,10)]]);"
                "a.contains(np.array([4.5, 9.5, 2.0]), np.array([4.5, 9.5, -0.5]));"
                "print('PySide6' in sys.modules)")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             cwd=str(Path(__file__).resolve().parents[1]))
        self.assertEqual(out.stdout.strip(), "False", out.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
