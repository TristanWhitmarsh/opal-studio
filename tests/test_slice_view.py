"""Stepping through slices keeps the zoom; opening an image fits it.

Run directly: python tests/test_slice_view.py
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


class SliceView(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import tifffile
        import _gui_driver as gui
        gui.app()
        cls.tmp = Path(tempfile.mkdtemp())
        for name, (h, w) in (("a", (800, 1000)), ("b", (800, 1000)), ("small", (50, 50))):
            tifffile.imwrite(cls.tmp / f"{name}.tif", np.zeros((2, h, w), np.uint16),
                             metadata={"axes": "CYX"})

    def test_keep_view(self):
        from PySide6.QtCore import QRectF
        from opal_studio.channel_model import ChannelListModel
        from opal_studio.image_loader import open_image
        from opal_studio.widgets.image_canvas import ImageCanvas

        canvas = ImageCanvas(ChannelListModel())
        canvas.resize(600, 400)
        self.addCleanup(canvas.deleteLater)
        self.addCleanup(canvas._stop_worker)     # the render thread, before the canvas goes
        canvas.set_image(open_image(self.tmp / "a.tif"))
        fit = QRectF(canvas._viewport)
        zoom = QRectF(300, 200, 120, 80)

        canvas.set_image_viewport(zoom)
        canvas.set_image(open_image(self.tmp / "b.tif"), load_overview=False, keep_view=True)
        self.assertEqual(canvas._viewport, zoom)          # next slice: same zoom and place

        canvas.set_image(open_image(self.tmp / "a.tif"))
        self.assertEqual(canvas._viewport, fit)           # opening an image: whole slide

    def test_no_blank_frame_between_slices(self):
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QImage
        from opal_studio.channel_model import ChannelListModel
        from opal_studio.image_loader import open_image
        from opal_studio.widgets.image_canvas import ImageCanvas

        canvas = ImageCanvas(ChannelListModel())
        canvas.resize(600, 400)
        self.addCleanup(canvas.deleteLater)
        self.addCleanup(canvas._stop_worker)
        canvas.set_image(open_image(self.tmp / "a.tif"))
        zoom = QRectF(300, 200, 120, 80)
        canvas.set_image_viewport(zoom)
        old = QImage(600, 400, QImage.Format.Format_RGB32)
        canvas._display_image, canvas._display_viewport = old, QRectF(zoom)

        # Next slice: the previous frame stays on screen meanwhile ...
        canvas.set_image(open_image(self.tmp / "b.tif"), load_overview=False, keep_view=True)
        self.assertIs(canvas._display_image, old)
        # ... until the new slice's first frame (here a coarse one) replaces it.
        new = QImage(600, 400, QImage.Format.Format_RGB32)
        canvas._on_frame_ready(new, QRectF(zoom), canvas._seq + 1, canvas._channel_version, 2, True)
        self.assertIsNone(canvas._display_image)
        self.assertIs(canvas._progressive_image, new)

        # Opening an image (whole slide) starts blank, as before.
        canvas._display_image = old
        canvas.set_image(open_image(self.tmp / "a.tif"))
        self.assertIsNone(canvas._display_image)

    def test_view_falls_back_to_fit(self):
        from PySide6.QtCore import QRectF
        from opal_studio.channel_model import ChannelListModel
        from opal_studio.image_loader import open_image
        from opal_studio.widgets.image_canvas import ImageCanvas

        canvas = ImageCanvas(ChannelListModel())
        canvas.resize(600, 400)
        self.addCleanup(canvas.deleteLater)
        self.addCleanup(canvas._stop_worker)
        canvas.set_image(open_image(self.tmp / "a.tif"))
        zoom = QRectF(300, 200, 120, 80)

        canvas.set_image_viewport(zoom)
        canvas.set_image(open_image(self.tmp / "small.tif"), load_overview=False, keep_view=True)
        self.assertNotEqual(canvas._viewport, zoom)       # the view would miss it: fit instead
        self.assertTrue(canvas._viewport.intersects(QRectF(0, 0, 50, 50)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
