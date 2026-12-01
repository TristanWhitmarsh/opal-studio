"""Drive the real MainWindow headless, for tests that compare the GUI with the
MCP server. Not a test module itself.
"""

from __future__ import annotations

import os
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_APP = None
NEXT_PATH = {"path": None}
MESSAGES: list = []


def app():
    """The QApplication, with file dialogs answered from NEXT_PATH and message
    boxes recorded in MESSAGES instead of shown."""
    global _APP
    if _APP is not None:
        return _APP
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
    _APP = QApplication.instance() or QApplication([])
    QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (NEXT_PATH["path"], ""))
    QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (NEXT_PATH["path"], ""))
    QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: NEXT_PATH["path"])

    def record(kind):
        def f(*a, **k):
            MESSAGES.append((kind, str(a[2]) if len(a) > 2 else ""))
            return (QMessageBox.StandardButton.Yes if kind == "question"
                    else QMessageBox.StandardButton.Ok)
        return staticmethod(f)
    for kind in ("information", "warning", "critical", "question"):
        setattr(QMessageBox, kind, record(kind))
    QMessageBox.exec = lambda self: MESSAGES.append(("exec", self.text())) or 0
    QMessageBox.show = lambda self: None
    return _APP


def _busy():
    return [t for t in threading.enumerate()
            if t.is_alive() and getattr(getattr(t, "_target", None), "__qualname__", "").startswith("MainWindow.")]


def settle(timeout=600):
    """Wait for MainWindow's background operations and deliver their signals."""
    a = app()
    t0 = time.time()
    while time.time() - t0 < timeout:
        a.processEvents()
        if not _busy():
            for _ in range(30):
                a.processEvents()
                time.sleep(0.005)
            if not _busy():
                return
        time.sleep(0.02)
    raise TimeoutError("GUI operation did not finish")


def window():
    app()
    from opal_studio.main_window import MainWindow
    return MainWindow()


def find(w, name, kind=None):
    """Row of the channel called *name* (and of *kind*, if given)."""
    cm = w._channel_model
    for i in range(cm.rowCount()):
        ch = cm.channel(i)
        k = ("region" if ch.is_region else "type" if ch.is_type_mask else "cell" if ch.is_cell_mask
             else "mask" if ch.is_mask else "derived" if ch.is_processed else "channel")
        if ch.name == name and (kind is None or k == kind):
            return i
    raise KeyError(f"no channel {name!r} ({kind})")


def segment(w, params):
    p = dict(region_mode="full", target_mode="new")
    p.update(params)
    w._start_segmentation(p)
    w._segmentation_thread.join(1800)
    settle()


def rich_state(w, image_path, dna="191Ir_DNA"):
    """Load an image and run the common pipeline: watershed, expansion, threshold
    positivity, a region, phenotypes, gating and k-means clustering."""
    from PySide6.QtCore import QPointF
    w._load_image(str(image_path))
    settle()
    d = find(w, dna, "channel")
    segment(w, dict(method="watershed", channel_indices=[d], labeller="voronoi", spot_sigma=2.0,
                    outline_sigma=2.0, threshold=1.0, min_mean_intensity=0.1))
    w._run_mask_expansion(dict(tool="expansion_watershed", mask_index=find(w, "Watershed", "mask"),
                               expansion_pixels=3))
    settle()
    w._on_region_drawn([QPointF(x, y) for x, y in [(20.5, 15.2), (200.7, 30.1), (150.3, 180.9), (25.0, 140.0)]])
    settle()
    w._run_threshold_compute(dict(mask_index=find(w, "Watershed_Expand", "mask"), method="otsu",
                                  region_mode="full"))
    settle()
    w._phenotyping_tab.import_state({"cell_types": ["Nuclear", "Marked"],
                                     "states": [[dna, "Nuclear", 1], ["152Sm_CD3", "Marked", 1]]})
    w._run_cell_identification()
    settle()
    markers = [i for i in range(w._channel_model.rowCount())
               if w._channel_model.channel(i).can_be_active and w._channel_model.channel(i).active]
    w._run_clustering(dict(mask_index=find(w, "Watershed_Expand", "mask"), method="kmeans", n_clusters=3,
                           normalization="zscore", use_pca=False, pca_components=None,
                           selected_channels=markers))
    settle()
    return w
