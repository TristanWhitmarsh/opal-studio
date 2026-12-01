"""
Main application window — assembles the three-panel layout.
Handles image loading, coordinate mapping, and background operations.
"""

from __future__ import annotations

import sys
import os
import math
import threading
import multiprocessing
from pathlib import Path
import random
import colorsys
import xml.etree.ElementTree as ET
import numpy as np
import tifffile
from PySide6.QtCore import Qt, Slot, QPoint, QSize, Signal, QPointF, QTimer
from PySide6.QtGui import (
     QImage, QPainter, QPixmap, QColor, QIcon, QPolygonF, QAction
)
from PySide6.QtWidgets import (
    QMainWindow, QFileDialog, QSplitter, QWidget, QStackedWidget,
    QHBoxLayout, QVBoxLayout, QStatusBar, QMessageBox, QTabWidget,
    QApplication, QScrollBar, QLabel
)

from opal_studio.cell_area import PolygonArea, cells_in_area, label_centroids
from opal_studio.channel_model import Channel, ChannelListModel
from opal_studio.image_loader import (
    ImageData, open_image, open_spatialdata_collection,
    spatialdata_channel_maxima, get_tile, _get_yx
)
from opal_studio.region_io import geojson_region_parts
from opal_studio.widgets.channel_panel import ChannelPanel
from opal_studio.widgets.image_canvas import ImageCanvas
from opal_studio.widgets.operations_panel import OperationsPanel
from opal_studio.widgets.phenotyping_tab import PhenotypingTab
from opal_studio.widgets.clustering_heatmap_tab import ClusteringHeatmapTab
from opal_studio.widgets.scatter_plot_tab import ScatterPlotTab
from opal_studio.widgets.brightfield_view import BrightfieldView

import scipy.ndimage as ndi
from scipy.ndimage import distance_transform_edt, find_objects
from skimage.segmentation import find_boundaries
from skimage.measure import find_contours
from skimage.morphology import white_tophat, opening, closing, disk


def _app_version() -> str:
    """Return the app version for the title bar.

    Reads ``opal_studio.__version__`` -- the single source of the version -- so a
    source checkout shows the current version even when stale install metadata
    (e.g. an old ``opal_studio.egg-info``) is lying around.
    """
    try:
        from opal_studio import __version__
        return __version__
    except Exception:
        return ""


_APP_VERSION = _app_version()
_APP_TITLE = f"Opal Studio {_APP_VERSION}".rstrip()

# Display range for a deconvolved stain channel. Optical density runs roughly
# 0-0.2 on an H&E scan, so this is the top of the useful range rather than a
# hard limit; the channel's own slider adjusts it like any other.
DECONVOLUTION_DISPLAY_MAX = 0.25

# Largest area, in megapixels, that a brightfield segmentation run will read at
# full resolution in one go. A whole-slide scan is orders of magnitude bigger;
# above this the run stops and points at the region modes instead.
BRIGHTFIELD_MAX_MEGAPIXELS = 120.0

# A channel's limits start at these intensity percentiles. IMC channels are
# mostly zero or near it and carry saturated hot pixels, so the maximum (a hot
# pixel) renders almost black and a low percentile renders every cell at full
# brightness; the 99.9th percentile clips only the brightest pixels.
DISPLAY_PERCENTILES = (1.0, 99.9)

# Pixels a pyramid level needs before its percentiles are used for the range.
DISPLAY_RANGE_MIN_PIXELS = 2_000_000


def _finite_values(data: np.ndarray) -> np.ndarray:
    values = np.asarray(data).ravel()
    if np.issubdtype(values.dtype, np.floating):
        values = values[np.isfinite(values)]
    return values


def display_range(data: np.ndarray) -> tuple[float, float, float, float]:
    """(data_min, data_max, range_min, range_max) for rendering a channel.

    The data range is the full intensity range, so the limits slider reaches
    every value; the limits start at the DISPLAY_PERCENTILES, as fractions of
    it. Very large arrays are subsampled for the percentiles. When almost every
    pixel is at the lower percentile (a near-empty channel), the upper one comes
    from the pixels above it, so its few signal pixels still show.
    """
    values = _finite_values(data)
    if values.size == 0:
        return 0.0, 1.0, 0.0, 1.0
    data_min, data_max = float(values.min()), float(values.max())
    if data_max <= data_min:
        return data_min, data_min + 1.0, 0.0, 1.0
    sample = np.asarray(data)
    if sample.size > 4 * DISPLAY_RANGE_MIN_PIXELS and sample.ndim >= 2:
        step = int(np.ceil(np.sqrt(sample.size / (4 * DISPLAY_RANGE_MIN_PIXELS))))
        sample = sample[::step, ::step]
    sample = _finite_values(sample)
    low, high = (float(v) for v in np.percentile(sample, DISPLAY_PERCENTILES))
    if high <= low:
        above = sample[sample > low]
        high = float(np.percentile(above, DISPLAY_PERCENTILES[1])) if above.size else data_max
    span = data_max - data_min
    return data_min, data_max, (low - data_min) / span, (high - data_min) / span


def restored_limits(entry: dict, ranges: tuple) -> tuple[float, float, float, float]:
    """(data_min, data_max, range_min, range_max) for a channel loaded from a project.

    *ranges* is the channel's display_range. The saved limits keep their
    intensities, and a saved range wider than *ranges* (from full resolution) is
    kept. Projects saved before the limits slider spanned the full intensity
    range stored the limits as fractions of the percentile range; they are
    converted so the channel looks as it did.
    """
    data_min, data_max, low, high = ranges
    limits = (float(entry.get("range_min", 0.0)), float(entry.get("range_max", 1.0)))
    if entry.get("range_basis") != "full":
        return (data_min, data_max, *(low + f * (high - low) for f in limits))
    saved_min, saved_max = float(entry["data_min"]), float(entry["data_max"])
    values = [saved_min + f * (saved_max - saved_min) for f in limits]
    data_min, data_max = min(data_min, saved_min), max(data_max, saved_max)
    return (data_min, data_max, *((v - data_min) / (data_max - data_min) for v in values))


def project_io_unique(existing: dict, name: str) -> str:
    """Return a key based on *name* that is not already present in *existing*."""
    if name not in existing:
        return name
    i = 1
    while f"{name}_{i}" in existing:
        i += 1
    return f"{name}_{i}"


def expand_labels_watershed(labels, expansion_pixels=6):
    """
    Expand labeled regions using watershed, ensuring touching cells are separated.
    """
    # 1. Create the expansion mask
    mask = labels > 0
    distances = distance_transform_edt(~mask)
    expansion_mask = distances <= expansion_pixels

    # 2. Define the Topography
    elevation = distances

    # 3. Create Markers
    boundaries = find_boundaries(labels, mode='inner')
    markers = labels.copy()
    markers[boundaries] = 0
    
    # 3b. Safety: Resurrection for tiny cells
    unique_labels = np.unique(labels)
    unique_markers = np.unique(markers)
    if len(unique_labels) != len(unique_markers):
        lost_cells = np.setdiff1d(unique_labels, unique_markers)
        lost_cells = lost_cells[lost_cells != 0]
        
        if len(lost_cells) > 0:
            for cell_id in lost_cells:
                coords = np.argwhere(labels == cell_id)
                if len(coords) > 0:
                    center = coords.mean(axis=0).astype(int)
                    markers[center[0], center[1]] = cell_id

    # 4. Apply watershed with explicit types for Cython compatibility
    from skimage.segmentation import watershed
    expanded_labels = watershed(
        elevation.astype(np.float32),
        markers=markers.astype(np.int32),
        mask=expansion_mask,
        watershed_line=True
    )
    
    return expanded_labels


def expand_labels_labelmap(labels, expansion_pixels=6):
    """
    Expand labeled regions by simple dilation, preserving each cell's integer label value.
    Touching cells overwrite each other based on proximity (Voronoi-style via distance transform),
    with no watershed separation lines.
    """
    from skimage.segmentation import expand_labels
    return expand_labels(labels, distance=expansion_pixels)


def instance_labels(mask_ch):
    """The label map of a mask channel: one integer ID per cell.

    An expanded mask keeps its IDs in processed_data, and a label map is its own
    answer. Any other binary mask is separated into cells. That has to be
    4-connected: the watershed line of expand_labels_watershed only separates cells
    left/right and up/down, so neighbours can still meet at a corner, and counting
    corners as connected merges them, until a whole image can become one cell. Each
    expanded cell is itself 4-connected, so this does not split cells either.
    """
    if mask_ch.processed_data is not None:
        return mask_ch.processed_data
    labels = mask_ch.mask_data
    foreground = labels > 0
    if foreground.any() and labels.max() == labels[foreground].min():
        from scipy import ndimage
        return ndimage.label(foreground)[0].astype(np.int32)
    return labels


def _simple_merge_masks(masks: list[np.ndarray]) -> np.ndarray:
    """Overlay label masks in list order (top → bottom), later masks winning.

    Each mask is laid onto the running result in order.  Wherever a cell in the
    current mask overlaps one or more cells already placed by an earlier mask,
    those earlier cells are removed **in full** (not just the overlapping
    pixels) and the current cell takes their place.  Labels are offset per mask
    so every surviving cell keeps a unique id.

    Parameters
    ----------
    masks:
        2-D integer label arrays (0 = background), all the same shape, ordered
        top-to-bottom as shown in the Merge tab's list.

    Returns
    -------
    np.ndarray
        int32 label array with the merged cells.
    """
    result = np.zeros_like(np.asarray(masks[0]), dtype=np.int32)
    offset = 0
    for m in masks:
        m = np.asarray(m, dtype=np.int32)
        fg = m > 0
        if not fg.any():
            continue
        # Earlier cells that this mask's foreground touches — evict them whole.
        overlapped = np.unique(result[fg])
        overlapped = overlapped[overlapped > 0]
        if overlapped.size:
            result[np.isin(result, overlapped)] = 0
        # Place this mask's cells, offsetting ids to stay globally unique.
        result[fg] = m[fg] + offset
        offset = int(result.max())
    return result


_IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
_IMAGE_FILTER = "*.ome.tif *.ome.tiff *.tif *.tiff *.png *.jpg *.jpeg *.bmp"


def _zarr_folder_kind(path: Path) -> str | None:
    """'project' for an Opal Studio project, 'spatialdata' for another
    SpatialData folder, None for anything else."""
    import json
    try:
        meta = json.loads((path / "zarr.json").read_text())
        if "opal_studio" in meta.get("attributes", {}):
            return "project"
    except Exception:
        pass
    if (path / "images").is_dir():
        return "spatialdata"
    return None


class MainWindow(QMainWindow):
    """Top-level window for Opal Studio."""

    # Signals for cross-thread communication
    segmentationResultReady = Signal(object, str, bool, object, object, str, bool, int, object, bool, object) # labels, name, is_cell_mask, color, contour_data, source_marker, is_type_mask, target_idx, pos_lut, random_colors, aux_labels
    segmentationError = Signal(str)
    segmentationStatus = Signal(str)  # thread-safe status-bar text from worker reader
    segmentationTileReady = Signal(object)  # dict with tile info from child process
    preprocessingResultReady = Signal(str, str, object, object) # original_name, suffix, data, display_range
    fullResolutionExtremesReady = Signal(object, object) # image, {channel index: (min, max)}
    preprocessingError = Signal(str)
    operationProgress = Signal(int, int)
    operationFinished = Signal(int)
    positivityFinished = Signal(str)  # message for the "finished" popup
    thresholdMeansReady = Signal(object, object, object, int, object, object)  # labels, cell_means dict, all_thresholds dict, mask_model_idx, cell_ids, inactive channel rows
    contoursReady = Signal(object, object)  # label map, contour_data built from it
    clusteringHeatmapReady = Signal(object, object, object)  # cluster_ids, channel_names, heatmap_data
    clusteringDimReductionReady = Signal(object, object, object, object)  # tsne_coords, umap_coords, cluster_labels, cluster_colors
    clusteringMetricsReady = Signal(str)
    clusterTypesIdentified = Signal(object)  # dict[int, str]  cluster_id -> type_name
    brightfieldResultReady = Signal(object)  # (H, W, 3) uint8 ndarray

    def __init__(self):
        super().__init__()
        print("DEBUG: MainWindow initializing...")
        self.setWindowTitle(_APP_TITLE)
        self.resize(1400, 900)
        # Images, SpatialData folders and projects can be dropped onto the window.
        self.setAcceptDrops(True)

        # Data model
        self._channel_model = ChannelListModel()
        # Mask outlines are built on demand and shared by every channel that
        # uses the same label map (see _ensure_contours).
        self._contour_cache: dict = {}        # id(labels) -> (weakref(labels), contour_data)
        self._contour_pending: dict = {}      # id(labels) -> labels, while being built
        self._image: ImageData | None = None
        self._project_path: str | None = None   # current .zarr project file, if any
        self._spatialdata_collection = None
        self._spatialdata_slice_index = 0
        self._pending_spatialdata_slice = 0

        # Components
        self._channel_panel = ChannelPanel(self._channel_model)
        self._canvas = ImageCanvas(self._channel_model)
        self._ops_panel = OperationsPanel(self._channel_model, self)
        self._phenotyping_tab = PhenotypingTab(self._channel_model)
        self._clustering_heatmap_tab = ClusteringHeatmapTab()
        self._tsne_tab = ScatterPlotTab("t-SNE")
        self._umap_tab = ScatterPlotTab("UMAP")
        self._brightfield_view = BrightfieldView(self._channel_model)
        # A loaded brightfield / H&E scan is a pyramidal image like any other, so
        # it gets a real canvas — lazy tile loading and zoom to full resolution —
        # rather than the single-raster view used for a generated brightfield.
        self._bf_canvas = ImageCanvas(self._channel_model)
        self._active_cluster_ids: list[int] = []
        self._cluster_cell_ids: "np.ndarray | None" = None
        self._cluster_labels_arr: "np.ndarray | None" = None
        self._cluster_working_labels: "np.ndarray | None" = None

        # Signals
        self._ops_panel.runSegmentationRequested.connect(self._start_segmentation)
        self._ops_panel.runPreprocessingRequested.connect(self._run_preprocessing)
        self._ops_panel.runBrightfieldRequested.connect(self._run_brightfield)
        self.brightfieldResultReady.connect(self._on_brightfield_complete)
        self._ops_panel.runMaskProcessingRequested.connect(self._run_mask_expansion)
        self._ops_panel.runCellPositivityRequested.connect(self._run_cell_positivity)
        self._ops_panel.runCellIdentificationRequested.connect(self._run_cell_identification)
        self._ops_panel.runClusteringRequested.connect(self._run_clustering)
        self._ops_panel.runClusterCellIdentificationRequested.connect(self._run_cluster_cell_identification)
        self._ops_panel.runThresholdComputeRequested.connect(self._run_threshold_compute)
        self._ops_panel.applyThresholdRequested.connect(self._apply_threshold_positivity)
        self.operationProgress.connect(self._ops_panel.set_progress_info)
        self.segmentationStatus.connect(lambda m: self._status.showMessage(m))
        self.operationFinished.connect(self._on_operation_complete)
        self.positivityFinished.connect(self._on_positivity_finished)
        self.thresholdMeansReady.connect(self._on_threshold_means_ready)
        self.contoursReady.connect(self._on_contours_ready)
        self.clusteringHeatmapReady.connect(self._on_clustering_heatmap_ready)
        self.clusterTypesIdentified.connect(self._on_cluster_types_identified)
        self.clusteringDimReductionReady.connect(self._on_dim_reduction_ready)
        self.clusteringMetricsReady.connect(self._ops_panel.set_clustering_metrics)
        self._clustering_heatmap_tab.clusterRenamed.connect(self._on_cluster_renamed)
        self._channel_model.dataChanged.connect(self._on_channel_data_changed)
        
        self.segmentationResultReady.connect(self._on_segmentation_complete)
        self.segmentationError.connect(self._on_segmentation_error)
        self.segmentationTileReady.connect(self._on_segmentation_tile_ready)
        self._ops_panel.cancelSegmentationRequested.connect(self._cancel_segmentation)
        self.preprocessingResultReady.connect(self._on_preprocessing_complete)
        self.fullResolutionExtremesReady.connect(self._on_full_resolution_extremes)
        self.preprocessingError.connect(self._on_segmentation_error)
        self._canvas.pixelHovered.connect(self._on_pixel_hovered)
        self._segmentation_proc = None
        self._seg_preview_channel_idx = -1
        self._seg_cancelled = False

        # Connect drawing signals between panel and canvas / brightfield view
        self._channel_panel._draw_btn.toggled.connect(self._canvas.set_draw_mode)
        self._channel_panel._draw_btn.toggled.connect(self._brightfield_view.set_draw_mode)
        self._channel_panel._draw_btn.toggled.connect(self._bf_canvas.set_draw_mode)
        self._channel_panel._simplification_spin.valueChanged.connect(self._canvas.set_simplification_epsilon)
        self._channel_panel._simplification_spin.valueChanged.connect(self._brightfield_view.set_simplification_epsilon)
        self._channel_panel._simplification_spin.valueChanged.connect(self._bf_canvas.set_simplification_epsilon)
        self._canvas.regionDrawn.connect(self._on_region_drawn)
        self._brightfield_view.regionDrawn.connect(self._on_region_drawn)
        self._bf_canvas.regionDrawn.connect(self._on_region_drawn)
        self._bf_canvas.pixelHovered.connect(self._on_pixel_hovered)

        # Sync viewport between multiplex canvas and brightfield view
        self._viewport_syncing = False
        self._canvas.viewportChanged.connect(self._sync_canvas_to_brightfield)
        self._brightfield_view.viewportChanged.connect(self._sync_brightfield_to_canvas)

        # Layout
        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.addWidget(self._channel_panel)
        
        self._center_tabs = QTabWidget()

        self._multiplex_tab = QWidget()
        multiplex_layout = QVBoxLayout(self._multiplex_tab)
        multiplex_layout.setContentsMargins(0, 0, 0, 0)
        multiplex_layout.setSpacing(0)
        multiplex_layout.addWidget(self._canvas, 1)

        self._slice_controls = QWidget()
        slice_layout = QHBoxLayout(self._slice_controls)
        slice_layout.setContentsMargins(8, 4, 8, 4)
        self._slice_label = QLabel("Slice 1 / 1")
        self._slice_scrollbar = QScrollBar(Qt.Orientation.Horizontal)
        self._slice_scrollbar.setRange(1, 1)
        self._slice_scrollbar.setSingleStep(1)
        self._slice_scrollbar.setPageStep(1)
        self._slice_scrollbar.valueChanged.connect(self._on_spatialdata_slice_changed)
        slice_layout.addWidget(self._slice_label)
        slice_layout.addWidget(self._slice_scrollbar, 1)
        self._slice_controls.hide()
        multiplex_layout.addWidget(self._slice_controls)

        self._slice_load_timer = QTimer(self)
        self._slice_load_timer.setSingleShot(True)
        self._slice_load_timer.setInterval(120)
        self._slice_load_timer.timeout.connect(self._load_pending_spatialdata_slice)
        
        # Inject an invisible native icon to force the tab bar to draw taller, preventing cut-off text
        spacer_pixmap = QPixmap(1, 24)
        spacer_pixmap.fill(Qt.GlobalColor.transparent)
        spacer_icon = QIcon(spacer_pixmap)
        
        self._center_tabs.setIconSize(QSize(1, 24))
        # The Brightfield tab shows whichever of the two applies: a canvas for a
        # loaded RGB scan, or the single-raster view for one generated from the
        # multiplex channels.
        self._brightfield_stack = QStackedWidget()
        self._brightfield_stack.addWidget(self._brightfield_view)   # index 0
        self._brightfield_stack.addWidget(self._bf_canvas)          # index 1

        self._center_tabs.addTab(self._multiplex_tab, spacer_icon, "Multiplex")
        self._center_tabs.addTab(self._brightfield_stack, spacer_icon, "Brightfield")
        self._center_tabs.addTab(self._phenotyping_tab, spacer_icon, "Phenotyping")
        self._center_tabs.addTab(self._clustering_heatmap_tab, spacer_icon, "Heatmap")
        self._center_tabs.addTab(self._tsne_tab, spacer_icon, "t-SNE")
        self._center_tabs.addTab(self._umap_tab, spacer_icon, "UMAP")
        self._splitter.addWidget(self._center_tabs)
        
        self._splitter.addWidget(self._ops_panel)
        
        self._splitter.setStretchFactor(0, 0) # channel
        self._splitter.setStretchFactor(1, 1) # canvas
        self._splitter.setStretchFactor(2, 0) # operations
        self._splitter.setSizes([300, 630, 350])
        self._splitter.setCollapsible(0, False)  # channel panel cannot vanish
        self._splitter.setCollapsible(2, False)  # operations panel cannot vanish
        self._channel_panel.setMinimumWidth(180)
        self._ops_panel.setMinimumWidth(220)
        
        self.setCentralWidget(self._splitter)

        self._status = QStatusBar()
        self.setStatusBar(self._status)

        # Permanent loading indicator pinned to the right of the status bar so
        # the user always knows the canvas is rendering (vs. frozen).
        self._loading_label = QLabel("")
        self._loading_label.setStyleSheet("color: #f0c000; padding-right: 8px;")
        self._status.addPermanentWidget(self._loading_label)
        self._canvas.loadingChanged.connect(self._on_canvas_loading)

        self._setup_menus()

    @Slot(bool)
    def _on_canvas_loading(self, loading: bool):
        """Reflect the canvas render state in the bottom-right status bar."""
        self._loading_label.setText("● Loading…" if loading else "")

    def _setup_menus(self):
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("&File")

        # ── New (clear everything) ──────────────────────────────────────────
        new_act = QAction("&New Project", self)
        new_act.setShortcut("Ctrl+N")
        new_act.triggered.connect(self._on_new_project)
        file_menu.addAction(new_act)

        file_menu.addSeparator()

        # ── Open ────────────────────────────────────────────────────────────
        open_act = QAction("&Open Image…", self)
        open_act.setShortcut("Ctrl+O")
        open_act.triggered.connect(self._on_open)
        file_menu.addAction(open_act)

        open_sdata_act = QAction("Open S&patialData…", self)
        open_sdata_act.setShortcut("Ctrl+Shift+O")
        open_sdata_act.triggered.connect(self._on_open_spatialdata)
        file_menu.addAction(open_sdata_act)

        open_project_act = QAction("Open Pro&ject…", self)
        open_project_act.triggered.connect(self._on_open_project)
        file_menu.addAction(open_project_act)

        file_menu.addSeparator()

        # ── Save project (primary save) ─────────────────────────────────────
        save_project_act = QAction("&Save Project", self)
        save_project_act.setShortcut("Ctrl+S")
        save_project_act.triggered.connect(self._on_save_project)
        file_menu.addAction(save_project_act)

        save_project_as_act = QAction("Save Project &As…", self)
        save_project_as_act.setShortcut("Ctrl+Shift+S")
        save_project_as_act.triggered.connect(self._on_save_project_as)
        file_menu.addAction(save_project_as_act)

        file_menu.addSeparator()

        # ── Import individual elements ──────────────────────────────────────
        import_menu = file_menu.addMenu("&Import")

        act = QAction("&Masks…", self)
        act.triggered.connect(lambda: self._on_import_masks(target="mask"))
        import_menu.addAction(act)

        act = QAction("&Positivity…", self)
        act.triggered.connect(lambda: self._on_import_masks(target="cell"))
        import_menu.addAction(act)

        act = QAction("&Types…", self)
        act.triggered.connect(self._on_import_types)
        import_menu.addAction(act)

        act = QAction("&Regions…", self)
        act.triggered.connect(self._on_import_regions)
        import_menu.addAction(act)

        act = QAction("&Contours…", self)
        act.triggered.connect(self._on_import_contours)
        import_menu.addAction(act)

        act = QAction("P&henotyping…", self)
        act.triggered.connect(self._on_import_phenotypes)
        import_menu.addAction(act)

        # ── Export individual elements ──────────────────────────────────────
        export_menu = file_menu.addMenu("&Export")

        act = QAction("&Masks…", self)
        act.triggered.connect(lambda: self._on_export_masks(target="mask"))
        export_menu.addAction(act)

        act = QAction("&Positivity…", self)
        act.triggered.connect(lambda: self._on_export_masks(target="cell"))
        export_menu.addAction(act)

        act = QAction("&Types…", self)
        act.triggered.connect(self._on_export_types)
        export_menu.addAction(act)

        act = QAction("&Regions…", self)
        act.triggered.connect(self._on_export_regions)
        export_menu.addAction(act)

        act = QAction("&Contours…", self)
        act.triggered.connect(self._on_export_contours)
        export_menu.addAction(act)

        act = QAction("P&henotyping…", self)
        act.triggered.connect(self._on_export_phenotypes)
        export_menu.addAction(act)

        act = QAction("&Brightfield…", self)
        act.triggered.connect(self._on_export_brightfield)
        export_menu.addAction(act)

        act = QAction("Cell &Data…", self)
        act.triggered.connect(self._on_export_cells)
        export_menu.addAction(act)

        file_menu.addSeparator()

        download_act = QAction("&Download All Models…", self)
        download_act.setToolTip(
            "Fetch every segmentation and positivity model now, so Opal Studio "
            "works later without an internet connection.")
        download_act.triggered.connect(self._on_download_all_models)
        file_menu.addAction(download_act)

        file_menu.addSeparator()

        quit_act = QAction("&Quit", self)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

    def _on_open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", f"Images ({_IMAGE_FILTER});;All files (*)")
        if path: self._load_image(path)

    # ── Drag and drop ─────────────────────────────────────────────────────────
    @staticmethod
    def _dropped_path(event) -> str | None:
        """The single local file or folder being dragged, if there is one."""
        mime = event.mimeData()
        if not mime.hasUrls():
            return None
        urls = [u for u in mime.urls() if u.isLocalFile()]
        if len(urls) != 1:
            return None
        return urls[0].toLocalFile().rstrip("/\\") or None

    def dragEnterEvent(self, event):
        if self._dropped_path(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if self._dropped_path(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        path = self._dropped_path(event)
        if not path:
            event.ignore()
            return
        event.acceptProposedAction()
        # Load after the drop returns, so the drag source (e.g. a file manager)
        # isn't left waiting while a large image opens.
        QTimer.singleShot(0, lambda: self._open_path(path))

    def _open_path(self, path: str):
        """Open whatever *path* is: an image file, a project or a SpatialData folder."""
        p = Path(path)
        if p.is_dir():
            kind = _zarr_folder_kind(p)
            if kind == "project":
                self._load_project(str(p))
            elif kind == "spatialdata":
                self._load_spatialdata(str(p))
            else:
                QMessageBox.warning(
                    self, "Open",
                    f"{p.name} is not an Opal Studio project or a SpatialData folder.")
        elif p.is_file():
            if p.name.lower() == "zarr.json":   # dropped the folder's metadata file
                self._open_path(str(p.parent))
            elif p.suffix.lower() in _IMAGE_SUFFIXES:
                self._load_image(str(p))
            else:
                QMessageBox.warning(
                    self, "Open",
                    f"Can't open {p.name}. Drop an image ({', '.join(sorted(_IMAGE_SUFFIXES))}), "
                    "a project (.zarr) or a SpatialData folder.")

    def _on_open_spatialdata(self):
        """Let the user pick a SpatialData root directory, then load it."""
        path = QFileDialog.getExistingDirectory(self, "Open SpatialData Directory", "")
        if path:
            self._load_spatialdata(path)

    def _load_spatialdata(self, path: str):
        """Open a SpatialData directory and set it as the active image."""
        try:
            self._project_path = None
            self.setWindowTitle(_APP_TITLE)
            collection = open_spatialdata_collection(path)
            img = collection.open_image(0)
            self._image = img
            self._spatialdata_collection = collection
            self._spatialdata_slice_index = 0
            self._pending_spatialdata_slice = 0

            from opal_studio.channel_model import default_active, generate_spaced_colors
            palette = generate_spaced_colors(len(img.channel_names))
            active = default_active(img.channel_names)

            # Efficiently compute per-channel maxima from coarsest level once
            self._status.showMessage("Computing channel ranges...")
            maxima = spatialdata_channel_maxima(img)

            channels = []
            for i, name in enumerate(img.channel_names):
                rgb = palette[i]
                channels.append(Channel(
                    name=name, color=QColor(*rgb),
                    visible=True,
                    data_min=0.0,
                    data_max=float(maxima[i]),
                    index=i,
                    active=active[i],
                ))
            self._channel_model.set_channels(channels)

            self._canvas.set_image(img)
            self._ops_panel.reset()
            self._phenotyping_tab.clear()
            self._clustering_heatmap_tab.clear()

            slice_count = len(collection)
            self._slice_scrollbar.blockSignals(True)
            self._slice_scrollbar.setRange(1, slice_count)
            self._slice_scrollbar.setValue(1)
            self._slice_scrollbar.blockSignals(False)
            self._slice_label.setText(
                f"Slice 1 / {slice_count}: {collection.image_names[0]}"
            )
            self._slice_controls.setVisible(slice_count > 1)
            self._status.showMessage(
                f"Loaded SpatialData: {Path(path).name} (slice 1 of {slice_count})",
                5000,
            )
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Error", f"Could not load SpatialData: {e}")

    @Slot(int)
    def _on_spatialdata_slice_changed(self, value: int):
        collection = self._spatialdata_collection
        if collection is None:
            return
        index = value - 1
        if not 0 <= index < len(collection):
            return

        self._pending_spatialdata_slice = index
        self._slice_label.setText(
            f"Slice {value} / {len(collection)}: {collection.image_names[index]}"
        )
        if index == self._spatialdata_slice_index:
            self._slice_load_timer.stop()
            return

        # Coalesce rapid scrollbar changes. Opening a slice below only builds
        # lazy metadata objects; pixel chunks remain on the render thread.
        self._slice_load_timer.start()

    @Slot()
    def _load_pending_spatialdata_slice(self):
        collection = self._spatialdata_collection
        if collection is None:
            return
        index = self._pending_spatialdata_slice
        if index == self._spatialdata_slice_index:
            return

        try:
            img = collection.open_image(index)
            self._image = img
            self._spatialdata_slice_index = index

            from opal_studio.channel_model import default_active, generate_spaced_colors
            palette = generate_spaced_colors(len(img.channel_names))
            active = default_active(img.channel_names)
            previous = [
                self._channel_model.channel(i)
                for i in range(min(self._channel_model.rowCount(), len(img.channel_names)))
            ]
            channels = []
            for i, name in enumerate(img.channel_names):
                old = previous[i] if i < len(previous) else None
                if old is not None and old.index == i and not (
                    old.is_mask or old.is_cell_mask or old.is_type_mask
                    or old.is_processed or old.is_region
                ):
                    channels.append(Channel(
                        name=name,
                        color=QColor(old.color),
                        visible=old.visible,
                        selected=old.selected,
                        range_min=old.range_min,
                        range_max=old.range_max,
                        data_min=old.data_min,
                        data_max=old.data_max,
                        index=i,
                        alpha=old.alpha,
                        active=old.active,
                    ))
                else:
                    channels.append(Channel(
                        name=name,
                        color=QColor(*palette[i]),
                        visible=True,
                        data_min=0.0,
                        data_max=1.0,
                        index=i,
                        active=active[i],
                    ))

            self._channel_model.set_channels(channels)
            self._canvas.set_image(img, load_overview=False)
            self._ops_panel.reset()
            self._phenotyping_tab.clear()
            self._clustering_heatmap_tab.clear()
            self._status.showMessage(
                f"Loaded slice {index + 1} of {len(collection)}: "
                f"{collection.image_names[index]}",
                3000,
            )
        except Exception as e:
            import traceback; traceback.print_exc()
            self._slice_scrollbar.blockSignals(True)
            self._slice_scrollbar.setValue(self._spatialdata_slice_index + 1)
            self._slice_scrollbar.blockSignals(False)
            QMessageBox.critical(self, "Error", f"Could not load SpatialData slice: {e}")

    def _on_new_project(self):
        """Discard all loaded data and return to a blank workspace."""
        reply = QMessageBox.question(
            self,
            "New Project",
            "This will remove all loaded data (image, channels, masks, regions, "
            "and analysis results). Any unsaved work will be lost.\n\nContinue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self._slice_load_timer.stop()
        self._image = None
        self._project_path = None
        self._spatialdata_collection = None
        self._spatialdata_slice_index = 0
        self._pending_spatialdata_slice = 0
        self._brightfield_rgb = None
        self.setWindowTitle(_APP_TITLE)
        self._slice_controls.hide()

        self._channel_model.has_brightfield = False
        self._channel_model.set_channels([])
        self._canvas.clear()
        self._bf_canvas.force_rgb = False
        self._bf_canvas.clear()
        self._brightfield_view.clear()
        self._brightfield_stack.setCurrentWidget(self._brightfield_view)
        self._ops_panel.reset()
        self._phenotyping_tab.clear()
        self._clustering_heatmap_tab.clear()
        self._tsne_tab.clear()
        self._umap_tab.clear()
        self._status.showMessage("Cleared all data", 3000)

    def _load_image(self, path: str):
        try:
            self._slice_load_timer.stop()
            self._project_path = None
            self.setWindowTitle(_APP_TITLE)
            self._spatialdata_collection = None
            self._slice_controls.hide()
            img = open_image(path)
            self._image = img
            
            if img.is_rgb:
                # A brightfield / H&E scan carries no marker channels, but the
                # two stains can be separated out of the RGB. The haematoxylin
                # channel is offered as an ordinary channel so the single-channel
                # nuclei models can work on it; it holds no pixels of its own and
                # is computed from the RGB wherever it is needed.
                self._channel_model.has_brightfield = True
                self._channel_model.set_channels([Channel(
                    name="Hematoxylin", color=QColor(255, 255, 255), visible=True,
                    data_min=0.0, data_max=DECONVOLUTION_DISPLAY_MAX,
                    index=-1, deconvolution="hematoxylin",
                )])
                self._show_brightfield_image(img)
            else:
                from opal_studio.channel_model import default_active, generate_spaced_colors
                palette = generate_spaced_colors(len(img.channel_names))
                active = default_active(img.channel_names)
                ranges = self._channel_display_ranges(img, range(len(img.channel_names)))
                channels = []
                for i, name in enumerate(img.channel_names):
                    dmin, dmax, rmin, rmax = ranges[i]
                    rgb = palette[i]
                    channels.append(Channel(
                        name=name, color=QColor(*rgb),
                        visible=True, data_min=float(dmin), data_max=float(dmax),
                        range_min=float(rmin), range_max=float(rmax), index=i,
                        active=active[i],
                    ))
                # Clear the flag before the reset: set_channels emits modelReset,
                # which is what makes the segmentation tabs rebuild their channel
                # lists, and they read the flag as they do it.
                self._channel_model.has_brightfield = False
                self._channel_model.set_channels(channels)
                self._widen_to_full_resolution(img, range(len(img.channel_names)))
                self._canvas.set_image(img)
                self._bf_canvas.force_rgb = False
                self._bf_canvas.clear()
                self._brightfield_stack.setCurrentWidget(self._brightfield_view)

            self._ops_panel.reset()
            self._phenotyping_tab.clear()
            self._clustering_heatmap_tab.clear()
            self._status.showMessage(f"Loaded: {Path(path).name}", 5000)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Error", f"Could not load image: {e}")

    def _on_export_masks(self, target="mask"):
        if not self._image: return
        
        # 1. Collect all matching masks
        masks = []
        names = []
        label = "Masks" if target == "mask" else "Cells"
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            # Filter by target
            is_match = False
            if target == "mask" and ch.is_mask and not ch.is_cell_mask:
                is_match = True
            elif target == "cell" and ch.is_cell_mask:
                is_match = True
                
            if is_match and ch.mask_data is not None:
                prefix = "Cell: " if ch.is_cell_mask else "Mask: "
                masks.append(ch.mask_data)
                names.append(prefix + ch.name)
        
        if not masks:
            QMessageBox.information(self, "Export", f"No {label.lower()} found to export.")
            return
            
        # 2. Ask for filename
        path, _ = QFileDialog.getSaveFileName(self, f"Export {label}", "", "OME-TIFF (*.ome.tif *.ome.tiff)")
        if not path: return
        if not path.lower().endswith(".ome.tif") and not path.lower().endswith(".ome.tiff"):
            path += ".ome.tif"
            
        # 3. Write OME-TIFF
        try:
            data = np.stack(masks) # (C, H, W)
            # Ensure uint16 or uint32 if labels are large
            if data.max() < 65535:
                data = data.astype(np.uint16)
            else:
                data = data.astype(np.uint32)
                
            tifffile.imwrite(
                path,
                data,
                ome=True,
                metadata={'axes': 'CYX', 'Channel': {'Name': names}},
                compression='zlib'
            )
            self._status.showMessage(f"Exported {len(masks)} {label.lower()} to {Path(path).name}", 5000)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Export Error", f"Could not export {label.lower()}: {e}")

    def _on_import_masks(self, target="mask"):
        label = "Masks" if target == "mask" else "Cells"
        path, _ = QFileDialog.getOpenFileName(self, f"Import {label}", "", "Images (*.ome.tif *.ome.tiff *.tif *.tiff)")
        if not path: return
        
        try:
            with tifffile.TiffFile(path) as tif:
                series = tif.series[0]
                data = series.asarray() # (C, H, W) or (H, W)
                
                # Handle single channel case
                if data.ndim == 2:
                    data = data[np.newaxis, ...]
                
                # Extract names from OME-XML
                names = []
                try:
                    ome_xml = tif.ome_metadata
                    if ome_xml:
                        root = ET.fromstring(ome_xml)
                        ns = {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}
                        channels = root.findall(".//ome:Channel", ns)
                        if not channels:
                            channels = root.findall(".//{*}Channel")
                        for ch_xml in channels:
                            names.append(ch_xml.get("Name") or ch_xml.get("ID"))
                except:
                    pass
                
                if len(names) < data.shape[0]:
                    for i in range(len(names), data.shape[0]):
                        names.append(f"Imported Mask {i}")
                
                # Add to model
                imported_count = 0
                for i in range(data.shape[0]):
                    name = names[i]
                    # Determine if it's a cell mask or normal mask
                    is_cell = name.startswith("Cell: ")
                    is_reg_mask = name.startswith("Mask: ")
                    
                    # If prefix is missing, use the target requested by the user
                    final_is_cell = is_cell
                    if not is_cell and not is_reg_mask:
                        final_is_cell = (target == "cell")
                    
                    # Clean up name
                    clean_name = name
                    if is_cell: clean_name = name[len("Cell: "):]
                    elif is_reg_mask: clean_name = name[len("Mask: "):]
                    
                    mask_data = data[i].astype(np.int32)
                    contour_data = self._get_contour_data(mask_data)
                    
                    new_ch = Channel(
                        name=clean_name,
                        color=QColor(255, 255, 255),
                        visible=True,
                        is_mask=(not final_is_cell),
                        is_cell_mask=final_is_cell,
                        mask_data=mask_data,
                        contour_data=contour_data,
                        index=-1
                    )
                    self._channel_model.add_channel(new_ch)
                    imported_count += 1
                
            self._status.showMessage(f"Imported {imported_count} {label.lower()}", 5000)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Import Error", f"Could not import {label.lower()}: {e}")

    def _on_export_phenotypes(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export Phenotypes", "", "CSV Files (*.csv)")
        if not path: return
        if not path.lower().endswith(".csv"): path += ".csv"
        
        try:
            self._phenotyping_tab.save_to_csv(path)
            self._status.showMessage(f"Exported phenotypes to {Path(path).name}", 5000)
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Could not export phenotypes: {e}")

    def _on_import_phenotypes(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import Phenotypes", "", "CSV Files (*.csv)")
        if not path: return
        
        try:
            ignored = self._phenotyping_tab.load_from_csv(path) or []
            msg = f"Imported phenotypes from {Path(path).name}"
            if ignored:
                # Dropping them is intended — the table only has rows for real
                # channels — but say so, since a typo in a marker name looks
                # exactly like a marker that is simply not loaded.
                shown = ", ".join(ignored[:5])
                more = f" and {len(ignored) - 5} more" if len(ignored) > 5 else ""
                msg += f" — ignored {len(ignored)} marker(s) not in the channel list: {shown}{more}"
            self._status.showMessage(msg, 8000)
        except Exception as e:
            QMessageBox.critical(self, "Import Error", f"Could not import phenotypes: {e}")

    def _on_export_contours(self):
        if not self._image: return
        
        ch = self._channel_model.selected_channel()
        if ch and not ch.contour_data and self._contour_source(ch) is not None:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self._ensure_contours(ch, wait=True)
            finally:
                QApplication.restoreOverrideCursor()
        if not ch or not ch.contour_data:
            QMessageBox.warning(self, "Export Contours", "Please select a computed mask or cell channel with contours.")
            return
            
        path, _ = QFileDialog.getSaveFileName(self, "Export Contours", f"{ch.name}_contours.geojson", "GeoJSON (*.geojson)")
        if not path: return
        if not path.endswith(".geojson"): path += ".geojson"
        
        try:
            import json
            features = []
            
            for label_id, data in ch.contour_data.items():
                polygons = data.get("polygons", [])
                if not polygons: continue
                
                coordinates = []
                for poly in polygons:
                    ring = []
                    # QPolygonF contains QPointF points
                    for i in range(poly.count()):
                        pt = poly.at(i)
                        ring.append([pt.x(), pt.y()])
                        
                    # GeoJSON rings must be closed (first and last coordinate identical)
                    if ring and ring[0] != ring[-1]:
                        ring.append(ring[0])
                        
                    if len(ring) >= 4: # Minimum 4 points for a valid closed polygon (triangle: a, b, c, a)
                        coordinates.append(ring)
                        
                if not coordinates: continue
                
                # Cells are QuPath detections, unnamed like QuPath's own. The label ID
                # goes in the measurement table rather than the Hierarchy view.
                feature = {
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": coordinates
                    },
                    "properties": {
                        "objectType": "detection",
                        "measurements": {"Label": int(label_id)}
                    }
                }
                
                if len(coordinates) > 1:
                    # If multiple disconnected parts, represent as MultiPolygon
                    feature["geometry"]["type"] = "MultiPolygon"
                    feature["geometry"]["coordinates"] = [[ring] for ring in coordinates]
                    
                features.append(feature)
                
            geojson_col = {
                "type": "FeatureCollection",
                "features": features
            }
            
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(geojson_col, f)
                
            self._status.showMessage(f"Exported contours to {Path(path).name}", 5000)
            
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Export Error", f"Could not export contours: {e}")

    def _on_import_contours(self):
        if not self._image: return

        path, _ = QFileDialog.getOpenFileName(self, "Load Contours", "", "GeoJSON (*.geojson);;All files (*)")
        if not path: return

        try:
            import json
            import cv2
            from PySide6.QtGui import QPolygonF
            from opal_studio.image_loader import _get_yx

            with open(path, 'r', encoding='utf-8') as f:
                geojson_data = json.load(f)

            # Accept the several shapes QuPath emits as well as our own export:
            #   - a FeatureCollection: {"type": "FeatureCollection", "features": [...]}
            #   - a bare list of features: [{...}, {...}]   (QuPath multi-object export)
            #   - a single bare Feature: {"type": "Feature", ...}  (QuPath single-object export)
            if isinstance(geojson_data, list):
                features = geojson_data
            elif isinstance(geojson_data, dict) and geojson_data.get("type") == "Feature":
                features = [geojson_data]
            else:
                features = geojson_data.get("features", [])
            if not features:
                QMessageBox.information(self, "Load Contours", "No features found in GeoJSON file.")
                return

            h, w = _get_yx(self._image.base_shape, self._image.axes, self._image.is_rgb)
            labels = np.zeros((h, w), dtype=np.int32)
            contour_data = {}

            label_id = 1
            for feat in features:
                geom = feat.get("geometry", {})
                geom_type = geom.get("type", "")
                coords = geom.get("coordinates", [])

                if geom_type == "Polygon" and coords:
                    rings = [coords[0]]
                elif geom_type == "MultiPolygon" and coords:
                    rings = [sub[0] for sub in coords if sub]
                else:
                    continue

                polygons = []
                all_xs, all_ys = [], []
                for ring_coords in rings:
                    if len(ring_coords) < 3:
                        continue
                    # Coordinates are stored at pixel-centres (+0.5 offset from _get_contour_data).
                    # Subtract 0.5 before rounding so each centre maps back to its origin pixel.
                    pts_np = np.array([[c[0] - 0.5, c[1] - 0.5] for c in ring_coords], dtype=np.float64)
                    pts_np = np.round(pts_np).astype(np.int32)
                    pts_np[:, 0] = np.clip(pts_np[:, 0], 0, w - 1)
                    pts_np[:, 1] = np.clip(pts_np[:, 1], 0, h - 1)
                    cv2.fillPoly(labels, [pts_np], label_id)

                    points = [QPointF(c[0], c[1]) for c in ring_coords]
                    # Ensure closed ring in QPolygonF (consistent with _get_contour_data)
                    if points[0].x() != points[-1].x() or points[0].y() != points[-1].y():
                        points.append(points[0])
                    polygons.append(QPolygonF(points))
                    all_xs.extend(c[0] for c in ring_coords)
                    all_ys.extend(c[1] for c in ring_coords)

                if polygons:
                    contour_data[label_id] = {
                        "polygons": polygons,
                        "bbox": [min(all_ys), min(all_xs), max(all_ys), max(all_xs)]
                    }
                    label_id += 1

            if label_id == 1:
                QMessageBox.information(self, "Load Contours", "No valid polygons found in the GeoJSON file.")
                return

            name = self._channel_model.get_unique_name(Path(path).stem)
            new_ch = Channel(
                name=name,
                color=QColor(255, 255, 255),
                visible=True,
                is_mask=True,
                mask_data=labels,
                contour_data=contour_data,
                index=-1
            )
            self._channel_model.add_channel(new_ch)
            self._status.showMessage(f"Loaded {label_id - 1} contours as mask from {Path(path).name}", 5000)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Import Error", f"Could not load contours: {e}")

    def _on_export_regions(self):
        if not self._image: return

        regions = []
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if getattr(ch, 'is_region', False) and ch.contour_data:
                regions.append(ch)

        if not regions:
            QMessageBox.information(self, "Export", "No regions found to export.")
            return

        path, _ = QFileDialog.getSaveFileName(self, "Save Regions", "regions.geojson", "GeoJSON (*.geojson)")
        if not path: return
        if not path.endswith(".geojson"): path += ".geojson"

        try:
            import json
            features = []

            for ch in regions:
                for label_id, data in ch.contour_data.items():
                    polygons = data.get("polygons", [])
                    if not polygons: continue

                    coordinates = []
                    for poly in polygons:
                        ring = []
                        for j in range(poly.count()):
                            pt = poly.at(j)
                            ring.append([pt.x(), pt.y()])
                        # GeoJSON rings must be explicitly closed (first coord == last coord).
                        # Strip any existing closing duplicate first, then re-append, to avoid
                        # a double-closing point when the stored QPolygonF is already closed.
                        if len(ring) >= 2 and ring[0][0] == ring[-1][0] and ring[0][1] == ring[-1][1]:
                            ring = ring[:-1]
                        if len(ring) < 3:
                            continue
                        ring.append(ring[0])  # explicit closure
                        coordinates.append(ring)

                    if not coordinates: continue

                    feature = {
                        "type": "Feature",
                        "geometry": {"type": "Polygon", "coordinates": coordinates},
                        "properties": {"objectType": "annotation", "name": ch.name}
                    }
                    if len(coordinates) > 1:
                        feature["geometry"]["type"] = "MultiPolygon"
                        feature["geometry"]["coordinates"] = [[ring] for ring in coordinates]
                    features.append(feature)

            with open(path, 'w', encoding='utf-8') as f:
                json.dump({"type": "FeatureCollection", "features": features}, f)

            self._status.showMessage(f"Saved {len(features)} regions to {Path(path).name}", 5000)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Export Error", f"Could not save regions: {e}")

    def _on_import_regions(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Regions", "", "GeoJSON (*.geojson);;All files (*)")
        if not path: return

        try:
            import json
            from PySide6.QtGui import QPolygonF
            from opal_studio.channel_model import generate_spaced_colors

            with open(path, 'r', encoding='utf-8') as f:
                geojson_data = json.load(f)

            # Accept the several shapes QuPath emits as well as our own export:
            #   - a FeatureCollection: {"type": "FeatureCollection", "features": [...]}
            #   - a bare list of features: [{...}, {...}]   (QuPath multi-object export)
            #   - a single bare Feature: {"type": "Feature", ...}  (QuPath single-object export)
            if isinstance(geojson_data, list):
                features = geojson_data
            elif isinstance(geojson_data, dict) and geojson_data.get("type") == "Feature":
                features = [geojson_data]
            else:
                features = geojson_data.get("features", [])
            if not features:
                QMessageBox.information(self, "Load Regions", "No features found in GeoJSON file.")
                return

            existing_regions = sum(
                1 for i in range(self._channel_model.rowCount())
                if getattr(self._channel_model.channel(i), 'is_region', False)
            )
            region_parts = []
            for feat in features:
                fallback_name = f"Region {existing_regions + len(region_parts) + 1}"
                region_parts.extend(geojson_region_parts(feat, fallback_name))

            colors = generate_spaced_colors(len(region_parts) + existing_regions + 1)

            imported_count = 0
            for name, ring_coords in region_parts:
                points = [QPointF(c[0], c[1]) for c in ring_coords]
                # Normalise: strip any existing closing duplicate, then always re-append it.
                # This matches the format that _simplify_contour produces for drawn regions,
                # so drawPolyline renders a visually closed shape.
                if len(points) >= 2 and points[0].x() == points[-1].x() and points[0].y() == points[-1].y():
                    points = points[:-1]
                if len(points) < 3:
                    continue
                points.append(points[0])  # explicit closure — first == last

                qpoly = QPolygonF(points)
                xs = [pt.x() for pt in points]
                ys = [pt.y() for pt in points]
                contour_data = {1: {"polygons": [qpoly], "bbox": [min(ys), min(xs), max(ys), max(xs)]}}

                rgb = colors[(existing_regions + imported_count) % len(colors)]
                new_ch = Channel(
                    name=self._channel_model.get_unique_name(name),
                    color=QColor(*rgb),
                    visible=True,
                    is_region=True,
                    contour_data=contour_data,
                    index=-1
                )
                self._channel_model.add_channel(new_ch)
                imported_count += 1

            self._status.showMessage(f"Loaded {imported_count} regions from {Path(path).name}", 5000)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Import Error", f"Could not load regions: {e}")

    def _on_export_types(self):
        if not self._image: return

        masks = []
        names = []
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_type_mask and ch.mask_data is not None:
                masks.append(ch.mask_data)
                names.append("Type: " + ch.name)

        if not masks:
            QMessageBox.information(self, "Export", "No cell type masks found to export.")
            return

        path, _ = QFileDialog.getSaveFileName(self, "Save Types", "", "OME-TIFF (*.ome.tif *.ome.tiff)")
        if not path: return
        if not path.lower().endswith(".ome.tif") and not path.lower().endswith(".ome.tiff"):
            path += ".ome.tif"

        try:
            data = np.stack(masks).astype(np.uint8)
            tifffile.imwrite(
                path,
                data,
                ome=True,
                metadata={'axes': 'CYX', 'Channel': {'Name': names}},
                compression='zlib'
            )
            self._status.showMessage(f"Saved {len(masks)} type masks to {Path(path).name}", 5000)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Export Error", f"Could not save types: {e}")

    def _on_import_types(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Types", "", "Images (*.ome.tif *.ome.tiff *.tif *.tiff)")
        if not path: return

        try:
            from opal_studio.channel_model import generate_spaced_colors

            with tifffile.TiffFile(path) as tif:
                data = tif.series[0].asarray()
                if data.ndim == 2:
                    data = data[np.newaxis, ...]

                names = []
                try:
                    ome_xml = tif.ome_metadata
                    if ome_xml:
                        root = ET.fromstring(ome_xml)
                        channels = root.findall(".//ome:Channel", {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"})
                        if not channels:
                            channels = root.findall(".//{*}Channel")
                        for ch_xml in channels:
                            names.append(ch_xml.get("Name") or ch_xml.get("ID"))
                except Exception:
                    pass

                for i in range(len(names), data.shape[0]):
                    names.append(f"Type {i}")

            colors = generate_spaced_colors(data.shape[0])

            imported_count = 0
            for i in range(data.shape[0]):
                name = names[i]
                clean_name = name[len("Type: "):] if name.startswith("Type: ") else name
                new_ch = Channel(
                    name=clean_name,
                    color=QColor(*colors[i % len(colors)]),
                    visible=True,
                    is_type_mask=True,
                    mask_data=data[i].astype(np.int32),
                    index=-1
                )
                self._channel_model.add_channel(new_ch)
                imported_count += 1

            self._status.showMessage(f"Loaded {imported_count} type masks from {Path(path).name}", 5000)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Import Error", f"Could not load types: {e}")

    @staticmethod
    def _display_level(img: ImageData):
        """The smallest pyramid level with enough pixels for the upper percentile
        to be reliable, falling back to the finest level."""
        for candidate in reversed(img.levels):
            h, w = _get_yx(candidate.shape, img.axes, img.is_rgb)
            if h * w >= DISPLAY_RANGE_MIN_PIXELS:
                return candidate
        return img.levels[0]

    @classmethod
    def _quick_percentile_range(cls, img: ImageData, channel: int) -> tuple[float, float, float, float]:
        """display_range (data_min, data_max, range_min, range_max) of one image channel.

        Read from _display_level. Averaged (rather than subsampled) pyramid levels
        miss the brightest pixels, which _widen_to_full_resolution adds later.
        """
        if not img.levels:
            return 0.0, 1.0, 0.0, 1.0
        level = cls._display_level(img)
        h, w = _get_yx(level.shape, img.axes, img.is_rgb)
        try:
            data = get_tile(img, level.index, channel, slice(0, h), slice(0, w))
            return display_range(data)
        except Exception:
            import traceback; traceback.print_exc()
            return 0.0, 1.0, 0.0, 1.0

    @staticmethod
    def _full_resolution_extremes(img: ImageData, channel: int) -> tuple[float, float] | None:
        """(minimum, maximum) of a channel at full resolution, read in row strips."""
        h, w = _get_yx(img.levels[0].shape, img.axes, img.is_rgb)
        rows = max(1, 8 * DISPLAY_RANGE_MIN_PIXELS // max(w, 1))
        low, high = np.inf, -np.inf
        for start in range(0, h, rows):
            values = _finite_values(get_tile(img, 0, channel, slice(start, min(start + rows, h)), slice(0, w)))
            if values.size:
                low, high = min(low, float(values.min())), max(high, float(values.max()))
        return (low, high) if high >= low else None

    def _widen_to_full_resolution(self, img: ImageData, channels) -> None:
        """Extend the channels' intensity ranges to their full-resolution extremes.

        Read in the background, as a full-resolution pass is too slow for loading;
        the limits keep their intensities, so the image does not change.
        """
        channels = list(channels)
        if not channels or not img.levels or self._display_level(img) is img.levels[0]:
            return

        def _run():
            extremes = {}
            for channel in channels:
                if self._image is not img:
                    return
                try:
                    found = self._full_resolution_extremes(img, channel)
                except Exception:
                    import traceback; traceback.print_exc()
                    continue
                if found is not None:
                    extremes[channel] = found
            self.fullResolutionExtremesReady.emit(img, extremes)
        threading.Thread(target=_run, daemon=True).start()

    def _on_full_resolution_extremes(self, img, extremes: dict) -> None:
        if self._image is not img:
            return
        for row in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(row)
            if (ch.index in extremes and not (ch.is_mask or ch.is_cell_mask or ch.is_type_mask
                                              or ch.is_processed or ch.is_region)):
                self._channel_model.widen_data_range(row, *extremes[ch.index])

    @classmethod
    def _channel_display_ranges(cls, img: ImageData, channels) -> dict:
        """{channel index: display range} for several channels, read in parallel."""
        from concurrent.futures import ThreadPoolExecutor
        channels = list(channels)
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(channels)))) as pool:
            return dict(zip(channels, pool.map(lambda c: cls._quick_percentile_range(img, c), channels)))

    # ------------------------------------------------------------------
    # Pre-processing
    # ------------------------------------------------------------------

    def _run_preprocessing(self, params: dict):
        if not self._image: return
        def _run():
            try:
                if params.get("is_merge"):
                    idx1 = params["channel1_index"]
                    idx2 = params["channel2_index"]
                    ch1 = self._channel_model.channel(idx1)
                    ch2 = self._channel_model.channel(idx2)
                    
                    if ch1.is_processed and ch1.processed_data is not None:
                        data1 = ch1.processed_data.astype(np.float32)
                    else:
                        data1 = self._image.get_full_channel_data(ch1.index, level=0).astype(np.float32)
                        
                    if ch2.is_processed and ch2.processed_data is not None:
                        data2 = ch2.processed_data.astype(np.float32)
                    else:
                        data2 = self._image.get_full_channel_data(ch2.index, level=0).astype(np.float32)
                        
                    x = (data1 + data2) / 2.0
                    suffix = "_Merge"
                    original_name = f"{ch1.name}_{ch2.name}"
                else:
                    idx = params["channel_index"]
                    ch = self._channel_model.channel(idx)
                    original_name = ch.name
                    
                    # Check if we should use memory-cached data or disk data
                    if ch.is_processed and ch.processed_data is not None:
                        data = ch.processed_data.astype(np.float32)
                    else:
                        data = self._image.get_full_channel_data(ch.index, level=0).astype(np.float32)
                    
                    if params.get("is_filter"):
                        filter_type = params["filter_type"]
                        
                        if filter_type == 'median':
                            filter_value = params["filter_value"]
                            suffix = "_Median"
                            # Use a disk/elliptical footprint for smoother results
                            footprint = disk(max(1, filter_value // 2))
                            x = ndi.median_filter(data, footprint=footprint, mode='reflect')
                        elif filter_type == 'opening':
                            filter_value = params["filter_value"]
                            suffix = "_Open"
                            # The user expects this filter to perform noise removal (subtraction).
                            # Mathematically, this is an Opening operation.
                            x = opening(data, footprint=disk(max(1, filter_value // 2)))
                        elif filter_type == 'clahe':
                            from skimage import exposure
                            suffix = "_Equal"
                            
                            # 1. Get raw values at percentiles for rescaling
                            p_low_val = np.percentile(data, params["p_low"])
                            p_high_val = np.percentile(data, params["p_high"])
                            diff = p_high_val - p_low_val if p_high_val > p_low_val else 1.0
                            
                            # 2. Normalize to [0, 1]
                            x = (data - p_low_val) / diff
                            x = np.clip(x, 0.0, 1.0)
                            
                            # 3. Apply CLAHE
                            if params["apply_clahe"]:
                                x = exposure.equalize_adapthist(x, kernel_size=params["clahe_kernel"], clip_limit=params["clahe_clip"]).astype(np.float32)
                            
                            # 4. Rescale back to original intensity range
                            x = x * diff + p_low_val
                        elif filter_type == 'subtract background':
                            from scipy.ndimage import gaussian_filter
                            from skimage.restoration import rolling_ball
                            suffix = "_BkgSub"
                            sigma = params["sigma"]
                            radius = params["radius"]
                            image_gauss = gaussian_filter(data, sigma)
                            bkg = rolling_ball(image_gauss, radius=radius)
                            x = data - bkg
                        elif filter_type == 'remove hotpixels':
                            from opal_studio.remove_hotpixels import run as remove_hotpixels_run
                            x = remove_hotpixels_run(
                                data,
                                threshold=params["threshold"],
                                npass=params["npass"],
                                filter_size=params["filter_size"],
                            )
                            suffix = "_Hotpix"
                        elif filter_type == 'intensity rescale':
                            from skimage import exposure
                            p1 = params["p1"]
                            p2 = params["p2"]
                            p2_val, p98_val = np.percentile(data, (p1, p2))
                            x = exposure.rescale_intensity(data, in_range=(p2_val, p98_val))
                            suffix = "_Rescale"
                        else:
                            suffix = f"_{filter_type.capitalize()}"
                            x = data
                    else:
                        from csbdeep.utils import normalize
                        from skimage import exposure
                        suffix = "_Equal"
                        
                        # 1. Get raw values at percentiles for rescaling
                        p_low_val = np.percentile(data, params["p_low"])
                        p_high_val = np.percentile(data, params["p_high"])
                        diff = p_high_val - p_low_val if p_high_val > p_low_val else 1.0
                        
                        # 2. Normalize to [0, 1]
                        x = (data - p_low_val) / diff
                        x = np.clip(x, 0.0, 1.0)
                        
                        # 3. Apply CLAHE
                        if params["apply_clahe"]:
                            x = exposure.equalize_adapthist(x, kernel_size=params["clahe_kernel"], clip_limit=params["clahe_clip"]).astype(np.float32)
                        
                        # 4. Rescale back to original intensity range
                        x = x * diff + p_low_val
                
                # Same display range and starting limits as an image channel.
                self.preprocessingResultReady.emit(original_name, suffix, x, display_range(x))
            except Exception as e:
                import traceback; traceback.print_exc()
                self.preprocessingError.emit(str(e))
        threading.Thread(target=_run, daemon=True).start()

    def _on_preprocessing_complete(self, original_name, suffix, data, ranges):
        self._ops_panel.stop_loading()
        new_name = self._channel_model.get_unique_name(f"{original_name}{suffix}", always_suffix=True)
        data_min, data_max, range_min, range_max = ranges
        new_ch = Channel(
            name=new_name, color=QColor(255, 255, 255), visible=True,
            data_min=data_min, data_max=data_max, range_min=range_min, range_max=range_max,
            is_processed=True, processed_data=data, index=-1, active=False
        )
        self._channel_model.add_channel(new_ch)
        self._status.showMessage(f"Generated: {new_name}", 3000)

    # ------------------------------------------------------------------
    # Brightfield generation
    # ------------------------------------------------------------------

    def _run_brightfield(self, params: dict):
        if not self._image: return

        def _run():
            try:
                import json
                from multiplex2brightfield import convert
                from multiplex2brightfield.configuration_presets import GetConfiguration

                config_json = params.get("config_json")
                if config_json:
                    try:
                        config = json.loads(config_json)
                    except json.JSONDecodeError as e:
                        self.segmentationError.emit(f"Invalid config JSON: {e}")
                        return
                else:
                    preset = params.get("preset", "H&E")
                    config = GetConfiguration(preset)

                channel_names = []
                channels_data = []
                for i in range(self._channel_model.rowCount()):
                    ch = self._channel_model.channel(i)
                    if ch.is_mask or ch.is_cell_mask or ch.is_type_mask or getattr(ch, 'is_region', False):
                        continue
                    if ch.is_processed and ch.processed_data is not None:
                        data = ch.processed_data.astype(np.float32)
                    else:
                        data = self._image.get_full_channel_data(ch.index, level=0).astype(np.float32)
                    channels_data.append(data)
                    channel_names.append(ch.name)

                if not channels_data:
                    self.segmentationError.emit("No image channels found for brightfield generation.")
                    return

                # convert expects (n_slices, n_channels, H, W); single slice = (1, C, H, W)
                imc_image = np.stack(channels_data, axis=0)[np.newaxis]

                result = convert(
                    imc_image,
                    output_filename=None,
                    channel_names=channel_names,
                    config=config,
                    AI_enhancement=False,
                )
                # result: (1, 3, H, W) -> (H, W, 3) uint8
                rgb = np.transpose(result[0], (1, 2, 0)).astype(np.uint8)
                self.brightfieldResultReady.emit(rgb)

            except Exception as e:
                import traceback; traceback.print_exc()
                self.segmentationError.emit(str(e))

        threading.Thread(target=_run, daemon=True).start()

    def _show_brightfield_image(self, img):
        """Put a loaded RGB scan on the Brightfield tab's canvas.

        The Multiplex tab is cleared: an H&E scan has no marker channels to
        so there is nothing for it to show.
        """
        self._brightfield_rgb = None
        # Both tabs show the same scan: the Brightfield tab as it was scanned,
        # the Multiplex tab as the deconvolved stain channels the channel list
        # offers. force_rgb is what keeps the scan itself on the Brightfield tab.
        self._bf_canvas.force_rgb = True
        self._canvas.set_image(img)
        # Show the canvas before handing it the image. A widget that is still
        # hidden inside the stack reports its default 640x480, and the first
        # render would be built for that size — leaving part of the view filled
        # with the stretched overview until something forced a re-render.
        self._brightfield_stack.setCurrentWidget(self._bf_canvas)
        self._focus_brightfield_tab()
        self._bf_canvas.set_image(img)

    def _focus_brightfield_tab(self):
        # Looked up by widget rather than by label, so renaming a tab cannot
        # silently stop this working.
        idx = self._center_tabs.indexOf(self._brightfield_stack)
        if idx >= 0:
            self._center_tabs.setCurrentIndex(idx)

    def _model_download_progress(self, label):
        """A progress callback that reports a model download in the status bar."""
        state = {"last": -1}

        def report(done, total):
            pct = int(100 * done / total) if total else -1
            if pct == state["last"]:
                return
            state["last"] = pct
            if total:
                self.operationProgress.emit(done, total)
                self.segmentationStatus.emit(
                    f"Downloading model {label}… {pct}% ({done / 1e6:.0f} of "
                    f"{total / 1e6:.0f} MB)")
            else:
                self.segmentationStatus.emit(
                    f"Downloading model {label}… {done / 1e6:.0f} MB")
        return report

    def _resolve_model_refs(self, params: dict):
        """Replace any model reference in *params* with a local path.

        Dropdowns carry a reference for Opal Studio's own models rather than a
        path, because those may not have been downloaded yet. Runs off the GUI
        thread: a first download can take a while.
        """
        from opal_studio import model_store
        for field in ("model_path", "model_folder"):
            value = params.get(field)
            if model_store.is_ref(value):
                key = value[len(model_store.STORE_PREFIX):]
                params[field] = model_store.resolve(
                    value, self._model_download_progress(key))
                print(f"[Models] {key} -> {params[field]}")

    def _on_download_all_models(self):
        """File > Download All Models: fetch everything for offline use."""
        from PySide6.QtWidgets import QDialog, QPlainTextEdit, QDialogButtonBox
        from opal_studio import model_store

        dlg = QDialog(self)
        dlg.setWindowTitle("Download All Models")
        dlg.resize(640, 380)
        lay = QVBoxLayout(dlg)
        info = QLabel(
            f"Models are saved to:\n{model_store.models_dir()}\n\n"
            "Opal Studio's own models come from its GitHub release, and the Mask "
            "R-CNN models from nucleAIzer's Zenodo record; StarDist, Cellpose and "
            "InstanSeg fetch their pretrained models into their own caches. "
            "Anything already present is skipped.")
        info.setWordWrap(True)
        lay.addWidget(info)
        log = QPlainTextEdit()
        log.setReadOnly(True)
        lay.addWidget(log, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dlg.reject)
        buttons.button(QDialogButtonBox.StandardButton.Close).setEnabled(False)
        lay.addWidget(buttons)

        # Log lines arrive from the worker thread, so go through a queued signal.
        from PySide6.QtCore import QObject, Signal

        class _Bridge(QObject):
            line = Signal(str)
            finished = Signal(dict)

        bridge = _Bridge(dlg)
        bridge.line.connect(log.appendPlainText)

        def on_finished(results):
            failed = [k for k, v in results.items() if str(v).startswith("FAILED")]
            log.appendPlainText("")
            log.appendPlainText(
                f"Finished: {len(results) - len(failed)} of {len(results)} models "
                f"available." + (f" {len(failed)} failed — see above." if failed else ""))
            buttons.button(QDialogButtonBox.StandardButton.Close).setEnabled(True)

        bridge.finished.connect(on_finished)

        def work():
            try:
                bridge.finished.emit(model_store.download_all(log=bridge.line.emit))
            except Exception as exc:
                bridge.line.emit(f"Error: {exc}")
                bridge.finished.emit({})

        threading.Thread(target=work, daemon=True).start()
        dlg.exec()

    def _active_canvas(self):
        """The canvas currently showing the image.

        A brightfield / H&E scan is displayed on the Brightfield tab, everything
        else on the Multiplex tab, so anything working from the visible region has
        ask which of the two is live.
        """
        if self._image is not None and self._image.is_rgb:
            return self._bf_canvas
        return self._canvas

    @Slot(object)
    def _on_brightfield_complete(self, rgb_array):
        self._brightfield_rgb = rgb_array
        self._ops_panel.stop_loading()
        self._brightfield_view.set_image(rgb_array)
        self._brightfield_stack.setCurrentWidget(self._brightfield_view)
        self._focus_brightfield_tab()
        self._status.showMessage("Brightfield image generated", 3000)

    def _on_export_brightfield(self):
        rgb = getattr(self, "_brightfield_rgb", None)
        if rgb is None:
            QMessageBox.information(self, "Export", "No brightfield image has been generated yet.")
            return

        path, _ = QFileDialog.getSaveFileName(self, "Export Brightfield", "", "OME-TIFF (*.ome.tif *.ome.tiff)")
        if not path:
            return
        if not path.lower().endswith(".ome.tif") and not path.lower().endswith(".ome.tiff"):
            path += ".ome.tif"

        try:
            tifffile.imwrite(
                path,
                rgb,
                ome=True,
                photometric="rgb",
                metadata={"axes": "YXS"},
            )
            self._status.showMessage(f"Brightfield saved to {Path(path).name}", 5000)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Export Error", f"Could not save brightfield: {e}")

    # ------------------------------------------------------------------
    # Cell data export
    # ------------------------------------------------------------------

    def _build_cell_export_dataframe(self):
        """Collect all per-cell data into a pandas DataFrame plus a metadata dict.

        Returns (df, metadata) or (None, {}) if no cell label map is found.
        """
        import pandas as pd
        from skimage.measure import regionprops_table

        # Resolve label map: prefer the one used for clustering, else any cell mask
        working_labels = self._cluster_working_labels
        if working_labels is None:
            for i in range(self._channel_model.rowCount()):
                ch = self._channel_model.channel(i)
                if ch.is_cell_mask and ch.mask_data is not None:
                    working_labels = instance_labels(ch).astype(np.int32)
                    break

        if working_labels is None or working_labels.max() == 0:
            return None, {}

        # Cell IDs, centroids, areas
        props = regionprops_table(
            working_labels, properties=("label", "centroid", "area")
        )
        cell_ids = props["label"]           # actual label values
        cx = props["centroid-1"]            # column → x
        cy = props["centroid-0"]            # row    → y
        areas = props["area"]

        pixel_size = self._ops_panel.get_pixel_size()

        data: dict = {
            "cell_id": cell_ids.astype(np.int32),
            "x_px":    cx.astype(np.float32),
            "y_px":    cy.astype(np.float32),
            "area_px": areas.astype(np.int32),
        }
        if pixel_size > 0:
            data["x_um"]     = (cx    * pixel_size     ).astype(np.float32)
            data["y_um"]     = (cy    * pixel_size     ).astype(np.float32)
            data["area_um2"] = (areas * pixel_size ** 2).astype(np.float32)

        df = pd.DataFrame(data)

        # Cluster assignments
        if self._cluster_cell_ids is not None and self._cluster_labels_arr is not None:
            max_label = int(working_labels.max())
            id_to_cluster = np.full(max_label + 1, -1, dtype=np.int32)
            for j, cid in enumerate(self._cluster_cell_ids):
                if cid <= max_label:
                    id_to_cluster[cid] = self._cluster_labels_arr[j]
            cluster_ids = id_to_cluster[cell_ids]
            df["cluster_id"] = cluster_ids
            names_map = self._clustering_heatmap_tab.get_cluster_names()
            df["cluster_name"] = pd.Categorical([
                names_map.get(int(c), f"Cluster {c}") if c >= 0 else "Noise"
                for c in cluster_ids
            ])

        # Phenotypes from type-mask channels
        type_masks: list[tuple[str, np.ndarray]] = []
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_type_mask and ch.mask_data is not None:
                type_masks.append((ch.name, ch.mask_data))
        if type_masks:
            cell_phenotype: dict[int, str] = {}
            for type_name, type_data in type_masks:
                region_ids = np.unique(working_labels[type_data > 0])
                for cid in region_ids[region_ids > 0]:
                    cell_phenotype[int(cid)] = type_name
            df["phenotype"] = pd.Categorical([
                cell_phenotype.get(int(c), "Unknown") for c in cell_ids
            ])

        # Per-marker means and positivity, interleaved per marker
        thresh_tab = self._ops_panel._thresh_tab
        pos_luts: dict[str, np.ndarray] = {}
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_cell_mask and ch.pos_lut is not None:
                key = ch.source_marker if ch.source_marker else ch.name
                pos_luts[key] = ch.pos_lut

        marker_names: list[str] = []
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_mask or ch.is_cell_mask or ch.is_type_mask or getattr(ch, "is_region", False):
                continue
            has_mean = i in thresh_tab._cell_means
            has_pos  = ch.name in pos_luts
            if not has_mean and not has_pos:
                continue
            marker_names.append(ch.name)
            if has_mean:
                lut = thresh_tab._cell_means[i]
                safe = np.clip(cell_ids, 0, len(lut) - 1)
                df[f"{ch.name}_mean"] = lut[safe].astype(np.float32)
            if has_pos:
                lut = pos_luts[ch.name]
                safe = np.clip(cell_ids, 0, len(lut) - 1)
                df[f"{ch.name}_positive"] = (lut[safe] == 2)

        thresholds: dict[str, float] = {}
        for k, v in thresh_tab._thresholds.items():
            try:
                thresholds[self._channel_model.channel(k).name] = float(v)
            except Exception:
                pass

        metadata = {
            "pixel_size_um": float(pixel_size),
            "n_cells": len(cell_ids),
            "marker_names": marker_names,
            "thresholds": thresholds,
        }
        return df, metadata

    def _on_export_cells(self):
        df, metadata = self._build_cell_export_dataframe()
        if df is None:
            QMessageBox.information(self, "Export",
                "No cell data available. Run segmentation and cell identification first.")
            return

        parquet_filter = "Parquet (*.parquet)"
        h5ad_filter    = "AnnData (*.h5ad)"
        path, selected_filter = QFileDialog.getSaveFileName(
            self, "Export Cell Data", "", f"{parquet_filter};;{h5ad_filter}")
        if not path:
            return

        try:
            if selected_filter == h5ad_filter or path.lower().endswith(".h5ad"):
                self._save_cells_h5ad(path, df, metadata)
            else:
                if not path.lower().endswith(".parquet"):
                    path += ".parquet"
                df.to_parquet(path, index=False)
                self._status.showMessage(
                    f"Exported {len(df)} cells to {Path(path).name}", 5000)
        except ImportError as e:
            QMessageBox.critical(self, "Missing Dependency", str(e))
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Export Error", f"Could not export cell data: {e}")

    def _build_cells_anndata(self, df, metadata: dict, region_name: str | None = None):
        """Build a per-cell AnnData from the export DataFrame.

        When *region_name* is given, the table is linked to that labels element
        via SpatialData's ``uns['spatialdata_attrs']`` so a SpatialData reader
        can associate each row with its cell in the label map.
        """
        import anndata as ad
        import pandas as pd
        import datetime

        marker_names = metadata.get("marker_names", [])
        pixel_size   = metadata.get("pixel_size_um", 1.0)

        mean_cols = [f"{m}_mean" for m in marker_names if f"{m}_mean" in df.columns]
        var_names = [c[:-5] for c in mean_cols]
        X = df[mean_cols].values.astype(np.float32) if mean_cols else np.zeros((len(df), 0), dtype=np.float32)

        obs_keys = ["cell_id", "x_px", "y_px", "area_px"]
        for k in ("x_um", "y_um", "area_um2", "phenotype", "cluster_id", "cluster_name"):
            if k in df.columns:
                obs_keys.append(k)
        obs = df[obs_keys].copy()
        obs.index = obs["cell_id"].astype(str)
        # The index must not share a name with a column (the AnnData zarr writer
        # rejects that), so clear it; the integer cell_id stays as a column.
        obs.index.name = None

        var = pd.DataFrame(index=pd.Index(var_names, name="marker"))

        adata = ad.AnnData(X=X, obs=obs, var=var)

        if mean_cols:
            adata.layers["intensity"] = X
        pos_cols = [f"{m}_positive" for m in var_names if f"{m}_positive" in df.columns]
        if pos_cols and len(pos_cols) == len(var_names):
            adata.layers["positive"] = df[pos_cols].values.astype(bool)

        xy_cols = ("x_um", "y_um") if "x_um" in df.columns else ("x_px", "y_px")
        adata.obsm["spatial"] = df[list(xy_cols)].values.astype(np.float32)

        adata.uns["opal_studio"] = {
            "pixel_size_um": pixel_size,
            "thresholds":    metadata.get("thresholds", {}),
            "export_date":   datetime.datetime.now().isoformat(),
        }

        if region_name is not None:
            adata.obs["region"] = pd.Categorical([region_name] * len(adata))
            adata.uns["spatialdata_attrs"] = {
                "region": region_name,
                "region_key": "region",
                "instance_key": "cell_id",
            }

        return adata

    def _save_cells_h5ad(self, path: str, df, metadata: dict):
        if not path.lower().endswith(".h5ad"):
            path += ".h5ad"

        adata = self._build_cells_anndata(df, metadata)
        adata.write_h5ad(path)
        self._status.showMessage(
            f"Exported {len(df)} cells to {Path(path).name}", 5000)

    # ------------------------------------------------------------------
    # Project save / load  (SpatialData-style Zarr store)
    # ------------------------------------------------------------------

    @staticmethod
    def _qpoly_to_rings(contour_entry: dict) -> list:
        """Convert a contour_data entry's QPolygonF list to [[ [x, y], ... ], ...]."""
        rings = []
        for poly in contour_entry.get("polygons", []):
            rings.append([[poly.at(i).x(), poly.at(i).y()]
                          for i in range(poly.count())])
        return rings

    @staticmethod
    def _rings_to_contour_data(shapes_dict: dict) -> dict:
        """Inverse of _qpoly_to_rings — rebuild a contour_data dict for a region."""
        from PySide6.QtGui import QPolygonF
        from PySide6.QtCore import QPointF
        contour_data = {}
        for sid, rings in shapes_dict.items():
            polygons, xs, ys = [], [], []
            for ring in rings:
                polygons.append(QPolygonF([QPointF(float(x), float(y)) for x, y in ring]))
                xs.extend(p[0] for p in ring)
                ys.extend(p[1] for p in ring)
            if not polygons:
                continue
            try:
                key = int(sid)
            except (TypeError, ValueError):
                key = sid
            contour_data[key] = {
                "polygons": polygons,
                "bbox": [min(ys), min(xs), max(ys), max(xs)] if xs else [0, 0, 0, 0],
            }
        return contour_data

    def _channel_display_entry(self, ch) -> dict:
        """Serialise a channel's display state (no pixel data) to a JSON dict."""
        c = ch.color
        return {
            "name": ch.name,
            "color": [c.red(), c.green(), c.blue()],
            "visible": bool(ch.visible),
            "active": bool(ch.active),
            "selected": bool(ch.selected),
            "range_min": float(ch.range_min),
            "range_max": float(ch.range_max),
            # The limits are fractions of the full intensity range (see restored_limits).
            "range_basis": "full",
            "data_min": float(ch.data_min),
            "data_max": float(ch.data_max),
            "alpha": float(ch.alpha),
            "contour_visible": bool(ch.contour_visible),
            "random_contour_colors": bool(ch.random_contour_colors),
            "source_marker": ch.source_marker or "",
            "index": int(ch.index),
        }

    def _on_save_project(self):
        """Save to the current project file, prompting only if none is set yet."""
        if not self._image:
            QMessageBox.information(self, "Save Project",
                                   "Open an image before saving a project.")
            return
        if not self._project_path:
            self._on_save_project_as()
            return
        self._write_project_to(self._project_path)

    def _on_save_project_as(self):
        """Always prompt for a new project location."""
        if not self._image:
            QMessageBox.information(self, "Save Project",
                                   "Open an image before saving a project.")
            return
        suggested = self._project_path or "project.zarr"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Project As", suggested,
            "Opal Studio Project (*.zarr)")
        if not path:
            return
        if not path.lower().endswith(".zarr"):
            path += ".zarr"
        self._write_project_to(path)

    def _write_project_to(self, path: str):
        try:
            self._status.showMessage("Saving project…")
            QApplication.processEvents()
            n = self._save_project(path)
            self._project_path = path
            self.setWindowTitle(f"{_APP_TITLE} — {Path(path).name}")
            self._status.showMessage(
                f"Saved project ({n} elements) to {Path(path).name}", 5000)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Save Error", f"Could not save project: {e}")

    def _save_project(self, path: str) -> int:
        """Assemble a ProjectDocument from the current session and write it."""
        from opal_studio import project_io

        store_path = Path(path)
        doc = project_io.ProjectDocument()

        # ── Source-image reference (never copied, only referenced) ──────────
        if self._spatialdata_collection is not None:
            backend = "spatialdata"
            image_name = self._spatialdata_collection.image_names[
                self._spatialdata_slice_index]
            slice_index = self._spatialdata_slice_index
        else:
            backend = "ome-tiff"
            image_name = None
            slice_index = None
        doc.source_image = project_io.make_source_reference(
            self._image.path, store_path,
            backend=backend, base_shape=self._image.base_shape,
            axes=self._image.axes, channel_names=self._image.channel_names,
            image_name=image_name, slice_index=slice_index,
        )

        # ── Walk channels: build display state + collect element arrays ─────
        channel_entries: list[dict] = []
        derived_arrays: list[np.ndarray] = []
        derived_labels: list[str] = []
        first_cell_mask_key: str | None = None
        # Every positivity layer shares the label map of the mask it was made
        # from, so each map is written once and the layers refer to it.
        saved_maps: dict[int, str] = {}     # id(label map) -> its key in doc.labels
        layer_keys: dict[str, bool] = {}    # names the per-layer aux arrays

        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            entry = self._channel_display_entry(ch)

            if getattr(ch, "is_region", False):
                entry["kind"] = "region"
                if ch.contour_data:
                    key = project_io_unique(doc.shapes, ch.name)
                    doc.shapes[key] = {str(sid): self._qpoly_to_rings(data)
                                       for sid, data in ch.contour_data.items()}
                    entry["data_ref"] = ["regions", key]
            elif ch.is_type_mask or ch.is_cell_mask or ch.is_mask:
                entry["kind"] = ("type_mask" if ch.is_type_mask else
                                 "cell_mask" if ch.is_cell_mask else "mask")
                if ch.mask_data is not None:
                    key = saved_maps.get(id(ch.mask_data))
                    if key is None:
                        key = project_io_unique(doc.labels, ch.name)
                        doc.labels[key] = np.asarray(ch.mask_data)
                        saved_maps[id(ch.mask_data)] = key
                    entry["data_ref"] = ["labels", key]
                    if ch.is_cell_mask and first_cell_mask_key is None:
                        first_cell_mask_key = key
                    # Named after the layer, not the label map, which several
                    # layers can share.
                    layer = project_io_unique(layer_keys, ch.name)
                    layer_keys[layer] = True
                    if ch.is_cell_mask and ch.pos_lut is not None:
                        entry["pos_lut_key"] = f"pos_lut__{layer}"
                        doc.aux[entry["pos_lut_key"]] = np.asarray(ch.pos_lut)
                        entry["has_pos_lut"] = True
                    if ch.processed_data is not None:
                        entry["aux_key"] = f"auxlabels__{layer}"
                        doc.aux[entry["aux_key"]] = np.asarray(ch.processed_data)
                        entry["has_aux"] = True
            elif ch.is_processed and ch.processed_data is not None:
                entry["kind"] = "derived"
                entry["data_ref"] = ["derived", len(derived_arrays)]
                derived_arrays.append(np.asarray(ch.processed_data))
                derived_labels.append(ch.name)
            else:
                entry["kind"] = "original"
                entry["data_ref"] = None

            channel_entries.append(entry)

        if derived_arrays:
            doc.images["derived"] = {
                "data": np.stack(derived_arrays, axis=0),
                "channel_labels": derived_labels,
            }

        # ── Brightfield (separate image element, not a marker channel) ──────
        bf = getattr(self, "_brightfield_rgb", None)
        if bf is not None:
            doc.images["brightfield"] = {
                "data": np.transpose(np.asarray(bf), (2, 0, 1)),  # (H,W,3)->(3,H,W)
                "channel_labels": ["R", "G", "B"],
            }

        # ── Per-cell table (linked to the first cell mask) ──────────────────
        try:
            df, metadata = self._build_cell_export_dataframe()
            if df is not None:
                doc.table = self._build_cells_anndata(
                    df, metadata,
                    region_name=first_cell_mask_key or "cell_masks")
        except Exception:
            import traceback; traceback.print_exc()

        # ── Clustering / analysis session state ─────────────────────────────
        clustering: dict = {}
        if self._cluster_cell_ids is not None and self._cluster_labels_arr is not None:
            doc.aux["cluster_cell_ids"] = np.asarray(self._cluster_cell_ids)
            doc.aux["cluster_labels"] = np.asarray(self._cluster_labels_arr)
            if self._cluster_working_labels is not None:
                doc.aux["cluster_working_labels"] = np.asarray(self._cluster_working_labels)
                clustering["working_labels_key"] = "cluster_working_labels"
            names = self._clustering_heatmap_tab.get_cluster_names()
            clustering["names"] = {str(k): v for k, v in names.items()}

        heatmap_data = getattr(self._clustering_heatmap_tab, "_heatmap_data", None)
        if heatmap_data is not None:
            doc.aux["heatmap_data"] = np.asarray(heatmap_data)
            clustering["heatmap"] = {
                "cluster_ids": [int(c) for c in
                                getattr(self._clustering_heatmap_tab, "_cluster_ids", [])],
                "channel_names": list(
                    getattr(self._clustering_heatmap_tab, "_channel_names", [])),
            }

        # ── Session block ───────────────────────────────────────────────────
        doc.session = {
            "pixel_size": float(self._ops_panel.get_pixel_size()),
            "brightness": float(self._channel_model.brightness),
            "channels": channel_entries,
            "clustering": clustering,
            "phenotyping": self._phenotyping_tab.export_state(),
        }

        project_io.save_project(store_path, doc)
        return (len(doc.images) + len(doc.labels) + len(doc.shapes)
                + (1 if doc.table is not None else 0))

    def _on_open_project(self):
        path = QFileDialog.getExistingDirectory(self, "Open Project (.zarr)", "")
        if path:
            self._load_project(path)

    def _load_project(self, path: str):
        from opal_studio import project_io
        from PySide6.QtGui import QColor

        try:
            doc = project_io.load_project(path)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Open Error", f"Not a valid project: {e}")
            return

        # ── Resolve and reopen the referenced original image ────────────────
        ref = doc.source_image or {}
        backend = ref.get("backend", "ome-tiff")
        src = project_io.resolve_source_path(ref, Path(path))
        if src is None:
            src = self._prompt_for_source(ref, backend)
            if src is None:
                self._status.showMessage("Project load cancelled.", 4000)
                return

        try:
            self._slice_load_timer.stop()
            if backend == "spatialdata":
                collection = open_spatialdata_collection(src)
                self._spatialdata_collection = collection
                idx = int(ref.get("slice_index", 0) or 0)
                idx = max(0, min(idx, len(collection) - 1))
                img = collection.open_image(idx)
                self._spatialdata_slice_index = idx
                self._pending_spatialdata_slice = idx
            else:
                collection = None
                self._spatialdata_collection = None
                img = open_image(str(src))
            self._image = img
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "Open Error",
                                 f"Could not open the referenced image: {e}")
            return

        # ── Rebuild channels from saved display state + element arrays ──────
        derived = doc.images.get("derived", {}).get("data")
        # Display ranges are derived from the data, not chosen by the user (the
        # limits slider stores range_min/range_max), so they are recomputed rather
        # than trusting the saved ones — projects saved before the percentile
        # range carry values that render IMC channels binary or black. Older
        # saved limits are converted to the full range by restored_limits.
        # SpatialData keeps its own per-chunk ranges, as when it is opened.
        image_ranges = {}
        if backend != "spatialdata":
            wanted = sorted({int(e.get("index", -1)) for e in doc.session.get("channels", [])
                             if e.get("kind", "original") == "original"
                             and 0 <= int(e.get("index", -1)) < len(img.channel_names)})
            self._status.showMessage("Computing channel display ranges…")
            QApplication.processEvents()
            image_ranges = self._channel_display_ranges(img, wanted)
        channels: list = []
        for entry in doc.session.get("channels", []):
            kind = entry.get("kind", "original")
            ref_ = entry.get("data_ref")
            common = dict(
                name=entry.get("name", ""),
                color=QColor(*entry.get("color", [255, 255, 255])),
                visible=entry.get("visible", True),
                active=entry.get("active", kind != "derived"),
                selected=entry.get("selected", False),
                range_min=entry.get("range_min", 0.0),
                range_max=entry.get("range_max", 1.0),
                data_min=entry.get("data_min", 0.0),
                data_max=entry.get("data_max", 1.0),
                alpha=entry.get("alpha", 1.0),
                contour_visible=entry.get("contour_visible", False),
                random_contour_colors=entry.get("random_contour_colors", True),
                source_marker=entry.get("source_marker", ""),
                index=int(entry.get("index", -1)),
            )

            limit_keys = ("data_min", "data_max", "range_min", "range_max")
            if kind == "original" and common["index"] in image_ranges:
                common.update(zip(limit_keys, restored_limits(entry, image_ranges[common["index"]])))
            if kind == "derived" and derived is not None and ref_:
                common["is_processed"] = True
                common["processed_data"] = derived[int(ref_[1])]
                common.update(zip(limit_keys, restored_limits(entry, display_range(common["processed_data"]))))
            elif kind in ("cell_mask", "mask", "type_mask") and ref_:
                key = ref_[1]
                mask = doc.labels.get(key)
                if mask is None:
                    continue
                common["mask_data"] = np.asarray(mask)
                # Outlines are built when first shown (see _ensure_contours below).
                common["is_cell_mask"] = (kind == "cell_mask")
                common["is_type_mask"] = (kind == "type_mask")
                common["is_mask"] = (kind == "mask")
                # Projects before schema 3 name these after the label map key.
                if entry.get("has_pos_lut"):
                    common["pos_lut"] = doc.aux.get(entry.get("pos_lut_key", f"pos_lut__{key}"))
                if entry.get("has_aux"):
                    common["processed_data"] = doc.aux.get(entry.get("aux_key", f"auxlabels__{key}"))
            elif kind == "region" and ref_:
                common["is_region"] = True
                common["contour_data"] = self._rings_to_contour_data(
                    doc.shapes.get(ref_[1], {}))
                # Regions are lightweight vector overlays — always show them on
                # load regardless of the saved visibility state.
                common["visible"] = True
            # kind == "original": data comes from the reopened image via index

            channels.append(Channel(**common))

        self._channel_model.set_channels(channels)
        self._widen_to_full_resolution(img, image_ranges)
        self._canvas.set_image(img)
        for ch in channels:
            if ch.contour_visible:
                self._ensure_contours(ch)

        # ── Slice controls (SpatialData multi-slice) ────────────────────────
        if collection is not None and len(collection) > 1:
            self._slice_scrollbar.blockSignals(True)
            self._slice_scrollbar.setRange(1, len(collection))
            self._slice_scrollbar.setValue(self._spatialdata_slice_index + 1)
            self._slice_scrollbar.blockSignals(False)
            self._slice_label.setText(
                f"Slice {self._spatialdata_slice_index + 1} / {len(collection)}: "
                f"{collection.image_names[self._spatialdata_slice_index]}")
            self._slice_controls.show()
        else:
            self._slice_controls.hide()

        # ── Brightfield ─────────────────────────────────────────────────────
        bf = doc.images.get("brightfield", {}).get("data")
        if bf is not None:
            rgb = np.ascontiguousarray(np.transpose(np.asarray(bf), (1, 2, 0)))
            self._brightfield_rgb = rgb.astype(np.uint8, copy=False)
            self._brightfield_view.set_image(self._brightfield_rgb)

        # ── Restore session: pixel size, clustering, heatmap ────────────────
        self._restore_session_state(doc)

        self._project_path = path
        self.setWindowTitle(f"{_APP_TITLE} — {Path(path).name}")
        self._status.showMessage(
            f"Loaded project {Path(path).name}", 5000)

    def _prompt_for_source(self, ref: dict, backend: str):
        """Ask the user to locate the original image when the reference is stale."""
        name = ref.get("channel_names") and ref.get("uri") or ref.get("uri", "the image")
        QMessageBox.information(
            self, "Locate Original Image",
            "The original image referenced by this project could not be found at:\n\n"
            f"{ref.get('uri', '(unknown)')}\n\n"
            "Please locate it, or cancel to abort loading.")
        if backend == "spatialdata":
            chosen = QFileDialog.getExistingDirectory(
                self, "Locate Original SpatialData Directory", "")
            return chosen or None
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Locate Original Image", "",
            f"Images ({_IMAGE_FILTER});;All files (*)")
        return chosen or None

    def _restore_session_state(self, doc) -> None:
        """Restore pixel size, brightness, clustering arrays and the heatmap tab."""
        session = doc.session or {}

        # Overall brightness; projects saved before it was stored open at 1x.
        self._channel_panel.set_brightness(session.get("brightness", 1.0))

        # Pixel size → segmentation tabs that expose a _pixel_size field
        ps = session.get("pixel_size")
        if ps:
            for attr in ("_instanseg_tab", "_mesmer_tab", "_maskrcnn_tab"):
                tab = getattr(self._ops_panel, attr, None)
                field = getattr(tab, "_pixel_size", None)
                if field is not None:
                    try:
                        field.setText(str(ps))
                    except Exception:
                        pass

        # Phenotyping definitions table
        phenotyping = session.get("phenotyping")
        if phenotyping:
            try:
                self._phenotyping_tab.import_state(phenotyping)
            except Exception:
                import traceback; traceback.print_exc()

        # Clustering assignment arrays (enable cluster→cell identification again)
        self._cluster_cell_ids = doc.aux.get("cluster_cell_ids")
        self._cluster_labels_arr = doc.aux.get("cluster_labels")
        self._cluster_working_labels = doc.aux.get("cluster_working_labels")

        clustering = session.get("clustering", {})

        # Heatmap tab
        heatmap = clustering.get("heatmap")
        heatmap_data = doc.aux.get("heatmap_data")
        if heatmap and heatmap_data is not None:
            try:
                self._clustering_heatmap_tab.set_heatmap(
                    heatmap.get("cluster_ids", []),
                    heatmap.get("channel_names", []),
                    np.asarray(heatmap_data))
                names = clustering.get("names", {})
                if names:
                    self._clustering_heatmap_tab.rename_clusters(
                        {int(k): v for k, v in names.items()})
            except Exception:
                import traceback; traceback.print_exc()

    # ------------------------------------------------------------------
    # Segmentation
    # ------------------------------------------------------------------

    def _region_polygons(self, region_mode: str, region_ch=None) -> list:
        """Outlines for the region area modes, as point lists in image coordinates.

        "selected_region" takes every outline of ``region_ch``; "regions" every
        outline of every region channel. Raises ValueError when there are none.
        Reads Qt polygons, so call it on the main thread or with the model idle.
        """
        chs = ([region_ch] if region_mode == "selected_region"
               else [ch for ch in self._channel_model._channels if getattr(ch, "is_region", False)])
        polygons = []
        for ch in chs:
            if ch is None:
                continue
            for entry in (ch.contour_data or {}).values():
                for poly in entry.get("polygons", []):
                    pts = [(pt.x(), pt.y()) for pt in poly]
                    if len(pts) >= 3:
                        polygons.append(pts)
        if not polygons:
            raise ValueError("The selected region has no polygon data."
                             if region_mode == "selected_region"
                             else "There are no regions with polygon data.")
        return polygons

    def _start_segmentation(self, params: dict):
        if not self._image: return
        if hasattr(self, "_segmentation_thread") and self._segmentation_thread.is_alive():
            QMessageBox.warning(self, "Busy", "A task is already running.")
            return

        def _run():
            try:
                # Opal Studio's own models are fetched on first use. Do it here,
                # in this thread and before the worker process starts, so a
                # download shows progress and the worker only ever sees paths.
                self._resolve_model_refs(params)

                method = params.get("method", "stardist")
                indices = params["channel_indices"]
                region_mode = params.get("region_mode", "full")
                target_mode = params.get("target_mode", "new")
                target_mask_index = params.get("target_mask_index", None)
                method_names = {
                    "stardist": "StarDist",
                    "cellpose": "Cellpose",
                    "omnipose": "Omnipose",
                    "instanseg": "InstanSeg",
                    "watershed": "Watershed",
                    "mesmer": "Mesmer",
                    "maskrcnn": "Mask R-CNN",
                }
                override_name = method_names.get(method, "Mask")
                x = None
                contour_data = None
                input_channels_data = []
                print(f"[Segmentation] Model: {method} | Region: {region_mode} | Target: {target_mode}")
                
                v_top, v_bottom, v_left, v_right = 0, 0, 0, 0
                full_shape = None

                # ---- Region modes: resolve polygons and their bounding box ----
                # "selected_region" segments inside the selected region;
                # "regions" inside every region at once, in one run over the
                # box that holds them all. Either way only cells whose centroid
                # falls inside a polygon are kept.
                polygon_mode = region_mode in ("selected_region", "regions")
                region_polygons = []    # [[(x, y), ...], ...] in image coordinates
                r_top = r_bottom = r_left = r_right = 0
                if polygon_mode:
                    region_polygons = self._region_polygons(
                        region_mode, self._channel_model.channel(params["region_channel_index"])
                        if region_mode == "selected_region" else None)
                    all_x = [p[0] for pts in region_polygons for p in pts]
                    all_y = [p[1] for pts in region_polygons for p in pts]
                    r_top, r_bottom = int(math.floor(min(all_y))), int(math.ceil(max(all_y)))
                    r_left, r_right = int(math.floor(min(all_x))), int(math.ceil(max(all_x)))
                
                # ---- Brightfield / H&E ----------------------------------------
                # Two things read from the RGB scan rather than from a stored
                # channel: the whole scan (offered by the tabs as index -1, since
                # it is not a row in the channel list) and any stain deconvolved
                # from it. Both are read a region at a time, so a whole-slide scan
                # never has to be held at full resolution.
                stains = [self._channel_model.channel(i).deconvolution
                          for i in indices
                          if i is not None and i >= 0
                          and getattr(self._channel_model.channel(i), "deconvolution", "")]
                brightfield = any(i is not None and i < 0 for i in indices) or bool(stains)
                if brightfield:
                    from opal_studio.image_loader import get_tile, _get_yx

                    if not self._image.is_rgb:
                        raise ValueError("No brightfield image is loaded.")
                    viewport = self._active_canvas()._viewport
                    bh, bw = _get_yx(self._image.base_shape, self._image.axes,
                                     self._image.is_rgb)
                    full_shape = (bh, bw)

                    if region_mode == "visible":
                        v_top = int(max(0, viewport.top()))
                        v_left = int(max(0, viewport.left()))
                        v_bottom = int(min(bh, viewport.bottom()))
                        v_right = int(min(bw, viewport.right()))
                        if v_top >= v_bottom or v_left >= v_right:
                            raise ValueError("Visible region is completely outside the image.")
                        y0, y1, x0, x1 = v_top, v_bottom, v_left, v_right
                    elif polygon_mode:
                        r_top, r_left = int(max(0, r_top)), int(max(0, r_left))
                        r_bottom, r_right = int(min(bh, r_bottom)), int(min(bw, r_right))
                        if r_top >= r_bottom or r_left >= r_right:
                            raise ValueError("The region bounding box is outside the image.")
                        y0, y1, x0, x1 = r_top, r_bottom, r_left, r_right
                    else:
                        y0, y1, x0, x1 = 0, bh, 0, bw

                    # Segmentation works in full-resolution coordinates, so the
                    # crop is read at level 0. A whole slide is far too large to
                    # hold at that resolution, so say so rather than exhausting
                    # memory — that is what the region modes are for.
                    megapixels = (y1 - y0) * (x1 - x0) / 1e6
                    if megapixels > BRIGHTFIELD_MAX_MEGAPIXELS:
                        raise ValueError(
                            f"The requested area is {megapixels:.0f} megapixels, over the "
                            f"{BRIGHTFIELD_MAX_MEGAPIXELS:.0f} MP limit for one run. "
                            f"Segment a part of the slide instead — choose 'Visible' "
                            f"and zoom in, or draw a region and choose 'Region'.")

                    print(f"[Segmentation] Brightfield RGB crop "
                          f"y[{y0}:{y1}] x[{x0}:{x1}] ({megapixels:.1f} MP) at level 0")
                    rgb = np.asarray(get_tile(self._image, 0, None,
                                              slice(y0, y1), slice(x0, x1)))
                    if rgb.ndim == 2:
                        rgb = np.repeat(rgb[..., None], 3, axis=-1)
                    rgb = rgb[..., :3]

                    if stains:
                        # A single-channel model gets the stain on its own. The
                        # deconvolution returns optical density, so a stained
                        # nucleus is already bright against dark background —
                        # which is the polarity these models were trained on, and
                        # why nothing is inverted here.
                        from opal_studio.deconvolution import separate
                        for stain in stains:
                            od = separate(rgb, stain)
                            p_lo, p_hi = np.percentile(od, (1, 99.8))
                            data = np.clip((od - p_lo) / (p_hi - p_lo + 1e-6), 0, 1)
                            input_channels_data.append(data.astype(np.float32))
                            print(f"[Segmentation] {stain} from RGB: "
                                  f"OD {od.min():.4f}-{od.max():.4f}, "
                                  f"scaled on p1={p_lo:.4f} p99.8={p_hi:.4f}")
                    else:
                        # An H&E model takes the RGB itself. Scaled by the dtype's
                        # own range rather than per-crop percentiles, which would
                        # stretch the stain balance differently for every crop and
                        # make the result depend on where you were looking.
                        rgbf = rgb.astype(np.float32)
                        top = (float(np.iinfo(self._image.dtype).max)
                               if np.issubdtype(self._image.dtype, np.integer)
                               else max(float(rgbf.max()), 1e-6))
                        input_channels_data.append(np.clip(rgbf / top, 0.0, 1.0))

                    x = input_channels_data[0]
                    indices = []          # the loop below has nothing left to read

                for idx in indices:
                    ch = self._channel_model.channel(idx)
                    if ch.is_processed and ch.processed_data is not None:
                        raw = ch.processed_data.astype(np.float32)
                    else:
                        raw = self._image.get_full_channel_data(ch.index, level=0).astype(np.float32)

                    full_shape = raw.shape
                    if region_mode == "visible":
                        v_top = int(max(0, self._canvas._viewport.top()))
                        v_left = int(max(0, self._canvas._viewport.left()))
                        v_bottom = int(min(full_shape[0], self._canvas._viewport.bottom()))
                        v_right = int(min(full_shape[1], self._canvas._viewport.right()))
                        if v_top >= v_bottom or v_left >= v_right:
                            raise ValueError("Visible region is completely outside the image.")
                        raw = raw[v_top:v_bottom, v_left:v_right]
                    elif polygon_mode:
                        r_top = int(max(0, r_top))
                        r_left = int(max(0, r_left))
                        r_bottom = int(min(full_shape[0], r_bottom))
                        r_right = int(min(full_shape[1], r_right))
                        if r_top >= r_bottom or r_left >= r_right:
                            raise ValueError("The region bounding box is outside the image.")
                        raw = raw[r_top:r_bottom, r_left:r_right]

                    # Normalize for deep learning models to prevent NMS hangs or junk results
                    # Subsample for percentile calculation if image is large
                    if raw.size > 1000000:
                        subsample = raw[::int(np.sqrt(raw.size/1000000)), ::int(np.sqrt(raw.size/1000000))]
                        p = np.percentile(subsample, (1, 99.8))
                    else:
                        p = np.percentile(raw, (1, 99.8))
                    data = np.clip((raw - p[0]) / (p[1] - p[0] + 1e-6), 0, 1)
                    input_channels_data.append(data)
                    x = data if x is None else x + data
                
                region_area = PolygonArea(region_polygons) if polygon_mode else None

                def _keep_cells_in_regions(labels_crop, offset_y, offset_x):
                    """Zero every cell whose centroid is outside the region polygons."""
                    if labels_crop.max() <= 0:
                        return labels_crop
                    ids, cy, cx = label_centroids(labels_crop)
                    inside = region_area.contains(cy + offset_y, cx + offset_x)
                    if inside.all():
                        return labels_crop
                    lut = np.zeros(int(labels_crop.max()) + 1, dtype=labels_crop.dtype)
                    lut[ids[inside]] = ids[inside]
                    return lut[labels_crop]

                def process_and_emit(out_labels, out_name, out_is_cell):
                    if out_labels is None: return
                    target_idx = -1
                    if target_mode == "overwrite" and target_mask_index is not None:
                        tgt_ch = self._channel_model.channel(target_mask_index)
                        if getattr(tgt_ch, 'is_cell_mask', False) == out_is_cell:
                            target_idx = target_mask_index

                    existing_labels = None
                    if target_idx != -1:
                        target_ch = self._channel_model.channel(target_idx)
                        existing_labels = target_ch.mask_data.copy() if target_ch.mask_data is not None else None

                    if region_mode == "visible":
                        from skimage.segmentation import clear_border
                        if out_labels.max() > 0:
                            out_labels = clear_border(out_labels)

                        if existing_labels is not None:
                            # 1. remove cells in existing_labels that are inside the viewport but don't touch viewport bounds
                            viewport_ext = existing_labels[v_top:v_bottom, v_left:v_right]
                            if viewport_ext.shape[0] > 0 and viewport_ext.shape[1] > 0:
                                top_b = viewport_ext[0, :]
                                bot_b = viewport_ext[-1, :]
                                left_b = viewport_ext[:, 0]
                                right_b = viewport_ext[:, -1]
                                border_ids = np.unique(np.concatenate([top_b, bot_b, left_b, right_b]))
                                all_ids = np.unique(viewport_ext)
                                ids_to_remove = np.setdiff1d(all_ids, border_ids)
                                ids_to_remove = ids_to_remove[ids_to_remove > 0]
                                if len(ids_to_remove) > 0:
                                    mask_to_remove = np.isin(existing_labels, ids_to_remove)
                                    existing_labels[mask_to_remove] = 0

                            # 2. Add out_labels into existing_labels offsetting IDs
                            if out_labels.max() > 0:
                                max_id = existing_labels.max()
                                mask_new = out_labels > 0
                                existing_labels[v_top:v_bottom, v_left:v_right][mask_new] = out_labels[mask_new] + max_id
                            final_labels = existing_labels
                        else:
                            # New mask, apply zeros outside
                            full_labels = np.zeros(full_shape, dtype=out_labels.dtype)
                            full_labels[v_top:v_bottom, v_left:v_right] = out_labels
                            final_labels = full_labels

                    elif polygon_mode:
                        # Keep only cells whose centroid is inside a region polygon
                        out_labels = _keep_cells_in_regions(out_labels, r_top, r_left)

                        if existing_labels is not None and existing_labels.max() > 0:
                            # Remove existing cells whose centroids are inside the regions
                            ids, cy, cx = label_centroids(existing_labels)
                            inside = region_area.contains(cy, cx)
                            if inside.any():
                                lut = np.arange(int(existing_labels.max()) + 1,
                                                dtype=existing_labels.dtype)
                                lut[ids[inside]] = 0
                                existing_labels = lut[existing_labels]

                        if existing_labels is not None:
                            # Merge new detections into existing mask
                            if out_labels.max() > 0:
                                max_id = existing_labels.max()
                                mask_new = out_labels > 0
                                existing_labels[r_top:r_bottom, r_left:r_right][mask_new] = out_labels[mask_new] + max_id
                            final_labels = existing_labels
                        else:
                            # New mask: place results at region bounding box, zeros elsewhere
                            full_labels = np.zeros(full_shape, dtype=out_labels.dtype)
                            if out_labels.max() > 0:
                                full_labels[r_top:r_bottom, r_left:r_right] = out_labels
                            final_labels = full_labels
                    else:
                        final_labels = out_labels

                    # Tile-based methods (e.g. custom InstanSeg) drive the bar to
                    # 100% on the last tile, but building one contour per cell can
                    # take a while for dense masks. Flip the bar to an indeterminate
                    # "busy" state and report progress so it doesn't look finished.
                    n_cells = int(final_labels.max())
                    print(f"[Segmentation] {out_name}: {n_cells} objects detected. "
                          f"Generating contours…")
                    self.operationProgress.emit(0, 0)
                    self.segmentationStatus.emit(
                        f"Finalizing {out_name}: generating contours for {n_cells} objects…")
                    contour_data = self._get_contour_data(final_labels.astype(np.int32))
                    print(f"[Segmentation] {out_name}: contours generated "
                          f"({len(contour_data)} objects). Adding to view…")
                    self.segmentationStatus.emit(f"Adding {out_name} to view…")
                    self.segmentationResultReady.emit(final_labels, out_name, out_is_cell, None, contour_data, "", False, target_idx, None, True, None)

                if method == "watershed":
                    from opal_studio.watershed import _voronoi_otsu_labeling, _gauss_otsu_labeling

                    labeller = params.get("labeller", "voronoi")
                    spot_sigma = params.get("spot_sigma", 2)
                    outline_sigma = params.get("outline_sigma", 2)
                    threshold = params.get("threshold", 1)
                    min_mean_intensity = params.get("min_mean_intensity", 0)

                    # Pre-process: Gaussian blur + Laplacian edge enhancement
                    nuclei_gauss = ndi.gaussian_filter(x, sigma=1.5)
                    nuclei_gauss = ndi.convolve(
                        nuclei_gauss, np.asarray([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
                    )

                    if labeller == "voronoi":
                        labels = _voronoi_otsu_labeling(
                            nuclei_gauss,
                            spot_sigma=spot_sigma,
                            outline_sigma=outline_sigma,
                            threshold=threshold,
                        )
                    elif labeller == "gauss":
                        labels = _gauss_otsu_labeling(
                            nuclei_gauss,
                            outline_sigma=outline_sigma,
                            threshold=threshold,
                        )

                    if min_mean_intensity > x.min():
                        cell_ids = np.unique(labels)
                        cell_ids = cell_ids[cell_ids > 0]
                        if len(cell_ids) > 0:
                            means = ndi.mean(x, labels=labels, index=cell_ids)
                            if not isinstance(means, (list, np.ndarray)):
                                means = [means]
                            mapping = np.zeros(int(labels.max()) + 1, dtype=labels.dtype)
                            for cid, mean_val in zip(cell_ids, means):
                                if mean_val >= min_mean_intensity:
                                    mapping[cid] = cid
                            labels = mapping[labels]
                    
                    process_and_emit(labels, override_name, False)
                else:
                    # Run deep learning models in a separate process
                    from opal_studio.segmentation_engine import run_segmentation_task_pipe
                    
                    ctx = multiprocessing.get_context("spawn")
                    parent_conn, child_conn = ctx.Pipe()
                    stop_event = ctx.Event()

                    worker_params = params.copy()
                    worker_params["override_name"] = override_name
                    worker_params["crop_offset_y"] = v_top if region_mode == "visible" else (r_top if polygon_mode else 0)
                    worker_params["crop_offset_x"] = v_left if region_mode == "visible" else (r_left if polygon_mode else 0)
                    worker_params["full_shape"] = list(full_shape) if full_shape is not None else None
                    worker_params["target_mode"] = target_mode
                    worker_params["target_mask_index"] = target_mask_index

                    proc = ctx.Process(target=run_segmentation_task_pipe, args=(child_conn, worker_params, input_channels_data, stop_event))
                    proc.start()
                    child_conn.close()
                    self._segmentation_proc = proc
                    self._seg_cancelled = False

                    try:
                        while True:
                            try:
                                msg = parent_conn.recv()
                            except EOFError:
                                if not self._seg_cancelled:
                                    raise Exception("Worker process terminated unexpectedly.")
                                break
                            msg_type = msg.get("type")
                            if msg_type == "tile_update":
                                self.segmentationTileReady.emit(msg)
                            elif msg_type == "result":
                                for out_labels, out_name, out_is_cell in msg.get("results", []):
                                    process_and_emit(out_labels, out_name, out_is_cell)
                                break
                            elif msg_type == "cancelled":
                                break
                            elif msg_type == "error":
                                raise Exception(f"Worker Error: {msg.get('error')}\n{msg.get('traceback')}")
                    finally:
                        proc.join(timeout=5)
                        parent_conn.close()
                        self._segmentation_proc = None
                if not self._seg_cancelled:
                    print(f"[Segmentation] Result emitted.")
            except Exception as e:
                import traceback; traceback.print_exc()
                if not self._seg_cancelled:
                    self.segmentationError.emit(str(e))
                else:
                    self.segmentationError.emit("")  # triggers stop_loading without dialog

        self._segmentation_thread = threading.Thread(target=_run, daemon=True)
        self._segmentation_thread.start()

    @Slot()
    def _cancel_segmentation(self):
        self._seg_cancelled = True
        proc = self._segmentation_proc
        if proc is not None and proc.is_alive():
            proc.terminate()
        self._segmentation_proc = None
        self._seg_preview_channel_idx = -1
        self._ops_panel.stop_loading()

    @Slot(object)
    def _on_segmentation_tile_ready(self, info: dict):
        y0 = info.get('y0', 0)
        x0 = info.get('x0', 0)
        y1 = info.get('y1', 0)
        x1 = info.get('x1', 0)
        tile_labels = info.get('tile_labels')
        full_shape_list = info.get('full_shape')
        name = info.get('name', 'Preview')
        is_cell_mask = info.get('is_cell_mask', False)
        tile_idx = info.get('tile_idx', 0)
        n_tiles = info.get('n_tiles', 1)
        target_mode = info.get('target_mode', 'new')
        target_mask_index = info.get('target_mask_index')

        if tile_labels is None or full_shape_list is None:
            return

        full_shape = tuple(full_shape_list)
        self._ops_panel.set_progress_info(tile_idx + 1, n_tiles)

        if target_mode == 'overwrite' and target_mask_index is not None:
            try:
                ch = self._channel_model.channel(target_mask_index)
                if ch.mask_data is not None:
                    # Label maps can be shared (positivity masks reuse their
                    # cell mask's array; a loaded project shares identical maps).
                    # Copy before editing so the other channels keep theirs.
                    if any(o is not ch and (o.mask_data is ch.mask_data
                                            or o.processed_data is ch.mask_data)
                           for o in self._channel_model._channels):
                        ch.mask_data = ch.mask_data.copy()
                    self._contour_cache.pop(id(ch.mask_data), None)
                    ch.mask_data[y0:y1, x0:x1] = tile_labels
                    idx_qt = self._channel_model.index(target_mask_index)
                    self._channel_model.dataChanged.emit(idx_qt, idx_qt, [])
                    self._channel_model.channels_changed.emit()
            except Exception:
                pass
            return

        preview_idx = self._seg_preview_channel_idx
        ch = None
        if preview_idx >= 0:
            try:
                candidate = self._channel_model.channel(preview_idx)
                if candidate.mask_data is not None and candidate.mask_data.shape == full_shape:
                    ch = candidate
            except Exception:
                preview_idx = -1

        if ch is None:
            new_ch = Channel(
                name=self._channel_model.get_unique_name(name),
                color=QColor(255, 255, 255),
                visible=True,
                is_mask=True,
                is_cell_mask=is_cell_mask,
                mask_data=np.zeros(full_shape, dtype=np.int32),
                contour_data={},
                index=-1,
            )
            self._channel_model.add_channel(new_ch)
            preview_idx = self._channel_model.rowCount() - 1
            self._seg_preview_channel_idx = preview_idx
            idx_qt = self._channel_model.index(preview_idx)
            self._channel_model.setData(idx_qt, True, ChannelListModel.SelectedRole)
            ch = new_ch

        ch.mask_data[y0:y1, x0:x1] = tile_labels
        idx_qt = self._channel_model.index(preview_idx)
        self._channel_model.dataChanged.emit(idx_qt, idx_qt, [])
        self._channel_model.channels_changed.emit()

    def _on_segmentation_complete(self, labels, name, is_cell_mask, color, contour_data, source_marker, is_type_mask, target_idx, pos_lut=None, random_colors=True, aux_labels=None):
        # Type masks and positivity LUTs arrive incrementally while their
        # operation is still running. Only operationFinished stops those runs;
        # an ordinary segmentation result completes its operation here.
        if not is_type_mask and pos_lut is None:
            self._ops_panel.stop_loading()

        # If a tile-progress preview channel was created, use it as the final target
        # so contour data replaces the raw tile preview in-place.
        if not is_type_mask and target_idx < 0 and self._seg_preview_channel_idx >= 0:
            target_idx = self._seg_preview_channel_idx
        if not is_type_mask:
            self._seg_preview_channel_idx = -1

        # For cell masks with no explicit target, overwrite any existing mask
        # for the same marker rather than accumulating duplicates.
        if is_cell_mask and target_idx < 0 and source_marker:
            for i in range(self._channel_model.rowCount()):
                ch = self._channel_model.channel(i)
                if ch.is_cell_mask and ch.source_marker == source_marker:
                    target_idx = i
                    break

        if target_idx >= 0:
            # Update existing
            try:
                ch = self._channel_model.channel(target_idx)
                if is_cell_mask and source_marker:
                    # A project saved before positivity masks were named after
                    # their marker holds this one as "<marker>1". The mask is
                    # matched by source_marker, so it is found and overwritten
                    # either way — and overwriting it is the moment to put the
                    # marker's own name back.
                    ch.name = source_marker
                ch.mask_data = labels
                ch.contour_data = contour_data
                ch.pos_lut = pos_lut
                ch.random_contour_colors = random_colors
                if aux_labels is not None:
                    ch.processed_data = aux_labels
                idx_qt = self._channel_model.index(target_idx)
                self._channel_model.dataChanged.emit(idx_qt, idx_qt, [])
                self._channel_model.channels_changed.emit()
                self._status.showMessage(f"Updated: {ch.name}", 5000)
                return
            except Exception:
                pass

        # Create new
        if is_cell_mask and source_marker:
            # A cell mask is keyed by source_marker everywhere — the lookup above,
            # phenotype gating, export and project save — and that lookup has
            # already overwritten any existing mask for this marker, so there can
            # never be two. Uniquifying would only append a "1" that collides with
            # nothing and leaves the channel named differently from the marker it
            # belongs to. The threshold path names these the same way.
            mask_name = name or source_marker
        else:
            mask_name = self._channel_model.get_unique_name(name if name else "Mask")
        row_color = color if color else QColor(255, 255, 255)
        
        new_ch = Channel(
            name=mask_name, color=row_color, visible=True,
            is_mask=(not is_cell_mask and not is_type_mask), 
            is_cell_mask=is_cell_mask,
            is_type_mask=is_type_mask,
            mask_data=labels,
            contour_data=contour_data,
            pos_lut=pos_lut,
            processed_data=aux_labels,
            random_contour_colors=random_colors,
            source_marker=source_marker,
            index=-1
        )
        # If the user has a region selected (e.g. iterating segmentation methods
        # over the same "Selected region"), keep that region selected rather than
        # stealing the selection to the new mask — the single-selection model
        # would otherwise deselect the region and force the user to reselect it.
        region_selected = any(
            getattr(ch, 'is_region', False) and ch.selected
            for ch in self._channel_model._channels
        )

        self._channel_model.add_channel(new_ch)

        if not region_selected:
            # Select it!
            new_idx = self._channel_model.rowCount() - 1
            idx_qt = self._channel_model.index(new_idx)
            self._channel_model.setData(idx_qt, True, ChannelListModel.SelectedRole)

        self._status.showMessage(f"Task Complete: {mask_name}", 5000)

    @Slot(str)
    def _on_segmentation_error(self, message):
        self._ops_panel.stop_loading()
        self._seg_preview_channel_idx = -1
        if message:
            QMessageBox.critical(self, "Task Error", message)

    @Slot(dict)
    def _run_mask_expansion(self, params):
        tool = params.get("tool", "expansion_watershed")
        
        if tool == "cell_sampler":
            mask_indices = params.get("mask_indices", [])
            labels_list = []
            for idx in mask_indices:
                ch = self._channel_model.channel(idx)
                if ch.mask_data is not None:
                    labels_list.append(ch.mask_data)
                    
            if len(labels_list) < 2:
                self._ops_panel.stop_loading()
                return

            def _run_sampler():
                try:
                    import numpy as np

                    merit = params.get("merit", "pop")
                    if merit == "simple":
                        # Simple merge: lay each mask down top → bottom.  A new
                        # cell that overlaps a cell from an earlier mask evicts
                        # that earlier cell entirely and takes its place, so the
                        # lower masks in the list win any overlap.
                        mask_result = _simple_merge_masks(labels_list)
                        new_name = "Merged"
                    else:
                        from opal_studio.uber import UBM
                        carray = np.stack(labels_list)
                        nsize = params.get("nsize", 40)
                        joint_mask, method_mask = UBM(carray).form_um(merit=merit, nsize=nsize)
                        mask_result = joint_mask.astype(np.int32)

                        merit_suffixes = {"pop": "_Count", "j1": "_Jac", "cstd": "_Var"}
                        suffix = merit_suffixes.get(merit, f"_{merit}")
                        new_name = f"Sampled{suffix}"

                    contour_data = self._get_contour_data(mask_result)
                    self.segmentationResultReady.emit(mask_result, new_name, False, None, contour_data, "", False, -1, None, True, None)
                except Exception as e:
                    import traceback; traceback.print_exc()
                    self.segmentationError.emit(str(e))

            threading.Thread(target=_run_sampler, daemon=True).start()
            return

        mask_idx = params.get("mask_index")
        if mask_idx is None:
            self._ops_panel.stop_loading()
            return
            
        # In current model, mask_data is stored in .mask_data
        original_mask_ch = self._channel_model.channel(mask_idx)
        labels = original_mask_ch.mask_data
        if labels is None:
            self._ops_panel.stop_loading()
            return

        def _run():
            try:
                if tool == "expansion_watershed":
                    expansion_pixels = params["expansion_pixels"]
                    expanded = expand_labels_watershed(labels, expansion_pixels)
                    # Extract individual contours before binarizing
                    contour_data = self._get_contour_data(expanded.astype(np.int32))
                    mask_result = (expanded > 0).astype(np.int32)
                    new_name = f"{original_mask_ch.name}_Expand"
                    
                    # Store the labeled version in aux_labels so thresholding can find individual cells
                    # even though mask_data is binary.
                    self.segmentationResultReady.emit(mask_result, new_name, original_mask_ch.is_cell_mask, original_mask_ch.color, contour_data, "", original_mask_ch.is_type_mask, -1, None, False, expanded.astype(np.int32))
                    return
                elif tool == "expansion_labelmap":
                    expansion_pixels = params["expansion_pixels"]
                    expanded = expand_labels_labelmap(labels, expansion_pixels)
                    mask_result = expanded.astype(np.int32)
                    new_name = f"{original_mask_ch.name}_Expand"
                elif tool == "filter_size":
                    min_size = params["min_size"]
                    max_size = params["max_size"]
                    
                    sizes = np.bincount(labels.ravel())
                    sizes[0] = 0 # Ignore background
                    
                    mask_keep = (sizes >= min_size) & (sizes <= max_size)
                    
                    valid_labels = np.where(mask_keep)[0]
                    mapper = np.zeros(len(sizes), dtype=np.int32)
                    mapper[valid_labels] = valid_labels
                    mask_result = mapper[labels]
                    
                    new_name = f"{original_mask_ch.name}_Filter"
                
                contour_data = self._get_contour_data(mask_result)
                self.segmentationResultReady.emit(mask_result, new_name, original_mask_ch.is_cell_mask, original_mask_ch.color, contour_data, "", original_mask_ch.is_type_mask, -1, None, True, None)
            except Exception as e:
                import traceback; traceback.print_exc()
                self.segmentationError.emit(str(e))

        threading.Thread(target=_run, daemon=True).start()

    def _clear_positivity_maps(self) -> int:
        """Remove every positivity map (the channels listed in the Positivity tab).

        A positivity run replaces the whole set, so clearing it first means the
        maps that appear are the ones this run produced.
        """
        removed = 0
        for i in range(self._channel_model.rowCount() - 1, -1, -1):
            if self._channel_model.channel(i).is_cell_mask:
                self._channel_model.remove_channel(i)
                removed += 1
        return removed

    def _positivity_area(self, params: dict) -> dict:
        """Resolve a positivity run's area on the main thread.

        Returns {"mode", "viewport", "polygons"} for cells_in_area: the viewport as
        (left, top, right, bottom) and the region outlines as plain point lists,
        so the worker thread never touches the canvas or Qt polygons. Raises
        ValueError when the area cannot be used.
        """
        mode = params.get("region_mode", "full")
        area = {"mode": mode, "viewport": None, "polygons": None}
        if mode == "visible":
            vp = self._active_canvas()._viewport
            area["viewport"] = (vp.left(), vp.top(), vp.right(), vp.bottom())
        elif mode in ("selected_region", "regions"):
            region_ch = (self._channel_model.channel(params["region_channel_index"])
                         if mode == "selected_region" else None)
            area["polygons"] = self._region_polygons(mode, region_ch)
        return area

    _AREA_NAMES = {"full": "the image", "visible": "the visible area",
                   "selected_region": "the selected region", "regions": "the regions"}

    def _start_positivity(self, params: dict):
        """Common start of both positivity runs: resolve the mask and the area,
        then clear the existing positivity maps. Returns (mask_ch, area), or None
        after reporting why the run cannot start."""
        mask_ch = self._channel_model.channel(params["mask_index"])
        if mask_ch is None or mask_ch.mask_data is None:
            self._ops_panel.stop_loading()
            return None
        if not any(ch.can_be_active and ch.active for ch in self._channel_model._channels):
            self._ops_panel.stop_loading()
            QMessageBox.warning(
                self, "Cell positivity",
                "No channel is active. Tick the channels to detect positivity "
                "for in the Channels tab.")
            return None
        try:
            area = self._positivity_area(params)
        except ValueError as e:
            self._ops_panel.stop_loading()
            QMessageBox.warning(self, "Cell positivity", str(e))
            return None
        # The positivity tab offers plain masks only, so the chosen mask is never
        # one of the maps removed here; rows shift, so it is held by object.
        self._clear_positivity_maps()
        return mask_ch, area

    @staticmethod
    def _inactive_note(n_inactive: int) -> str:
        """The end of a positivity finished message: what happened to inactive channels."""
        if not n_inactive:
            return ""
        return f" {n_inactive} inactive channel{'s' if n_inactive != 1 else ''} set negative."

    @Slot(dict)
    def _run_cell_positivity(self, params):
        if not self._image: return
        started = self._start_positivity(params)
        if started is None:
            return
        original_mask_ch, area = started
        self._ops_panel._thresh_tab._clear_computed()   # its slider drove the maps just removed

        def _run():
            shm_blocks = []      # shared-memory blocks handed to the worker
            markers = shared_labels = None
            try:
                from queue import Empty

                from opal_studio.image_loader import _get_yx
                from opal_studio.segmentation_engine import run_positivity_task
                from opal_studio import model_store

                params["model_path"] = model_store.resolve(
                    model_store.ref("cellpos"), self._model_download_progress("cellpos"))

                print(f"[AI] Starting cell positivity detection for mask: {original_mask_ch.name}")

                labels = instance_labels(original_mask_ch)

                # Gather raw image channels in channel order. The worker keeps
                # their raw counts without normalization or clipping, matching
                # the current CellMarkerPositivity training notebook.
                # Added channels (CLAHE, background-subtracted, merges) have a
                # different intensity distribution and follow the original channels,
                # so they shift the neighbouring-metal context the model reads, and
                # take part only when ticked. Unticked, they get no layer.
                # Inactive channels never reach the worker, so its neighbouring
                # channels skip them. Each is listed under the number of active
                # channels before it, to deliver the results in channel order.
                target_channels = []
                inactive_before = [[]]
                for i in range(self._channel_model.rowCount()):
                    ch = self._channel_model.channel(i)
                    if not ch.can_be_active:
                        continue
                    if ch.active:
                        target_channels.append(ch)
                        inactive_before.append([])
                    elif not ch.is_processed:
                        inactive_before[-1].append(ch)

                S = len(target_channels)
                n_inactive = sum(len(chs) for chs in inactive_before)
                print(f"[AI] {S} active channels, {n_inactive} inactive")
                h, w = _get_yx(self._image.base_shape, self._image.axes, self._image.is_rgb)

                # Only the cells in the chosen area are classified. The worker
                # gets the box around them plus a margin wider than the model's
                # crop, so every cell sees the same surroundings as in a
                # full-image run; cells outside the area stay unclassified.
                area_ids, box = cells_in_area(labels, area["mode"],
                                              area["viewport"], area["polygons"])
                if box is None:
                    raise ValueError(f"No cells of {original_mask_ch.name} are in "
                                     f"{self._AREA_NAMES.get(area['mode'], 'the area')}.")
                margin = 128
                lh, lw = min(h, labels.shape[0]), min(w, labels.shape[1])
                y0, y1 = max(0, box[0] - margin), min(lh, box[1] + margin)
                x0, x1 = max(0, box[2] - margin), min(lw, box[3] + margin)
                if area["mode"] != "full":
                    params["cell_ids"] = area_ids.astype(np.int32)
                print(f"[AI] {len(area_ids)} cells in {self._AREA_NAMES.get(area['mode'])}, "
                      f"box y[{y0}:{y1}] x[{x0}:{x1}]")
                h, w = y1 - y0, x1 - x0

                # The marker stack and label map go to the worker through shared
                # memory: pickling them through the spawn pipe fails on Windows
                # for large images (50 channels of a whole slide is tens of GB).
                # Markers keep the image's own integer type when it has one (the
                # worker casts each crop to float32, so the values are unchanged)
                # instead of doubling the stack to float32 up front.
                from multiprocessing import shared_memory
                img_dtype = np.dtype(self._image.dtype)
                marker_dtype = (img_dtype if img_dtype.kind in "ui" and img_dtype.itemsize <= 2
                                and not any(ch.is_processed for ch in target_channels)
                                else np.dtype(np.float32))

                def _shared_array(shape, dtype):
                    dtype = np.dtype(dtype)
                    # math.prod, not np.prod: numpy's default int is 32-bit on
                    # Windows and overflows for a whole-slide stack.
                    nbytes = max(1, math.prod(int(s) for s in shape) * dtype.itemsize)
                    shm = shared_memory.SharedMemory(create=True, size=nbytes)
                    shm_blocks.append(shm)
                    arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
                    ref = {"name": shm.name, "shape": list(shape), "dtype": dtype.str}
                    return arr, ref

                markers, markers_ref = _shared_array((h, w, S), marker_dtype)
                markers[...] = 0
                for z, ch in enumerate(target_channels):
                    if ch.is_processed:
                        data = ch.processed_data
                    else:
                        data = self._image.get_full_channel_data(ch.index, level=0)
                        if not np.can_cast(data.dtype, marker_dtype, casting="safe"):
                            raise ValueError(
                                f"Channel {ch.name} is {data.dtype}, expected {marker_dtype}")
                    part = data[y0:y1, x0:x1]
                    markers[:part.shape[0], :part.shape[1], z] = part
                    data = part = None

                shared_labels, labels_ref = _shared_array((h, w), np.int32)
                shared_labels[...] = labels[y0:y1, x0:x1]
                markers = shared_labels = None   # the worker reads its own views

                # Run in worker process
                ctx = multiprocessing.get_context("spawn")
                queue = multiprocessing.Queue()

                proc = ctx.Process(target=run_positivity_task,
                                   args=(queue, params, {"labels": labels_ref, "markers": markers_ref}))
                proc.start()

                # Outlines are built only when shown (_ensure_contours); reuse
                # them if this mask already has some.
                contour_data = self._cached_contours(labels)
                max_id = int(np.max(labels))

                def _deliver(ch, pos_lut):
                    self.segmentationResultReady.emit(
                        labels, ch.name, True, ch.color, contour_data,
                        ch.name, False, -1, pos_lut, False, None
                    )

                # Inactive channels bypass the model: every cell in the area is
                # negative. Cells outside the area stay unclassified, as for the
                # active channels.
                def _deliver_inactive(channels):
                    for ch in channels:
                        pos_lut = np.zeros(max_id + 1, dtype=np.int16)
                        pos_lut[area_ids] = 1
                        _deliver(ch, pos_lut)

                self.operationProgress.emit(0, 10000)

                # Batch progress updates the bar; channel messages deliver results.
                # Scale large cell counts to fit Qt's signed 32-bit progress values.
                done = 0
                missing = 0
                try:
                    while True:
                        try:
                            msg = queue.get(timeout=1.0)
                        except Empty:
                            if proc.is_alive():
                                continue
                            # A dead worker can still have a message in flight,
                            # so only give up once nothing more arrives.
                            missing += 1
                            if missing >= 3:
                                raise Exception(
                                    f"Worker process died after {done}/{S} channels "
                                    f"(exit code {proc.exitcode}).")
                            continue

                        missing = 0
                        kind = msg.get("type")
                        if kind == "error":
                            raise Exception(f"Worker Error: {msg.get('error')}\n{msg.get('traceback')}")
                        if kind == "done":
                            break
                        if kind == "progress":
                            total = max(1, int(msg["total"]))
                            value = min(10000, max(0, int(msg["completed"]) * 10000 // total))
                            self.operationProgress.emit(value, 10000)
                            continue

                        z_idx = msg["z"]
                        ch = target_channels[z_idx]

                        # The worker returns the call per label ID (0 = background,
                        # 1 = negative, 2 = positive), sized to the largest ID.
                        pos_lut = np.zeros(max_id + 1, dtype=np.int16)
                        lut = msg["lut"]
                        n = min(len(lut), len(pos_lut))
                        pos_lut[:n] = lut[:n]

                        _deliver_inactive(inactive_before[z_idx])
                        _deliver(ch, pos_lut)

                        done += 1
                        print(f"[AI] channel {done}/{S} {ch.name}: "
                              f"{msg['positive']:.1%} positive", flush=True)
                finally:
                    # A worker abandoned on error must not keep the GPU.
                    proc.join(timeout=10)
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(timeout=5)

                _deliver_inactive(inactive_before[S])

                self.operationProgress.emit(10000, 10000)
                print("[AI] Cell positivity detection complete.")
                self.operationFinished.emit(S + n_inactive)
                self.positivityFinished.emit(
                    f"AI cell positivity is finished: {S} markers, "
                    f"{len(area_ids):,} cells.{self._inactive_note(n_inactive)}")

            except Exception as e:
                import traceback; traceback.print_exc()
                self.segmentationError.emit(str(e))
            finally:
                markers = shared_labels = None   # views must go before close()
                for shm in shm_blocks:
                    try:
                        shm.close()
                        shm.unlink()
                    except Exception:
                        pass

        threading.Thread(target=_run, daemon=True).start()

    # ------------------------------------------------------------------
    # Threshold-based cell positivity
    # ------------------------------------------------------------------

    @Slot(dict)
    def _run_threshold_compute(self, params: dict):
        """Background thread: compute per-cell mean intensity for every image channel."""
        if not self._image:
            self._ops_panel.stop_loading()
            return

        method = params.get("method", "otsu")
        started = self._start_positivity(params)
        if started is None:
            return
        mask_ch, area = started
        mask_idx = self._channel_model._channels.index(mask_ch)   # rows moved when maps were removed
        labels = mask_ch.mask_data

        def _run():
            try:
                from opal_studio.image_loader import _get_yx
                from concurrent.futures import ThreadPoolExecutor
                from skimage.filters import (
                    threshold_otsu, threshold_triangle, threshold_li,
                    threshold_yen, threshold_isodata,
                )

                THRESH_METHODS = {
                    "otsu":     threshold_otsu,
                    "triangle": threshold_triangle,
                    "li":       threshold_li,
                    "yen":      threshold_yen,
                    "isodata":  threshold_isodata,
                }
                thresh_fn = THRESH_METHODS.get(method, threshold_otsu)

                # Handle binary masks (e.g. from Expansion) by using aux labels or re-labeling
                working_labels = instance_labels(mask_ch)

                max_label = int(working_labels.max())
                h, w = _get_yx(self._image.base_shape, self._image.axes, self._image.is_rgb)

                # Only the cells in the chosen area are measured, classified and
                # used to find the automatic threshold; the means are reduced
                # over the box holding all their pixels.
                lh, lw = working_labels.shape[:2]
                crop_h, crop_w = min(h, lh), min(w, lw)
                cell_ids, box = cells_in_area(working_labels[:crop_h, :crop_w], area["mode"],
                                              area["viewport"], area["polygons"])
                if box is None:
                    self.segmentationError.emit(
                        f"No cells of {mask_ch.name} are in "
                        f"{self._AREA_NAMES.get(area['mode'], 'the area')}.")
                    return
                y0, y1, x0, x1 = box
                in_area = np.zeros(max_label + 1, dtype=bool)
                in_area[cell_ids] = True
                print(f"[Thresholds] {len(cell_ids)} cells in "
                      f"{self._AREA_NAMES.get(area['mode'])}, box y[{y0}:{y1}] x[{x0}:{x1}]")

                # Collect the image channels to process: the ticked ones. Of the
                # others, the original channels are all negative, while added
                # channels (a filter's output or a merge) get no layer.
                rows = [i for i in range(self._channel_model.rowCount())
                        if self._channel_model.channel(i).can_be_active]
                channel_indices = [i for i in rows if self._channel_model.channel(i).active]
                inactive = [i for i in rows if i not in channel_indices
                            and not self._channel_model.channel(i).is_processed]
                channels_snapshot = {i: self._channel_model.channel(i) for i in channel_indices}

                # ── Precompute label geometry ONCE. The foreground (cell) pixels
                #    and per-cell pixel counts depend only on the label map, so they
                #    are computed a single time and reused for every channel. The
                #    image is split into contiguous strips; for each strip we keep
                #    the foreground mask and the matching label ids, so the per-cell
                #    sum reduction for every channel runs fully in parallel across
                #    cores (np.bincount releases the GIL and each strip writes its
                #    own partial histogram — no contention, no single-threaded gather,
                #    and the foreground mask is never recomputed per channel). ───────
                flat_lbl = np.ascontiguousarray(working_labels[y0:y1, x0:x1]).ravel()
                N = flat_lbl.size

                n_threads = max(1, (os.cpu_count() or 4))
                edges = np.linspace(0, N, n_threads + 1).astype(np.int64)
                seg_bounds = [(int(edges[k]), int(edges[k + 1]))
                              for k in range(n_threads) if edges[k + 1] > edges[k]]
                seg_mask = [flat_lbl[a:b] > 0 for (a, b) in seg_bounds]          # cell pixels
                seg_lbl = [flat_lbl[a:b][m] for (a, b), m in zip(seg_bounds, seg_mask)]

                counts = np.zeros(max_label + 1, dtype=np.int64)
                for sl in seg_lbl:
                    counts += np.bincount(sl, minlength=max_label + 1)
                safe_counts = np.where(counts > 0, counts, 1).astype(np.float64)
                zero_count = counts == 0

                def _cell_means(flat_dat, pool):
                    """Per-cell mean LUT for one channel, reduced in parallel by strip."""
                    def _sum_strip(k):
                        a, b = seg_bounds[k]
                        vals = flat_dat[a:b][seg_mask[k]].astype(np.float64)
                        return np.bincount(seg_lbl[k], weights=vals, minlength=max_label + 1)
                    if len(seg_bounds) <= 1:
                        sums = _sum_strip(0)
                    else:
                        sums = np.sum(list(pool.map(_sum_strip, range(len(seg_bounds)))), axis=0)
                    means_lut = (sums / safe_counts).astype(np.float32)
                    means_lut[zero_count] = 0.0
                    return means_lut

                def _read_channel(ch):
                    if ch.is_processed and ch.processed_data is not None:
                        return ch.processed_data
                    return self._image.get_full_channel_data(ch.index, level=0)

                cell_means: dict[int, np.ndarray] = {}
                thresholds: dict[int, float] = {}

                # One progress step per channel; advances as each threshold is found.
                total = len(channel_indices)
                self.operationProgress.emit(0, total)

                # Process channels sequentially — only one full-resolution image is
                # held in memory at a time, so peak RAM stays bounded for very large
                # datasets (e.g. a whole mouse embryo). The per-cell reduction inside
                # each channel is what uses all the cores.
                with ThreadPoolExecutor(max_workers=n_threads) as pool:
                    for done, ci in enumerate(channel_indices, start=1):
                        ch = channels_snapshot[ci]
                        data = _read_channel(ch)               # load whole channel
                        dh, dw = data.shape[:2]

                        if dh >= y1 and dw >= x1:
                            flat_dat = np.ascontiguousarray(data[y0:y1, x0:x1]).ravel()
                            means_lut = _cell_means(flat_dat, pool)
                        else:
                            # Rare: channel smaller than the box — self-contained.
                            cy1, cx1 = min(y1, dh), min(x1, dw)
                            fl = np.ascontiguousarray(working_labels[y0:cy1, x0:cx1]).ravel()
                            fd = np.ascontiguousarray(data[y0:cy1, x0:cx1]).ravel().astype(np.float64)
                            s = np.bincount(fl, weights=fd, minlength=max_label + 1)
                            c = np.bincount(fl, minlength=max_label + 1)
                            with np.errstate(invalid="ignore"):
                                means_lut = np.where(c > 0, s / np.where(c > 0, c, 1), 0.0).astype(np.float32)
                        # Cells outside the area have no mean (the box can hold
                        # parts of them), so nothing downstream reads a partial one.
                        means_lut[~in_area] = 0.0

                        valid_means = means_lut[cell_ids]
                        valid_means = valid_means[valid_means > 0]
                        if valid_means.size > 1:
                            try:
                                val = thresh_fn(valid_means)
                                if not np.isnan(val):
                                    thresholds[ci] = float(val)
                            except Exception:
                                pass

                        cell_means[ci] = means_lut
                        data = None                            # free before next read
                        self.operationProgress.emit(done, total)

                self.thresholdMeansReady.emit(working_labels, cell_means, thresholds, mask_idx, cell_ids, inactive)

            except Exception as e:
                import traceback; traceback.print_exc()
                self.segmentationError.emit(str(e))

        threading.Thread(target=_run, daemon=True).start()

    @Slot(object, object, object, int, object, object)
    def _on_threshold_means_ready(self, labels, cell_means, thresholds, mask_model_idx,
                                  cell_ids=None, inactive=()):
        """Deliver computed means to the Thresholds tab (main thread)."""
        self._ops_panel.stop_loading()
        self._ops_panel._thresh_tab.receive_means(
            labels, cell_means, thresholds, mask_model_idx, cell_ids, inactive)
        # receive_means has created the positivity layers by now.
        n_cells = f", {len(cell_ids):,} cells" if cell_ids is not None else ""
        self._on_positivity_finished(
            f"Threshold cell positivity is finished: {len(cell_means)} markers{n_cells}."
            f"{self._inactive_note(len(inactive))}")

    @Slot(str)
    def _on_positivity_finished(self, message: str):
        # Keep the completion notice visible even when the main window is
        # minimised or another application is in front. An independent window
        # avoids inheriting the main window's minimised state.
        notice = QMessageBox(
            QMessageBox.Information, "Cell positivity", message, QMessageBox.Ok)
        notice.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        notice.setWindowModality(Qt.ApplicationModal)
        notice.show()
        notice.raise_()
        notice.activateWindow()
        notice.exec()

    @Slot(dict)
    def _apply_threshold_positivity(self, params: dict):
        """
        Apply a threshold to the precomputed per-cell means and update (or create)
        the result channel.  Runs on the MAIN THREAD — the LUT lookup is O(H×W)
        and completes in <50 ms even for very large images.
        """
        ch_model_idx    = params["ch_model_index"]
        threshold       = params["threshold"]
        mask_idx        = params["mask_index"]
        ch_name         = params["ch_name"]
        ch_color        = params["ch_color"]
        target_ch_idx   = params["target_ch_index"]  # -1 = not yet created

        rows = self._channel_model.rowCount()
        if not 0 <= mask_idx < rows or not 0 <= ch_model_idx < rows:
            return                         # stale rows: the channels were replaced
        if target_ch_idx >= rows:
            target_ch_idx = -1
        mask_ch = self._channel_model.channel(mask_idx)
        labels  = mask_ch.mask_data
        if labels is None:
            return

        # Source of truth for IDs: processed_data (if it's a label map) or connected components if binary
        working_labels = instance_labels(mask_ch)
        
        # Retrieve the per-cell means LUT that was already computed
        thresh_tab = self._ops_panel._thresh_tab
        means_lut  = thresh_tab._cell_means.get(ch_model_idx)
        if params.get("inactive"):
            # No means were measured: no threshold is reached, so all are negative.
            means_lut = np.zeros(int(working_labels.max()) + 1, dtype=np.float32)
            threshold = np.inf
        if means_lut is None:
            return

        # --- Individual Cell identity ---
        # We store the ORIGINAL label map (with 10k unique IDs) in mask_data,
        # but store the positivity classification in a LUT (pos_lut).
        # This allows per-cell contours and individual cell manipulation.
        
        # Classify EVERY real cell. The set of real cells comes from the label map
        # (computed once alongside the means), NOT from `means_lut > 0`: a cell whose
        # mean intensity in this channel is exactly 0 (no signal — common for a sparse
        # marker on IMC ion-count data) is still a real cell and must be marked
        # negative. Using `means_lut > 0` left those cells at state 0, which the
        # renderer does not draw, so they silently vanished from the pos/neg mask.
        pos_lut = np.zeros(len(means_lut), dtype=np.int16)
        cell_ids = thresh_tab._cell_ids
        if cell_ids is None:                      # fallback for pre-existing state
            cell_ids = np.flatnonzero(means_lut > 0)
        cell_ids = np.asarray(cell_ids)
        cell_ids = cell_ids[cell_ids < len(means_lut)]
        if len(cell_ids):
            pos_lut[cell_ids] = np.where(means_lut[cell_ids] >= threshold, 2, 1).astype(np.int16)

        # If no registered target yet, check for an existing cell mask for this marker
        if target_ch_idx == -1:
            for i in range(self._channel_model.rowCount()):
                existing = self._channel_model.channel(i)
                if existing.is_cell_mask and existing.source_marker == ch_name:
                    target_ch_idx = i
                    thresh_tab.register_generated_channel(ch_model_idx, i)
                    break

        if target_ch_idx != -1:
            # Update existing channel in-place
            try:
                tgt_ch = self._channel_model.channel(target_ch_idx)
                # As above: an older project may hold this as "<marker>1", and
                # overwriting it restores the marker's own name.
                tgt_ch.name = ch_name
                tgt_ch.mask_data = working_labels
                tgt_ch.pos_lut = pos_lut
                idx_qt = self._channel_model.index(target_ch_idx)
                self._channel_model.dataChanged.emit(idx_qt, idx_qt, [])
                self._channel_model.channels_changed.emit()
                return
            except Exception:
                pass  # Channel may have been removed — fall through to create new

        # First time: create a new cell-mask channel. Name it exactly after the
        # marker — the positivity map is keyed by source_marker everywhere (lookup,
        # export, project save), and cell masks live in their own panel, so there
        # is no need to append a uniquifying "1" that collides with the marker name.
        # Outlines are built only when shown (_ensure_contours); reuse them if
        # this label map already has some.
        contour_data = self._cached_contours(working_labels)
        new_name = ch_name
        new_ch = Channel(
            name=new_name,
            color=ch_color,
            visible=True,
            is_cell_mask=True,
            mask_data=working_labels,        # Use working labels
            pos_lut=pos_lut,         # Positivity states
            contour_data=contour_data,
            source_marker=ch_name,
            index=-1,
        )
        self._channel_model.add_channel(new_ch)
        new_idx = self._channel_model.rowCount() - 1

        # Register so future slider moves update in-place
        thresh_tab.register_generated_channel(ch_model_idx, new_idx)
        self._status.showMessage(f"Threshold positivity: {new_name}", 3000)

    def _clear_type_masks(self) -> int:
        """Remove every existing cell-type mask channel.

        Identifying cells produces a fresh, complete set of type masks, so the
        previous run's types are replaced rather than accumulated alongside the
        new ones (which would otherwise pile up as "Tumor cells1", "Tumor
        cells2", …).  The Types tab is a filtered view of these channels, so
        clearing them also resets that list.
        """
        removed = 0
        for i in range(self._channel_model.rowCount() - 1, -1, -1):
            if self._channel_model.channel(i).is_type_mask:
                self._channel_model.remove_channel(i)
                removed += 1
        return removed

    @Slot(dict)
    def _run_cluster_cell_identification(self, params: dict):
        """Rename existing cluster channels to their identified cell types."""
        if not self._image:
            self._ops_panel.stop_loading()
            return

        if self._cluster_cell_ids is None or self._cluster_labels_arr is None:
            self._ops_panel.stop_loading()
            self.statusBar().showMessage("Run clustering first.", 5000)
            return

        definitions = self._phenotyping_tab.get_phenotype_definitions()
        if not definitions:
            self._ops_panel.stop_loading()
            self.statusBar().showMessage("No cell types defined in the Phenotyping tab.", 5000)
            return

        pos_cutoff = params.get("positive_fraction_cutoff", 0.60)
        neg_cutoff = params.get("negative_fraction_cutoff", 0.20)

        # Collect per-marker positivity LUTs on main thread (safe Qt model access)
        marker_luts: dict[str, np.ndarray] = {}
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_cell_mask and ch.pos_lut is not None:
                key = ch.source_marker if ch.source_marker else ch.name
                marker_luts[key] = ch.pos_lut

        if not marker_luts:
            self._ops_panel.stop_loading()
            self.statusBar().showMessage(
                "No positivity masks found. Run thresholding first.", 5000
            )
            return

        cell_ids       = self._cluster_cell_ids
        cluster_labels = self._cluster_labels_arr

        def _run():
            try:
                real_clusters = np.unique(cluster_labels)
                real_clusters = real_clusters[real_clusters >= 0]

                # Step 1: per-cluster, per-marker positivity fraction → state
                # State: 1 = positive, 2 = negative, 0 = neutral/mixed
                cluster_states: dict[int, dict[str, int]] = {}
                for cluster_id in real_clusters:
                    cells = cell_ids[cluster_labels == cluster_id]
                    states_for_cluster: dict[str, int] = {}
                    for marker_name, lut in marker_luts.items():
                        max_cell = int(cells.max()) if len(cells) else 0
                        if max_cell >= len(lut):
                            safe_lut = np.zeros(max_cell + 1, dtype=np.int16)
                            safe_lut[:len(lut)] = lut
                        else:
                            safe_lut = lut
                        cell_states = safe_lut[cells]
                        valid = cell_states[cell_states > 0]
                        if len(valid) == 0:
                            states_for_cluster[marker_name] = 0
                            continue
                        pos_fraction = float(np.sum(valid == 2)) / len(valid)
                        if pos_fraction >= pos_cutoff:
                            states_for_cluster[marker_name] = 1
                        elif pos_fraction <= neg_cutoff:
                            states_for_cluster[marker_name] = 2
                        else:
                            states_for_cluster[marker_name] = 0
                    cluster_states[int(cluster_id)] = states_for_cluster

                # Step 2: match each cluster to the first matching phenotype
                cluster_to_type: dict[int, str] = {}
                for cluster_id in real_clusters:
                    c_states = cluster_states[int(cluster_id)]
                    assigned = None
                    for type_name, criteria in definitions.items():
                        if not criteria:
                            continue
                        if all(c_states.get(m, 0) == req for m, req in criteria.items()):
                            assigned = type_name
                            break
                    cluster_to_type[int(cluster_id)] = assigned or "Unknown"

                self.clusterTypesIdentified.emit(cluster_to_type)

            except Exception as e:
                import traceback; traceback.print_exc()
                self.segmentationError.emit(f"Cluster identification error: {e}")

        threading.Thread(target=_run, daemon=True).start()

    @Slot(object)
    def _on_cluster_types_identified(self, cluster_to_type: dict):
        """Rename existing cluster channels and heatmap columns to identified cell types."""
        # Snapshot current heatmap names before modifying anything
        current_names = self._clustering_heatmap_tab.get_cluster_names()

        for cluster_id, type_name in cluster_to_type.items():
            old_name = current_names.get(cluster_id, f"Cluster {cluster_id}")
            for i in range(self._channel_model.rowCount()):
                ch = self._channel_model.channel(i)
                if ch.is_type_mask and ch.name == old_name:
                    ch.name = type_name
                    idx_qt = self._channel_model.index(i)
                    self._channel_model.dataChanged.emit(idx_qt, idx_qt, [])
                    break

        self._clustering_heatmap_tab.rename_clusters(cluster_to_type)
        self._ops_panel.stop_loading()
        self.statusBar().showMessage(
            f"Identified {len(cluster_to_type)} clusters.", 5000
        )

    def _run_cell_identification(self):
        """Perform logical gating based on phenotyping definitions in a background thread."""
        if not self._image: return


        definitions = self._phenotyping_tab.get_phenotype_definitions()
        if not definitions:
            self._ops_panel.stop_loading()
            self.statusBar().showMessage("No cell types defined in the Phenotyping tab.", 5000)
            return

        # Replace, don't accumulate: drop the previous run's type masks first.
        self._clear_type_masks()

        # Build per-marker positivity maps: 0=background, 1=negative, 2=positive
        # ch.mask_data is the label map; ch.pos_lut maps label -> positivity state
        cell_positivity: dict[str, np.ndarray] = {}
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_cell_mask and ch.mask_data is not None and ch.pos_lut is not None:
                key = ch.source_marker if ch.source_marker else ch.name
                label_map = ch.mask_data
                lut = ch.pos_lut
                max_label = int(label_map.max())
                if max_label >= len(lut):
                    safe_lut = np.zeros(max_label + 1, dtype=np.int16)
                    safe_lut[:len(lut)] = lut
                else:
                    safe_lut = lut
                cell_positivity[key] = safe_lut[label_map]

        if not cell_positivity:
            self._ops_panel.stop_loading()
            self.statusBar().showMessage("No cell positivity masks found. Detect marker positivity first.", 5000)
            return

        def _run():
            try:
                some_map = next(iter(cell_positivity.values()))
                h, w = some_map.shape

                from opal_studio.channel_model import generate_spaced_colors
                colors = generate_spaced_colors(len(definitions) + 10)

                total_types = len(definitions)
                identified_count = 0
                any_identified_mask = np.zeros((h, w), dtype=bool)

                for i, (type_name, criteria) in enumerate(definitions.items()):
                    if not criteria:
                        self.operationProgress.emit(i+1, total_types)
                        continue

                    valid_mask = np.ones((h, w), dtype=bool)
                    criteria_met = True
                    for marker_name, required_state in criteria.items():
                        if marker_name in cell_positivity:
                            # pos_lut values: 1=negative, 2=positive
                            target_val = 2 if required_state == 1 else 1
                            valid_mask &= (cell_positivity[marker_name] == target_val)
                        else:
                            criteria_met = False
                            break

                    if criteria_met and np.any(valid_mask):
                        any_identified_mask |= valid_mask
                        type_data = np.zeros((h, w), dtype=np.uint8)
                        type_data[valid_mask] = 1 # Binary mask for this type
                        
                        color_rgb = colors[i % len(colors)]
                        row_color = QColor(*color_rgb)
                        
                        # We use the existing result handler to handle thread-safe model addition
                        # We pass is_cell_mask=False and use source_marker="" for types.
                        # Wait, we need it to be is_type_mask. 
                        # I'll update _on_segmentation_complete once more to handle this.
                        # Signal compatibility: is_cell_mask=False, source_marker="", is_type_mask=True
                        self.segmentationResultReady.emit(type_data, type_name, False, row_color, None, "", True, -1, None, False, None)
                        identified_count += 1
                    
                    self.operationProgress.emit(i+1, total_types)

                # Add Unknown phenotype for cells that matched nothing
                # some_map > 0 covers all pixels that belong to any cell (neg or pos)
                is_cell = (some_map > 0)
                unknown_mask = is_cell & (~any_identified_mask)
                if np.any(unknown_mask):
                    unknown_data = np.zeros((h, w), dtype=np.uint8)
                    unknown_data[unknown_mask] = 1
                    self.segmentationResultReady.emit(unknown_data, "Unknown", False, QColor(128, 128, 128), None, "", True, -1, None, False, None)
                    identified_count += 1

                self.operationFinished.emit(identified_count)

            except Exception as e:
                import traceback; traceback.print_exc()
                self.segmentationError.emit(f"Identification Error: {e}")

        threading.Thread(target=_run, daemon=True).start()

    @Slot(dict)
    def _run_clustering(self, params: dict):
        """Perform cell clustering based on per-cell mean intensities."""
        if not self._image:
            self._ops_panel.stop_loading()
            return

        mask_idx = params["mask_index"]
        mask_ch = self._channel_model.channel(mask_idx)
        labels = mask_ch.mask_data
        if labels is None:
            self._ops_panel.stop_loading()
            return

        # Remove any existing type masks (clusters) from previous runs
        for i in range(self._channel_model.rowCount() - 1, -1, -1):
            ch = self._channel_model.channel(i)
            if ch.is_type_mask:
                self._channel_model.remove_channel(i)
        self._clustering_heatmap_tab.clear()
        self._tsne_tab.clear()
        self._umap_tab.clear()

        def _run():
            try:
                from opal_studio.image_loader import _get_yx
                from opal_studio.clustering import (
                    normalize_data, run_leiden, run_louvain, run_dbscan,
                    run_kmeans, run_phenograph, run_flowsom, run_hierarchical,
                )
                from opal_studio.channel_model import generate_spaced_colors

                # Resolve label map: use aux labels if available, or re-label binary
                working_labels = instance_labels(mask_ch).astype(np.int32)
                cell_ids = np.unique(working_labels)
                cell_ids = cell_ids[cell_ids > 0]
                if len(cell_ids) == 0:
                    self.segmentationError.emit("No cells found in the selected mask.")
                    return

                max_label = int(working_labels.max())
                h, w = _get_yx(self._image.base_shape, self._image.axes, self._image.is_rgb)

                # ── Compute per-cell mean intensity for every image channel ──
                channel_names = []
                means_columns = []
                selected_channels = set(params.get("selected_channels") or [])

                for i in range(self._channel_model.rowCount()):
                    ch = self._channel_model.channel(i)
                    if ch.is_mask or ch.is_cell_mask or ch.is_type_mask or ch.is_region:
                        continue
                    if selected_channels and i not in selected_channels:
                        continue

                    if ch.is_processed and ch.processed_data is not None:
                        data = ch.processed_data.astype(np.float32)
                    else:
                        data = self._image.get_full_channel_data(ch.index, level=0).astype(np.float32)

                    dh, dw = data.shape[:2]
                    crop_h, crop_w = min(h, dh), min(w, dw)
                    lab_crop = working_labels[:crop_h, :crop_w]
                    dat_crop = data[:crop_h, :crop_w]

                    means_list = ndi.mean(dat_crop, labels=lab_crop, index=cell_ids)
                    if not isinstance(means_list, np.ndarray):
                        means_list = np.array([means_list])
                    means_list = np.nan_to_num(means_list)

                    channel_names.append(ch.name)
                    means_columns.append(means_list)

                if len(means_columns) == 0:
                    self.segmentationError.emit("No image channels found for clustering.")
                    return

                # Shape: (n_cells, n_channels)
                cell_means = np.column_stack(means_columns).astype(np.float32)

                # ── Normalize ────────────────────────────────────────────────
                norm_method = params.get("normalization", "zscore")
                cell_means_norm = normalize_data(
                    cell_means,
                    method=norm_method,
                    cofactor=params.get("cofactor", 5),
                    skewness_threshold=params.get("skewness_threshold", 1),
                )

                # ── PCA (always for DBSCAN, optional for others) ─────────────
                method = params["method"]
                use_pca = params.get("use_pca", False) or method == "dbscan"
                pca_n_used: int | None = None
                pca_auto = False
                if use_pca:
                    from sklearn.decomposition import PCA as _PCA
                    from opal_studio.dimensionality_reduction import parallel_analysis_n_components
                    override = params.get("pca_components")  # None = use PA
                    if override is None:
                        n_comp = parallel_analysis_n_components(cell_means_norm)
                        pca_auto = True
                    else:
                        n_comp = override
                    n_comp = min(n_comp, cell_means_norm.shape[1], cell_means_norm.shape[0] - 1)
                    n_comp = max(1, n_comp)
                    cell_means_clust = _PCA(n_components=n_comp, random_state=42).fit_transform(cell_means_norm)
                    pca_n_used = n_comp
                else:
                    cell_means_clust = cell_means_norm

                # ── Cluster ──────────────────────────────────────────────────
                if method == "leiden":
                    cluster_labels, n_clusters = run_leiden(
                        cell_means_clust,
                        resolution=params.get("resolution", 0.5),
                    )
                elif method == "louvain":
                    cluster_labels, n_clusters = run_louvain(
                        cell_means_clust,
                        resolution=params.get("resolution", 0.5),
                    )
                elif method == "phenograph":
                    cluster_labels, n_clusters = run_phenograph(
                        cell_means_clust,
                        k=params.get("k", 30),
                    )
                elif method == "flowsom":
                    cluster_labels, n_clusters = run_flowsom(
                        cell_means_clust,
                        xdim=params.get("xdim", 10),
                        ydim=params.get("ydim", 10),
                        n_clusters=params.get("n_clusters", 10),
                    )
                elif method == "dbscan":
                    cluster_labels, n_clusters = run_dbscan(
                        cell_means_clust,
                        eps=params.get("eps", None),
                        min_samples=params.get("min_samples", 10),
                    )
                elif method == "kmeans":
                    cluster_labels, n_clusters = run_kmeans(
                        cell_means_clust,
                        n_clusters=params.get("n_clusters", 5),
                    )
                elif method == "hierarchical":
                    cluster_labels, n_clusters = run_hierarchical(
                        cell_means_clust,
                        n_clusters=params.get("n_clusters", 5),
                        linkage=params.get("linkage", "ward"),
                        metric=params.get("metric", "euclidean"),
                    )
                else:
                    self.segmentationError.emit(f"Unknown clustering method: {method}")
                    return

                # ── Build a type mask per cluster and emit ────────────────────
                unique_clusters = np.unique(cluster_labels)
                # For DBSCAN, -1 means noise
                real_clusters = unique_clusters[unique_clusters >= 0]
                colors = generate_spaced_colors(len(real_clusters) + 5)

                # Build a cell_id -> cluster_label lookup
                # cell_ids[j] has cluster cluster_labels[j]
                id_to_cluster = np.full(max_label + 1, -1, dtype=np.int32)
                for j, cid in enumerate(cell_ids):
                    id_to_cluster[cid] = cluster_labels[j]

                for ci, cluster_id in enumerate(real_clusters):
                    # Binary mask: pixels belonging to cells in this cluster
                    member_ids = cell_ids[cluster_labels == cluster_id]
                    member_set = np.zeros(max_label + 1, dtype=bool)
                    member_set[member_ids] = True
                    type_data = member_set[working_labels].astype(np.uint8)

                    cluster_name = f"Cluster {cluster_id}"
                    color_rgb = colors[ci % len(colors)]
                    row_color = QColor(*color_rgb)

                    self.segmentationResultReady.emit(
                        type_data, cluster_name, False, row_color, None, "", True, -1, None, False, None
                    )
                    self.operationProgress.emit(ci + 1, len(real_clusters))

                # Handle DBSCAN noise as a separate "Noise" type
                noise_ids = cell_ids[cluster_labels == -1] if -1 in cluster_labels else np.array([])
                if len(noise_ids) > 0:
                    noise_set = np.zeros(max_label + 1, dtype=bool)
                    noise_set[noise_ids] = True
                    noise_data = noise_set[working_labels].astype(np.uint8)
                    self.segmentationResultReady.emit(
                        noise_data, "Noise", False, QColor(128, 128, 128), None, "", True, -1, None, False, None
                    )

                # Store for cluster-based cell identification
                self._cluster_cell_ids     = cell_ids
                self._cluster_labels_arr   = cluster_labels
                self._cluster_working_labels = working_labels

                # ── Emit heatmap data ─────────────────────────────────────
                # Compute per-cluster mean of the ORIGINAL (pre-norm) data
                heatmap = np.zeros((len(real_clusters), len(channel_names)), dtype=np.float32)
                for ci, cluster_id in enumerate(real_clusters):
                    member_mask = cluster_labels == cluster_id
                    if np.any(member_mask):
                        heatmap[ci] = cell_means[member_mask].mean(axis=0)

                self.clusteringHeatmapReady.emit(
                    list(real_clusters), channel_names, heatmap
                )

                # ── Dimensionality reduction (t-SNE & UMAP) ──────────────────
                cluster_colors_map = {
                    int(cluster_id): colors[ci % len(colors)]
                    for ci, cluster_id in enumerate(real_clusters)
                }
                # Noise cluster (-1) gets grey
                if -1 in cluster_labels:
                    cluster_colors_map[-1] = (128, 128, 128)

                from opal_studio.dimensionality_reduction import run_tsne, run_umap
                tsne_coords = run_tsne(cell_means_clust)
                umap_coords = run_umap(cell_means_clust)

                self.clusteringDimReductionReady.emit(
                    tsne_coords, umap_coords, cluster_labels, cluster_colors_map
                )

                # ── Clustering quality metrics ────────────────────────────────
                from sklearn.metrics import (
                    silhouette_score, davies_bouldin_score, calinski_harabasz_score
                )
                valid_mask = cluster_labels >= 0
                X_valid = cell_means_clust[valid_mask]
                y_valid = cluster_labels[valid_mask]
                n_unique = len(np.unique(y_valid))

                lines = []
                lines.append(f"Cells: {len(cell_ids):,}  |  Clusters: {len(real_clusters)}")
                if pca_n_used is not None:
                    pa_note = "Horn's PA, correlation shuffle" if pca_auto else "manual override"
                    lines.append(f"PCA: {pca_n_used}/{cell_means_norm.shape[1]} components ({pa_note})")
                if -1 in cluster_labels:
                    n_noise = int((cluster_labels == -1).sum())
                    lines.append(f"Noise (DBSCAN): {n_noise:,} cells ({100*n_noise/len(cell_ids):.1f}%)")
                lines.append("")
                lines.append("Quality Metrics")
                lines.append("-" * 32)

                if n_unique >= 2:
                    # Subsample silhouette for large datasets to stay responsive
                    MAX_SIL = 10_000
                    if len(X_valid) > MAX_SIL:
                        rng = np.random.default_rng(42)
                        idx = rng.choice(len(X_valid), MAX_SIL, replace=False)
                        sil = silhouette_score(X_valid[idx], y_valid[idx])
                        lines.append(f"Silhouette Score:          {sil:+.3f}  (subsample {MAX_SIL:,})")
                    else:
                        sil = silhouette_score(X_valid, y_valid)
                        lines.append(f"Silhouette Score:          {sil:+.3f}")
                    lines.append(f"  ↑ higher is better  (−1 to 1)")
                    db = davies_bouldin_score(X_valid, y_valid)
                    lines.append(f"Davies-Bouldin Index:      {db:.3f}")
                    lines.append(f"  ↓ lower is better")
                    ch = calinski_harabasz_score(X_valid, y_valid)
                    lines.append(f"Calinski-Harabasz Index: {ch:,.1f}")
                    lines.append(f"  ↑ higher is better")
                else:
                    lines.append("(need ≥ 2 clusters for quality metrics)")

                lines.append("")
                lines.append("Cluster Sizes")
                lines.append("-" * 32)
                n_total = len(cell_ids)
                for cluster_id in real_clusters:
                    n = int((cluster_labels == cluster_id).sum())
                    lines.append(f"  Cluster {cluster_id}: {n:>6,} cells  ({100*n/n_total:.1f}%)")

                self.clusteringMetricsReady.emit("\n".join(lines))

                self.operationFinished.emit(len(real_clusters))

            except Exception as e:
                import traceback; traceback.print_exc()
                self.segmentationError.emit(f"Clustering Error: {e}")

        threading.Thread(target=_run, daemon=True).start()

    def _on_operation_complete(self, count):
        self._ops_panel.stop_loading()
        # count might be total markers or total types
        self.statusBar().showMessage(f"Task complete. Processed {count} items.", 5000)

    @Slot(object, object, object)
    def _on_clustering_heatmap_ready(self, cluster_ids, channel_names, heatmap_data):
        """Populate the clustering heatmap tab."""
        self._clustering_heatmap_tab.set_heatmap(cluster_ids, channel_names, heatmap_data)

    @Slot(object, object, object, object)
    def _on_dim_reduction_ready(self, tsne_coords, umap_coords, cluster_labels, cluster_colors):
        """Populate the t-SNE and UMAP scatter plot tabs."""
        # Store ordering for later color-sync when the user changes cluster colors
        self._active_cluster_ids = sorted(k for k in cluster_colors if k >= 0)
        if -1 in cluster_colors:
            self._active_cluster_ids.append(-1)

        self._tsne_tab.set_data(tsne_coords, cluster_labels, cluster_colors)
        if umap_coords is not None:
            self._umap_tab.set_data(umap_coords, cluster_labels, cluster_colors)

    @Slot(object, object, object)
    def _on_channel_data_changed(self, top_left, bottom_right, roles):
        from opal_studio.channel_model import ChannelListModel
        row = top_left.row()
        ch = self._channel_model.channel(row)
        if (ch and ch.contour_visible and not ch.contour_data
                and (not roles or ChannelListModel.ContourVisibleRole in roles)):
            self._ensure_contours(ch)
        if not ch or not ch.is_type_mask:
            return
        if not roles or ChannelListModel.ColorRole in roles:
            self._sync_scatter_colors()
        if not roles or ChannelListModel.VisibleRole in roles:
            self._sync_scatter_visibility()

    def _sync_scatter_visibility(self):
        """Hide/show clusters in scatter plots to match type mask visibility."""
        if not self._active_cluster_ids:
            return
        hidden: set[int] = set()
        type_idx = 0
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_type_mask:
                if type_idx < len(self._active_cluster_ids):
                    if not ch.visible:
                        hidden.add(self._active_cluster_ids[type_idx])
                type_idx += 1
        self._tsne_tab.set_hidden_clusters(hidden)
        self._umap_tab.set_hidden_clusters(hidden)

    def _sync_scatter_colors(self):
        """Rebuild the cluster→color map from current type mask channels and repaint."""
        if not self._active_cluster_ids:
            return
        new_colors: dict[int, tuple] = {}
        type_idx = 0
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_type_mask:
                if type_idx < len(self._active_cluster_ids):
                    cid = self._active_cluster_ids[type_idx]
                    new_colors[cid] = (ch.color.red(), ch.color.green(), ch.color.blue())
                type_idx += 1
        if new_colors:
            self._tsne_tab.update_colors(new_colors)
            self._umap_tab.update_colors(new_colors)

    @Slot(int, str, str)
    def _on_cluster_renamed(self, _cluster_id: int, old_name: str, new_name: str):
        """Rename the type mask channel that corresponds to a cluster."""
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_type_mask and ch.name == old_name:
                ch.name = new_name
                idx_qt = self._channel_model.index(i)
                self._channel_model.dataChanged.emit(idx_qt, idx_qt, [])
                break

    def _on_segmentation_error(self, message):
        self._ops_panel.stop_loading()
        QMessageBox.critical(self, "Segmentation Error", message)

    @Slot(int, int)
    def _on_pixel_hovered(self, x: int, y: int):
        if not self._image: return
        axes = self._image.axes
        from opal_studio.image_loader import _get_yx, get_tile
        h, w = _get_yx(self._image.base_shape, axes, self._image.is_rgb)
        
        ch = self._channel_model.selected_channel()
        if not ch:
            self._status.showMessage(f"X: {x}, Y: {y}")
            return
            
        if 0 <= y < h and 0 <= x < w:
            val = None
            if ch.is_processed and ch.processed_data is not None:
                val = ch.processed_data[y, x]
            elif (ch.is_mask or ch.is_cell_mask) and ch.mask_data is not None:
                val = ch.mask_data[y, x]
            elif getattr(ch, 'is_region', False):
                val = "Region"
            elif ch.index >= 0:
                try:
                    tile = get_tile(self._image, 0, ch.index, slice(y, y+1), slice(x, x+1))
                    if tile.size > 0:
                        if self._image.is_rgb:
                            val = f"RGB{tuple(tile[0, 0])}"
                        else:
                            val = tile[0, 0]
                except Exception:
                    pass
            
            if val is not None:
                self._status.showMessage(f"X: {x}, Y: {y} | [{ch.name}] Val: {val}")
            else:
                self._status.showMessage(f"X: {x}, Y: {y}")
        else:
            self._status.clearMessage()

    def _sync_canvas_to_brightfield(self, vp):
        if self._viewport_syncing:
            return
        self._viewport_syncing = True
        try:
            self._brightfield_view.set_image_viewport(vp)
        finally:
            self._viewport_syncing = False

    def _sync_brightfield_to_canvas(self, vp):
        if self._viewport_syncing:
            return
        self._viewport_syncing = True
        try:
            self._canvas.set_image_viewport(vp)
        finally:
            self._viewport_syncing = False

    @Slot(list)
    def _on_region_drawn(self, points: list[QPointF]):
        if not points:
            return
            
        xs = [pt.x() for pt in points]
        ys = [pt.y() for pt in points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        
        from PySide6.QtGui import QPolygonF
        qpoly = QPolygonF(points)
        
        contour_data = {
            1: {
                "polygons": [qpoly],
                "bbox": [min_y, min_x, max_y, max_x]
            }
        }
        
        regions_count = sum(1 for ch in self._channel_model._channels if getattr(ch, 'is_region', False))
        
        from opal_studio.channel_model import generate_spaced_colors
        colors = generate_spaced_colors(regions_count + 1)
        rgb = colors[regions_count % len(colors)]
        row_color = QColor(*rgb)
        
        region_name = self._channel_model.get_unique_name("Region", always_suffix=True)
        
        new_ch = Channel(
            name=region_name,
            color=row_color,
            visible=True,
            is_region=True,
            contour_data=contour_data,
            index=-1
        )
        self._channel_model.add_channel(new_ch)
        
        new_idx = self._channel_model.rowCount() - 1
        idx_qt = self._channel_model.index(new_idx)
        self._channel_model.setData(idx_qt, True, ChannelListModel.SelectedRole)
        
        self.statusBar().showMessage(f"Created region: {region_name}", 3000)

    def closeEvent(self, event):
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # On-demand mask outlines
    # ------------------------------------------------------------------
    # Mask fills are drawn from the label map; the vector outlines are only
    # used by the outline overlay and contour export. Building them takes about
    # a minute per ~1M cells, and a project can hold dozens of masks that share
    # one label map (one positivity mask per marker), so they are built only
    # when needed, once per label map, and shared by every channel using it.

    @staticmethod
    def _contour_source(ch):
        """The label map a mask channel's outlines are built from."""
        if not (ch.is_mask or ch.is_cell_mask or ch.is_type_mask):
            return None
        # Expanded masks keep their per-cell labels in processed_data.
        if ch.processed_data is not None:
            return ch.processed_data
        return ch.mask_data

    def _cached_contours(self, labels):
        entry = self._contour_cache.get(id(labels))
        if entry is not None and entry[0]() is labels:
            return entry[1]
        return None

    def _ensure_contours(self, ch, wait: bool = False):
        """Give ``ch`` its outlines, building them if no channel has them yet.

        By default the build runs in the background and the channels are filled
        in by _on_contours_ready (returns None meanwhile). ``wait`` builds on the
        calling thread and returns the outlines.
        """
        if ch.contour_data:
            return ch.contour_data
        labels = self._contour_source(ch)
        if labels is None:
            return None
        cached = self._cached_contours(labels)
        if cached is None and wait:
            cached = self._get_contour_data(labels)
        if cached is not None:
            self._on_contours_ready(labels, cached)
            return cached
        if id(labels) in self._contour_pending:
            return None
        self._contour_pending[id(labels)] = labels
        self._status.showMessage(f"Building outlines for {ch.name}…")

        def _build():
            self.contoursReady.emit(labels, self._get_contour_data(labels))

        threading.Thread(target=_build, daemon=True).start()
        return None

    @Slot(object, object)
    def _on_contours_ready(self, labels, contour_data):
        import weakref
        self._contour_pending.pop(id(labels), None)
        self._contour_cache = {k: v for k, v in self._contour_cache.items()
                               if v[0]() is not None}
        self._contour_cache[id(labels)] = (weakref.ref(labels), contour_data)
        changed = False
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if not ch.contour_data and self._contour_source(ch) is labels:
                ch.contour_data = contour_data
                changed = True
        if changed:
            self._channel_model.channels_changed.emit()
            self._status.clearMessage()

    def _get_contour_data(self, labels: np.ndarray) -> dict:
        """Generate vector contours from a label image (Pre-cached as QPolygonF)."""
        try:
            import cv2
            objs = find_objects(labels)
            contour_data = {}
            
            for i, loc in enumerate(objs):
                if loc is None: continue
                label_id = i + 1
                
                crop = labels[loc]
                binary_crop = (crop == label_id).astype(np.uint8)
                
                # Use OpenCV for much faster contour finding
                cnts, _ = cv2.findContours(binary_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts: continue
                
                polygons = []
                offset = (loc[1].start + 0.5, loc[0].start + 0.5)   # (x, y)
                for c in cnts:
                    if len(c) < 3: continue
                    # Offset back to original image space. Building the polygon
                    # from one list is ~10x faster than appending point by point.
                    pts = (c.reshape(-1, 2) + offset).tolist()
                    qpoly = QPolygonF([QPointF(x, y) for x, y in pts])
                    # Close the polygon
                    qpoly.append(qpoly.at(0))
                    polygons.append(qpoly)
                
                if polygons:
                    contour_data[label_id] = {
                        "polygons": polygons,
                        "bbox": [loc[0].start, loc[1].start, loc[0].stop, loc[1].stop] # [y0, x0, y1, x1]
                    }
            
            return contour_data
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"Error generating vector contours: {e}")
            return {}
