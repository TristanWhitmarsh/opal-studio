"""
Right-side operations panel.
Includes expandable sections for image pre-processing and multi-engine segmentation.
"""

from __future__ import annotations

import os
import numpy as np
import threading
from PySide6.QtCore import Qt, Signal, Slot, QSize, QEvent
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QFrame, QSizePolicy,
    QComboBox, QLineEdit, QPushButton, QProgressBar,
    QFormLayout, QMessageBox, QCheckBox, QRadioButton, QButtonGroup,
    QHBoxLayout, QGridLayout, QScrollArea, QTabWidget, QToolButton,
    QListWidget, QListWidgetItem, QAbstractItemView, QPlainTextEdit
)
from PySide6.QtGui import (
    QDoubleValidator, QIntValidator, QPixmap, QIcon, QStandardItem, QStandardItemModel,
)

from opal_studio.channel_model import ChannelListModel, Channel
from opal_studio.core import models as _models

class CollapsiblePanel(QWidget):
    """A simple collapsible section with a native QToolButton toggle."""
    def __init__(self, title, collapsed=True, parent=None):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        self._btn = QToolButton()
        self._btn.setText(title)
        self._btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._btn.setAutoRaise(True)
        self._btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        
        self._is_expanded = not collapsed
        self._btn.setArrowType(Qt.ArrowType.DownArrow if self._is_expanded else Qt.ArrowType.RightArrow)
        self._btn.clicked.connect(self._toggle)
        self._layout.addWidget(self._btn)

        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(2, 5, 2, 5)
        self._content_layout.setSpacing(5)
        self._layout.addWidget(self._content)
        
        self._content.setVisible(self._is_expanded)

    def _toggle(self):
        self._is_expanded = not self._is_expanded
        self._content.setVisible(self._is_expanded)
        self._btn.setArrowType(Qt.ArrowType.DownArrow if self._is_expanded else Qt.ArrowType.RightArrow)

    def addWidget(self, widget):
        self._content_layout.addWidget(widget)
    
    def addLayout(self, layout):
        self._content_layout.addLayout(layout)

class OperationsTabWidget(QTabWidget):
    """A QTabWidget that adjusts its height to match the current tab's contents."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self.setElideMode(Qt.TextElideMode.ElideNone)
        self.setUsesScrollButtons(True)
        self.setTabBarAutoHide(False)
        self.tabBar().setExpanding(False)
        # Enable wheel scrolling to cycle through tabs
        self.tabBar().wheelEvent = self._wheel_scroll_tabs
        self.currentChanged.connect(self._on_current_changed)

    def _wheel_scroll_tabs(self, event):
        if event.angleDelta().y() > 0:
            self.setCurrentIndex(max(0, self.currentIndex() - 1))
        else:
            self.setCurrentIndex(min(self.count() - 1, self.currentIndex() + 1))
        event.accept()

    def _on_current_changed(self, index):
        self.updateGeometry()
        # Force parent update if it's a collapsible panel content
        if self.parent() and self.parent().parent():
            self.parent().updateGeometry()

    def sizeHint(self):
        hint = super().sizeHint()
        if self.currentWidget():
            # Height = current tab height + tab bar height + margin
            h = self.currentWidget().sizeHint().height() + self.tabBar().sizeHint().height() + 8
            hint.setHeight(h)
        return hint

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        hint.setHeight(self.sizeHint().height())
        return hint

class FilterTab(QWidget):
    """Smoothing, normalization, and custom image filters."""
    runRequested = Signal(dict)

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        
        # Channel Selector
        self._channel_combo = QComboBox()
        self._channel_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._channel_combo.setMinimumWidth(50)
        form.addRow("Channel:", self._channel_combo)

        self.filter_type = QComboBox()
        self.filter_type.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.filter_type.setMinimumWidth(50)
        self.filter_type.addItems([
            "Median",
            "Opening",
            "CLAHE",
            "Subtract Background",
            "Remove Hotpixels",
            "Intensity Rescale"
        ])
        self.filter_type.currentIndexChanged.connect(self._on_filter_type_changed)
        form.addRow("Type:", self.filter_type)
        
        layout.addLayout(form)

        # 1. Median / Opening container
        self.median_container = QWidget()
        med_lay = QFormLayout(self.median_container)
        med_lay.setContentsMargins(0, 0, 0, 0)
        med_lay.setSpacing(6)
        med_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        med_lay.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        med_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.filter_value = QLineEdit("3")
        self.filter_value.setValidator(QIntValidator(1, 101))
        self.filter_value.setFixedWidth(60)
        med_lay.addRow("Size:", self.filter_value)
        layout.addWidget(self.median_container)

        # 2. Equalize container
        self.equalize_container = QWidget()
        eq_lay = QFormLayout(self.equalize_container)
        eq_lay.setContentsMargins(0, 0, 0, 0)
        eq_lay.setSpacing(6)
        eq_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        eq_lay.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        eq_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        
        self.p_low = QLineEdit("1.0")
        self.p_low.setValidator(QDoubleValidator(0, 100, 2))
        self.p_high = QLineEdit("99.8")
        self.p_high.setValidator(QDoubleValidator(0, 100, 2))
        self.p_low.setFixedWidth(50)
        self.p_high.setFixedWidth(50)
        p_lay = QHBoxLayout()
        p_lay.addWidget(self.p_low)
        p_lay.addWidget(QLabel(" - "))
        p_lay.addWidget(self.p_high)
        p_lay.addStretch()
        eq_lay.addRow("Range:", p_lay)
        
        self.clahe_clip = QLineEdit("0.05")
        self.clahe_clip.setValidator(QDoubleValidator(0.001, 1.0, 3))
        self.clahe_clip.setFixedWidth(60)
        eq_lay.addRow("Clip:", self.clahe_clip)
        
        self.clahe_kernel = QLineEdit("20")
        self.clahe_kernel.setValidator(QIntValidator(8, 256))
        self.clahe_kernel.setFixedWidth(60)
        eq_lay.addRow("Kernel:", self.clahe_kernel)
        layout.addWidget(self.equalize_container)

        # 3. Subtract Background container
        self.subtract_bkg_container = QWidget()
        sub_lay = QFormLayout(self.subtract_bkg_container)
        sub_lay.setContentsMargins(0, 0, 0, 0)
        sub_lay.setSpacing(6)
        sub_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        sub_lay.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        sub_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        
        self.bkg_sigma = QLineEdit("3")
        self.bkg_sigma.setValidator(QDoubleValidator(0.1, 100.0, 2))
        self.bkg_sigma.setFixedWidth(60)
        sub_lay.addRow("Sigma:", self.bkg_sigma)
        
        self.bkg_radius = QLineEdit("15")
        self.bkg_radius.setValidator(QIntValidator(1, 1000))
        self.bkg_radius.setFixedWidth(60)
        sub_lay.addRow("Radius:", self.bkg_radius)
        layout.addWidget(self.subtract_bkg_container)

        # 4. Remove Hotpixels container
        self.remove_hotpixels_container = QWidget()
        hot_lay = QFormLayout(self.remove_hotpixels_container)
        hot_lay.setContentsMargins(0, 0, 0, 0)
        hot_lay.setSpacing(6)
        hot_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        hot_lay.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        hot_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        
        self.hot_threshold = QLineEdit("10")
        self.hot_threshold.setValidator(QDoubleValidator(0.1, 1000.0, 2))
        self.hot_threshold.setFixedWidth(60)
        hot_lay.addRow("Threshold:", self.hot_threshold)
        
        self.hot_npass = QLineEdit("3")
        self.hot_npass.setValidator(QIntValidator(1, 20))
        self.hot_npass.setFixedWidth(60)
        hot_lay.addRow("Passes (npass):", self.hot_npass)
        
        self.hot_filter_size = QLineEdit("5")
        self.hot_filter_size.setValidator(QIntValidator(1, 101))
        self.hot_filter_size.setFixedWidth(60)
        hot_lay.addRow("Filter Size:", self.hot_filter_size)
        layout.addWidget(self.remove_hotpixels_container)

        # 5. Intensity Rescale container
        self.rescale_container = QWidget()
        rescale_lay = QFormLayout(self.rescale_container)
        rescale_lay.setContentsMargins(0, 0, 0, 0)
        rescale_lay.setSpacing(6)
        rescale_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        rescale_lay.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        rescale_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        
        self.rescale_p1 = QLineEdit("2")
        self.rescale_p1.setValidator(QDoubleValidator(0, 100, 2))
        self.rescale_p1.setFixedWidth(60)
        rescale_lay.addRow("P1 percentile:", self.rescale_p1)
        
        self.rescale_p2 = QLineEdit("98")
        self.rescale_p2.setValidator(QDoubleValidator(0, 100, 2))
        self.rescale_p2.setFixedWidth(60)
        rescale_lay.addRow("P2 percentile:", self.rescale_p2)
        layout.addWidget(self.rescale_container)
        
        self._run_btn = QPushButton("Run Filter")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)
        layout.addStretch()

        self._refresh_channels()
        self._on_filter_type_changed() # Initialize visible parameters
        self._channel_model.modelReset.connect(self._refresh_channels)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_channels())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_channels())

    def _refresh_channels(self):
        current = self._channel_combo.currentText()
        self._channel_combo.clear()
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if (not ch.is_mask and not ch.is_cell_mask
                    and not ch.is_type_mask and not getattr(ch, "is_region", False)):
                self._channel_combo.addItem(ch.name, i)
        idx = self._channel_combo.findText(current)
        if idx >= 0: self._channel_combo.setCurrentIndex(idx)

    def _on_filter_type_changed(self):
        text = self.filter_type.currentText().lower()
        
        # Hide all parameter containers
        self.median_container.setVisible(False)
        self.equalize_container.setVisible(False)
        self.subtract_bkg_container.setVisible(False)
        self.remove_hotpixels_container.setVisible(False)
        self.rescale_container.setVisible(False)
        
        if text in ["median", "opening"]:
            self.median_container.setVisible(True)
        elif text == "clahe":
            self.equalize_container.setVisible(True)
        elif text == "subtract background":
            self.subtract_bkg_container.setVisible(True)
        elif text == "remove hotpixels":
            self.remove_hotpixels_container.setVisible(True)
        elif text == "intensity rescale":
            self.rescale_container.setVisible(True)
            
        # Update widget and parent sizes
        self.updateGeometry()
        if self.parent():
            self.parent().updateGeometry()
            if self.parent().parent():
                self.parent().parent().updateGeometry()

    def _on_run(self):
        if self._channel_combo.currentIndex() < 0: return
        
        filter_type = self.filter_type.currentText().lower()
        params = {
            "is_filter": True,
            "channel_index": self._channel_combo.currentData(),
            "filter_type": filter_type
        }
        
        if filter_type in ["median", "opening"]:
            params["filter_value"] = int(self.filter_value.text() or 3)
        elif filter_type == "clahe":
            params["p_low"] = float(self.p_low.text() or 1.0)
            params["p_high"] = float(self.p_high.text() or 99.8)
            params["apply_clahe"] = True
            params["clahe_clip"] = float(self.clahe_clip.text() or 0.05)
            k_val = int(self.clahe_kernel.text() or 20)
            params["clahe_kernel"] = (k_val, k_val)
        elif filter_type == "subtract background":
            params["sigma"] = float(self.bkg_sigma.text() or 3.0)
            params["radius"] = int(self.bkg_radius.text() or 15)
        elif filter_type == "remove hotpixels":
            params["threshold"] = float(self.hot_threshold.text() or 10.0)
            params["npass"] = int(self.hot_npass.text() or 3)
            params["filter_size"] = int(self.hot_filter_size.text() or 5)
        elif filter_type == "intensity rescale":
            params["p1"] = float(self.rescale_p1.text() or 2.0)
            params["p2"] = float(self.rescale_p2.text() or 98.0)
            
        self.runRequested.emit(params)

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        self._run_btn.setEnabled(enabled)

class MergeTab(QWidget):
    """Averaging two channels."""
    runRequested = Signal(dict)

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)
        
        # Channel 1 Selector
        self._channel1_combo = QComboBox()
        self._channel1_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._channel1_combo.setMinimumWidth(50)
        form.addRow("Channel 1:", self._channel1_combo)

        # Channel 2 Selector
        self._channel2_combo = QComboBox()
        self._channel2_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._channel2_combo.setMinimumWidth(50)
        form.addRow("Channel 2:", self._channel2_combo)

        layout.addLayout(form)
        
        self._run_btn = QPushButton("Run Merge")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)
        layout.addStretch()

        self._refresh_channels()
        self._channel_model.modelReset.connect(self._refresh_channels)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_channels())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_channels())

    def _refresh_channels(self):
        c1_current = self._channel1_combo.currentText()
        c2_current = self._channel2_combo.currentText()
        self._channel1_combo.clear()
        self._channel2_combo.clear()
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if (not ch.is_mask and not ch.is_cell_mask
                    and not ch.is_type_mask and not getattr(ch, "is_region", False)):
                self._channel1_combo.addItem(ch.name, i)
                self._channel2_combo.addItem(ch.name, i)
        
        idx1 = self._channel1_combo.findText(c1_current)
        if idx1 >= 0: self._channel1_combo.setCurrentIndex(idx1)
        
        idx2 = self._channel2_combo.findText(c2_current)
        if idx2 >= 0: self._channel2_combo.setCurrentIndex(idx2)

    def _on_run(self):
        if self._channel1_combo.currentIndex() < 0: return
        if self._channel2_combo.currentIndex() < 0: return
        self.runRequested.emit({
            "is_merge": True,
            "channel1_index": self._channel1_combo.currentData(),
            "channel2_index": self._channel2_combo.currentData(),
        })

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        self._run_btn.setEnabled(enabled)

class _VResizeHandle(QFrame):
    """Thin drag strip that vertically resizes a target widget."""

    def __init__(self, target: QWidget, parent=None):
        super().__init__(parent)
        self._target = target
        self._drag_start_y = None
        self._drag_start_h = None
        self.setFixedHeight(6)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setStyleSheet(
            "background: transparent;"
            "border-top: 2px solid palette(mid);"
        )

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start_y = event.globalPosition().y()
            self._drag_start_h = self._target.height()

    def mouseMoveEvent(self, event):
        if self._drag_start_y is not None:
            delta = event.globalPosition().y() - self._drag_start_y
            self._target.setFixedHeight(max(60, int(self._drag_start_h + delta)))

    def mouseReleaseEvent(self, _):
        self._drag_start_y = None
        self._drag_start_h = None


from opal_studio.core.preprocess import BRIGHTFIELD_PRESETS as _BRIGHTFIELD_PRESETS  # noqa: E402


class BrightfieldTab(QWidget):
    """Generate a virtual brightfield image from the multiplex image."""
    runRequested = Signal(dict)

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        self._preset_combo = QComboBox()
        self._preset_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for name in _BRIGHTFIELD_PRESETS:
            self._preset_combo.addItem(name)
        self._preset_combo.currentTextChanged.connect(self._on_preset_changed)
        form.addRow("Preset:", self._preset_combo)
        layout.addLayout(form)

        from PySide6.QtGui import QFont
        self._config_edit = QPlainTextEdit()
        self._config_edit.setFixedHeight(240)
        self._config_edit.setFont(QFont("Courier New", 8))
        layout.addWidget(self._config_edit)
        layout.addWidget(_VResizeHandle(self._config_edit))

        self._run_btn = QPushButton("Generate Brightfield")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)
        layout.addStretch()

        self._on_preset_changed(self._preset_combo.currentText())

    def _on_preset_changed(self, name):
        import json
        # 'multiplex2brightfield' is an optional dependency — it is deliberately
        # NOT installed in the standard environment because it pins
        # tensorflow==2.14, which conflicts with the Mesmer/DeepCell stack.
        # Degrade gracefully instead of crashing the whole app at startup.
        try:
            from multiplex2brightfield.configuration_presets import GetConfiguration
        except ImportError:
            self._config_edit.setPlainText(
                "# Brightfield generation is unavailable in this environment.\n"
                "#\n"
                "# The 'multiplex2brightfield' package is not installed. It pins\n"
                "# tensorflow==2.14, which is incompatible with the Mesmer/DeepCell\n"
                "# stack, so it is not part of the default dependencies. Install it\n"
                "# in a separate environment to use this feature."
            )
            self._run_btn.setEnabled(False)
            return
        config = GetConfiguration(name)
        self._config_edit.setPlainText(json.dumps(config, indent=2))
        self._run_btn.setEnabled(True)

    def _on_run(self):
        self.runRequested.emit({
            "preset": self._preset_combo.currentText(),
            "config_json": self._config_edit.toPlainText(),
        })

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        self._run_btn.setEnabled(enabled)


def _dedupe(entries):
    """Drop repeated model names, keeping the first -- a published model and a
    stray local copy of it would otherwise both be listed."""
    seen, out = set(), []
    for name, data in entries:
        if name not in seen:
            seen.add(name)
            out.append((name, data))
    return out


class StarDistTab(QWidget):
    """Sub-widget for StarDist segmentation parameters."""
    runRequested = Signal(dict)

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        # Model Parameters
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)

        # Channel Selector
        self._channel_combo = QComboBox()
        self._channel_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._channel_combo.setMinimumWidth(50)
        form.addRow("Channel:", self._channel_combo)

        self._model_combo = QComboBox()
        self._model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._model_combo.setMinimumWidth(50)
        self._model_catalog = self._build_model_catalog()
        self._refresh_models()
        self._channel_combo.currentIndexChanged.connect(self._refresh_models)
        self._model_combo.setToolTip(
            "Pre-trained StarDist models for different imaging modalities. "
            "2D_versatile_fluo for fluorescence nuclei; 2D_versatile_he for "
            "H&E / brightfield RGB.")
        form.addRow("Model:", self._model_combo)

        self._prob_thresh = QLineEdit()
        self._prob_thresh.setPlaceholderText("Auto")
        self._prob_thresh.setValidator(QDoubleValidator(0.01, 1.0, 2))
        self._prob_thresh.setFixedWidth(60)
        self._prob_thresh.setToolTip("Probability threshold for object detection. Higher values lead to fewer, more confident detections. Range [0.01, 1.0]. Leave empty for model defaults.")
        form.addRow("prob_thresh:", self._prob_thresh)

        self._nms_thresh = QLineEdit("0.3")
        self._nms_thresh.setValidator(QDoubleValidator(0.01, 1.0, 2))
        self._nms_thresh.setFixedWidth(60)
        self._nms_thresh.setToolTip("Non-Maximum Suppression (NMS) threshold. Controls how much overlap is allowed between predicted shapes. Range [0.01, 1.0]. Higher values allow more overlap.")
        form.addRow("nms_thresh:", self._nms_thresh)
        
        layout.addLayout(form)

        # Run Button
        self._run_btn = QPushButton("Run StarDist")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)

        self._refresh_channels()
        self._channel_model.modelReset.connect(self._refresh_channels)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_channels())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_channels())

    def _refresh_channels(self):
        current = self._channel_combo.currentText()
        self._channel_combo.clear()
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if (not ch.is_mask and not ch.is_cell_mask
                    and not ch.is_type_mask and not getattr(ch, "is_region", False)):
                self._channel_combo.addItem(ch.name, i)
        # A brightfield / H&E scan has no marker channels, so it is offered here
        # as index -1 rather than as a row in the channel list.
        if getattr(self._channel_model, "has_brightfield", False):
            self._channel_combo.addItem("Brightfield (RGB)", -1)
        idx = self._channel_combo.findText(current)
        if idx >= 0: self._channel_combo.setCurrentIndex(idx)
        

    #: Models that take a three-channel RGB image. Everything else takes one.
    RGB_MODELS = _models.RGB_MODELS["stardist"]

    def _build_model_catalog(self):
        """Every model on offer (see core.models.catalog).

        StarDist's own pretrained models (data None) are fetched by StarDist.
        Opal Studio's are listed whether or not they have been downloaded yet, and
        fetched the first time they are run.
        """
        from opal_studio.core.models import catalog
        return catalog("stardist")

    def _refresh_models(self):
        """Offer only the models that match the selected channel.

        An H&E model wants a three-channel RGB image and a fluorescence model
        wants a single channel, so showing both for a given input only invites a
        run that cannot work.
        """
        rgb = self._channel_combo.currentData() == -1
        current = self._model_combo.currentText()
        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        for text, data in self._model_catalog:
            if (text in self.RGB_MODELS) == rgb:
                self._model_combo.addItem(text, data)
        idx = self._model_combo.findText(current)
        if idx >= 0:
            self._model_combo.setCurrentIndex(idx)
        self._model_combo.blockSignals(False)

    def _on_run(self):
        if self._channel_combo.currentIndex() < 0: return
        
        prob_text = self._prob_thresh.text()
        use_default = not prob_text
        prob_val = float(prob_text) if prob_text else 0.5

        self.runRequested.emit({
            "method": "stardist",
            "channel_indices": [self._channel_combo.currentData()],
            "model_name": self._model_combo.currentText(),
            "model_folder": self._model_combo.currentData() or self._model_combo.currentText(),
            "use_default_thresh": use_default,
            "prob_thresh": prob_val,
            "nms_thresh": float(self._nms_thresh.text() or 0.3),
        })

class CellposeTab(QWidget):
    """Sub-widget for Cellpose segmentation parameters."""
    runRequested = Signal(dict)

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # Model Parameters
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)

        # Channel Selector (nuclei and custom models)
        self._channel_label = QLabel("Channel:")
        self._channel_combo = QComboBox()
        self._channel_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._channel_combo.setMinimumWidth(50)
        form.addRow(self._channel_label, self._channel_combo)

        # Nuclear and membrane channels (cyto models)
        self._nuclear_label = QLabel("Nuclear Channel:")
        self._nuclear_combo = QComboBox()
        self._nuclear_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._nuclear_combo.setMinimumWidth(50)
        self._nuclear_combo.setToolTip("Optional nuclear channel, which helps the model separate touching cells.")
        form.addRow(self._nuclear_label, self._nuclear_combo)

        self._membrane_label = QLabel("Membrane Channel:")
        self._membrane_combo = QComboBox()
        self._membrane_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._membrane_combo.setMinimumWidth(50)
        self._membrane_combo.setToolTip("Membrane or cytoplasm channel that outlines the cells.")
        self._membrane_combo.currentIndexChanged.connect(self._on_membrane_changed)
        form.addRow(self._membrane_label, self._membrane_combo)

        self._model_combo = QComboBox()
        self._model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._model_combo.setMinimumWidth(50)
        self._model_combo.addItems(["nuclei", "cyto", "cyto2", "cyto3"])
        self._scan_models()
        self._model_combo.setToolTip(
            "Pre-trained Cellpose models. 'nuclei' takes a nuclear channel; 'cyto', 'cyto2' "
            "and 'cyto3' take a membrane or cytoplasm channel plus an optional nuclear channel.")
        self._model_combo.currentIndexChanged.connect(self._on_model_changed)
        form.addRow("Model:", self._model_combo)

        self._diameter = QLineEdit("6.5")
        self._diameter.setPlaceholderText("Auto")
        self._diameter.setValidator(QDoubleValidator(0.0, 1000.0, 2))
        self._diameter.setFixedWidth(60)
        self._diameter.setToolTip("Expected cell diameter in pixels. Set to 0 or 'Auto' for automated estimation based on image content.")
        form.addRow("Diameter:", self._diameter)

        self._cellprob_threshold = QLineEdit("0.0")
        self._cellprob_threshold.setValidator(QDoubleValidator(-6.0, 6.0, 2))
        self._cellprob_threshold.setFixedWidth(60)
        self._cellprob_threshold.setToolTip("Threshold for cell probability map. Higher values (stricter) reduce the number and size of detected cells. Range [-6.0, 6.0]. Default 0.0.")
        form.addRow("Cell Prob Threshold:", self._cellprob_threshold)

        self._flow_threshold = QLineEdit("0.4")
        self._flow_threshold.setValidator(QDoubleValidator(0.0, 10.0, 2))
        self._flow_threshold.setFixedWidth(60)
        self._flow_threshold.setToolTip("Maximum allowed error for the flow field. Higher values allow more masks to be created but may include low-quality results. Range [0.0, 10.0]. Default 0.4.")
        form.addRow("Flow Threshold:", self._flow_threshold)
        
        layout.addLayout(form)

        # Run Button
        self._run_btn = QPushButton("Run Cellpose")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)

        self._refresh_channels()
        self._channel_model.modelReset.connect(self._refresh_channels)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_channels())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_channels())
        self._on_model_changed()

    #: Built-in models trained on a cytoplasm/membrane channel plus a nuclear one.
    TWO_CHANNEL_MODELS = _models.CELLPOSE_TWO_CHANNEL

    #: (diameter, cell probability threshold, flow threshold) for each built-in
    #: model. The cyto models segment whole cells and take Cellpose's own default
    #: diameter; a nuclear diameter magnifies the image so far they find no cells.
    MODEL_DEFAULTS = {"nuclei": ("6.5", "0.0", "0.4"),
                      **{name: ("30", "0.0", "0.4") for name in TWO_CHANNEL_MODELS}}

    def _uses_two_channels(self) -> bool:
        return (self._model_combo.currentText() in self.TWO_CHANNEL_MODELS
                and self._model_combo.currentData() is None)

    def _on_model_changed(self, *_):
        """Show the nuclear and membrane selectors for the cyto models, one channel otherwise,
        and reset the parameters to the model's defaults. A trained model keeps them."""
        defaults = self.MODEL_DEFAULTS.get(self._model_combo.currentText())
        if defaults and self._model_combo.currentData() is None:
            for field, value in zip((self._diameter, self._cellprob_threshold,
                                     self._flow_threshold), defaults):
                field.setText(value)
        two = self._uses_two_channels()
        for widget in (self._nuclear_label, self._nuclear_combo,
                       self._membrane_label, self._membrane_combo):
            widget.setVisible(two)
        self._channel_label.setVisible(not two)
        self._channel_combo.setVisible(not two)

    def _on_membrane_changed(self, *_):
        # The RGB scan is a whole image of its own, with no separate nuclear channel.
        self._nuclear_combo.setEnabled(self._membrane_combo.currentData() != -1)

    def _refresh_channels(self):
        brightfield = getattr(self._channel_model, "has_brightfield", False)
        current = {combo: combo.currentText()
                   for combo in (self._channel_combo, self._nuclear_combo, self._membrane_combo)}
        for combo in current:
            combo.blockSignals(True)
            combo.clear()
        self._nuclear_combo.addItem("None", -1)
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if (not ch.is_mask and not ch.is_cell_mask
                    and not ch.is_type_mask and not getattr(ch, "is_region", False)):
                for combo in current:
                    combo.addItem(ch.name, i)
        # A brightfield / H&E scan has no marker channels, so it is offered here
        # as index -1 rather than as a row in the channel list.
        if brightfield:
            self._channel_combo.addItem("Brightfield (RGB)", -1)
            self._membrane_combo.addItem("Brightfield (RGB)", -1)
        for combo, text in current.items():
            idx = combo.findText(text)
            if idx >= 0: combo.setCurrentIndex(idx)
            combo.blockSignals(False)
        self._on_membrane_changed()

    def _scan_models(self):
        """Opal Studio's Cellpose models, fetched on first use, plus local ones."""
        from opal_studio.core.models import catalog
        for name, data in catalog("cellpose"):
            if self._model_combo.findText(name) == -1:
                self._model_combo.addItem(name, data)

    def _on_run(self):
        if self._uses_two_channels():
            if self._membrane_combo.currentIndex() < 0: return
            # Membrane first, then the optional nucleus: Cellpose's channels=[1, 2].
            indices = [self._membrane_combo.currentData()]
            if indices[0] != -1 and self._nuclear_combo.currentData() != -1:
                indices.append(self._nuclear_combo.currentData())
        else:
            if self._channel_combo.currentIndex() < 0: return
            indices = [self._channel_combo.currentData()]
        diam_text = self._diameter.text()
        if diam_text.lower() == "auto" or not diam_text:
            diam = None
        else:
            try:
                diam = float(diam_text)
            except ValueError:
                diam = None

        cellprob_threshold = float(self._cellprob_threshold.text() or 0.0)
        flow_threshold = float(self._flow_threshold.text() or 0.4)
        
        self.runRequested.emit({
            "method": "cellpose",
            "channel_indices": indices,
            "model_name": self._model_combo.currentText(),
            "model_path": self._model_combo.currentData(),
            "diameter": diam,
            "cellprob_threshold": cellprob_threshold,
            "flow_threshold": flow_threshold
        })
        
class OmniposeTab(QWidget):
    """Sub-widget for Omnipose segmentation parameters."""
    runRequested = Signal(dict)

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # Model Parameters
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)

        # Channel Selector
        self._channel_combo = QComboBox()
        self._channel_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._channel_combo.setMinimumWidth(50)
        form.addRow("Channel:", self._channel_combo)

        self._model_combo = QComboBox()
        self._model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._model_combo.setMinimumWidth(50)
        self._model_combo.addItems(["bact_phase_omni", "bact_fluor_omni", "worm_omni", "worm_bact_omni", "worm_high_res_omni", "cyto2_omni", "plant_omni"])
        self._scan_models()
        self._model_combo.setToolTip("Specialized Omnipose models for various cell shapes (bacteria, worms, plant cells, etc.).")
        form.addRow("Model:", self._model_combo)

        self._diameter = QLineEdit("Auto")
        self._diameter.setPlaceholderText("Auto")
        self._diameter.setValidator(QDoubleValidator(0.0, 1000.0, 2))
        self._diameter.setFixedWidth(60)
        self._diameter.setToolTip("Expected cell diameter in pixels. For Omnipose, 0 or 'Auto' uses internal scale estimation.")
        form.addRow("Diameter:", self._diameter)

        self._mask_threshold = QLineEdit("0.0")
        self._mask_threshold.setPlaceholderText("Default 0.0")
        self._mask_threshold.setValidator(QDoubleValidator(-10.0, 10.0, 2))
        self._mask_threshold.setFixedWidth(60)
        self._mask_threshold.setToolTip("Threshold for mask probability map. Higher values reduce the number and size of detected masks. Range [-10.0, 10.0]. Default 0.0.")
        form.addRow("Mask Threshold:", self._mask_threshold)

        self._flow_threshold = QLineEdit("0.4")
        self._flow_threshold.setValidator(QDoubleValidator(0.0, 10.0, 2))
        self._flow_threshold.setFixedWidth(60)
        self._flow_threshold.setToolTip("Maximum allowed error for the flow field. Higher values are less strict and may create more masks. Range [0.0, 10.0]. Default 0.4.")
        form.addRow("Flow Threshold:", self._flow_threshold)
        
        layout.addLayout(form)

        # Run Button
        self._run_btn = QPushButton("Run Omnipose")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)

        self._refresh_channels()
        self._channel_model.modelReset.connect(self._refresh_channels)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_channels())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_channels())

    def _refresh_channels(self):
        current = self._channel_combo.currentText()
        self._channel_combo.clear()
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if (not ch.is_mask and not ch.is_cell_mask
                    and not ch.is_type_mask and not getattr(ch, "is_region", False)):
                self._channel_combo.addItem(ch.name, i)
        idx = self._channel_combo.findText(current)
        if idx >= 0: self._channel_combo.setCurrentIndex(idx)

    def _scan_models(self):
        """Omnipose models someone has placed in the models directory."""
        from opal_studio.core.models import catalog
        for name, data in catalog("omnipose"):
            if data is not None:
                self._model_combo.addItem(name, data)

    def _on_run(self):
        if self._channel_combo.currentIndex() < 0: return
        diam_text = self._diameter.text()
        if diam_text.lower() == "auto" or not diam_text:
            diam = 0.0
        else:
            try:
                diam = float(diam_text)
            except ValueError:
                diam = 0.0
        
        mask_threshold = float(self._mask_threshold.text() or 0.0)
        flow_threshold = float(self._flow_threshold.text() or 0.4)
        
        self.runRequested.emit({
            "method": "omnipose",
            "channel_indices": [self._channel_combo.currentData()],
            "model_name": self._model_combo.currentText(),
            "model_path": self._model_combo.currentData(),
            "diameter": diam,
            "mask_threshold": mask_threshold,
            "flow_threshold": flow_threshold
        })
        
class CheckableComboBox(QComboBox):
    """A drop-down list whose items have checkboxes; the box shows the checked names.

    Clicking an item toggles it and leaves the list open, so several can be
    picked in one go.
    """
    checkedChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._bulk = False   # set while set_checked changes several items at once
        self.setModel(QStandardItemModel(self))
        self.setEditable(True)
        self.lineEdit().setReadOnly(True)
        self.lineEdit().installEventFilter(self)
        self.view().viewport().installEventFilter(self)
        self.model().itemChanged.connect(self._on_item_changed)
        # QComboBox writes the current item's name into the box; show the checked ones.
        self.currentIndexChanged.connect(lambda *_: self._update_text())

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.MouseButtonRelease:
            if obj is self.lineEdit():
                self.showPopup()
                return True
            if obj is self.view().viewport():
                item = self.model().itemFromIndex(self.view().indexAt(event.position().toPoint()))
                if item is not None:
                    checked = item.checkState() == Qt.CheckState.Checked
                    item.setCheckState(Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked)
                return True
        return super().eventFilter(obj, event)

    def add_check_item(self, text: str, data, checked: bool = False) -> None:
        item = QStandardItem(text)
        item.setData(data, Qt.ItemDataRole.UserRole)
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self.model().appendRow(item)
        self._update_text()

    def _items(self):
        return [self.model().item(row) for row in range(self.model().rowCount())]

    def texts(self) -> list:
        return [item.text() for item in self._items()]

    def checked_texts(self) -> list:
        return [item.text() for item in self._items() if item.checkState() == Qt.CheckState.Checked]

    def checked_data(self) -> list:
        return [item.data(Qt.ItemDataRole.UserRole) for item in self._items()
                if item.checkState() == Qt.CheckState.Checked]

    def set_checked(self, texts) -> None:
        """Check exactly the items named in *texts*."""
        texts = set(texts)
        self._bulk = True
        try:
            for item in self._items():
                item.setCheckState(Qt.CheckState.Checked if item.text() in texts else Qt.CheckState.Unchecked)
        finally:
            self._bulk = False
        self._on_item_changed()

    def clear(self) -> None:
        super().clear()
        self._update_text()

    def _on_item_changed(self, *_):
        if self._bulk:
            return
        self._update_text()
        self.checkedChanged.emit()

    def _update_text(self):
        texts = self.checked_texts()
        self.lineEdit().setText(", ".join(texts) if texts else "None")
        self.lineEdit().setCursorPosition(0)
        self.setToolTip("\n".join(texts))


def _with_all_none(combo: CheckableComboBox, on_all, on_none) -> QWidget:
    """*combo* with All and None buttons beside it, as one form field.

    The buttons are the row's ``all_button`` and ``none_button``.
    """
    row = QWidget()
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    lay.addWidget(combo, 1)
    for text, width, slot in (("All", 34, on_all), ("None", 40, on_none)):
        btn = QPushButton(text)
        btn.setFixedWidth(width)
        btn.clicked.connect(slot)
        lay.addWidget(btn)
        setattr(row, f"{text.lower()}_button", btn)
    return row


class InstanSegTab(QWidget):
    """Sub-widget for InstanSeg segmentation parameters."""
    runRequested = Signal(dict)

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # Model Parameters
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)

        # Channel Selector: the checked channels go to the model together.
        self._channels_combo = CheckableComboBox()
        self._channels_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._channels_combo.setMinimumWidth(50)
        self._checked = []
        # All means every channel: the RGB scan is never combined with them.
        channels_row = _with_all_none(
            self._channels_combo,
            lambda: self._channels_combo.set_checked(
                [t for t in self._channels_combo.texts() if t != self.BRIGHTFIELD]),
            lambda: self._channels_combo.set_checked([]))
        self._all_btn = channels_row.all_button
        form.addRow("Channels:", channels_row)

        # Model Selector
        self._model_combo = QComboBox()
        self._model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._model_combo.setMinimumWidth(50)
        self._model_combo.setEditable(True)
        self._model_catalog = self._build_model_catalog()
        self._refresh_models()
        self._channels_combo.checkedChanged.connect(self._on_channels_checked)
        self._model_combo.currentTextChanged.connect(self._on_model_changed)
        self._model_combo.setToolTip(
            "InstanSeg models for single-channel nuclei, multi-channel "
            "fluorescence (nuclei and cells), or brightfield / H&E RGB. "
            "fluorescence_nuclei_and_cells takes any number of channels: "
            "check a nuclear and a membrane channel for cell outlines. "
            "The other models take one channel.")
        form.addRow("Model:", self._model_combo)

        # Pixel Size
        self._pixel_size = QLineEdit("1.0")
        self._pixel_size.setValidator(QDoubleValidator(0.001, 1000.0, 3))
        self._pixel_size.setFixedWidth(60)
        self._pixel_size.setToolTip("The resolution of the image in micrometers per pixel (\u03bcm/px). Used to scale the model's receptive field to the physical size of cells.")
        form.addRow("Pixel Size (\u03bcm):", self._pixel_size)

        self._fill_holes = QCheckBox("Fill holes")
        self._fill_holes.setChecked(False)
        self._fill_holes.setToolTip("Fill internal holes in detected cell masks.")
        form.addRow(self._fill_holes)

        self._keep_largest = QCheckBox("Keep largest component")
        self._keep_largest.setChecked(False)
        self._keep_largest.setToolTip("If a cell ID is fragmented, only keep the largest connected component.")
        form.addRow(self._keep_largest)
        
        layout.addLayout(form)

        # Run Button
        self._run_btn = QPushButton("Run InstanSeg")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)

        self._refresh_channels()
        self._channel_model.modelReset.connect(self._refresh_channels)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_channels())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_channels())

    BRIGHTFIELD = "Brightfield (RGB)"

    def _refresh_channels(self):
        current = self._channels_combo.checked_texts()
        combo = self._channels_combo
        combo.clear()
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if (not ch.is_mask and not ch.is_cell_mask
                    and not ch.is_type_mask and not getattr(ch, "is_region", False)):
                combo.add_check_item(ch.name, i)
        # A brightfield / H&E scan has no marker channels, so it is offered here
        # as index -1 rather than as a row in the channel list.
        if getattr(self._channel_model, "has_brightfield", False):
            combo.add_check_item(self.BRIGHTFIELD, -1)
        names = [combo.itemText(row) for row in range(combo.count())]
        keep = [name for name in current if name in names]
        # Start with the first channel, as a single-channel selector would.
        combo.set_checked(keep or names[:1])

    def _on_channels_checked(self):
        """The RGB scan is a whole image of its own, so it is never combined with channels."""
        checked = self._channels_combo.checked_texts()
        added = [name for name in checked if name not in self._checked]
        if self.BRIGHTFIELD in checked and len(checked) > 1:
            keep = [self.BRIGHTFIELD] if self.BRIGHTFIELD in added else [
                name for name in checked if name != self.BRIGHTFIELD]
            self._checked = keep
            self._channels_combo.set_checked(keep)
            return
        # A single-channel model takes the channel checked last.
        if self._single_channel() and len(checked) > 1:
            keep = added[-1:] or checked[:1]
            self._checked = keep
            self._channels_combo.set_checked(keep)
            return
        self._checked = checked
        self._refresh_models()

    #: The brightfield model takes an RGB image; the others take channels.
    RGB_MODELS = _models.RGB_MODELS["instanseg"]

    #: Models that take any number of channels; the other channel models take one.
    MULTICHANNEL_MODELS = _models.INSTANSEG_MULTICHANNEL

    def _single_channel(self) -> bool:
        model = self._model_combo.currentText()
        return model not in self.MULTICHANNEL_MODELS and model not in self.RGB_MODELS

    def _on_model_changed(self, *_):
        """A single-channel model keeps one checked channel: the one shown in the viewer."""
        single = self._single_channel()
        self._all_btn.setEnabled(not single)
        checked = [i for i in self._channels_combo.checked_data() if i is not None and i >= 0]
        if not single or len(checked) <= 1:
            return
        rows = [self._channels_combo.itemData(r) for r in range(self._channels_combo.count())]
        shown = [i for i in rows if i is not None and i >= 0 and self._channel_model.channel(i).visible]
        keep = next((i for i in checked if i in shown), None)
        if keep is None:
            keep = shown[0] if shown else checked[0]
        self._channels_combo.set_checked([self._channels_combo.itemText(rows.index(keep))])

    def _build_model_catalog(self):
        """Every model on offer (see core.models.catalog).

        InstanSeg fetches its zoo models itself (data None). single_channel_nuclei
        is in InstanSeg's releases but not the installed library's index, so Opal
        Studio fetches it; it and Opal Studio's own models are fetched on first use.
        """
        from opal_studio.core.models import catalog
        return catalog("instanseg")

    def _refresh_models(self):
        """Offer only the models that match the selected channels."""
        rgb = -1 in self._channels_combo.checked_data()
        current = self._model_combo.currentText()
        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        for text, data in self._model_catalog:
            if (text in self.RGB_MODELS) == rgb:
                self._model_combo.addItem(text, data)
        idx = self._model_combo.findText(current)
        if idx >= 0:
            self._model_combo.setCurrentIndex(idx)
        self._model_combo.blockSignals(False)
        # The list may have changed the model without a signal.
        self._on_model_changed()

    def _on_run(self):
        indices = self._channels_combo.checked_data()
        if not indices:
            QMessageBox.information(self, "InstanSeg", "Check at least one channel.")
            return
        self.runRequested.emit({
            "method": "instanseg",
            "channel_indices": indices,
            "model_name": self._model_combo.currentText(),
            "model_path": self._model_combo.currentData(),
            "pixel_size": float(self._pixel_size.text() or 1.0),
            "fill_holes": self._fill_holes.isChecked(),
            "keep_largest": self._keep_largest.isChecked(),
        })

class MesmerTab(QWidget):
    """Sub-widget for Mesmer (DeepCell) segmentation parameters."""
    runRequested = Signal(dict)

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)


        # ── Model / channel parameters ──────────────────────────────────────
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)

        # Nuclear Channel
        self._nuclear_combo = QComboBox()
        self._nuclear_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._nuclear_combo.setMinimumWidth(50)
        form.addRow("Nuclear Channel:", self._nuclear_combo)

        # Membrane Channel (hidden for local models)
        self._membrane_label = QLabel("Membrane Channel:")
        self._membrane_combo = QComboBox()
        self._membrane_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._membrane_combo.setMinimumWidth(50)
        form.addRow(self._membrane_label, self._membrane_combo)

        # Model Selector
        self._model_combo = QComboBox()
        self._model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._model_combo.setMinimumWidth(50)
        self._model_combo.addItem("Default (DeepCell)", None)
        self._model_combo.setToolTip("Select a local Mesmer model folder or use the default DeepCell cloud model.")
        self._model_combo.currentIndexChanged.connect(self._on_model_changed)
        self._scan_models()
        form.addRow("Model:", self._model_combo)

        # Compartment
        self._compartment_combo = QComboBox()
        self._compartment_combo.addItems(["nuclear", "whole-cell"])
        self._compartment_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._compartment_combo.setToolTip("Segment either only the nuclei or the whole-cell area (including cytoplasm).")
        form.addRow("Compartment:", self._compartment_combo)

        # API Key
        from opal_studio.core.segment import MESMER_DEFAULT_TOKEN
        self._api_key = QLineEdit(MESMER_DEFAULT_TOKEN)
        self._api_key.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        form.addRow("API Key:", self._api_key)

        # Pixel Size
        self._pixel_size = QLineEdit("1.0")
        self._pixel_size.setValidator(QDoubleValidator(0.001, 1000.0, 3))
        self._pixel_size.setFixedWidth(60)
        self._pixel_size.setToolTip("The resolution of the image in micrometers per pixel (\u03bcm/px). Crucial for accurate deep learning inference on varied datasets.")
        form.addRow("Pixel Size (\u03bcm):", self._pixel_size)

        # ── Watershed postprocessing parameters ─────────────────────────────
        self._ws_radius = QLineEdit("3")
        self._ws_radius.setValidator(QIntValidator(1, 100))
        self._ws_radius.setFixedWidth(70)
        self._ws_radius.setToolTip("Radius for local maxima detection. Smaller values detect finer peaks; larger values merge nearby nuclei.")
        form.addRow("Radius:", self._ws_radius)

        self._ws_maxima_thresh = QLineEdit("0.0004")
        self._ws_maxima_thresh.setValidator(QDoubleValidator(0.0, 1.0, 6))
        self._ws_maxima_thresh.setFixedWidth(70)
        self._ws_maxima_thresh.setToolTip("Minimum height of a peak in the inner-distance map to be counted as a seed. Lower = more seeds (may over-segment).")
        form.addRow("Maxima threshold:", self._ws_maxima_thresh)

        self._ws_maxima_smooth = QLineEdit("0")
        self._ws_maxima_smooth.setValidator(QDoubleValidator(0.0, 10.0, 2))
        self._ws_maxima_smooth.setFixedWidth(70)
        self._ws_maxima_smooth.setToolTip("Gaussian smoothing sigma applied to the inner-distance map before peak detection. 0 = no smoothing.")
        form.addRow("Maxima smooth:", self._ws_maxima_smooth)

        self._ws_interior_thresh = QLineEdit("0.1")
        self._ws_interior_thresh.setValidator(QDoubleValidator(0.0, 1.0, 4))
        self._ws_interior_thresh.setFixedWidth(70)
        self._ws_interior_thresh.setToolTip("Pixels with outer-distance below this threshold are treated as background. Higher = smaller/fewer cells.")
        form.addRow("Interior threshold:", self._ws_interior_thresh)

        self._ws_interior_smooth = QLineEdit("2")
        self._ws_interior_smooth.setValidator(QDoubleValidator(0.0, 10.0, 2))
        self._ws_interior_smooth.setFixedWidth(70)
        self._ws_interior_smooth.setToolTip("Gaussian smoothing sigma applied to the outer-distance map before thresholding. 0 = no smoothing.")
        form.addRow("Interior smooth:", self._ws_interior_smooth)

        self._ws_small_objects = QLineEdit("0")
        self._ws_small_objects.setValidator(QIntValidator(0, 100000))
        self._ws_small_objects.setFixedWidth(70)
        self._ws_small_objects.setToolTip("Objects smaller than this area (px\u00b2) are removed after watershed.")
        form.addRow("Min object size:", self._ws_small_objects)

        self._ws_fill_holes = QLineEdit("15")
        self._ws_fill_holes.setValidator(QIntValidator(0, 100000))
        self._ws_fill_holes.setFixedWidth(70)
        self._ws_fill_holes.setToolTip("Holes smaller than this area (px\u00b2) inside segmented regions are filled.")
        form.addRow("Fill holes (px\u00b2):", self._ws_fill_holes)

        self._ws_exclude_border = QComboBox()
        self._ws_exclude_border.addItems(["False", "True"])
        self._ws_exclude_border.setFixedWidth(70)
        self._ws_exclude_border.setToolTip("If True, objects touching the image border are removed.")
        form.addRow("Exclude border:", self._ws_exclude_border)

        layout.addLayout(form)

        # Run Button
        self._run_btn = QPushButton("Run Mesmer")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)


        self._refresh_channels()
        self._channel_model.modelReset.connect(self._refresh_channels)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_channels())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_channels())
        # Apply initial visibility
        self._on_model_changed(self._model_combo.currentIndex())


    def _scan_models(self):
        """Opal Studio's Mesmer models, fetched on first use, plus local ones."""
        from opal_studio.core.models import catalog
        for name, data in catalog("mesmer"):
            if data is not None and self._model_combo.findText(name) == -1:
                self._model_combo.addItem(name, data)

    def _on_model_changed(self, index):
        """Show/hide the membrane channel selector and update defaults."""
        model_path = self._model_combo.currentData()
        is_local = model_path is not None
        self._membrane_label.setVisible(not is_local)
        self._membrane_combo.setVisible(not is_local)
        
        # Reset to appropriate defaults based on model type
        if is_local:
            self._ws_radius.setText("2")
            self._ws_maxima_thresh.setText("0.1")
            self._ws_maxima_smooth.setText("0")
            self._ws_interior_thresh.setText("0.15")
            self._ws_interior_smooth.setText("1")
            self._ws_small_objects.setText("15")
            self._ws_fill_holes.setText("15")
            self._ws_exclude_border.setCurrentText("False")
        else:
            self._ws_radius.setText("2")
            self._ws_maxima_thresh.setText("0.1")
            self._ws_maxima_smooth.setText("0")
            self._ws_interior_thresh.setText("0.2")
            self._ws_interior_smooth.setText("2")
            self._ws_small_objects.setText("15")
            self._ws_fill_holes.setText("15")
            self._ws_exclude_border.setCurrentText("False")

    def _refresh_channels(self):
        n_current = self._nuclear_combo.currentText()
        m_current = self._membrane_combo.currentText()
        self._nuclear_combo.clear()
        self._membrane_combo.clear()
        self._membrane_combo.addItem("None", -1)
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if (not ch.is_mask and not ch.is_cell_mask
                    and not ch.is_type_mask and not getattr(ch, "is_region", False)):
                self._nuclear_combo.addItem(ch.name, i)
                self._membrane_combo.addItem(ch.name, i)
        
        ni = self._nuclear_combo.findText(n_current)
        if ni >= 0: self._nuclear_combo.setCurrentIndex(ni)
        mi = self._membrane_combo.findText(m_current)
        if mi >= 0: self._membrane_combo.setCurrentIndex(mi)

    def _on_run(self):
        if self._nuclear_combo.currentIndex() < 0: return
        
        model_path = self._model_combo.currentData()
        # For local models the membrane is always zero-filled (nucleus-only)
        indices = [self._nuclear_combo.currentData()]
        if model_path is None and self._membrane_combo.currentData() != -1:
            indices.append(self._membrane_combo.currentData())

        params = {
            "method": "mesmer",
            "channel_indices": indices,
            "model_path": model_path,
            "api_key": self._api_key.text(),
            "pixel_size": float(self._pixel_size.text() or 1.0),
            "compartment": self._compartment_combo.currentText(),
            "watershed_kwargs": {
                "radius": int(self._ws_radius.text() or 3),
                "maxima_threshold": float(self._ws_maxima_thresh.text() or 0.0004),
                "maxima_smooth": float(self._ws_maxima_smooth.text() or 0),
                "interior_threshold": float(self._ws_interior_thresh.text() or 0.1),
                "interior_smooth": float(self._ws_interior_smooth.text() or 2),
                "small_objects_threshold": int(self._ws_small_objects.text() or 0),
                "fill_holes_threshold": int(self._ws_fill_holes.text() or 15),
                "exclude_border": self._ws_exclude_border.currentText() == "True",
            },
        }

        self.runRequested.emit(params)

class MaskRCNNTab(QWidget):
    """Sub-widget for Mask R-CNN segmentation, with nucleAIzer's pretrained weights."""
    runRequested = Signal(dict)

    BRIGHTFIELD = "Brightfield (RGB)"
    #: Models trained on brightfield RGB scans only.
    RGB_MODELS = _models.RGB_MODELS["maskrcnn"]
    #: Models trained on fluorescence only.
    CHANNEL_MODELS = _models.CHANNEL_ONLY_MODELS["maskrcnn"]
    #: The cytoplasm model takes a cytoplasm channel and, optionally, a nuclear one.
    CYTOPLASM = "Fluorescent cytoplasm"
    #: Typical object diameter in micrometres: a nucleus, or a whole cell.
    NUCLEUS_UM, CELL_UM = 7.0, 40.0

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)

        self._channel_combo = QComboBox()
        self._channel_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._channel_combo.setMinimumWidth(50)
        self._channel_combo.setToolTip(
            "The image to segment: one channel (nuclei, or cytoplasm for the cytoplasm "
            "model), or the brightfield RGB scan.")
        form.addRow("Channel:", self._channel_combo)

        # Nuclear channel — only for the cytoplasm model, which was trained on
        # composites with the nuclei in blue.
        self._nuclear_label = QLabel("Nuclear channel:")
        self._nuclear_combo = QComboBox()
        self._nuclear_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._nuclear_combo.setMinimumWidth(50)
        self._nuclear_combo.setToolTip(
            "Optional nuclear stain for the cytoplasm model, which was trained on "
            "images with cytoplasm in red/green and nuclei in blue.")
        form.addRow(self._nuclear_label, self._nuclear_combo)

        self._model_combo = QComboBox()
        self._model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._model_combo.setMinimumWidth(50)
        self._model_combo.setToolTip(
            "nucleAIzer's pretrained Mask R-CNN models (CC BY 4.0), downloaded on first use.\n"
            "General nucleus: fluorescent nuclei, or nuclei in brightfield tissue.\n"
            "Tissue nucleus H&E / IHC: nuclei in H&E or IHC brightfield scans.\n"
            "Fluorescent cytoplasm: whole cells from a cytoplasm stain (actin, tubulin),\n"
            "with an optional nuclear channel.")
        self._model_catalog = self._build_model_catalog()
        form.addRow("Model:", self._model_combo)

        self._pixel_size = QLineEdit("1.0")
        self._pixel_size.setValidator(QDoubleValidator(0.001, 1000.0, 3))
        self._pixel_size.setFixedWidth(60)
        self._pixel_size.setToolTip(
            "The resolution of the image in micrometres per pixel (μm/px). With the "
            "diameter it sets how far the image is magnified for the network.")
        form.addRow("Pixel Size (μm):", self._pixel_size)

        self._diameter = QLineEdit(str(self.NUCLEUS_UM))
        self._diameter.setValidator(QDoubleValidator(0.1, 10000.0, 2))
        self._diameter.setFixedWidth(60)
        self._diameter.setToolTip(
            "Typical diameter of the objects, in micrometres: about 7 for nuclei, "
            "30-50 for whole cells. The models were trained at one object size, so the "
            "image is rescaled to bring objects of this diameter to that size.")
        form.addRow("Diameter (μm):", self._diameter)

        self._smoothing = QLineEdit("1.0")
        self._smoothing.setValidator(QDoubleValidator(0.0, 20.0, 2))
        self._smoothing.setFixedWidth(60)
        self._smoothing.setToolTip(
            "Gaussian smoothing (sigma, in pixels) applied to a channel before "
            "segmenting. Noisy low-resolution channels such as IMC need about 1; "
            "0 turns it off. The brightfield RGB scan is never smoothed.")
        form.addRow("Smoothing σ (px):", self._smoothing)

        self._confidence = QLineEdit("0.5")
        self._confidence.setValidator(QDoubleValidator(0.5, 0.99, 2))
        self._confidence.setFixedWidth(60)
        self._confidence.setToolTip(
            "Minimum detection score [0.5, 0.99]. Higher keeps fewer, surer objects. "
            "Below 0.5 has no effect: an object is only detected when the network "
            "scores it above background.")
        form.addRow("Min. confidence:", self._confidence)

        self._nms_thresh = QLineEdit("0.35")
        self._nms_thresh.setValidator(QDoubleValidator(0.01, 1.0, 2))
        self._nms_thresh.setFixedWidth(60)
        self._nms_thresh.setToolTip(
            "Non-maximum suppression threshold: how much two detected boxes may "
            "overlap before the weaker is dropped. Higher keeps more touching objects.")
        form.addRow("nms_thresh:", self._nms_thresh)

        self._fill_holes = QCheckBox("Fill holes")
        self._fill_holes.setToolTip("Fill internal holes in detected masks.")
        form.addRow(self._fill_holes)

        self._keep_largest = QCheckBox("Keep largest component")
        self._keep_largest.setToolTip(
            "If an object is split into pieces, keep only its largest connected component.")
        form.addRow(self._keep_largest)

        layout.addLayout(form)

        self._run_btn = QPushButton("Run Mask R-CNN")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)

        self._rgb_input = None          # last input kind, to reset the smoothing default
        self._kind = None               # last model kind, to reset the diameter default
        self._channel_combo.currentIndexChanged.connect(self._on_channel_changed)
        self._model_combo.currentIndexChanged.connect(self._on_model_changed)
        self._refresh_channels()
        self._on_channel_changed()
        self._channel_model.modelReset.connect(self._refresh_channels)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_channels())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_channels())

    def _build_model_catalog(self):
        """nucleAIzer's models, fetched on first use, plus any local ones."""
        from opal_studio.core.models import catalog
        return catalog("maskrcnn")

    def _refresh_channels(self):
        current = self._channel_combo.currentText()
        nuclear = self._nuclear_combo.currentText()
        self._channel_combo.blockSignals(True)
        self._channel_combo.clear()
        self._nuclear_combo.clear()
        self._nuclear_combo.addItem("None", -1)
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if (not ch.is_mask and not ch.is_cell_mask
                    and not ch.is_type_mask and not getattr(ch, "is_region", False)):
                self._channel_combo.addItem(ch.name, i)
                self._nuclear_combo.addItem(ch.name, i)
        # A brightfield / H&E scan has no marker channels, so it is offered here
        # as index -1 rather than as a row in the channel list.
        if getattr(self._channel_model, "has_brightfield", False):
            self._channel_combo.addItem(self.BRIGHTFIELD, -1)
        idx = self._channel_combo.findText(current)
        if idx >= 0:
            self._channel_combo.setCurrentIndex(idx)
        idx = self._nuclear_combo.findText(nuclear)
        if idx >= 0:
            self._nuclear_combo.setCurrentIndex(idx)
        self._channel_combo.blockSignals(False)
        self._on_channel_changed()

    def _on_channel_changed(self, *_):
        """Offer only the models that suit the input, and its smoothing default."""
        rgb = self._channel_combo.currentData() == -1
        current = self._model_combo.currentText()
        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        for text, data in self._model_catalog:
            if text in (self.CHANNEL_MODELS if rgb else self.RGB_MODELS):
                continue
            self._model_combo.addItem(text, data)
        idx = self._model_combo.findText(current)
        if idx >= 0:
            self._model_combo.setCurrentIndex(idx)
        self._model_combo.blockSignals(False)
        if rgb != self._rgb_input:
            self._rgb_input = rgb
            self._smoothing.setText("0" if rgb else "1.0")
        self._on_model_changed()

    def _on_model_changed(self, *_):
        cytoplasm = self._model_combo.currentText() == self.CYTOPLASM
        self._nuclear_label.setVisible(cytoplasm)
        self._nuclear_combo.setVisible(cytoplasm)
        # Changing between nuclei and whole cells resets the diameter to suit.
        kind = "cell" if cytoplasm else "nucleus"
        if kind != self._kind:
            if self._kind is not None:
                self._diameter.setText(str(self.CELL_UM if cytoplasm else self.NUCLEUS_UM))
            self._kind = kind

    def _on_run(self):
        if self._channel_combo.currentIndex() < 0 or self._model_combo.currentIndex() < 0:
            return
        indices = [self._channel_combo.currentData()]
        if (self._model_combo.currentText() == self.CYTOPLASM
                and self._nuclear_combo.currentData() not in (None, -1)):
            indices.append(self._nuclear_combo.currentData())
        self.runRequested.emit({
            "method": "maskrcnn",
            "channel_indices": indices,
            "model_name": self._model_combo.currentText(),
            "model_path": self._model_combo.currentData(),
            "pixel_size": float(self._pixel_size.text() or 1.0),
            "diameter": float(self._diameter.text() or self.NUCLEUS_UM),
            "smoothing": float(self._smoothing.text() or 0.0),
            "confidence": float(self._confidence.text() or 0.5),
            "nms_threshold": float(self._nms_thresh.text() or 0.35),
            "fill_holes": self._fill_holes.isChecked(),
            "keep_largest": self._keep_largest.isChecked(),
        })

class HoverFastTab(QWidget):
    """Sub-widget for HoverFast nucleus segmentation of brightfield (H&E / IHC) scans."""
    runRequested = Signal(dict)

    BRIGHTFIELD = "Brightfield (RGB)"
    STAINS = (("H&E", "he"), ("IHC (DAB): hematoxylin", "ihc_dab"))

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)

        self._channel_combo = QComboBox()
        self._channel_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._channel_combo.setMinimumWidth(50)
        self._channel_combo.setToolTip("HoverFast segments the brightfield RGB scan.")
        form.addRow("Channel:", self._channel_combo)

        self._model_combo = QComboBox()
        self._model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._model_combo.setMinimumWidth(50)
        self._model_combo.setToolTip(
            "HoverFast's cross-tissue model (BSD-3-Clause), trained on H&E scans of\n"
            "several tissues at 40x; downloaded on first use.")
        from opal_studio.core.models import catalog
        for text, data in catalog("hoverfast"):
            self._model_combo.addItem(text, data)
        form.addRow("Model:", self._model_combo)

        self._stain_combo = QComboBox()
        for text, value in self.STAINS:
            self._stain_combo.addItem(text, value)
        self._stain_combo.setToolTip(
            "H&E: the scan as it is. IHC (DAB): the hematoxylin is separated out and\n"
            "segmented on its own, as HoverFast does for IHC.")
        form.addRow("Stain:", self._stain_combo)

        self._pixel_size = QLineEdit("0.25")
        self._pixel_size.setValidator(QDoubleValidator(0.001, 1000.0, 4))
        self._pixel_size.setFixedWidth(60)
        self._pixel_size.setToolTip(
            "The resolution of the scan in micrometres per pixel (μm/px). HoverFast works\n"
            "at 40x (about 0.25 μm/px); other scans are rescaled to it.")
        form.addRow("Pixel Size (μm):", self._pixel_size)

        self._min_area = QLineEdit("5")
        self._min_area.setValidator(QDoubleValidator(0.0, 10000.0, 2))
        self._min_area.setFixedWidth(60)
        self._min_area.setToolTip("Nuclei smaller than this area (μm²) are dropped.")
        form.addRow("Min. area (μm²):", self._min_area)

        self._fill_holes = QCheckBox("Fill holes")
        self._fill_holes.setToolTip("Fill internal holes in detected masks.")
        form.addRow(self._fill_holes)

        self._keep_largest = QCheckBox("Keep largest component")
        self._keep_largest.setToolTip(
            "If an object is split into pieces, keep only its largest connected component.")
        form.addRow(self._keep_largest)

        layout.addLayout(form)

        self._run_btn = QPushButton("Run HoverFast")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)

        self._refresh_channels()
        self._channel_model.modelReset.connect(self._refresh_channels)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_channels())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_channels())

    def _refresh_channels(self):
        # Only the brightfield scan: HoverFast was trained on RGB alone.
        self._channel_combo.clear()
        if getattr(self._channel_model, "has_brightfield", False):
            self._channel_combo.addItem(self.BRIGHTFIELD, -1)
        self._run_btn.setEnabled(self._channel_combo.count() > 0)

    def _on_run(self):
        if self._channel_combo.currentIndex() < 0 or self._model_combo.currentIndex() < 0:
            return
        self.runRequested.emit({
            "method": "hoverfast",
            "channel_indices": [-1],
            "model_name": self._model_combo.currentText(),
            "model_path": self._model_combo.currentData(),
            "pixel_size": float(self._pixel_size.text() or 0.25),
            "stain": self._stain_combo.currentData(),
            "min_area": float(self._min_area.text() or 0.0),
            "fill_holes": self._fill_holes.isChecked(),
            "keep_largest": self._keep_largest.isChecked(),
        })

class WatershedTab(QWidget):
    """Sub-widget for Watershed segmentation parameters."""
    runRequested = Signal(dict)

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        # Model Parameters
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)

        # Channel Selector
        self._channel_combo = QComboBox()
        self._channel_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._channel_combo.setMinimumWidth(50)
        form.addRow("Channel:", self._channel_combo)

        # Labeller mode
        self._labeller_combo = QComboBox()
        self._labeller_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._labeller_combo.setMinimumWidth(50)
        self._labeller_combo.addItems(["voronoi", "gauss"])
        self._labeller_combo.setToolTip("The core logic for seeding: 'voronoi' uses local maxima; 'gauss' uses global Otsu thresholding.")
        self._labeller_combo.currentTextChanged.connect(self._on_labeller_changed)
        form.addRow("Labeller:", self._labeller_combo)

        # Spot sigma (only for voronoi)
        self._spot_sigma = QLineEdit("2")
        self._spot_sigma.setValidator(QDoubleValidator(0.1, 100.0, 2))
        self._spot_sigma.setFixedWidth(80)
        self._spot_sigma.setToolTip("Smoothing factor for seed detection. Higher values merge nearby seeds, reducing over-segmentation. Range [0.1, 100.0].")
        self._spot_sigma_label = QLabel("Spot Sigma:")
        form.addRow(self._spot_sigma_label, self._spot_sigma)

        # Outline sigma
        self._outline_sigma = QLineEdit("2")
        self._outline_sigma.setValidator(QDoubleValidator(0.1, 100.0, 2))
        self._outline_sigma.setFixedWidth(80)
        self._outline_sigma.setToolTip("Smoothing factor for boundary detection. Higher values create smoother, more generalized cell shapes. Range [0.1, 100.0].")
        form.addRow("Outline:", self._outline_sigma)

        # Threshold
        self._threshold = QLineEdit("1")
        self._threshold.setValidator(QDoubleValidator(0.01, 100.0, 2))
        self._threshold.setFixedWidth(80)
        self._threshold.setToolTip(
            "Sensitivity of detection. Range [0.01, 100.0].\n"
            "Voronoi: offset from local threshold (>1 = stricter, <1 = more permissive).\n"
            "Gauss: multiplier on Otsu threshold (>1 = stricter, <1 = more permissive)."
        )
        form.addRow("Threshold:", self._threshold)

        self._min_mean_intensity = QLineEdit("0.2")
        self._min_mean_intensity.setValidator(QDoubleValidator(-1000000.0, 1000000.0, 4))
        self._min_mean_intensity.setFixedWidth(80)
        self._min_mean_intensity.setToolTip("Filters out detected objects whose average pixel intensity is below this value. Useful for removing background noise or dim artifacts.")
        form.addRow("Intensity Threshold:", self._min_mean_intensity)

        layout.addLayout(form)

        # Run Button
        self._run_btn = QPushButton("Run Watershed")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)

        self._refresh_channels()
        self._channel_model.modelReset.connect(self._refresh_channels)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_channels())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_channels())

    def _on_labeller_changed(self, text):
        is_voronoi = (text == "voronoi")
        self._spot_sigma.setVisible(is_voronoi)
        self._spot_sigma_label.setVisible(is_voronoi)

    def _refresh_channels(self):
        current = self._channel_combo.currentText()
        self._channel_combo.clear()
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if (not ch.is_mask and not ch.is_cell_mask
                    and not ch.is_type_mask and not getattr(ch, "is_region", False)):
                self._channel_combo.addItem(ch.name, i)
        idx = self._channel_combo.findText(current)
        if idx >= 0: self._channel_combo.setCurrentIndex(idx)

    def _on_run(self):
        if self._channel_combo.currentIndex() < 0: return
        self.runRequested.emit({
            "method": "watershed",
            "channel_indices": [self._channel_combo.currentData()],
            "labeller": self._labeller_combo.currentText(),
            "spot_sigma": float(self._spot_sigma.text() or 2),
            "outline_sigma": float(self._outline_sigma.text() or 2),
            "threshold": float(self._threshold.text() or 1),
            "min_mean_intensity": float(self._min_mean_intensity.text() or 0),
        })


class MaskFilterSizeTab(QWidget):
    """Sub-widget for filtering mask regions by size."""
    runRequested = Signal(dict)

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        # Parameters
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)

        self._mask_combo = QComboBox()
        self._mask_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._mask_combo.setMinimumWidth(50)
        form.addRow("Mask:", self._mask_combo)
        
        self._min_size = QLineEdit("10")
        self._min_size.setValidator(QIntValidator(0, 1000000))
        self._min_size.setFixedWidth(60)
        form.addRow("Min size:", self._min_size)

        self._max_size = QLineEdit("1000")
        self._max_size.setValidator(QIntValidator(0, 1000000))
        self._max_size.setFixedWidth(60)
        form.addRow("Max size:", self._max_size)

        layout.addLayout(form)

        # Run Button
        self._run_btn = QPushButton("Filter Sizes")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)
        
        self._refresh_masks()
        self._channel_model.modelReset.connect(self._refresh_masks)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_masks())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_masks())

    def _refresh_masks(self):
        current = self._mask_combo.currentText()
        self._mask_combo.clear()
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_mask:
                self._mask_combo.addItem(ch.name, i)
        idx = self._mask_combo.findText(current)
        if idx >= 0: self._mask_combo.setCurrentIndex(idx)

    def _on_run(self):
        if self._mask_combo.currentIndex() < 0: return
        self.runRequested.emit({
            "mask_index": self._mask_combo.currentData(),
            "min_size": int(self._min_size.text() or 10),
            "max_size": int(self._max_size.text() or 1000),
            "tool": "filter_size"
        })

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        self._run_btn.setEnabled(enabled)


class MaskExpansionTab(QWidget):
    """Sub-widget for mask expansion parameters."""
    runRequested = Signal(dict)

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        # Parameters
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)

        self._mask_combo = QComboBox()
        self._mask_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._mask_combo.setMinimumWidth(50)
        form.addRow("Mask:", self._mask_combo)

        self._pixels = QLineEdit("6")
        self._pixels.setValidator(QIntValidator(1, 100))
        self._pixels.setFixedWidth(60)
        form.addRow("Expand:", self._pixels)

        # Method selector
        self._method_combo = QComboBox()
        self._method_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._method_combo.setMinimumWidth(50)
        self._method_combo.addItem("Binary Mask", "binary_mask")
        self._method_combo.addItem("Label Map", "label_map")
        self._method_combo.setToolTip(
            "Binary Mask: expands each cell using watershed, creating separation lines between touching cells.\n"
            "Label Map: expands each cell with its integer label value, no watershed lines."
        )
        form.addRow("Method:", self._method_combo)

        layout.addLayout(form)

        # Run Button
        self._run_btn = QPushButton("Run Expansion")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)
        self._refresh_masks()
        self._channel_model.modelReset.connect(self._refresh_masks)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_masks())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_masks())

    def _refresh_masks(self):
        current = self._mask_combo.currentText()
        self._mask_combo.clear()
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_mask:
                self._mask_combo.addItem(ch.name, i)
        idx = self._mask_combo.findText(current)
        if idx >= 0: self._mask_combo.setCurrentIndex(idx)

    def _on_run(self):
        if self._mask_combo.currentIndex() < 0: return
        method = self._method_combo.currentData()
        tool = "expansion_watershed" if method == "binary_mask" else "expansion_labelmap"
        self.runRequested.emit({
            "mask_index": self._mask_combo.currentData(),
            "expansion_pixels": int(self._pixels.text() or 6),
            "tool": tool
        })

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        self._run_btn.setEnabled(enabled)

class CellSamplerTab(QWidget):
    """Sub-widget for sampling and merging multiple masks."""
    runRequested = Signal(dict)

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        # Parameters
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)

        # Mask Selector (List Widget for multiple selections)
        self._mask_list = QListWidget()
        self._mask_list.setFixedHeight(80)
        self._mask_list.setMinimumWidth(0)
        form.addRow("Masks:", self._mask_list)
        
        # Strategy Selector
        self._strategy_combo = QComboBox()
        self._strategy_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._strategy_combo.setMinimumWidth(50)
        self._strategy_combo.addItem("Simple merge", "simple")
        self._strategy_combo.addItem("Largest cell count", "pop")
        self._strategy_combo.addItem("Highest Jaccard", "j1")
        self._strategy_combo.addItem("Min area variance", "cstd")
        form.addRow("Strategy:", self._strategy_combo)

        # Window Size Parameter
        self._nsize_edit = QLineEdit("40")
        self._nsize_edit.setValidator(QIntValidator(1, 10000))
        self._nsize_edit.setFixedWidth(80)
        self._nsize_edit.setToolTip("Local window size (in pixels) for comparing masks. Default is 40.")
        form.addRow("Window Size (px):", self._nsize_edit)

        layout.addLayout(form)

        # Run Button
        self._run_btn = QPushButton("Run Merge")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)
        
        self._refresh_masks()
        self._channel_model.modelReset.connect(self._refresh_masks)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_masks())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_masks())

    def _refresh_masks(self):
        # Save selection
        checked_texts = []
        for i in range(self._mask_list.count()):
            item = self._mask_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                checked_texts.append(item.text())
        self._mask_list.clear()
        
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_mask:
                item = QListWidgetItem(ch.name)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if ch.name in checked_texts else Qt.CheckState.Unchecked)
                item.setData(Qt.ItemDataRole.UserRole, i)
                self._mask_list.addItem(item)

    def _on_run(self):
        selected_indices = []
        for i in range(self._mask_list.count()):
            item = self._mask_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                selected_indices.append(item.data(Qt.ItemDataRole.UserRole))
                
        if len(selected_indices) < 2:
            return  # Need at least two to merge
            
        self.runRequested.emit({
            "mask_indices": selected_indices,
            "merit": self._strategy_combo.currentData(),
            "nsize": int(self._nsize_edit.text() or 40),
            "tool": "cell_sampler"
        })

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        self._run_btn.setEnabled(enabled)


class AreaSelector(QWidget):
    """Full · Visible · Region · Regions: the part of the image an operation covers.

    ``area_params`` gives the run's ``region_mode`` (see opal_studio.cell_area),
    with ``region_channel_index`` for the selected region, after checking that the
    chosen area can be used.
    """

    MODES = (("full", "Full"), ("visible", "Visible"),
             ("selected_region", "Region"), ("regions", "Regions"))

    def __init__(self, channel_model, tooltips: dict, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._group = QButtonGroup(self)
        self.buttons: dict[str, QRadioButton] = {}
        for mode, text in self.MODES:
            rb = QRadioButton(text)
            rb.setToolTip(tooltips.get(mode, ""))
            self._group.addButton(rb)
            lay.addWidget(rb)
            self.buttons[mode] = rb
        lay.addStretch()
        self.buttons["full"].setChecked(True)

    def mode(self) -> str:
        return next(m for m, rb in self.buttons.items() if rb.isChecked())

    def reset(self):
        self.buttons["full"].setChecked(True)

    def area_params(self, action: str):
        """{"region_mode", ["region_channel_index"]}, or None after warning the user."""
        mode = self.mode()
        params = {"region_mode": mode}
        if mode == "selected_region":
            for i, ch in enumerate(self._channel_model._channels):
                if ch.selected and getattr(ch, "is_region", False):
                    params["region_channel_index"] = i
                    break
            else:
                QMessageBox.warning(
                    self, "No region selected",
                    f"Please select a region channel (drawn polygon) before running {action} in 'Region' mode.")
                return None
        elif mode == "regions":
            if not any(getattr(ch, "is_region", False) and ch.contour_data
                       for ch in self._channel_model._channels):
                QMessageBox.warning(
                    self, "No regions",
                    f"Draw or import at least one region before running {action} in 'Regions' mode.")
                return None
        return params


class ThresholdPositivityTab(QWidget):
    """
    Threshold-based cell positivity tab.

    Workflow
    --------
    1. User picks a cell-mask and clicks "Get Thresholds".
       → Background thread computes per-cell mean intensity for every
         image channel using scipy.ndimage.mean (one vectorised call per
         channel, fast for 10 k cells).
    2. For each channel the Otsu threshold over the per-cell means is
       calculated and stored.  A channel dropdown + scrollbar let the
       user inspect and adjust any channel's threshold interactively.
    3. On every scrollbar move the positivity map is rebuilt with a
       single numpy LUT lookup (O(H×W), no Python cell loop) and the
       existing channel's mask_data is updated in-place, triggering a
       canvas repaint without creating a new channel object.
    """

    runThresholdComputeRequested = Signal(dict)   # {mask_index}
    applyThresholdRequested      = Signal(dict)   # {ch_index, threshold, mask_index, ch_name, ch_color}

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model

        # State shared with MainWindow after compute
        # keyed by image-channel model index → np.ndarray of per-cell means
        # index 0 = background (always 0)
        self._cell_means: dict[int, np.ndarray] = {}
        self._labels: np.ndarray | None = None          # the label map used for compute
        self._cell_ids: np.ndarray | None = None        # label IDs of the real cells
        self._mask_model_index: int = -1                # which mask channel was used
        self._thresholds: dict[int, float] = {}  # ch_model_idx → threshold for the last-run method
        self._generated_ch_indices: dict[int, int] = {} # ch_model_idx → result channel model idx

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(6)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)

        # Mask picker
        self._mask_combo = QComboBox()
        self._mask_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._mask_combo.setMinimumWidth(50)
        form.addRow("Mask:", self._mask_combo)

        # Method picker (always visible — chosen before running)
        self._method_combo = QComboBox()
        self._method_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for label, key in [
            ("Otsu",     "otsu"),
            ("Triangle", "triangle"),
            ("Li",       "li"),
            ("Yen",      "yen"),
            ("IsoData",  "isodata"),
        ]:
            self._method_combo.addItem(label, key)
        form.addRow("Method:", self._method_combo)
        layout.addLayout(form)

        self._get_btn = QPushButton("Get Thresholds")
        self._get_btn.clicked.connect(self._on_get)
        layout.addWidget(self._get_btn)

        # ---- interactive threshold controls (hidden until compute done) ----
        self._controls = QWidget()
        ctrl_lay = QVBoxLayout(self._controls)
        ctrl_lay.setContentsMargins(0, 6, 0, 0)
        ctrl_lay.setSpacing(6)

        # Threshold value input
        thresh_row = QHBoxLayout()
        thresh_row.addWidget(QLabel("Selected marker threshold:"))
        self._thresh_input = QLineEdit()
        self._thresh_input.setFixedWidth(80)
        self._thresh_input.setValidator(QDoubleValidator())
        self._thresh_input.editingFinished.connect(self._on_input_changed)
        thresh_row.addWidget(self._thresh_input)
        thresh_row.addStretch()
        self._pos_count_label = QLabel("")
        thresh_row.addWidget(self._pos_count_label)
        ctrl_lay.addLayout(thresh_row)

        # Scrollbar for threshold
        from PySide6.QtWidgets import QScrollBar
        self._slider = QScrollBar(Qt.Orientation.Horizontal)
        self._slider.setMinimum(0)
        self._slider.setMaximum(1000)   # mapped to [min_mean, max_mean]
        self._slider.setPageStep(10)
        self._slider.valueChanged.connect(self._on_slider_changed)
        ctrl_lay.addWidget(self._slider)

        layout.addWidget(self._controls)
        self._controls.setVisible(False)
        layout.addStretch()

        self._refresh_masks()
        self._channel_model.modelReset.connect(self._refresh_masks)
        self._channel_model.modelReset.connect(self._clear_computed)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_masks())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_masks())
        self._channel_model.rowsRemoved.connect(self._on_rows_removed)
        self._channel_model.dataChanged.connect(self._on_model_data_changed)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _clear_computed(self):
        """Drop the computed means. They refer to channels by model row, and the
        rows no longer exist once the model is reset (e.g. a project or image
        was loaded), so a later slider move would address the wrong channel."""
        self._cell_means = {}
        self._labels = None
        self._cell_ids = None
        self._mask_model_index = -1
        self._thresholds = {}
        self._generated_ch_indices = {}
        self._controls.setVisible(False)

    def _on_rows_removed(self, _parent, first: int, last: int):
        """Keep the stored model rows pointing at the same channels after rows
        are removed (a channel deleted, old type masks cleared by clustering)."""
        if self._labels is None:
            return
        n = last - first + 1

        def shift(row: int):
            if first <= row <= last:
                return None
            return row - n if row > last else row

        mask_row = shift(self._mask_model_index)
        if mask_row is None:          # the mask the means came from is gone
            self._clear_computed()
            return
        self._mask_model_index = mask_row
        self._cell_means = {shift(k): v for k, v in self._cell_means.items()
                            if shift(k) is not None}
        self._thresholds = {shift(k): v for k, v in self._thresholds.items()
                            if shift(k) is not None}
        self._generated_ch_indices = {
            shift(k): shift(v) for k, v in self._generated_ch_indices.items()
            if shift(k) is not None and shift(v) is not None}

    def _refresh_masks(self):
        current = self._mask_combo.currentText()
        self._mask_combo.clear()
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_mask:
                self._mask_combo.addItem(ch.name, i)
        idx = self._mask_combo.findText(current)
        if idx >= 0:
            self._mask_combo.setCurrentIndex(idx)

    def _on_get(self):
        if self._mask_combo.currentIndex() < 0:
            return
        self._get_btn.setEnabled(False)
        self._controls.setVisible(False)
        mask_idx = self._mask_combo.currentData()
        method = self._method_combo.currentData()
        self.runThresholdComputeRequested.emit({"mask_index": mask_idx, "method": method})

    def receive_means(self, labels, cell_means: dict, thresholds: dict,
                      mask_model_index: int, cell_ids=None, inactive=()):
        """
        Called from MainWindow (main thread via signal) when per-cell
        means are ready.

        Parameters
        ----------
        labels            : (H,W) int32 label map
        cell_means        : {ch_model_idx: np.ndarray[max_label+1]}  (index 0 = bg)
        thresholds        : {ch_model_idx: float}  — one threshold per channel
        mask_model_index  : which mask channel was used
        cell_ids          : label IDs of the real cells. Kept so thresholding can
                            classify every cell — including cells whose mean is 0
                            in a given channel, which must still be marked negative.
        inactive          : ch_model_idx of the inactive channels. They have no means
                            or threshold, so the slider leaves them alone; each gets
                            a layer in which every cell is negative.
        """
        self._labels = labels
        self._cell_means = cell_means
        self._cell_ids = cell_ids
        self._thresholds = thresholds
        self._mask_model_index = mask_model_index
        self._generated_ch_indices = {}

        # Apply computed thresholds for ALL channels immediately
        for ch_idx in sorted({*self._thresholds, *inactive}):
            ch = self._channel_model.channel(ch_idx)
            self.applyThresholdRequested.emit({
                "ch_model_index":   ch_idx,
                "threshold":        self._thresholds.get(ch_idx),
                "inactive":         ch_idx in inactive,
                "mask_index":       self._mask_model_index,
                "ch_name":          ch.name,
                "ch_color":         ch.color,
                "target_ch_index":  -1,
            })

        self._controls.setVisible(True)
        self._get_btn.setEnabled(True)
        self._sync_slider()  # Sync slider to currently selected marker

    def _get_active_ch_idx(self) -> int | None:
        """Return the cell_means key for the currently selected positivity mask."""
        sel = self._channel_model.selected_channel()
        if sel is None or not sel.is_cell_mask:
            return None
        marker = sel.source_marker or sel.name
        for ch_idx in self._cell_means:
            if self._channel_model.channel(ch_idx).name == marker:
                return ch_idx
        return None

    def _area_means(self, means: np.ndarray) -> np.ndarray:
        """The means of the cells the thresholds were computed for (the chosen area)."""
        if self._cell_ids is None:
            return means[1:]                      # means[0] = background
        ids = np.asarray(self._cell_ids)
        return means[ids[ids < len(means)]]

    def _on_model_data_changed(self, top_left, bottom_right, roles):
        """Sync slider when the selected channel changes in the Positivity tab."""
        from opal_studio.channel_model import ChannelListModel
        if ChannelListModel.SelectedRole in roles:
            self._sync_slider()

    def _sync_slider(self):
        """Update slider range and position for the currently selected positivity mask."""
        ch_idx = self._get_active_ch_idx()
        if ch_idx is None or ch_idx not in self._cell_means:
            return
        valid = self._area_means(self._cell_means[ch_idx])
        if valid.size == 0:
            return
        self._means_min = float(np.min(valid))
        self._means_max = float(np.max(valid))
        if self._means_max <= self._means_min:
            self._means_max = self._means_min + 1.0

        auto = self._thresholds.get(ch_idx, (self._means_min + self._means_max) / 2)
        rng = self._means_max - self._means_min
        if rng > 0 and not np.isnan(auto):
            slider_val = int((auto - self._means_min) / rng * 1000)
            self._slider.blockSignals(True)
            self._slider.setValue(max(0, min(1000, slider_val)))
            self._slider.blockSignals(False)
        else:
            self._slider.setValue(0)

        self._update_threshold_display()

    def _on_slider_changed(self):
        self._update_threshold_display()
        self._emit_apply()

    def _on_input_changed(self):
        try:
            val = float(self._thresh_input.text())
            if hasattr(self, '_means_min') and hasattr(self, '_means_max') and self._means_max > self._means_min:
                frac = (val - self._means_min) / (self._means_max - self._means_min)
                self._slider.blockSignals(True)
                self._slider.setValue(max(0, min(1000, int(frac * 1000))))
                self._slider.blockSignals(False)
                ch_idx = self._get_active_ch_idx()
                means = self._cell_means.get(ch_idx)
                if means is not None:
                    valid = self._area_means(means)
                    n_pos = int(np.sum(valid >= val))
                    n_total = int(np.sum(valid > 0))
                    self._pos_count_label.setText(f"{n_pos}/{n_total}")
                self._emit_apply()
        except ValueError:
            pass

    def _update_threshold_display(self):
        thresh = self._current_threshold()
        if thresh is None:
            return
        ch_idx = self._get_active_ch_idx()
        means = self._cell_means.get(ch_idx)
        if means is not None:
            valid = self._area_means(means)
            n_pos = int(np.sum(valid >= thresh))
            n_total = int(np.sum(valid > 0))
            self._pos_count_label.setText(f"{n_pos}/{n_total}")
        self._thresh_input.blockSignals(True)
        self._thresh_input.setText(f"{thresh:.4g}")
        self._thresh_input.blockSignals(False)

    def _current_threshold(self) -> float | None:
        if not hasattr(self, '_means_min'):
            return None
        frac = self._slider.value() / 1000.0
        return self._means_min + frac * (self._means_max - self._means_min)

    def _emit_apply(self):
        thresh = self._current_threshold()
        if thresh is None or self._labels is None:
            return
        ch_idx = self._get_active_ch_idx()
        if ch_idx is None:
            return
        ch = self._channel_model.channel(ch_idx)
        target_idx = self._generated_ch_indices.get(ch_idx, -1)
        self.applyThresholdRequested.emit({
            "ch_model_index":   ch_idx,
            "threshold":        thresh,
            "mask_index":       self._mask_model_index,
            "ch_name":          ch.name,
            "ch_color":         ch.color,
            "target_ch_index":  target_idx,
        })

    def register_generated_channel(self, ch_model_index: int, result_ch_index: int):
        """Called by MainWindow after a new result channel is added for the first time."""
        self._generated_ch_indices[ch_model_index] = result_ch_index

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        self._get_btn.setEnabled(enabled)


class ClusteringTab(QWidget):
    """Sub-widget for cell clustering parameters."""
    runRequested           = Signal(dict)
    identifyCellsRequested = Signal(dict)

    def __init__(self, channel_model, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(4)

        # ── Channel selector ───────────────────────────────────────────────
        self._channels_combo = CheckableComboBox()
        self._channels_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._channels_combo.setMinimumWidth(50)
        form.addRow("Channels:", _with_all_none(
            self._channels_combo,
            lambda: self._channels_combo.set_checked(self._channels_combo.texts()),
            lambda: self._channels_combo.set_checked([])))

        # Mask selector
        self._mask_combo = QComboBox()
        self._mask_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._mask_combo.setMinimumWidth(50)
        self._mask_combo.setToolTip("Select a mask where each cell has a unique integer label (or cells are separated).")
        form.addRow("Mask:", self._mask_combo)

        # Method selector
        self._method_combo = QComboBox()
        self._method_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._method_combo.setMinimumWidth(50)
        self._method_combo.addItems(["Leiden", "Louvain", "PhenoGraph", "FlowSOM", "KMeans", "Hierarchical", "DBSCAN"])
        self._method_combo.currentIndexChanged.connect(self._on_method_changed)
        form.addRow("Method:", self._method_combo)

        # Normalization selector
        self._norm_combo = QComboBox()
        self._norm_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._norm_combo.setMinimumWidth(50)
        self._norm_combo.addItem("Yeo-Johnson", "yeo-johnson")
        self._norm_combo.addItem("Arcsinh", "arcsinh")
        self._norm_combo.addItem("Log-Z", "log-z")
        self._norm_combo.addItem("Z-score", "zscore")
        self._norm_combo.addItem("Min-Max", "minmax")
        self._norm_combo.addItem("None", "none")
        self._norm_combo.setToolTip(
            "Normalization applied to per-cell mean intensities before clustering.\n"
            "Yeo-Johnson: power transform + Z-score (handles skewed data well).\n"
            "Arcsinh: arcsinh(x / cofactor) + Z-score (common for mass cytometry).\n"
            "Log-Z: log1p + Z-score for skewed channels, Z-score for others.\n"
            "Z-score: zero mean, unit variance per channel.\n"
            "Min-Max: scale each channel to [0, 1].\n"
            "None: use raw mean intensities."
        )
        self._norm_combo.currentIndexChanged.connect(self._on_norm_changed)
        form.addRow("Normalize:", self._norm_combo)

        layout.addLayout(form)

        # ── PCA pre-processing ─────────────────────────────────────────────
        pca_row = QHBoxLayout()
        pca_row.setSpacing(6)
        self._pca_check = QCheckBox("PCA")
        self._pca_check.setToolTip(
            "Reduce dimensionality with PCA before clustering.\n"
            "Number of components chosen automatically via Horn's parallel\n"
            "analysis (shuffle correlation matrix). Always applied for DBSCAN."
        )
        self._pca_n_override = QLineEdit("")
        self._pca_n_override.setPlaceholderText("# components")
        self._pca_n_override.setFixedWidth(90)
        self._pca_n_override.setValidator(QIntValidator(1, 200))
        self._pca_n_override.setToolTip(
            "Override number of PCA components.\n"
            "Leave blank to use Horn's parallel analysis."
        )
        self._pca_n_override.setVisible(False)
        pca_row.addWidget(self._pca_check)
        pca_row.addWidget(self._pca_n_override)
        pca_row.addStretch()
        self._pca_check.toggled.connect(self._pca_n_override.setVisible)
        layout.addLayout(pca_row)

        # ── Arcsinh normalization parameter ────────────────────────────────
        self._arcsinh_container = QWidget()
        arc_lay = QFormLayout(self._arcsinh_container)
        arc_lay.setContentsMargins(0, 0, 0, 0)
        arc_lay.setSpacing(6)
        arc_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        arc_lay.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        arc_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._arcsinh_cofactor = QLineEdit("5")
        self._arcsinh_cofactor.setValidator(QDoubleValidator(0.0001, 10000.0, 4))
        self._arcsinh_cofactor.setFixedWidth(60)
        self._arcsinh_cofactor.setToolTip("Cofactor divisor for arcsinh transform. Common values: 5 (CyTOF), 150 (fluorescence).")
        arc_lay.addRow("Cofactor:", self._arcsinh_cofactor)
        layout.addWidget(self._arcsinh_container)

        # ── Log-Z normalization parameter ─────────────────────────────────
        self._logz_container = QWidget()
        logz_lay = QFormLayout(self._logz_container)
        logz_lay.setContentsMargins(0, 0, 0, 0)
        logz_lay.setSpacing(6)
        logz_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        logz_lay.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        logz_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._logz_skewness = QLineEdit("1")
        self._logz_skewness.setValidator(QDoubleValidator(0.0, 100.0, 4))
        self._logz_skewness.setFixedWidth(60)
        self._logz_skewness.setToolTip("Channels with abs(skewness) above this threshold get log1p before Z-score.")
        logz_lay.addRow("Skew threshold:", self._logz_skewness)
        layout.addWidget(self._logz_container)

        # ── Leiden parameters ──────────────────────────────────────────────
        self._leiden_container = QWidget()
        lei_lay = QFormLayout(self._leiden_container)
        lei_lay.setContentsMargins(0, 0, 0, 0)
        lei_lay.setSpacing(6)
        lei_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        lei_lay.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        lei_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._leiden_resolution = QLineEdit("0.5")
        self._leiden_resolution.setValidator(QDoubleValidator(0.0001, 100.0, 4))
        self._leiden_resolution.setFixedWidth(60)
        self._leiden_resolution.setToolTip("Resolution parameter for Leiden. Higher values produce more clusters.")
        lei_lay.addRow("Resolution:", self._leiden_resolution)
        layout.addWidget(self._leiden_container)

        # ── Louvain parameters ─────────────────────────────────────────────
        self._louvain_container = QWidget()
        lou_lay = QFormLayout(self._louvain_container)
        lou_lay.setContentsMargins(0, 0, 0, 0)
        lou_lay.setSpacing(6)
        lou_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        lou_lay.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        lou_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._louvain_resolution = QLineEdit("0.5")
        self._louvain_resolution.setValidator(QDoubleValidator(0.0001, 100.0, 4))
        self._louvain_resolution.setFixedWidth(60)
        self._louvain_resolution.setToolTip("Resolution parameter for Louvain. Higher values produce more clusters.")
        lou_lay.addRow("Resolution:", self._louvain_resolution)
        layout.addWidget(self._louvain_container)

        # ── PhenoGraph parameters ──────────────────────────────────────────
        self._phenograph_container = QWidget()
        pg_lay = QFormLayout(self._phenograph_container)
        pg_lay.setContentsMargins(0, 0, 0, 0)
        pg_lay.setSpacing(6)
        pg_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        pg_lay.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        pg_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._phenograph_k = QLineEdit("30")
        self._phenograph_k.setValidator(QIntValidator(5, 500))
        self._phenograph_k.setFixedWidth(60)
        self._phenograph_k.setToolTip("Number of nearest neighbours for the k-NN graph.")
        pg_lay.addRow("k neighbours:", self._phenograph_k)
        layout.addWidget(self._phenograph_container)

        # ── FlowSOM parameters ─────────────────────────────────────────────
        self._flowsom_container = QWidget()
        fs_lay = QFormLayout(self._flowsom_container)
        fs_lay.setContentsMargins(0, 0, 0, 0)
        fs_lay.setSpacing(6)
        fs_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        fs_lay.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        fs_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._flowsom_xdim = QLineEdit("10")
        self._flowsom_xdim.setValidator(QIntValidator(2, 50))
        self._flowsom_xdim.setFixedWidth(60)
        self._flowsom_xdim.setToolTip("SOM grid X dimension.")
        fs_lay.addRow("Grid X:", self._flowsom_xdim)

        self._flowsom_ydim = QLineEdit("10")
        self._flowsom_ydim.setValidator(QIntValidator(2, 50))
        self._flowsom_ydim.setFixedWidth(60)
        self._flowsom_ydim.setToolTip("SOM grid Y dimension.")
        fs_lay.addRow("Grid Y:", self._flowsom_ydim)

        self._flowsom_n_clusters = QLineEdit("10")
        self._flowsom_n_clusters.setValidator(QIntValidator(2, 200))
        self._flowsom_n_clusters.setFixedWidth(60)
        self._flowsom_n_clusters.setToolTip("Number of metaclusters to produce from the SOM nodes.")
        fs_lay.addRow("Metaclusters:", self._flowsom_n_clusters)
        layout.addWidget(self._flowsom_container)

        # ── Hierarchical parameters ────────────────────────────────────────
        self._hierarchical_container = QWidget()
        hc_lay = QFormLayout(self._hierarchical_container)
        hc_lay.setContentsMargins(0, 0, 0, 0)
        hc_lay.setSpacing(6)
        hc_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        hc_lay.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        hc_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._hc_n_clusters = QLineEdit("5")
        self._hc_n_clusters.setValidator(QIntValidator(2, 1000))
        self._hc_n_clusters.setFixedWidth(60)
        self._hc_n_clusters.setToolTip("Number of clusters to produce.")
        hc_lay.addRow("Clusters:", self._hc_n_clusters)

        self._hc_linkage = QComboBox()
        self._hc_linkage.addItems(["ward", "complete", "average", "single"])
        self._hc_linkage.setToolTip("Linkage criterion. 'ward' minimises variance and requires Euclidean metric.")
        self._hc_linkage.currentIndexChanged.connect(self._on_hc_linkage_changed)
        hc_lay.addRow("Linkage:", self._hc_linkage)

        self._hc_metric = QComboBox()
        self._hc_metric.addItems(["euclidean", "cosine", "manhattan"])
        self._hc_metric.setToolTip("Distance metric. Ignored when linkage is 'ward' (always Euclidean).")
        hc_lay.addRow("Metric:", self._hc_metric)
        layout.addWidget(self._hierarchical_container)

        # ── DBSCAN parameters ─────────────────────────────────────────────
        self._dbscan_container = QWidget()
        db_lay = QFormLayout(self._dbscan_container)
        db_lay.setContentsMargins(0, 0, 0, 0)
        db_lay.setSpacing(6)
        db_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        db_lay.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        db_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._dbscan_eps = QLineEdit("")
        self._dbscan_eps.setPlaceholderText("Auto")
        self._dbscan_eps.setValidator(QDoubleValidator(0.0001, 1000.0, 4))
        self._dbscan_eps.setFixedWidth(60)
        self._dbscan_eps.setToolTip(
            "Neighbourhood radius (Euclidean distance in normalised feature space).\n"
            "Leave blank to auto-estimate from the k-NN distance distribution\n"
            "(90th percentile of each cell's distance to its min_samples-th\n"
            "nearest neighbour). Override if too many cells become noise."
        )
        db_lay.addRow("Epsilon:", self._dbscan_eps)

        self._dbscan_min_samples = QLineEdit("10")
        self._dbscan_min_samples.setValidator(QIntValidator(1, 100000))
        self._dbscan_min_samples.setFixedWidth(60)
        self._dbscan_min_samples.setToolTip(
            "Minimum number of neighbours within epsilon for a point to be a core point.\n"
            "Lower values produce more (smaller) clusters.\n"
            "Typical range: 5–50."
        )
        db_lay.addRow("Min samples:", self._dbscan_min_samples)
        layout.addWidget(self._dbscan_container)

        # ── KMeans parameters ─────────────────────────────────────────────
        self._kmeans_container = QWidget()
        km_lay = QFormLayout(self._kmeans_container)
        km_lay.setContentsMargins(0, 0, 0, 0)
        km_lay.setSpacing(6)
        km_lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        km_lay.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        km_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._kmeans_n_clusters = QLineEdit("5")
        self._kmeans_n_clusters.setValidator(QIntValidator(2, 1000))
        self._kmeans_n_clusters.setFixedWidth(60)
        self._kmeans_n_clusters.setToolTip("Number of clusters to form.")
        km_lay.addRow("Clusters:", self._kmeans_n_clusters)
        layout.addWidget(self._kmeans_container)

        # Run button
        self._run_btn = QPushButton("Run Clustering")
        self._run_btn.clicked.connect(self._on_run)
        layout.addWidget(self._run_btn)

        # Metrics output
        from PySide6.QtGui import QFont
        self._metrics_output = QPlainTextEdit()
        self._metrics_output.setReadOnly(True)
        self._metrics_output.setPlaceholderText("Clustering metrics will appear here after running.")
        self._metrics_output.setFixedHeight(240)
        self._metrics_output.setFont(QFont("Courier New", 8))
        layout.addWidget(self._metrics_output)
        layout.addWidget(_VResizeHandle(self._metrics_output))

        # ── Identify Cells from clusters ──────────────────────────────────────
        id_line = QFrame()
        id_line.setFrameShape(QFrame.Shape.HLine)
        id_line.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(id_line)

        cutoff_form = QFormLayout()
        cutoff_form.setContentsMargins(0, 0, 0, 0)
        cutoff_form.setSpacing(4)
        cutoff_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        cutoff_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        cutoff_form.setHorizontalSpacing(4)

        from PySide6.QtWidgets import QDoubleSpinBox
        self._pos_cutoff = QDoubleSpinBox()
        self._pos_cutoff.setRange(0.0, 1.0)
        self._pos_cutoff.setSingleStep(0.05)
        self._pos_cutoff.setValue(0.60)
        self._pos_cutoff.setDecimals(2)
        self._pos_cutoff.setFixedWidth(70)
        self._pos_cutoff.setToolTip(
            "Clusters where ≥ this fraction of cells are positive are called positive for that marker."
        )
        cutoff_form.addRow("Positive cutoff:", self._pos_cutoff)

        self._neg_cutoff = QDoubleSpinBox()
        self._neg_cutoff.setRange(0.0, 1.0)
        self._neg_cutoff.setSingleStep(0.05)
        self._neg_cutoff.setValue(0.20)
        self._neg_cutoff.setDecimals(2)
        self._neg_cutoff.setFixedWidth(70)
        self._neg_cutoff.setToolTip(
            "Clusters where ≤ this fraction of cells are positive are called negative for that marker."
        )
        cutoff_form.addRow("Negative cutoff:", self._neg_cutoff)
        layout.addLayout(cutoff_form)

        self._identify_btn = QPushButton("Identify Cells")
        self._identify_btn.clicked.connect(self._on_identify_cells)
        layout.addWidget(self._identify_btn)

        layout.addStretch()

        self._refresh_channels()
        self._refresh_masks()
        self._on_method_changed()
        self._on_norm_changed()
        self._channel_model.modelReset.connect(self._refresh_channels)
        self._channel_model.modelReset.connect(self._refresh_masks)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_channels())
        self._channel_model.rowsInserted.connect(lambda: self._refresh_masks())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_channels())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_masks())
        self._channel_model.dataChanged.connect(lambda *_: self._refresh_channels())

    def _refresh_channels(self):
        combo = self._channels_combo
        first_populate = combo.count() == 0
        checked_names = set(combo.checked_texts())
        combo.clear()
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_mask or ch.is_cell_mask or ch.is_type_mask or getattr(ch, 'is_region', False):
                continue
            combo.add_check_item(ch.name, i, checked=first_populate or ch.name in checked_names)

    def _refresh_masks(self):
        current = self._mask_combo.currentText()
        self._mask_combo.clear()
        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_mask:
                self._mask_combo.addItem(ch.name, i)
        idx = self._mask_combo.findText(current)
        if idx >= 0: self._mask_combo.setCurrentIndex(idx)

    def _on_method_changed(self):
        method = self._method_combo.currentText().lower()
        self._leiden_container.setVisible(method == "leiden")
        self._louvain_container.setVisible(method == "louvain")
        self._phenograph_container.setVisible(method == "phenograph")
        self._flowsom_container.setVisible(method == "flowsom")
        self._dbscan_container.setVisible(method == "dbscan")
        self._kmeans_container.setVisible(method == "kmeans")
        self._hierarchical_container.setVisible(method == "hierarchical")
        # Default PCA on for DBSCAN (required), off for others
        self._pca_check.setChecked(method == "dbscan")

    def _on_hc_linkage_changed(self):
        """Disable the metric combo when ward linkage is selected (always Euclidean)."""
        is_ward = self._hc_linkage.currentText() == "ward"
        self._hc_metric.setEnabled(not is_ward)
        if is_ward:
            self._hc_metric.setCurrentIndex(0)  # euclidean

    def _on_norm_changed(self):
        norm = self._norm_combo.currentData()
        self._arcsinh_container.setVisible(norm == "arcsinh")
        self._logz_container.setVisible(norm == "log-z")

    def _on_run(self):
        if self._mask_combo.currentIndex() < 0:
            return
        method = self._method_combo.currentText().lower()
        norm = self._norm_combo.currentData()
        selected_channels = self._channels_combo.checked_data()
        params = {
            "mask_index": self._mask_combo.currentData(),
            "method": method,
            "normalization": norm,
            "use_pca": self._pca_check.isChecked(),
            "pca_components": int(self._pca_n_override.text()) if self._pca_n_override.text().strip() else None,
            "selected_channels": selected_channels,
        }
        # Normalization-specific params
        if norm == "arcsinh":
            params["cofactor"] = float(self._arcsinh_cofactor.text() or 5)
        elif norm == "log-z":
            params["skewness_threshold"] = float(self._logz_skewness.text() or 1)
        # Method-specific params
        if method == "leiden":
            params["resolution"] = float(self._leiden_resolution.text() or 0.5)
        elif method == "louvain":
            params["resolution"] = float(self._louvain_resolution.text() or 0.5)
        elif method == "phenograph":
            params["k"] = int(self._phenograph_k.text() or 30)
        elif method == "flowsom":
            params["xdim"] = int(self._flowsom_xdim.text() or 10)
            params["ydim"] = int(self._flowsom_ydim.text() or 10)
            params["n_clusters"] = int(self._flowsom_n_clusters.text() or 10)
        elif method == "dbscan":
            eps_text = self._dbscan_eps.text().strip()
            params["eps"] = float(eps_text) if eps_text else None
            params["min_samples"] = int(self._dbscan_min_samples.text() or 10)
        elif method == "kmeans":
            params["n_clusters"] = int(self._kmeans_n_clusters.text() or 5)
        elif method == "hierarchical":
            params["n_clusters"] = int(self._hc_n_clusters.text() or 5)
            params["linkage"] = self._hc_linkage.currentText()
            params["metric"] = self._hc_metric.currentText()
        self.runRequested.emit(params)

    def _on_identify_cells(self):
        self.identifyCellsRequested.emit({
            "positive_fraction_cutoff": self._pos_cutoff.value(),
            "negative_fraction_cutoff": self._neg_cutoff.value(),
        })

    def set_metrics(self, text: str) -> None:
        self._metrics_output.setPlainText(text)

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        self._run_btn.setEnabled(enabled)
        self._identify_btn.setEnabled(enabled)


class OperationsPanel(QWidget):
    """Right-side panel with collapsible sections for Pre-processing and Segmentation."""

    DEFAULT_WIDTH = 300
    runPreprocessingRequested = Signal(dict)
    runBrightfieldRequested = Signal(dict)
    runSegmentationRequested = Signal(dict)
    runMaskProcessingRequested = Signal(dict)
    runCellPositivityRequested = Signal(dict)
    runCellIdentificationRequested        = Signal()
    runClusteringRequested                = Signal(dict)
    runClusterCellIdentificationRequested = Signal(dict)
    runThresholdComputeRequested          = Signal(dict)
    applyThresholdRequested               = Signal(dict)
    segmentationFinished = Signal(object)
    cancelSegmentationRequested           = Signal()

    def __init__(self, channel_model: ChannelListModel, parent=None):
        super().__init__(parent)
        self._channel_model = channel_model
        self.setMinimumWidth(325)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 6, 0)
        main_layout.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        container = QWidget()
        self._container_layout = QVBoxLayout(container)
        self._container_layout.setContentsMargins(0, 0, 0, 0)
        self._container_layout.setSpacing(0)
        
        # Inject an invisible native icon to force the tab bar to draw taller, preventing cut-off text
        spacer_pixmap = QPixmap(1, 24)
        spacer_pixmap.fill(Qt.GlobalColor.transparent)
        self._spacer_icon = QIcon(spacer_pixmap)

        # Sections — all collapsed by default
        self._setup_preprocessing_section()
        self._setup_segmentation_section()
        self._setup_mask_processing_section()
        self._setup_cell_positivity_section()
        self._setup_cell_identification_section()

        self._container_layout.addStretch()
        scroll.setWidget(container)
        main_layout.addWidget(scroll)

        # Progress bar + cancel button at the absolute bottom
        progress_row = QHBoxLayout()
        progress_row.setContentsMargins(0, 0, 0, 0)
        progress_row.setSpacing(4)
        self._progress = QProgressBar()
        self._progress.setTextVisible(True)
        self._progress.setFormat("%p%")
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setFixedWidth(60)
        self._cancel_btn.setVisible(False)
        self._cancel_btn.clicked.connect(self.cancelSegmentationRequested)
        progress_row.addWidget(self._progress)
        progress_row.addWidget(self._cancel_btn)
        progress_widget = QWidget()
        progress_widget.setLayout(progress_row)
        progress_widget.setVisible(False)
        self._progress_widget = progress_widget
        main_layout.addWidget(progress_widget)

    def reset(self):
        """Restore all operations panel settings to defaults."""
        self.stop_loading()
        self._seg_area.reset()
        self._pos_area.reset()
        self._radio_new_mask.setChecked(True)
        
        # Optionally: Collapse all sections to start fresh
        # (Though some users might prefer them staying open, defaults are usually best)
        # for i in range(self._container_layout.count()):
        #     item = self._container_layout.itemAt(i)
        #     if item and item.widget() and isinstance(item.widget(), CollapsiblePanel):
        #         item.widget().set_expanded(False)

    def _setup_preprocessing_section(self):
        panel = CollapsiblePanel("Pre-processing", collapsed=True)
        self._container_layout.addWidget(panel)

        self._pre_tabs = OperationsTabWidget()
        self._pre_tabs.setIconSize(QSize(1, 24))
        self._filter_tab = FilterTab(self._channel_model)
        self._merge_tab = MergeTab(self._channel_model)
        self._brightfield_tab = BrightfieldTab(self._channel_model)

        self._filter_tab.runRequested.connect(self._on_run_preprocessing)
        self._merge_tab.runRequested.connect(self._on_run_preprocessing)
        self._brightfield_tab.runRequested.connect(self._on_run_brightfield)

        self._pre_tabs.addTab(self._merge_tab, self._spacer_icon, "Merge")
        self._pre_tabs.addTab(self._filter_tab, self._spacer_icon, "Filter")
        self._pre_tabs.addTab(self._brightfield_tab, self._spacer_icon, "Brightfield")
        panel.addWidget(self._pre_tabs)

    def _setup_segmentation_section(self):
        panel = CollapsiblePanel("Segmentation", collapsed=True)
        self._container_layout.addWidget(panel)

        # Area toggle
        self._seg_area = AreaSelector(self._channel_model, {
            "full": "Segment the whole image.",
            "visible": ("Segment only the part of the image currently shown in the viewer.\n"
                        "Quick for trying out parameters. Cells cut by the edge of the view are left out."),
            "selected_region": ("Segment inside the selected region.\n"
                                "Only cells whose centre lies inside the region's outline are kept."),
            "regions": ("Segment inside all regions at once, in a single run.\n"
                        "Only cells whose centre lies inside one of the regions are kept;\n"
                        "nothing is selected first."),
        })
        panel.addWidget(self._seg_area)

        # Target mask toggle
        target_lay = QHBoxLayout()
        self._radio_new_mask = QRadioButton("New mask")
        self._radio_overwrite = QRadioButton("Overwrite selected mask")
        self._radio_new_mask.setChecked(True)

        self._target_group = QButtonGroup(self)
        self._target_group.addButton(self._radio_new_mask)
        self._target_group.addButton(self._radio_overwrite)

        target_lay.addWidget(self._radio_new_mask)
        target_lay.addWidget(self._radio_overwrite)
        target_lay.addStretch()
        panel.addLayout(target_lay)

        self._seg_tabs = OperationsTabWidget()
        self._seg_tabs.setIconSize(QSize(1, 24))
        
        self._watershed_tab = WatershedTab(self._channel_model)
        self._watershed_tab.runRequested.connect(self._on_run_segmentation)
        self._seg_tabs.addTab(self._watershed_tab, self._spacer_icon, "Watershed")
        
        self._instanseg_tab = InstanSegTab(self._channel_model)
        self._instanseg_tab.runRequested.connect(self._on_run_segmentation)
        self._seg_tabs.addTab(self._instanseg_tab, self._spacer_icon, "InstanSeg")
        
        self._mesmer_tab = MesmerTab(self._channel_model)
        self._mesmer_tab.runRequested.connect(self._on_run_segmentation)
        self._seg_tabs.addTab(self._mesmer_tab, self._spacer_icon, "Mesmer")
        
        self._stardist_tab = StarDistTab(self._channel_model)
        self._stardist_tab.runRequested.connect(self._on_run_segmentation)
        self._seg_tabs.addTab(self._stardist_tab, self._spacer_icon, "StarDist")
        
        self._cellpose_tab = CellposeTab(self._channel_model)
        self._cellpose_tab.runRequested.connect(self._on_run_segmentation)
        self._seg_tabs.addTab(self._cellpose_tab, self._spacer_icon, "Cellpose")
        
        self._omnipose_tab = OmniposeTab(self._channel_model)
        self._omnipose_tab.runRequested.connect(self._on_run_segmentation)
        self._seg_tabs.addTab(self._omnipose_tab, self._spacer_icon, "Omnipose")

        self._maskrcnn_tab = MaskRCNNTab(self._channel_model)
        self._maskrcnn_tab.runRequested.connect(self._on_run_segmentation)
        self._seg_tabs.addTab(self._maskrcnn_tab, self._spacer_icon, "Mask R-CNN")

        self._hoverfast_tab = HoverFastTab(self._channel_model)
        self._hoverfast_tab.runRequested.connect(self._on_run_segmentation)
        self._seg_tabs.addTab(self._hoverfast_tab, self._spacer_icon, "HoverFast")
        panel.addWidget(self._seg_tabs)

    def _setup_mask_processing_section(self):
        panel = CollapsiblePanel("Mask Processing", collapsed=True)
        self._container_layout.addWidget(panel)

        self._mask_tabs = OperationsTabWidget()
        self._mask_tabs.setIconSize(QSize(1, 24))
        
        self._filter_size_tab = MaskFilterSizeTab(self._channel_model)
        self._filter_size_tab.runRequested.connect(self._on_run_mask_processing)
        self._mask_tabs.addTab(self._filter_size_tab, self._spacer_icon, "Filter")
        
        self._cell_sampler_tab = CellSamplerTab(self._channel_model)
        self._cell_sampler_tab.runRequested.connect(self._on_run_mask_processing)
        self._mask_tabs.addTab(self._cell_sampler_tab, self._spacer_icon, "Merge")
        
        self._expansion_tab = MaskExpansionTab(self._channel_model)
        self._expansion_tab.runRequested.connect(self._on_run_mask_processing)
        self._mask_tabs.addTab(self._expansion_tab, self._spacer_icon, "Expand")
        
        panel.addWidget(self._mask_tabs)

    def _setup_cell_positivity_section(self):
        panel = CollapsiblePanel("Cell positivity", collapsed=True)
        self._container_layout.addWidget(panel)

        # Area toggle, shared by the AI and threshold methods
        note = ("\n\nCells outside the area are left unclassified, and the automatic\n"
                "thresholds are computed from the cells inside it. Running removes\n"
                "the existing positivity maps first.")
        self._pos_area = AreaSelector(self._channel_model, {
            "full": "Determine positivity for every cell in the image." + note,
            "visible": ("Determine positivity only for cells whose centre is in the part\n"
                        "of the image currently shown in the viewer." + note),
            "selected_region": ("Determine positivity only for cells whose centre lies inside\n"
                                "the selected region." + note),
            "regions": ("Determine positivity only for cells whose centre lies inside\n"
                        "any of the regions; nothing is selected first." + note),
        })
        panel.addWidget(self._pos_area)

        self._pos_tabs = OperationsTabWidget()
        self._pos_tabs.setIconSize(QSize(1, 24))
        
        # AI Tab
        ai_tab = QWidget()
        ai_lay = QVBoxLayout(ai_tab)
        ai_lay.setContentsMargins(12, 12, 12, 12)
        ai_lay.setSpacing(6)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._pos_mask_combo = QComboBox()
        self._pos_mask_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._pos_mask_combo.setMinimumWidth(50)
        form.addRow("Mask:", self._pos_mask_combo)
        ai_lay.addLayout(form)

        self._pos_run_btn = QPushButton("Detect Cell Positivity")
        self._pos_run_btn.clicked.connect(self._on_run_cell_positivity)
        ai_lay.addWidget(self._pos_run_btn)
        ai_lay.addStretch()

        # Thresholds Tab
        self._thresh_tab = ThresholdPositivityTab(self._channel_model)
        self._thresh_tab.runThresholdComputeRequested.connect(self._on_run_threshold_compute)
        self._thresh_tab.applyThresholdRequested.connect(self._on_apply_threshold)

        self._pos_tabs.addTab(ai_tab, self._spacer_icon, "AI")
        self._pos_tabs.addTab(self._thresh_tab, self._spacer_icon, "Thresholds")
        panel.addWidget(self._pos_tabs)

        self._channel_model.modelReset.connect(self._refresh_positivity_combos)
        self._channel_model.rowsInserted.connect(lambda: self._refresh_positivity_combos())
        self._channel_model.rowsRemoved.connect(lambda: self._refresh_positivity_combos())
        self._refresh_positivity_combos()

    def _refresh_positivity_combos(self):
        # Refresh Mask Combo
        m_current = self._pos_mask_combo.currentText()
        self._pos_mask_combo.clear()

        for i in range(self._channel_model.rowCount()):
            ch = self._channel_model.channel(i)
            if ch.is_mask:
                self._pos_mask_combo.addItem(ch.name, i)
        
        m_idx = self._pos_mask_combo.findText(m_current)
        if m_idx >= 0: self._pos_mask_combo.setCurrentIndex(m_idx)

    def _setup_cell_identification_section(self):
        panel = CollapsiblePanel("Cell identification", collapsed=True)
        self._container_layout.addWidget(panel)

        self._ident_tabs = OperationsTabWidget()
        self._ident_tabs.setIconSize(QSize(1, 24))
        
        # Gating Tab
        gating_tab = QWidget()
        gating_lay = QVBoxLayout(gating_tab)
        gating_lay.setContentsMargins(12, 12, 12, 12)
        gating_lay.setSpacing(8)

        self._ident_run_btn = QPushButton("Identify Cells")
        self._ident_run_btn.clicked.connect(self._on_run_cell_identification)
        gating_lay.addWidget(self._ident_run_btn)
        gating_lay.addStretch()

        # Clustering Tab
        self._clustering_tab = ClusteringTab(self._channel_model)
        self._clustering_tab.runRequested.connect(self._on_run_clustering)
        self._clustering_tab.identifyCellsRequested.connect(self._on_run_cluster_identify)

        self._ident_tabs.addTab(gating_tab, self._spacer_icon, "Gating")
        self._ident_tabs.addTab(self._clustering_tab, self._spacer_icon, "Clustering")
        panel.addWidget(self._ident_tabs)


    def _on_run_preprocessing(self, params):
        self._filter_tab.setEnabled(False)
        self._progress_widget.setVisible(True); self._progress.setRange(0, 0)
        self.runPreprocessingRequested.emit(params)

    def _on_run_brightfield(self, params):
        self._brightfield_tab.setEnabled(False)
        self._progress_widget.setVisible(True); self._progress.setRange(0, 0)
        self.runBrightfieldRequested.emit(params)

    def _on_run_segmentation(self, params):
        target_mode = "new" if self._radio_new_mask.isChecked() else "overwrite"
        area = self._seg_area.area_params("segmentation")
        if area is None:
            return
        params.update(area)
        params["target_mode"] = target_mode

        # Validate overwrite mode
        if target_mode == "overwrite":
            # When in selected_region mode the region is the selected channel,
            # so look for any mask channel rather than requiring it to be "selected".
            if params["region_mode"] == "selected_region":
                mask_ch = None
                for i, ch in enumerate(self._channel_model._channels):
                    if ch.is_mask or ch.is_cell_mask or ch.is_type_mask:
                        mask_ch = ch
                        params["target_mask_index"] = i
                        break
                if mask_ch is None:
                    QMessageBox.warning(self, "No mask found",
                        "No mask channel found to overwrite. Please create a mask first.")
                    return
            else:
                # Normal case: require a mask to be the selected channel
                sel_ch = self._channel_model.selected_channel()
                if not sel_ch or not (sel_ch.is_mask or sel_ch.is_cell_mask or sel_ch.is_type_mask):
                    QMessageBox.warning(self, "No mask selected", "Please select a mask channel to overwrite.")
                    return
                params["target_mask_index"] = self._channel_model._channels.index(sel_ch)

        self._stardist_tab.setEnabled(False)
        self._cellpose_tab.setEnabled(False)
        self._omnipose_tab.setEnabled(False)
        self._instanseg_tab.setEnabled(False)
        self._watershed_tab.setEnabled(False)
        self._mesmer_tab.setEnabled(False)
        self._maskrcnn_tab.setEnabled(False)
        self._hoverfast_tab.setEnabled(False)
        self._progress_widget.setVisible(True); self._progress.setRange(0, 0)
        self._cancel_btn.setVisible(True)
        self.runSegmentationRequested.emit(params)

    def _on_run_mask_processing(self, params):
        self._expansion_tab.setEnabled(False)
        self._filter_size_tab.setEnabled(False)
        self._cell_sampler_tab.setEnabled(False)
        self._progress_widget.setVisible(True); self._progress.setRange(0, 0)
        self.runMaskProcessingRequested.emit(params)

    def _on_run_cell_positivity(self):
        if self._pos_mask_combo.currentIndex() < 0:
            return
        area = self._pos_area.area_params("cell positivity")
        if area is None:
            return
        self._pos_run_btn.setEnabled(False)
        self._progress_widget.setVisible(True)
        self.set_progress_info(0, 100)
        self.runCellPositivityRequested.emit({
            "mask_index": self._pos_mask_combo.currentData(), **area
        })

    def _on_run_threshold_compute(self, params):
        area = self._pos_area.area_params("thresholding")
        if area is None:
            self._thresh_tab._get_btn.setEnabled(True)
            self._thresh_tab._controls.setVisible(self._thresh_tab._labels is not None)
            return
        params.update(area)
        self._thresh_tab.setEnabled(False)
        self._progress_widget.setVisible(True)
        self._progress.setRange(0, 0)
        self.runThresholdComputeRequested.emit(params)

    def _on_apply_threshold(self, params):
        """Forwarded directly to MainWindow — intentionally not blocking the UI."""
        self.applyThresholdRequested.emit(params)

    def _on_run_cell_identification(self):
        self._ident_run_btn.setEnabled(False)
        self._progress_widget.setVisible(True); self._progress.setRange(0, 0)
        self.runCellIdentificationRequested.emit()

    def _on_run_clustering(self, params):
        self._clustering_tab.setEnabled(False)
        self._progress_widget.setVisible(True); self._progress.setRange(0, 0)
        self.runClusteringRequested.emit(params)

    def _on_run_cluster_identify(self, params):
        self._clustering_tab.setEnabled(False)
        self._progress_widget.setVisible(True); self._progress.setRange(0, 0)
        self.runClusterCellIdentificationRequested.emit(params)

    def stop_loading(self):
        self._filter_tab.setEnabled(True)
        self._brightfield_tab.setEnabled(True)
        self._stardist_tab.setEnabled(True)
        self._cellpose_tab.setEnabled(True)
        self._omnipose_tab.setEnabled(True)
        self._instanseg_tab.setEnabled(True)
        self._mesmer_tab.setEnabled(True)
        self._maskrcnn_tab.setEnabled(True)
        self._hoverfast_tab.setEnabled(True)
        self._watershed_tab.setEnabled(True)
        self._filter_size_tab.setEnabled(True)
        self._expansion_tab.setEnabled(True)
        self._cell_sampler_tab.setEnabled(True)
        self._pos_run_btn.setEnabled(True)
        self._thresh_tab.setEnabled(True)
        self._ident_run_btn.setEnabled(True)
        self._clustering_tab.setEnabled(True)
        self._cancel_btn.setVisible(False)
        self._progress_widget.setVisible(False)

    def set_clustering_metrics(self, text: str) -> None:
        self._clustering_tab.set_metrics(text)

    @Slot(int, int)
    def set_progress_info(self, val, total):
        self._progress.setRange(0, total)
        self._progress.setValue(val)

    def get_pixel_size(self) -> float:
        """Return pixel size in μm/px from the active segmentation tab, defaulting to 1.0."""
        current = self._seg_tabs.currentWidget()
        for tab in (current, self._instanseg_tab, self._mesmer_tab, self._maskrcnn_tab,
                    self._hoverfast_tab):
            if hasattr(tab, "_pixel_size"):
                try:
                    return float(tab._pixel_size.text() or 1.0)
                except (ValueError, AttributeError):
                    pass
        return 1.0
