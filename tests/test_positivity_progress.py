"""Progress stays visible while streamed positivity results are applied."""

import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opal_studio.channel_model import ChannelListModel
from opal_studio.main_window import MainWindow
from opal_studio.widgets.operations_panel import OperationsPanel


class PositivityProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        model = ChannelListModel()
        self.panel = OperationsPanel(model)
        status = SimpleNamespace(showMessage=lambda *args: None)
        self.window = SimpleNamespace(
            _ops_panel=self.panel, _channel_model=model,
            _seg_preview_channel_idx=-1, _status=status,
            statusBar=lambda: status)
        self.panel._progress_widget.setVisible(True)
        self.panel._pos_run_btn.setEnabled(False)
        self.panel.set_progress_info(0, 100)

    def tearDown(self):
        self.panel.deleteLater()
        self.app.processEvents()

    def deliver(self, marker, positivity=True):
        MainWindow._on_segmentation_complete(
            self.window, np.ones((4, 4), dtype=np.int32), marker,
            positivity, QColor('red'), {}, marker if positivity else None,
            False, -1, np.array([0, 2], dtype=np.int16) if positivity else None)

    def test_marker_results_and_updates_do_not_finish_the_run(self):
        for percent, marker in [(25, 'CD3'), (50, 'CD8'), (75, 'CD3')]:
            self.panel.set_progress_info(percent, 100)
            self.deliver(marker)
            self.assertFalse(self.panel._progress_widget.isHidden())
            self.assertFalse(self.panel._pos_run_btn.isEnabled())
            self.assertEqual(self.panel._progress.value(), percent)
        MainWindow._on_operation_complete(self.window, 2)
        self.assertTrue(self.panel._progress_widget.isHidden())
        self.assertTrue(self.panel._pos_run_btn.isEnabled())

    def test_ordinary_segmentation_still_finishes(self):
        self.deliver('Segmentation', positivity=False)
        self.assertTrue(self.panel._progress_widget.isHidden())

    def test_error_still_clears_progress(self):
        self.deliver('CD3')
        with patch('opal_studio.main_window.QMessageBox.critical'):
            MainWindow._on_segmentation_error(self.window, 'Test error')
        self.assertTrue(self.panel._progress_widget.isHidden())
        self.assertTrue(self.panel._pos_run_btn.isEnabled())


if __name__ == '__main__':
    unittest.main()
