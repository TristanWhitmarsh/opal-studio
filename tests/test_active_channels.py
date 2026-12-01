"""The active checkbox: its defaults, its row and what positivity does with it."""

import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QCheckBox, QMessageBox
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opal_studio.channel_model import Channel, ChannelListModel, default_active
from opal_studio.main_window import MainWindow, expand_labels_watershed, instance_labels
from opal_studio.widgets.channel_panel import ChannelPanel
from opal_studio.widgets.operations_panel import OperationsPanel


def marker(name, index, **kwargs):
    return Channel(name=name, color=QColor('red'), index=index, **kwargs)


class DefaultActiveTests(unittest.TestCase):
    def test_notebook_rule_for_metal_marker_names(self):
        names = ['141Pr_aSMA', '80ArAr', '142Nd_Empty', '143Nd_', '144Nd_ empty ', '145Nd_CD3']
        self.assertEqual(default_active(names), [True, False, False, False, False, True])

    def test_other_naming_conventions_stay_active(self):
        self.assertEqual(default_active(['DAPI', 'CD3', 'CD8']), [True, True, True])


class ActiveRowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.model = ChannelListModel()
        self.panel = ChannelPanel(self.model)
        self.model.set_channels([
            marker('A_CD3', 0),
            marker('CLAHE', -1, is_processed=True, active=False),
            marker('Cells', -1, is_mask=True),
            marker('Region', 0, is_region=True),
        ])
        self.panel._rebuild()

    def tearDown(self):
        self.panel.deleteLater()
        self.app.processEvents()

    def test_image_channels_have_a_checkbox_and_it_comes_first(self):
        rows = self.panel._row_widgets
        for row in rows[:2]:
            self.assertIsInstance(row.layout().itemAt(0).layout().itemAt(0).widget(), QCheckBox)
        for row in rows[2:]:
            self.assertEqual(row.findChildren(QCheckBox), [])

    def test_stain_channel_has_no_checkbox(self):
        stain = marker('Hematoxylin', -1, deconvolution='hematoxylin')
        self.assertFalse(stain.can_be_active)

    def test_added_channel_starts_unticked_and_can_be_ticked(self):
        box = self.panel._row_widgets[1].active_box
        self.assertFalse(box.isChecked())
        box.click()
        self.assertTrue(self.model.channel(1).active)

    def test_generated_channel_is_inactive(self):
        window = SimpleNamespace(
            _ops_panel=SimpleNamespace(stop_loading=lambda: None), _channel_model=self.model,
            _status=SimpleNamespace(showMessage=lambda *args: None))
        MainWindow._on_preprocessing_complete(
            window, 'A_CD3', '_Filter', np.zeros((2, 2), np.float32), (0.0, 1.0, 0.0, 1.0))
        added = self.model.channel(self.model.rowCount() - 1)
        self.assertTrue(added.is_processed)
        self.assertFalse(added.active)

    def test_checkbox_drives_the_model_without_redrawing(self):
        redraws = []
        self.model.channels_changed.connect(lambda: redraws.append(1))
        box = self.panel._row_widgets[0].active_box
        box.click()
        self.assertFalse(self.model.channel(0).active)
        self.assertEqual(redraws, [])

    def test_eye_still_updates_on_a_row_with_a_checkbox(self):
        self.model.setData(self.model.index(0), False, ChannelListModel.VisibleRole)
        self.assertFalse(self.panel._row_widgets[0].eye_btn.isChecked())
        self.assertTrue(self.panel._row_widgets[0].active_box.isChecked())

    def test_model_change_updates_the_checkbox(self):
        self.model.setData(self.model.index(0), False, ChannelListModel.ActiveRole)
        self.assertFalse(self.panel._row_widgets[0].active_box.isChecked())


class ThresholdInactiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.model = ChannelListModel()
        self.ops = OperationsPanel(self.model)
        self.labels = np.array([[1, 2], [3, 0]], dtype=np.int32)
        self.model.set_channels([
            marker('A_CD3', 0),
            marker('B_Empty', 1, active=False),
            marker('C_CD8', 2),
            marker('Cells', -1, is_mask=True, mask_data=self.labels),
        ])
        status = SimpleNamespace(showMessage=lambda *args: None)
        self.window = SimpleNamespace(
            _ops_panel=self.ops, _channel_model=self.model, _status=status,
            _cached_contours=lambda labels: None)
        self.ops._thresh_tab.applyThresholdRequested.connect(
            lambda params: MainWindow._apply_threshold_positivity(self.window, params))

    def tearDown(self):
        self.ops.deleteLater()
        self.app.processEvents()

    def test_inactive_layer_is_all_negative_and_in_channel_order(self):
        means = np.array([0, 10, 20, 30], dtype=np.float32)
        ids = np.array([1, 2])                    # cell 3 is outside the area
        self.ops._thresh_tab.receive_means(
            self.labels, {0: means, 2: means}, {0: 15.0, 2: 15.0}, 3, ids, [1])
        layers = [self.model.channel(i) for i in range(4, self.model.rowCount())]
        self.assertEqual([c.source_marker for c in layers], ['A_CD3', 'B_Empty', 'C_CD8'])
        np.testing.assert_array_equal(layers[1].pos_lut, [0, 1, 1, 0])
        np.testing.assert_array_equal(layers[0].pos_lut, [0, 1, 2, 0])

    def test_slider_leaves_an_inactive_layer_alone(self):
        means = np.array([0, 10, 20, 30], dtype=np.float32)
        self.ops._thresh_tab.receive_means(
            self.labels, {0: means}, {0: 15.0}, 3, np.array([1, 2, 3]), [1])
        row = next(i for i in range(self.model.rowCount())
                   if self.model.channel(i).source_marker == 'B_Empty')
        self.model.setData(self.model.index(row), True, ChannelListModel.SelectedRole)
        self.assertIsNone(self.ops._thresh_tab._get_active_ch_idx())


class InstanceLabelsTests(unittest.TestCase):
    def mask(self, mask_data, processed_data=None):
        return SimpleNamespace(mask_data=mask_data, processed_data=processed_data)

    def test_cells_meeting_at_a_corner_stay_apart(self):
        binary = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=np.int32)
        self.assertEqual(instance_labels(self.mask(binary)).max(), 2)

    def test_binary_value_other_than_one_is_still_binary(self):
        binary = np.array([[255, 0, 255]], dtype=np.uint8)
        self.assertEqual(instance_labels(self.mask(binary)).max(), 2)

    def test_stored_ids_win_and_label_maps_are_kept(self):
        ids = np.array([[4, 9]], dtype=np.int32)
        self.assertIs(instance_labels(self.mask(np.ones((1, 2), np.int32), ids)), ids)
        self.assertIs(instance_labels(self.mask(ids)), ids)

    def test_empty_mask_stays_empty(self):
        self.assertEqual(instance_labels(self.mask(np.zeros((2, 2), np.int32))).max(), 0)

    def test_expanded_binary_mask_recovers_exactly_the_expanded_cells(self):
        from skimage.segmentation import expand_labels
        rng = np.random.default_rng(0)
        seeds = np.zeros((200, 200), np.int32)
        points = rng.integers(0, 200, (300, 2))
        seeds[points[:, 0], points[:, 1]] = np.arange(1, 301)
        cells = expand_labels(seeds, distance=3)
        for pixels in (1, 6):
            grown = expand_labels_watershed(cells, pixels).astype(np.int32)
            found = instance_labels(self.mask((grown > 0).astype(np.int32)))
            # One object per cell: nothing merged, split or left as a stray pixel.
            foreground = grown > 0
            pairs = np.unique(np.stack([found[foreground], grown[foreground]]), axis=1)
            self.assertEqual(pairs.shape[1], len(np.unique(grown)) - 1)
            self.assertEqual(found.max(), pairs.shape[1])


class NoActiveChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_refuses_before_clearing_existing_layers(self):
        model = ChannelListModel()
        ops = OperationsPanel(model)
        labels = np.ones((2, 2), dtype=np.int32)
        existing = marker('old', -1, is_cell_mask=True, mask_data=labels)
        model.set_channels([marker('A_CD3', 0, active=False),
                            marker('Cells', -1, is_mask=True, mask_data=labels), existing])
        window = SimpleNamespace(_ops_panel=ops, _channel_model=model)
        with patch.object(QMessageBox, 'warning') as warning:
            self.assertIsNone(MainWindow._start_positivity(window, {'mask_index': 1}))
        warning.assert_called_once()
        self.assertEqual(model.rowCount(), 3)
        ops.deleteLater()
        self.app.processEvents()


if __name__ == '__main__':
    unittest.main()
