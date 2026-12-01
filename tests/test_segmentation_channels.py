"""Channel selection in the Cellpose and InstanSeg tabs."""

import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import sys
import unittest
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opal_studio.channel_model import Channel, ChannelListModel
from opal_studio.widgets.operations_panel import CellposeTab, ClusteringTab, InstanSegTab

app = QApplication.instance() or QApplication([])


def make_model():
    model = ChannelListModel()
    model.set_channels([Channel(name=name, color=QColor('red'), index=i)
                        for i, name in enumerate(['DNA1', 'CD45', 'Ecad'])])
    return model


class CellposeChannelsTests(unittest.TestCase):
    def setUp(self):
        self.tab = CellposeTab(make_model())
        self.runs = []
        self.tab.runRequested.connect(self.runs.append)
        self.tab.show()

    def test_cyto_models_take_a_membrane_and_an_optional_nuclear_channel(self):
        self.assertTrue(self.tab._channel_combo.isVisible())
        self.assertFalse(self.tab._membrane_combo.isVisible())
        for name in ('cyto', 'cyto2', 'cyto3'):
            self.tab._model_combo.setCurrentText(name)
            self.assertFalse(self.tab._channel_combo.isVisible())
            self.assertTrue(self.tab._membrane_combo.isVisible())
            self.assertTrue(self.tab._nuclear_combo.isVisible())
        self.tab._membrane_combo.setCurrentText('Ecad')
        self.tab._nuclear_combo.setCurrentText('DNA1')
        self.tab._on_run()
        self.tab._nuclear_combo.setCurrentText('None')
        self.tab._on_run()
        self.assertEqual([run['channel_indices'] for run in self.runs], [[2, 0], [2]])

    def test_changing_the_model_resets_its_parameters(self):
        self.assertEqual(self.tab._diameter.text(), '6.5')
        for name in ('cyto', 'cyto2', 'cyto3'):
            self.tab._diameter.setText('12')
            self.tab._flow_threshold.setText('0.9')
            self.tab._cellprob_threshold.setText('2')
            self.tab._model_combo.setCurrentText('nuclei')
            self.tab._model_combo.setCurrentText(name)
            self.assertEqual((self.tab._diameter.text(), self.tab._cellprob_threshold.text(),
                              self.tab._flow_threshold.text()), ('30', '0.0', '0.4'))
        self.tab._model_combo.setCurrentText('nuclei')
        self.assertEqual(self.tab._diameter.text(), '6.5')

    def test_nuclei_model_takes_one_channel(self):
        self.tab._model_combo.setCurrentText('nuclei')
        self.tab._channel_combo.setCurrentText('CD45')
        self.tab._on_run()
        self.assertEqual(self.runs[-1]['channel_indices'], [1])


class InstanSegChannelsTests(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        self.tab = InstanSegTab(self.model)
        self.runs = []
        self.tab.runRequested.connect(self.runs.append)
        self.combo = self.tab._channels_combo

    def test_checked_channels_are_sent_together(self):
        self.assertEqual(self.combo.checked_texts(), ['DNA1'])
        self.tab._model_combo.setCurrentText('fluorescence_nuclei_and_cells')
        self.combo.set_checked(['DNA1', 'Ecad'])
        self.assertEqual(self.combo.lineEdit().text(), 'DNA1, Ecad')
        self.tab._on_run()
        self.assertEqual(self.runs[-1]['channel_indices'], [0, 2])

    def test_new_channels_are_listed_and_the_selection_is_kept(self):
        self.combo.set_checked(['CD45'])
        self.model.add_channel(Channel(name='CD45_Filter', color=QColor('red'), index=-1,
                                       is_processed=True))
        self.assertIn('CD45_Filter', [self.combo.itemText(r) for r in range(self.combo.count())])
        self.assertEqual(self.combo.checked_texts(), ['CD45'])

    def test_brightfield_is_never_combined_with_channels(self):
        self.model.has_brightfield = True
        self.tab._refresh_channels()
        self.combo.model().item(self.combo.count() - 1).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(self.combo.checked_texts(), ['Brightfield (RGB)'])
        models = [self.tab._model_combo.itemText(i) for i in range(self.tab._model_combo.count())]
        self.assertEqual(models, ['brightfield_nuclei'])
        self.combo.model().item(0).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(self.combo.checked_texts(), ['DNA1'])

    def test_single_channel_model_keeps_the_channel_checked_last(self):
        self.assertEqual(self.tab._model_combo.currentText(), 'single_channel_nuclei')
        self.assertFalse(self._buttons()[0].isEnabled())
        self.combo.model().item(2).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(self.combo.checked_texts(), ['Ecad'])
        self.combo.model().item(1).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(self.combo.checked_texts(), ['CD45'])

    def test_switching_to_a_single_channel_model_keeps_the_visible_channel(self):
        self.tab._model_combo.setCurrentText('fluorescence_nuclei_and_cells')
        self.assertTrue(self._buttons()[0].isEnabled())
        self.combo.set_checked(['DNA1', 'CD45', 'Ecad'])
        for row, visible in enumerate([False, False, True]):
            self.model.channel(row).visible = visible
        self.tab._model_combo.setCurrentText('single_channel_nuclei')
        self.assertEqual(self.combo.checked_texts(), ['Ecad'])
        self.assertFalse(self._buttons()[0].isEnabled())

    def test_with_no_checked_channel_visible_the_visible_one_is_used(self):
        self.tab._model_combo.setCurrentText('fluorescence_nuclei_and_cells')
        self.combo.set_checked(['DNA1', 'CD45'])
        for row, visible in enumerate([False, False, True]):
            self.model.channel(row).visible = visible
        self.tab._model_combo.setCurrentText('single_channel_nuclei')
        self.assertEqual(self.combo.checked_texts(), ['Ecad'])

    def test_all_and_none_leave_out_brightfield(self):
        self.model.has_brightfield = True
        self.tab._refresh_channels()
        self.tab._model_combo.setCurrentText('fluorescence_nuclei_and_cells')
        all_btn, none_btn = self._buttons()
        all_btn.click()
        self.assertEqual(self.combo.checked_texts(), ['DNA1', 'CD45', 'Ecad'])
        none_btn.click()
        self.assertEqual(self.combo.checked_texts(), [])

    def _buttons(self):
        from PySide6.QtWidgets import QPushButton
        buttons = {b.text(): b for b in self.combo.parentWidget().findChildren(QPushButton)}
        return buttons['All'], buttons['None']

    def test_nothing_checked_does_not_run(self):
        self.combo.set_checked([])
        from unittest.mock import patch
        with patch('opal_studio.widgets.operations_panel.QMessageBox.information'):
            self.tab._on_run()
        self.assertEqual(self.runs, [])


class ClusteringChannelsTests(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        self.model.add_channel(Channel(name='Cells', color=QColor('red'), is_mask=True,
                                       mask_data=None))
        self.tab = ClusteringTab(self.model)
        self.runs = []
        self.tab.runRequested.connect(self.runs.append)
        self.combo = self.tab._channels_combo

    def test_all_channels_start_checked_and_masks_are_not_listed(self):
        self.assertEqual(self.combo.texts(), ['DNA1', 'CD45', 'Ecad'])
        self.assertEqual(self.combo.checked_texts(), ['DNA1', 'CD45', 'Ecad'])

    def test_checked_channels_are_clustered_and_kept_on_refresh(self):
        self.combo.set_checked(['CD45', 'Ecad'])
        self.model.add_channel(Channel(name='Ecad_Filter', color=QColor('red'), index=-1,
                                       is_processed=True))
        self.assertEqual(self.combo.checked_texts(), ['CD45', 'Ecad'])
        self.tab._on_run()
        self.assertEqual(self.runs[-1]['selected_channels'], [1, 2])

    def test_all_and_none(self):
        from PySide6.QtWidgets import QPushButton
        buttons = {b.text(): b for b in self.combo.parentWidget().findChildren(QPushButton)}
        buttons['None'].click()
        self.assertEqual(self.combo.checked_texts(), [])
        buttons['All'].click()
        self.assertEqual(self.combo.checked_texts(), ['DNA1', 'CD45', 'Ecad'])


if __name__ == '__main__':
    unittest.main()
