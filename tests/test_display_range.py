"""The limits slider spans a channel's full intensity range and starts at its percentiles."""

import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opal_studio.main_window import DISPLAY_PERCENTILES, display_range, restored_limits


class DisplayRangeTests(unittest.TestCase):
    def test_range_is_full_and_limits_start_at_percentiles(self):
        data = np.arange(10_001, dtype=np.uint16).reshape(1, -1)
        data_min, data_max, range_min, range_max = display_range(data)
        self.assertEqual((data_min, data_max), (0.0, 10_000.0))
        low, high = np.percentile(data, DISPLAY_PERCENTILES)
        self.assertAlmostEqual(range_min * data_max, low)
        self.assertAlmostEqual(range_max * data_max, high)

    def test_bright_outlier_is_reachable_but_does_not_set_the_start(self):
        data = np.zeros((100, 100), dtype=np.uint16)
        data[:, :50] = np.arange(50) * 20
        data[0, 0] = 40_000
        data_min, data_max, _, range_max = display_range(data)
        self.assertEqual(data_max, 40_000.0)
        self.assertLess(range_max * data_max, 1_000)

    def test_near_empty_channel_still_shows_its_signal(self):
        data = np.zeros((1000, 1000), dtype=np.float32)
        data[:3, :3] = [[5, 6, 7]] * 3
        data[5, 5] = np.nan
        data_min, data_max, range_min, range_max = display_range(data)
        self.assertEqual((data_min, data_max), (0.0, 7.0))
        self.assertEqual(range_min, 0.0)
        self.assertGreater(range_max, 5 / 7)

    def test_constant_and_empty_channels(self):
        self.assertEqual(display_range(np.full((4, 4), 3.0)), (3.0, 4.0, 0.0, 1.0))
        self.assertEqual(display_range(np.full((4, 4), np.nan)), (0.0, 1.0, 0.0, 1.0))


class RestoredLimitsTests(unittest.TestCase):
    ranges = (0.0, 1000.0, 0.1, 0.5)

    def test_full_range_limits_are_kept(self):
        entry = {"range_min": 0.2, "range_max": 0.3, "range_basis": "full",
                 "data_min": 0.0, "data_max": 1000.0}
        self.assertEqual(restored_limits(entry, self.ranges), (0.0, 1000.0, 0.2, 0.3))

    def test_saved_full_resolution_range_and_limit_intensities_are_kept(self):
        # Saved after the range was widened to 2000; the reloaded range is 1000.
        entry = {"range_min": 0.0, "range_max": 0.25, "range_basis": "full",
                 "data_min": 0.0, "data_max": 2000.0}
        data_min, data_max, low, high = restored_limits(entry, self.ranges)
        self.assertEqual((data_min, data_max, low), (0.0, 2000.0, 0.0))
        self.assertAlmostEqual(high * data_max, 500)

    def test_older_limits_are_converted_from_the_percentile_range(self):
        # Limits at 0..1 covered the percentile range, 100..500 here.
        self.assertEqual(restored_limits({}, self.ranges), (0.0, 1000.0, 0.1, 0.5))
        entry = {"range_min": 0.25, "range_max": 0.75}
        _, _, low, high = restored_limits(entry, self.ranges)
        self.assertAlmostEqual(low * 1000, 200)
        self.assertAlmostEqual(high * 1000, 400)


class WidenDataRangeTests(unittest.TestCase):
    def test_limits_keep_their_intensities(self):
        from PySide6.QtGui import QColor
        from opal_studio.channel_model import Channel, ChannelListModel
        model = ChannelListModel()
        model.set_channels([Channel(name='A_CD3', color=QColor('red'), data_min=0.0,
                                    data_max=1000.0, range_min=0.1, range_max=0.5)])
        changed = []
        model.dataChanged.connect(lambda *args: changed.append(args))
        model.widen_data_range(0, 0.0, 4000.0)
        ch = model.channel(0)
        self.assertEqual((ch.data_min, ch.data_max), (0.0, 4000.0))
        self.assertAlmostEqual(ch.range_min * 4000, 100)
        self.assertAlmostEqual(ch.range_max * 4000, 500)
        self.assertEqual(len(changed), 1)
        # A narrower range leaves the channel as it is.
        model.widen_data_range(0, 10.0, 3000.0)
        self.assertEqual((ch.data_min, ch.data_max), (0.0, 4000.0))
        self.assertEqual(len(changed), 1)


if __name__ == '__main__':
    unittest.main()
