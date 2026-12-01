"""Regression checks for batched raw-count positivity inference.

Run with: python -m unittest discover -s tests -p test_positivity.py
"""

import sys
import unittest
from pathlib import Path
from queue import Queue
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opal_studio.positivity import load_positivity_model, make_positivity_batch, remove_hot_pixels
from opal_studio.segmentation_engine import run_positivity_task


def reference_hot_pixels(markers, threshold=50.0):
    """CellMarkerPositivity's preprocessing.remove_hot_pixels, on a whole stack."""
    from scipy import ndimage
    markers = np.asarray(markers, dtype=np.float32)
    footprint = np.ones((3, 3, 1), dtype=bool)
    footprint[1, 1, 0] = False
    neighbour_max = ndimage.maximum_filter(markers, footprint=footprint, mode="mirror")
    return np.where(markers - neighbour_max > threshold, neighbour_max, markers)


def reference_sample(markers, cells, cell_id, centre, z, crop, n_side, other):
    """Original one-cell-at-a-time crop construction, in the notebook's (X, Y) layout."""
    y = min(max(int(centre[0]) - crop // 2, 0), cells.shape[0] - crop)
    x = min(max(int(centre[1]) - crop // 2, 0), cells.shape[1] - crop)
    wanted = np.arange(z - n_side, z + n_side + 1)
    exists = (wanted >= 0) & (wanted < markers.shape[2])
    planes = np.zeros((crop, crop, 2 * n_side + 1), np.float32)
    planes[..., exists] = markers[y:y + crop, x:x + crop, wanted[exists]]
    labels = cells[y:y + crop, x:x + crop]
    stack = [planes, (labels == cell_id)[..., None]]
    if other:
        stack.append(((labels > 0) & (labels != cell_id))[..., None])
    return np.swapaxes(np.concatenate(stack, axis=-1).astype(np.float32), 0, 1)


class PositivityTests(unittest.TestCase):
    def test_hot_pixels_match_the_notebook_filter(self):
        rng = np.random.default_rng(7)
        stack = rng.integers(0, 40, (20, 30, 3)).astype(np.uint16)
        stack[5, 7, 0] = 900                # inside the image
        stack[0, 0, 1] = 900                # corner, mirrored
        stack[10, 10, 2] = stack[10, 11, 2] = 900   # two together are not hot
        expected = reference_hot_pixels(stack)
        for z in range(3):
            np.testing.assert_array_equal(remove_hot_pixels(stack[..., z]), expected[..., z])
        self.assertLess(expected[5, 7, 0], 900)
        self.assertLess(expected[0, 0, 1], 900)
        self.assertEqual(expected[10, 10, 2], 900)

    def test_hot_pixels_stay_exact_in_integer_images(self):
        # No wrap-around in unsigned subtraction, and the values fit the type.
        plane = np.array([[60000, 0, 0], [0, 0, 0], [0, 0, 65535]], dtype=np.uint16)
        cast = remove_hot_pixels(plane).astype(np.uint16)
        np.testing.assert_array_equal(cast, np.zeros((3, 3), dtype=np.uint16))

    def test_hot_pixels_reject_non_finite_data(self):
        with self.assertRaises(ValueError):
            remove_hot_pixels(np.array([[0.0, np.nan], [0.0, 0.0]], dtype=np.float32))

    def test_custom_layer_is_offered_under_its_saved_name(self):
        loaded = {}

        def load_model(path, **kwargs):
            loaded.update(kwargs, path=path)
            return 'model'

        fake_tf = SimpleNamespace(keras=SimpleNamespace(
            layers=SimpleNamespace(Layer=object),
            models=SimpleNamespace(load_model=load_model)))
        self.assertEqual(load_positivity_model(fake_tf, 'test.h5'), 'model')
        self.assertFalse(loaded['compile'])
        self.assertIn('CellMarker>GroupNormalization', loaded['custom_objects'])

    def test_crops_have_x_as_first_axis(self):
        markers = np.arange(10 * 12, dtype=np.float32).reshape(10, 12, 1)
        cells = np.ones((10, 12), dtype=np.int32)
        batch = make_positivity_batch(markers, cells, np.array([1]), np.array([[2, 3]]),
                                      0, 4, 0, False)
        np.testing.assert_array_equal(batch[0, ..., 0], markers[2:6, 3:7, 0].T)

    def test_batches_match_original_crops_exactly(self):
        rng = np.random.default_rng(4)
        crop = 8
        cells = rng.choice([0, 3, 19, 104], (13, 17))
        ids = np.array([3, 19, 104, 3])
        centres = np.array([[0, 0], [12, 16], [6, 8], [2, 10]])
        origins = np.clip(centres - crop // 2, 0, np.array(cells.shape) - crop)
        for dtype in (np.uint16, np.float32):
            for channels in (1, 3, 7):
                markers = rng.integers(0, 60000, (13, 17, channels)).astype(dtype)
                if dtype == np.float32:
                    markers = markers / 7 - 123  # preserve fractions and negative values too
                for n_side in (0, 2):
                    for other in (False, True):
                        for z in range(channels):
                            with self.subTest(dtype=dtype, channels=channels,
                                              n_side=n_side, other=other, z=z):
                                actual = make_positivity_batch(
                                    markers, cells, ids, origins, z, crop, n_side, other)
                                expected = np.stack([
                                    reference_sample(markers, cells, cell_id, centre,
                                                     z, crop, n_side, other)
                                    for cell_id, centre in zip(ids, centres)])
                                np.testing.assert_array_equal(actual, expected)
                                self.assertEqual(actual.dtype, np.float32)

    def test_prefetch_and_oom_retries_keep_every_cell_in_order(self):
        from scipy import ndimage

        rng = np.random.default_rng(2)
        markers = rng.integers(0, 400, (19, 23, 3), dtype=np.uint16)
        cells = np.zeros((19, 23), np.int32)
        cells[::2, ::2] = np.arange(1, cells[::2, ::2].size + 1).reshape(
            cells[::2, ::2].shape) * 3
        ids = np.unique(cells)[1:][1::2]  # sparse labels and a selected area
        centres = np.asarray(ndimage.center_of_mass(cells > 0, cells, ids)).astype(np.int32)
        seen = []
        attempted_sizes = []

        class OutOfMemory(Exception):
            pass

        class Model:
            input_shape = (None, 8, 8, 7)

            def __call__(self, batch, training):
                if training:
                    raise AssertionError('Inference must disable training')
                attempted_sizes.append(len(batch))
                if len(batch) > 16:
                    raise OutOfMemory()
                seen.append(batch.copy())
                return (batch[:, 0, 0, 2] >= 200).astype(np.float32)[:, None]

        fake_tf = ModuleType("tensorflow")
        fake_tf.__dict__.update(
            config=SimpleNamespace(list_physical_devices=lambda _: []),
            keras=SimpleNamespace(layers=SimpleNamespace(Layer=object),
                                  models=SimpleNamespace(load_model=lambda *a, **k: Model())),
            function=lambda **kwargs: lambda fn: fn,
            TensorSpec=lambda *a, **k: None,
            float32=np.float32,
            errors=SimpleNamespace(ResourceExhaustedError=OutOfMemory))
        queue = Queue()
        filtered = reference_hot_pixels(markers)
        with patch.dict(sys.modules, {'tensorflow': fake_tf}):
            run_positivity_task(queue, {'model_path': 'test.h5', 'batch_size': 35,
                                        'cell_ids': ids},
                                {'labels': cells, 'markers': markers})
        messages = []
        while not queue.empty():
            messages.append(queue.get_nowait())
        self.assertFalse([m for m in messages if m['type'] == 'error'], messages)
        progress = [m for m in messages if m['type'] == 'progress']
        completed = [m['completed'] for m in progress]
        self.assertEqual(completed[0], 0)
        self.assertEqual(completed[-1], len(ids) * 3)
        self.assertTrue(all(m['total'] == len(ids) * 3 for m in progress))
        self.assertTrue(all(a < b for a, b in zip(completed, completed[1:])))
        self.assertTrue(any(0 < value < len(ids) for value in completed))
        messages = [m for m in messages if m['type'] != 'progress']
        self.assertEqual([m['type'] for m in messages], ['channel'] * 3 + ['done'])
        self.assertTrue(any(size > 16 for size in attempted_sizes))
        expected_channels = []
        for z, message in enumerate(messages[:-1]):
            expected = np.stack([reference_sample(filtered, cells, cell_id, centre,
                                                  z, 8, 2, True)
                                 for cell_id, centre in zip(ids, centres)])
            expected_channels.append(expected)
            calls = np.where(expected[:, 0, 0, 2] >= 200, 2, 1)
            np.testing.assert_array_equal(message['lut'][ids], calls)
            excluded = np.setdiff1d(np.unique(cells), ids)
            np.testing.assert_array_equal(message['lut'][excluded], 0)
        np.testing.assert_array_equal(np.concatenate(seen), np.concatenate(expected_channels))


if __name__ == '__main__':
    unittest.main()
