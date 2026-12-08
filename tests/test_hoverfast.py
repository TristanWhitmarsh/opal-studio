"""HoverFast: the weights reader, the tiling, the input rules and the GUI tab.

The network itself is replaced by a stand-in that marks the dark pixels as
nucleus, so the tiling and stitching are tested without the weights or a GPU.
With the weights installed, one more test runs the real model.

Run with pytest, or directly::

    python tests/test_hoverfast.py
"""

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from opal_studio import hoverfast_segmentation as hf  # noqa: E402
from opal_studio.hoverfast.model import read_safetensors  # noqa: E402


def _write_safetensors(path, tensors: dict, metadata: dict):
    header, offset, blobs = {"__metadata__": metadata}, 0, []
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        dtype = {np.dtype(np.float32): "F32", np.dtype(np.float16): "F16",
                 np.dtype(np.int64): "I64"}[arr.dtype]
        header[name] = {"dtype": dtype, "shape": list(arr.shape),
                        "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        blobs.append(raw)
    head = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def _blobs(h, w, centres, radius):
    """A white RGB image with dark round nuclei."""
    yy, xx = np.mgrid[:h, :w]
    rgb = np.ones((h, w, 3), np.float32)
    for cy, cx in centres:
        rgb[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2] = 0.2
    return rgb


class _Dark:
    """Stands in for the network: nucleus wherever the input is dark."""

    def __init__(self):
        self.tiles = 0

    def __call__(self, model, batch, device):
        self.tiles += len(batch)
        masks = batch.mean(axis=3) < 0.5
        maps = np.zeros((len(batch), 2) + batch.shape[1:3], np.float32)
        return masks, maps


class SafetensorsTests(unittest.TestCase):
    def test_round_trip(self):
        tensors = {"a.weight": np.arange(6, dtype=np.float32).reshape(2, 3),
                   "b.bias": np.array([1.5, -2], np.float16),
                   "c.count": np.array(7, np.int64)}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "w.safetensors")
            _write_safetensors(path, tensors, {"config": "{}"})
            state, meta = read_safetensors(path)
        self.assertEqual(meta, {"config": "{}"})
        self.assertEqual(set(state), set(tensors))
        for name, arr in tensors.items():
            self.assertIsInstance(state[name], torch.Tensor)
            np.testing.assert_array_equal(state[name].numpy(), arr)
            self.assertEqual(state[name].numpy().dtype, arr.dtype)


class TilingTests(unittest.TestCase):
    def setUp(self):
        self._predict, self._load = hf._predict, None
        import opal_studio.hoverfast.model as m
        self._model_mod, self._load = m, m.load
        m.load = lambda path, device: torch.nn.Identity()
        self.fake = _Dark()
        hf._predict = self.fake

    def tearDown(self):
        hf._predict = self._predict
        self._model_mod.load = self._load

    def test_positions_cover_and_shares_partition(self):
        for length in (900, 1024, 1025, 3000):
            starts = hf._positions(length, 1024, 1024 - hf.OVERLAP)
            self.assertEqual(starts[0], 0)
            self.assertEqual(starts[-1] + min(1024, length), max(length, min(1024, length)))
            shares = hf._shares(starts, 1024)
            for (a0, a1), (b0, _) in zip(shares, shares[1:]):
                self.assertEqual(a1, b0)

    def test_every_nucleus_once_across_tiles(self):
        # Nuclei on a grid, many of them straddling the seams between tiles.
        centres = [(y, x) for y in range(30, 2300, 70) for x in range(30, 2300, 70)]
        rgb = _blobs(2300, 2300, centres, 12)
        labels = hf.segment(rgb, "unused", 0.25, device="cpu")
        self.assertGreater(self.fake.tiles, 1)
        self.assertEqual(labels.shape, (2300, 2300))
        self.assertEqual(labels.max(), len(centres))
        for cy, cx in centres:
            lab = labels[cy, cx]
            self.assertGreater(lab, 0)
            # One label covers the whole nucleus, and nothing else.
            self.assertEqual(np.unique(labels[cy - 10:cy + 11, cx - 10:cx + 11]).tolist()[-1], lab)
        self.assertEqual(np.unique(labels).size, len(centres) + 1)

    def test_rescales_to_40x_and_back(self):
        centres = [(40, 40), (40, 160), (160, 100)]
        rgb = _blobs(200, 200, centres, 8)
        labels = hf.segment(rgb, "unused", 0.5, device="cpu")   # 20x: magnified 2x
        self.assertEqual(labels.shape, (200, 200))
        self.assertEqual(labels.max(), 3)
        for cy, cx in centres:
            self.assertGreater(labels[cy, cx], 0)

    def test_min_area(self):
        rgb = _blobs(300, 300, [(80, 80)], 15)
        rgb = np.minimum(rgb, _blobs(300, 300, [(200, 200)], 3))
        labels = hf.segment(rgb, "unused", 0.25, min_area_um2=5.0, device="cpu")
        self.assertEqual(labels.max(), 1)       # the 3-px dot is under 5 µm² (80 px)
        self.assertGreater(labels[80, 80], 0)

    def test_progress_and_stop(self):
        rgb = _blobs(2000, 2000, [(500, 500)], 10)
        seen = []
        hf.segment(rgb, "unused", 0.25, device="cpu",
                   on_tile=lambda done, total, *rest: seen.append((done, total)))
        self.assertEqual([d for d, _ in seen], list(range(1, len(seen) + 1)))
        self.assertEqual(seen[-1][0], seen[-1][1])
        self.assertIsNone(hf.segment(rgb, "unused", 0.25, device="cpu", should_stop=lambda: True))


class InputRuleTests(unittest.TestCase):
    def test_rgb_only(self):
        from opal_studio.core.dataset import check_inputs
        check_inputs("hoverfast", "Cross-tissue H&E", [], rgb=True)
        with self.assertRaisesRegex(ValueError, "brightfield RGB"):
            check_inputs("hoverfast", "Cross-tissue H&E", ["DNA"], rgb=False)

    def test_listed(self):
        from opal_studio import model_store as ms
        from opal_studio.core import models, segment
        self.assertIn("hoverfast", segment.METHODS)
        self.assertEqual(segment.DEFAULT_MODELS["hoverfast"], "Cross-tissue H&E")
        names = [name for name, _ in models.catalog("hoverfast")]
        self.assertIn("Cross-tissue H&E", names)
        spec = ms.MODELS["hoverfast/cross_tissue"]
        self.assertTrue(spec.filename.endswith(".safetensors") and spec.md5)


class TabTests(unittest.TestCase):
    def test_offers_only_the_brightfield_scan(self):
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QApplication
        from opal_studio.channel_model import Channel, ChannelListModel
        from opal_studio.widgets.operations_panel import HoverFastTab
        QApplication.instance() or QApplication([])
        model = ChannelListModel()
        model.set_channels([Channel(name="DNA", color=QColor("red"), index=0)])
        tab = HoverFastTab(model)
        self.assertEqual(tab._channel_combo.count(), 0)
        self.assertFalse(tab._run_btn.isEnabled())
        model.has_brightfield = True
        tab._refresh_channels()
        self.assertEqual(tab._channel_combo.currentData(), -1)
        got = []
        tab.runRequested.connect(got.append)
        tab._run_btn.click()
        self.assertEqual(got[0]["method"], "hoverfast")
        self.assertEqual(got[0]["channel_indices"], [-1])
        self.assertEqual(got[0]["stain"], "he")


class RealModelTests(unittest.TestCase):
    def test_finds_nuclei(self):
        from opal_studio import model_store as ms
        path = ms.find("hoverfast/cross_tissue")
        if path is None:
            self.skipTest("HoverFast weights not installed")
        weights = ms.entrypoint("hoverfast/cross_tissue", path)
        rgb = _blobs(256, 256, [(64, 64), (64, 192), (192, 128)], 14)
        rgb = rgb * np.array([0.95, 0.75, 0.9], np.float32)       # pinkish background
        rgb[rgb.mean(axis=2) < 0.5] = (0.3, 0.2, 0.5)              # hematoxylin-blue nuclei
        labels = hf.segment(rgb, str(weights), 0.25)
        self.assertEqual(labels.shape, (256, 256))
        self.assertGreaterEqual(labels.max(), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
