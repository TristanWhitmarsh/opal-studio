"""The MCP server: protocol-only stdout, the vertical slice end to end, laziness.

Needs Python >= 3.10 with the mcp extra (pip install -e ".[mcp]"). Run directly:

    python tests/test_mcp_server.py
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import mcp  # noqa: F401
    HAVE_MCP = True
except ImportError:
    HAVE_MCP = False


def write_test_image(path: Path, height=300, width=400, seed=0) -> None:
    """A two-channel OME-TIFF of bright round 'nuclei' on a noisy background."""
    import tifffile
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:height, :width]
    dna = rng.normal(5, 2, (height, width))
    for _ in range(160):
        cy, cx, r = rng.uniform(0, height), rng.uniform(0, width), rng.uniform(3.5, 6)
        dna += 80 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r ** 2))
    cd3 = rng.normal(3, 1, (height, width))
    data = np.clip(np.stack([dna, cd3]), 0, 65535).astype(np.uint16)
    tifffile.imwrite(path, data, ome=True, metadata={
        "axes": "CYX", "Channel": {"Name": ["191Ir_DNA", "152Sm_CD3"]},
        "PhysicalSizeX": 0.5, "PhysicalSizeXUnit": "µm",
        "PhysicalSizeY": 0.5, "PhysicalSizeYUnit": "µm"})


def server_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    return env


# ──────────────────────────────────────────────────────────────────────────────
# stdout carries protocol messages only
# ──────────────────────────────────────────────────────────────────────────────

@unittest.skipUnless(HAVE_MCP, "needs the mcp extra (Python >= 3.10)")
class StdoutIsProtocolOnly(unittest.TestCase):
    """Talk to a server over raw pipes and check every stdout line is JSON-RPC,
    while print(), sys.__stdout__, fd 1, a subprocess and a multiprocessing
    child all write "NOISE" to stdout - which must come out on stderr."""

    def test_only_jsonrpc_on_stdout(self):
        import mcp_types
        tmp = Path(tempfile.mkdtemp())
        image = tmp / "nuclei.ome.tif"
        write_test_image(image)

        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "tests" / "_mcp_noisy_server.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=server_env(), cwd=str(tmp))
        lines: queue.Queue = queue.Queue()
        stdout_lines, stderr_chunks = [], []

        def pump_out():
            for raw in proc.stdout:
                stdout_lines.append(raw)
                lines.put(raw)

        def pump_err():
            for raw in proc.stderr:
                stderr_chunks.append(raw)

        threading.Thread(target=pump_out, daemon=True).start()
        threading.Thread(target=pump_err, daemon=True).start()

        def send(msg):
            proc.stdin.write((json.dumps(msg) + "\n").encode())
            proc.stdin.flush()

        def request(id_, method, params):
            send({"jsonrpc": "2.0", "id": id_, "method": method, "params": params})
            deadline = time.time() + 180
            while time.time() < deadline:
                try:
                    raw = lines.get(timeout=1)
                except queue.Empty:
                    continue
                msg = json.loads(raw)
                if msg.get("id") == id_:
                    return msg
            self.fail(f"no response to {method}")

        try:
            init = request(1, "initialize", {
                "protocolVersion": mcp_types.LATEST_PROTOCOL_VERSION, "capabilities": {},
                "clientInfo": {"name": "stdout-test", "version": "0"}})
            self.assertIn("result", init)
            send({"jsonrpc": "2.0", "method": "notifications/initialized"})

            noise = request(2, "tools/call", {"name": "make_noise", "arguments": {}})
            self.assertFalse(noise["result"].get("isError"), noise)

            opened = request(3, "tools/call", {"name": "open_data", "arguments": {"path": str(image)}})
            self.assertIn("191Ir_DNA", json.dumps(opened))
            seg = request(4, "tools/call", {"name": "segment", "arguments": {
                "channels": ["DNA"], "params": {"min_mean_intensity": 0.1}}})
            self.assertIn("Created mask", json.dumps(seg))
        finally:
            proc.stdin.close()
            proc.wait(60)
            time.sleep(0.5)
            proc.stdout.close()
            proc.stderr.close()

        # Every stdout line is a JSON-RPC 2.0 message ...
        self.assertTrue(stdout_lines)
        for raw in stdout_lines:
            text = raw.decode("utf-8")
            self.assertNotIn("NOISE", text)
            msg = json.loads(text)
            self.assertEqual(msg.get("jsonrpc"), "2.0", text)
        # ... and the noise went to stderr instead of being lost.
        err = b"".join(stderr_chunks).decode("utf-8", "replace")
        for marker in ("NOISE-after-claim-print", "NOISE-print", "NOISE-sys-dunder-stdout",
                       "NOISE-fd1-write", "NOISE-subprocess", "NOISE-multiprocessing-child"):
            self.assertIn(marker, err, f"{marker} should be on stderr")


# ──────────────────────────────────────────────────────────────────────────────
# The vertical slice through a real MCP client
# ──────────────────────────────────────────────────────────────────────────────

@unittest.skipUnless(HAVE_MCP, "needs the mcp extra (Python >= 3.10)")
class VerticalSlice(unittest.TestCase):
    """open_data -> crop -> segment (watershed) -> mask_op expand -> summarize,
    through the MCP client against `python -m opal_studio.mcp_server`."""

    def test_chain(self):
        from mcp import Client, StdioServerParameters
        from opal_studio.core.dataset import Dataset, expand, label_stats, segment
        from opal_studio.core.source import open_path

        tmp = Path(tempfile.mkdtemp())
        image = tmp / "nuclei.ome.tif"
        write_test_image(image)

        # What the core gives directly, to compare with what the server reports.
        src, _ = open_path(image)
        ref_ds = Dataset.from_source(src).crop(40, 190, 50, 250)
        ref_labels, _ = segment(ref_ds, [ref_ds.layers[0]], "watershed", {"min_mean_intensity": 0.1})
        ref_n = label_stats(ref_labels)["objects"]
        ref_expanded = label_stats(expand(ref_labels, 3, "watershed"))["objects"]
        src.close()
        self.assertGreater(ref_n, 10)

        params = StdioServerParameters(command=sys.executable, args=["-m", "opal_studio.mcp_server"],
                                       env=server_env(), cwd=str(tmp))

        async def text(client, tool, args, error=False):
            result = await client.call_tool(tool, args)
            body = "\n".join(c.text for c in result.content if getattr(c, "text", None))
            self.assertEqual(bool(result.is_error), error, f"{tool}: {body}")
            return body

        async def run():
            async with Client(params) as client:
                names = {t.name for t in (await client.list_tools()).tools}
                self.assertTrue({"open_data", "crop", "segment", "mask_op", "summarize",
                                 "close_dataset", "list_layers", "job"} <= names)

                out = await text(client, "open_data", {"path": str(image)})
                self.assertIn("Dataset D1", out)
                self.assertIn("400 x 300 px", out)
                self.assertIn("0.5 µm/px", out)

                out = await text(client, "crop", {"dataset": "D1", "x": 50, "y": 40,
                                                  "width": 200, "height": 150})
                self.assertIn("Dataset D2", out)
                self.assertIn("200 x 150 px", out)

                out = await text(client, "segment", {"dataset": "D2", "channels": ["191Ir"],
                                                     "params": {"min_mean_intensity": 0.1}})
                self.assertIn(f"{ref_n:,} objects", out)

                out = await text(client, "mask_op", {"dataset": "D2", "mask": "Watershed",
                                                     "op": "expand", "pixels": 3})
                self.assertIn(f"{ref_expanded:,} objects", out)
                self.assertIn("Watershed_Expand", out)

                out = await text(client, "summarize", {"dataset": "D2"})
                self.assertIn("Watershed:", out)
                self.assertIn("Watershed_Expand:", out)
                self.assertIn("µm²", out)

                # A job: wait_seconds=0 hands back its ID; job(wait) brings the result.
                out = await text(client, "segment", {"dataset": "D2", "channels": ["DNA"],
                                                     "name": "Again", "wait_seconds": 0})
                job_id = out.split("job ")[1].split(" ")[0]
                out = await text(client, "job", {"id": job_id, "action": "wait", "wait_seconds": 60})
                self.assertIn("done", out)
                self.assertIn("Created mask", out)

                # Parameters are checked against the method's spec.
                out = await text(client, "segment", {"dataset": "D2", "channels": ["DNA"],
                                                     "params": {"spot_size": 2}}, error=True)
                self.assertIn("Valid:", out)
                out = await text(client, "segment", {"dataset": "D2", "channels": ["DNA"],
                                                     "params": {"labeller": "otsu"}}, error=True)
                self.assertIn("voronoi", out)

                out = await text(client, "close_dataset", {"dataset": "D2"})
                self.assertIn("Still open: D1", out)
                await text(client, "list_layers", {"dataset": "D2"}, error=True)
                out = await text(client, "close_dataset", {"dataset": "all"})
                self.assertIn("D1", out)

        asyncio.run(run())


# ──────────────────────────────────────────────────────────────────────────────
# Lazy reading
# ──────────────────────────────────────────────────────────────────────────────

class LazyReading(unittest.TestCase):

    def test_crop_reads_only_its_window(self):
        from opal_studio.core.dataset import Dataset, segment
        from opal_studio.core.source import ArraySource

        class Recording(ArraySource):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.reads = []

            def read(self, channel, ys, xs):
                self.reads.append((channel, ys.start, ys.stop, xs.start, xs.stop))
                return super().read(channel, ys, xs)

        rng = np.random.default_rng(1)
        src = Recording(rng.random((2, 500, 600)).astype(np.float32), ["DNA", "CD3"])
        ds = Dataset.from_source(src)
        crop = ds.crop(100, 220, 300, 450).crop(10, 60, 20, 100)
        self.assertEqual(src.reads, [], "opening and cropping read no pixels")
        segment(crop, [crop.layers[0]], "watershed", {})
        self.assertEqual(src.reads, [(0, 110, 160, 320, 400)])

    def test_tiff_window_read_does_not_load_the_level(self):
        from opal_studio.core.dataset import Dataset
        from opal_studio.core.source import open_path
        import tifffile

        tmp = Path(tempfile.mkdtemp())
        image = tmp / "nuclei.ome.tif"
        write_test_image(image)
        full = tifffile.imread(image)
        src, _ = open_path(image)
        try:
            ds = Dataset.from_source(src).crop(40, 90, 100, 180)
            window = ds.read_channel(ds.layers[1])
            np.testing.assert_array_equal(window, full[1, 40:90, 100:180].astype(np.float32))
            self.assertIsNone(src._img.levels[0]._cache, "the whole level was loaded")
        finally:
            src.close()

    def test_closing_keeps_a_source_in_use(self):
        from opal_studio.core.dataset import Dataset
        from opal_studio.core.source import ArraySource
        from opal_studio.mcp_server.store import Store

        closed = []

        class Closing(ArraySource):
            def close(self):
                closed.append(True)

        store = Store()
        ds = Dataset.from_source(Closing(np.zeros((1, 50, 50))))
        d1 = store.add_dataset(ds)
        d2 = store.add_dataset(ds.crop(0, 10, 0, 10))
        store.close(d1)
        self.assertEqual(closed, [], "D2 still reads from the source")
        store.close(d2)
        self.assertEqual(closed, [True])


class SegmentParams(unittest.TestCase):

    def test_defaults_and_checks(self):
        from opal_studio.core.segment import METHODS
        spec = METHODS["watershed"]
        self.assertEqual(spec.resolve(None), {"labeller": "voronoi", "spot_sigma": 2.0,
                                              "outline_sigma": 2.0, "threshold": 1.0,
                                              "min_mean_intensity": 0.2})
        self.assertEqual(spec.resolve({"spot_sigma": 3})["spot_sigma"], 3.0)
        for bad in ({"spot_sigma": 0}, {"labeller": "x"}, {"nope": 1}, {"threshold": "1"}):
            with self.assertRaises(ValueError):
                spec.resolve(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
