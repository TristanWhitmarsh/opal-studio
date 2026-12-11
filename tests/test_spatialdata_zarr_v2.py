"""SpatialData stores written as Zarr V2 / OME-Zarr 0.4 (spatialdata <= 0.5)."""

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")
if not zarr.__version__.startswith("2."):
    pytest.skip("needs zarr 2 to write V2 stores", allow_module_level=True)

from numcodecs import Blosc

from opal_studio.image_loader import (
    get_tile, open_spatialdata_collection, read_zarr_array,
)


def _image(root, name, data, channels, system, separator="/"):
    group = root.require_group("images").create_group(name)
    group.attrs.update({
        "multiscales": [{
            "datasets": [
                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
                {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [1, 2, 2]}]},
            ],
            "coordinateTransformations": [{"type": "identity", "input": {"name": "cyx"},
                                           "output": {"name": system}}],
        }],
        "omero": {"channels": [{"label": c} for c in channels]},
    })
    for level, arr in (("0", data), ("1", data[:, ::2, ::2])):
        group.create_dataset(level, data=arr, chunks=(1, 7, 6),
                             compressor=Blosc(cname="lz4"),
                             dimension_separator=separator)


def _labels(root, name, data, system):
    group = root.require_group("labels").create_group(name)
    group.attrs.update({"multiscales": [{
        "datasets": [{"path": "0"}],
        "coordinateTransformations": [{"type": "identity", "input": {"name": "yx"},
                                       "output": {"name": system}}],
    }]})
    group.create_dataset("0", data=data, chunks=(5, 8), compressor=Blosc(cname="zstd"),
                         dimension_separator="/")


@pytest.fixture
def store(tmp_path):
    rng = np.random.default_rng(0)
    root = zarr.open_group(str(tmp_path / "sample.zarr"), mode="w")
    big = rng.integers(0, 60000, (3, 20, 30), dtype=np.uint16)
    small = rng.integers(0, 60000, (2, 11, 13), dtype=np.uint16)
    _image(root, "xenium", big, ["DAPI", "18S", "Cadherin"], "global")
    _image(root, "imc", small, ["Ir191", "Ir193"], "IMC", separator=".")
    labels_big = rng.integers(0, 50, (20, 30), dtype=np.uint32)
    labels_small = rng.integers(0, 50, (11, 13), dtype=np.uint32)
    _labels(root, "cells", labels_big, "global")
    _labels(root, "imc_cells", labels_small, "IMC")
    _labels(root, "other_system", labels_small, "global")   # right size, wrong system
    return tmp_path / "sample.zarr", big, small, labels_big, labels_small


def test_v2_images_are_read(store):
    path, big, small, *_ = store
    collection = open_spatialdata_collection(path)
    assert collection.image_names == ["imc", "xenium"]
    assert not collection.are_slices()

    img = collection.open_image("xenium")
    assert img.channel_names == ["DAPI", "18S", "Cadherin"]
    assert img.base_shape == (3, 20, 30)
    assert len(img.levels) == 2
    np.testing.assert_array_equal(get_tile(img, 0, 2, slice(3, 19), slice(4, 29)), big[2, 3:19, 4:29])
    np.testing.assert_array_equal(get_tile(img, 1, 1, slice(0, 10), slice(0, 15)), big[1, ::2, ::2])

    img = collection.open_image("imc")      # "." dimension separator
    np.testing.assert_array_equal(get_tile(img, 0, 1, slice(0, 11), slice(0, 13)), small[1])
    np.testing.assert_array_equal(read_zarr_array(path / "images" / "imc" / "0"), small)


def test_only_matching_masks(store):
    path, _, _, labels_big, labels_small = store
    collection = open_spatialdata_collection(path)
    assert collection.matching_labels("xenium") == ["cells"]
    assert collection.matching_labels("imc") == ["imc_cells"]
    np.testing.assert_array_equal(collection.read_label("cells"), labels_big)
    np.testing.assert_array_equal(collection.read_label("imc_cells"), labels_small)


def test_same_channels_are_slices(tmp_path):
    root = zarr.open_group(str(tmp_path / "stpt.zarr"), mode="w")
    data = np.arange(2 * 9 * 9, dtype=np.uint16).reshape(2, 9, 9)
    for name in ("slice_1", "slice_2"):
        _image(root, name, data, ["a", "b"], "global")
    assert open_spatialdata_collection(tmp_path / "stpt.zarr").are_slices()


def test_mcp_asks_for_image_then_loads_its_masks(store):
    pytest.importorskip("mcp")
    import asyncio
    from mcp import Client
    from opal_studio.mcp_server.server import build_server

    path = str(store[0])

    async def run():
        replies = []
        async with Client(build_server()) as cl:
            for args in ({"path": path}, {"path": path, "slice": "imc"}):
                r = await cl.call_tool("open_data", args)
                assert not r.is_error
                replies.append("\n".join(x.text for x in r.content if getattr(x, "text", None)))
        return replies

    listing, opened = asyncio.run(run())
    assert "Nothing opened" in listing and "xenium" in listing and "imc" in listing
    assert "imc_cells" in opened
    assert "other_system" not in opened and "cells:" not in opened.replace("imc_cells", "")
