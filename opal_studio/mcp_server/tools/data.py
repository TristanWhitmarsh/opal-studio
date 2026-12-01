"""Opening, listing, cropping and closing datasets."""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import Field

from opal_studio.mcp_server.tools._common import tool, App, describe_dataset

DatasetRef = Annotated[Optional[str], Field(
    description="Dataset ID such as 'D1'. Omit to use the most recently opened dataset.")]


def register(server, app: App) -> None:

    @tool(server)
    def open_data(
        path: Annotated[str, Field(description=(
            "An image file (OME-TIFF, TIFF, PNG, JPEG) or a SpatialData folder (.zarr). "
            "Opal Studio project folders are not supported yet."))],
        slice: Annotated[Optional[str], Field(description=(
            "For a SpatialData folder with several images: the image's name or 0-based "
            "index. Default: the first."))] = None,
    ) -> str:
        """Open an image as a new dataset and list its channels.

        Lazy: only metadata is read; pixels are read later, and only for the region
        an operation needs, so whole-slide images open instantly. Returns the
        dataset ID (D1, D2, ...) that the other tools take.
        """
        from opal_studio.core.dataset import Dataset
        from opal_studio.core.source import open_path

        source, info = open_path(path, slice)
        ds = Dataset.from_source(source)
        ds_id = app.store.add_dataset(ds)
        text = describe_dataset(ds_id, ds, detail=True)
        if info.get("kind") == "spatialdata" and len(info["slices"]) > 1:
            text += (f"\nSpatialData store with {len(info['slices'])} images; opened "
                     f"#{info['slice']}. Others: {', '.join(info['slices'][:20])}")
        return text

    @tool(server)
    def list_layers(dataset: DatasetRef = None) -> str:
        """List a dataset's layers (channels and masks) with their IDs; or, if no
        dataset is open, say so. Also lists every other open dataset."""
        lines = []
        ds_id, ds = app.store.dataset(dataset)
        lines.append(describe_dataset(ds_id, ds, detail=True))
        others = [(i, d) for i, d in app.store.datasets() if i != ds_id]
        if others:
            lines.append("Other open datasets: " + "; ".join(
                f"{i} ({d.source.description}, {d.width}x{d.height})" for i, d in others))
        return "\n".join(lines)

    @tool(server)
    def crop(
        x: Annotated[float, Field(description="Left edge of the region.")],
        y: Annotated[float, Field(description="Top edge of the region.")],
        width: Annotated[float, Field(gt=0, description="Region width.")],
        height: Annotated[float, Field(gt=0, description="Region height.")],
        dataset: DatasetRef = None,
        units: Annotated[Literal["px", "um"], Field(description=(
            "'px' (pixels of this dataset) or 'um' (micrometres; needs a known pixel size)."))] = "px",
        include_masks: Annotated[bool, Field(description=(
            "Copy the dataset's masks into the crop (objects cut by the edge keep "
            "their inside part)."))] = True,
    ) -> str:
        """Make a new dataset from a rectangle of an existing one.

        Coordinates are relative to the source dataset's top-left corner. No pixels
        are read: the new dataset reads only its own region from the file when an
        operation needs it. The original dataset stays open.
        """
        src_id, ds = app.store.dataset(dataset)
        if units == "um":
            if not ds.pixel_size:
                raise ValueError(f"{src_id} has no known pixel size; give the region in px")
            x, y, width, height = (v / ds.pixel_size for v in (x, y, width, height))
        x0, y0 = int(round(x)), int(round(y))
        x1, y1 = int(round(x + width)), int(round(y + height))
        out = ds.crop(y0, y1, x0, x1, include_masks=include_masks)
        new_id = app.store.add_dataset(out)
        clipped = (x0, y0, x1, y1) != (max(0, x0), max(0, y0), min(ds.width, x1), min(ds.height, y1))
        note = " (clipped to the image)" if clipped else ""
        return f"Cropped {src_id}{note}.\n" + describe_dataset(new_id, out, detail=True)

    @tool(server)
    def close_dataset(dataset: Annotated[str, Field(description=(
            "Dataset ID to close, or 'all'."))]) -> str:
        """Close a dataset: forget its layers and free its memory; its file is closed
        once no other open dataset (e.g. a crop) uses it."""
        if dataset.strip().lower() == "all":
            ids = [i for i, _ in app.store.datasets()]
            for i in ids:
                app.store.close(i)
            return f"Closed {len(ids)} dataset(s): {', '.join(ids) or 'none were open'}."
        ds_id, ds = app.store.close(dataset)
        left = ", ".join(i for i, _ in app.store.datasets()) or "none"
        return f"Closed {ds_id} ({ds.source.description}). Still open: {left}."
