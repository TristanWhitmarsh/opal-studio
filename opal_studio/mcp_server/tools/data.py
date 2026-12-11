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
            "An image file (OME-TIFF, TIFF, PNG, JPEG), a SpatialData folder (.zarr), "
            "or an Opal Studio project folder (.zarr) saved by the GUI or by save_project."))],
        slice: Annotated[Optional[str], Field(description=(
            "For a SpatialData folder with several images: the image's name or 0-based "
            "index. If the folder holds different images (not slices of one sample) and "
            "this is omitted, nothing is opened and the images are listed to choose from; "
            "for slices it defaults to the first. (A project remembers its own.)"))] = None,
        source: Annotated[Optional[str], Field(description=(
            "Projects only: where the project's image is now, if it has moved since "
            "the project was saved."))] = None,
    ) -> str:
        """Open an image or an Opal Studio project as a new dataset.

        Lazy: only metadata is read; pixels are read later, and only for the region
        an operation needs, so whole-slide images open instantly. A project brings
        back its masks, positivity layers, cell types, regions, derived channels,
        phenotype definitions, clustering and pixel size. Returns the dataset ID
        (D1, D2, ...) that the other tools take.
        """
        from pathlib import Path

        from opal_studio.core.dataset import Dataset
        from opal_studio.core.source import _zarr_folder_kind, open_path

        p = Path(path).expanduser()
        if p.is_file() and p.name.lower() == "zarr.json":
            p = p.parent
        if p.is_dir() and _zarr_folder_kind(p) == "project":
            from opal_studio.core.project import dataset_from_project
            ds, _doc = dataset_from_project(p, source)
            ds_id = app.store.add_dataset(ds)
            return describe_dataset(ds_id, ds, detail=True)
        if source:
            raise ValueError("source only applies to opening a project")

        collection = None
        if p.is_dir() and _zarr_folder_kind(p) == "spatialdata":
            from opal_studio.core.source import spatialdata_image_choices
            from opal_studio.image_loader import open_spatialdata_collection
            collection = open_spatialdata_collection(p)
            if slice is None and len(collection) > 1 and not collection.are_slices():
                lines = "\n".join(f"  {i}: {line}" for i, line in
                                  enumerate(spatialdata_image_choices(collection)))
                return (f"Nothing opened: {p.name} holds {len(collection)} different images.\n"
                        f"{lines}\n"
                        f"Call open_data again with slice set to the image's name or number. "
                        f"Only the masks that belong to that image are loaded with it.")

        source_, info = open_path(p, slice)
        ds = Dataset.from_source(source_)

        mask_note = ""
        if collection is not None:
            from opal_studio.core.dataset import Layer
            from opal_studio.core.source import spatialdata_masks
            image_name = info["slices"][info["slice"]]
            masks, errors = spatialdata_masks(collection, image_name)
            for name, labels in masks:
                ds.layers.append(Layer(name=ds.unique_name(name), kind="mask", data=labels,
                                       origin=f"from {p.name}"))
            if masks:
                mask_note += f"\nLoaded masks of {image_name}: {', '.join(n for n, _ in masks)}"
            if errors:
                mask_note += "\nCould not load masks: " + "; ".join(errors)

        ds_id = app.store.add_dataset(ds)
        text = describe_dataset(ds_id, ds, detail=True)
        if info.get("kind") == "spatialdata" and len(info["slices"]) > 1:
            kind = "slices" if collection is not None and collection.are_slices() else "images"
            text += (f"\nSpatialData store with {len(info['slices'])} {kind}; opened "
                     f"#{info['slice']} ({info['slices'][info['slice']]}). "
                     f"Others: {', '.join(info['slices'][:20])}")
        return text + mask_note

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

    @tool(server)
    def save_project(
        path: Annotated[str, Field(description=(
            "Where to write the project: a folder ending in .zarr. An existing project "
            "there is replaced."))],
        dataset: DatasetRef = None,
    ) -> str:
        """Save a dataset as an Opal Studio project, to open in the GUI (or again here).

        Saves exactly what the GUI saves: a reference to the image (never a copy),
        every derived channel, mask, positivity layer, cell type and region, the
        per-cell table, phenotype definitions, clustering and pixel size. A cropped
        dataset is saved in place on the full image, as the GUI's region modes leave
        their results.
        """
        from pathlib import Path

        from opal_studio.core.project import save_dataset

        ds_id, ds = app.store.dataset(dataset)
        target = Path(path).expanduser()
        if target.suffix.lower() != ".zarr":
            raise ValueError("a project path must end in .zarr")
        n = save_dataset(ds, target)
        ds.project_path = str(target)
        note = "" if ds.is_full_image else " (the crop is placed on the full image)"
        return f"Saved {ds_id} to {target} ({n} elements){note}."

    @tool(server)
    def set_options(
        dataset: DatasetRef = None,
        pixel_size: Annotated[Optional[float], Field(gt=0, description=(
            "Micrometres per pixel. Used for µm areas, densities and crops in µm, and "
            "saved with a project. SpatialData stores do not record it."))] = None,
    ) -> str:
        """Set a dataset's options (so far: the pixel size)."""
        ds_id, ds = app.store.dataset(dataset)
        changed = []
        if pixel_size is not None:
            ds.pixel_size = float(pixel_size)
            changed.append(f"pixel size {pixel_size:g} µm/px")
        if not changed:
            return describe_dataset(ds_id, ds)
        return f"Set {', '.join(changed)} on {ds_id}.\n" + describe_dataset(ds_id, ds)

