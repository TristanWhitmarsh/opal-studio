"""Import and export: the GUI's File > Import and File > Export formats."""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import Field

from opal_studio.mcp_server.tools._common import DEFAULT_WAIT, App, run_or_job, tool
from opal_studio.mcp_server.tools.data import DatasetRef

ExportKind = Literal["masks", "cells", "types", "regions", "contours", "phenotypes", "brightfield",
                     "cell_table", "tiff"]
ImportKind = Literal["masks", "cells", "types", "regions", "contours", "phenotypes"]

_EXPORT_DOC = (
    "masks: segmentation masks as one OME-TIFF (a channel per mask, named 'Mask: <name>'); "
    "cells: cell masks (positivity layers) likewise ('Cell: <name>'); "
    "types: cell-type masks as uint8 OME-TIFF ('Type: <name>'); "
    "regions: regions as GeoJSON annotations (QuPath); "
    "contours: the outlines of ONE mask as GeoJSON detections (QuPath); "
    "phenotypes: the phenotype table as CSV; "
    "brightfield: the virtual brightfield as RGB OME-TIFF; "
    "cell_table: the per-cell table as .parquet or .h5ad (by the path's extension); "
    "tiff: one layer's pixels as a plain TIFF (not in the GUI).")


def _pad_to_source(ds):
    """Put a crop's array back in place on the full image, as the GUI's exports
    are always full-image size."""
    import numpy as np
    H, W = ds.source.height, ds.source.width
    full = ds.is_full_image

    def pad(a):
        if a is None or full:
            return a
        a = np.asarray(a)
        out = np.zeros((H, W) + a.shape[2:], dtype=a.dtype)
        out[ds.y0:ds.y1, ds.x0:ds.x1] = a
        return out
    return pad


def _cut_to_dataset(ds, a, what):
    """A full-image array (as files hold them) cut to the dataset's window."""
    H, W = ds.source.height, ds.source.width
    if a.shape[-2:] != (H, W):
        raise ValueError(f"{what} is {a.shape[-1]} x {a.shape[-2]} px but the image is {W} x {H}")
    return a[..., ds.y0:ds.y1, ds.x0:ds.x1]


def _contour_labels(layer):
    """The label map the GUI outlines a mask from: kept labels of an expanded
    mask, else the mask itself."""
    if layer.kind not in ("mask", "positivity", "type") or layer.data is None:
        raise ValueError(f"{layer.name} is not a mask")
    return layer.aux if layer.aux is not None else layer.data


def register(server, app: App) -> None:

    @tool(server)
    def export(
        kind: Annotated[ExportKind, Field(description=_EXPORT_DOC)],
        path: Annotated[str, Field(description=(
            "File to write. The GUI's extension is added when missing (.ome.tif, .geojson, .csv, "
            ".parquet); an existing file is replaced."))],
        layers: Annotated[Optional[list[str]], Field(description=(
            "masks/cells/types/regions: only these layers (default: all of the kind, as the GUI). "
            "contours and tiff: the one layer to write."))] = None,
        dataset: DatasetRef = None,
        wait_seconds: Annotated[float, Field(ge=0, le=120)] = DEFAULT_WAIT,
    ) -> str:
        """Write a dataset's results to a file, in the formats of the GUI's File > Export
        menu, so other tools (QuPath, scanpy, Fiji) or the GUI's File > Import can read
        them. A cropped dataset is written in full-image coordinates, as the GUI's own
        exports are."""
        from pathlib import Path

        import numpy as np

        from opal_studio.core import io_formats as fmt

        ds_id, ds = app.store.dataset(dataset)
        pad = _pad_to_source(ds)
        out = str(Path(path).expanduser())

        def pick(kinds, what):
            pool = [l for l in ds.layers if l.kind in kinds]
            if layers:
                chosen = [app.store.layer(ds, r, kind=kinds) for r in layers]
            else:
                chosen = pool
            if not chosen:
                raise ValueError(f"No {what} found to export.")
            return chosen

        def one_layer(kinds):
            if not layers or len(layers) != 1:
                raise ValueError(f"export(kind={kind!r}) takes exactly one layer in layers")
            return app.store.layer(ds, layers[0], kind=kinds)

        if kind in ("masks", "cells", "types"):
            k = {"masks": "mask", "cells": "positivity", "types": "type"}[kind]
            chosen = [l for l in pick((k,), {"masks": "masks", "cells": "cells",
                                             "types": "cell type masks"}[kind]) if l.data is not None]
            prefix = {"masks": "Mask: ", "cells": "Cell: ", "types": "Type: "}[kind]

            def work(job):
                job.step(f"writing {len(chosen)} {kind}")
                p = fmt.ome_tif_path(out)
                fmt.write_label_stack(p, [pad(l.data) for l in chosen], [prefix + l.name for l in chosen],
                                      types=(kind == "types"))
                return f"Exported {len(chosen)} {kind} to {p}: " + ", ".join(l.name for l in chosen) + "."

        elif kind == "regions":
            chosen = [l for l in pick(("region",), "regions") if l.rings]

            def work(job):
                shift = np.array([ds.x0, ds.y0], dtype=np.float64)
                p = out if out.endswith(".geojson") else out + ".geojson"
                collection = fmt.regions_geojson([
                    (l.name, {sid: [(np.asarray(r, dtype=np.float64) + shift).tolist() for r in rs]
                              for sid, rs in l.rings.items()}) for l in chosen])
                fmt.write_geojson(p, collection)
                return f"Saved {len(collection['features'])} regions to {p}."

        elif kind == "contours":
            layer = one_layer(("mask", "positivity", "type"))
            labels = _contour_labels(layer)

            def work(job):
                job.step(f"outlining {layer.name}")
                contours = fmt.label_contours(np.asarray(pad(labels)))
                job.check()
                p = out if out.endswith(".geojson") else out + ".geojson"
                collection = fmt.contours_geojson({sid: e["polygons"] for sid, e in contours.items()})
                fmt.write_geojson(p, collection)
                return f"Exported {len(collection['features'])} outlines of {layer.name} to {p}."

        elif kind == "phenotypes":
            def work(job):
                from opal_studio.core.phenotype import dict_to_state, write_csv
                cell_types, states = dict_to_state(ds.phenotypes)
                p = out if out.lower().endswith(".csv") else out + ".csv"
                markers = [l.name for l in ds.layers if l.kind in ("channel", "derived")]
                write_csv(p, cell_types, markers, states)
                return f"Exported {len(cell_types)} cell type definition(s) to {p}."

        elif kind == "brightfield":
            if ds.brightfield is None:
                raise ValueError("No brightfield image has been generated yet (make_brightfield).")

            def work(job):
                p = fmt.ome_tif_path(out)
                fmt.write_brightfield(p, pad(ds.brightfield))
                return f"Brightfield saved to {p}."

        elif kind == "cell_table":
            def work(job):
                from opal_studio.core.cell_table import build_cells_anndata
                from opal_studio.core.project import dataset_cell_table
                job.step("building the cell table")
                df, metadata = dataset_cell_table(ds, pad)
                if df is None:
                    raise ValueError("No cell data available. Run segmentation and cell identification first.")
                if out.lower().endswith(".h5ad"):
                    build_cells_anndata(df, metadata).write_h5ad(out)
                    p = out
                else:
                    p = out if out.lower().endswith(".parquet") else out + ".parquet"
                    df.to_parquet(p, index=False)
                return f"Exported {len(df)} cells x {len(df.columns)} columns to {p}."

        else:  # tiff
            layer = one_layer(None)
            if layer.kind == "region":
                raise ValueError("a region has no pixels; export it with kind='regions'")

            def work(job):
                import tifffile
                a = ds.read_channel(layer) if layer.is_image else layer.data
                a = pad(np.asarray(a))
                p = out if out.lower().endswith((".tif", ".tiff")) else out + ".tif"
                tifffile.imwrite(p, a, compression="zlib")
                return f"Wrote {layer.name} ({a.dtype}, {a.shape[1]} x {a.shape[0]} px) to {p}."

        return run_or_job(app, f"export {kind} from {ds_id}", work, wait_seconds)

    @tool(server)
    def import_file(
        kind: Annotated[ImportKind, Field(description=(
            "masks / cells: an OME-TIFF or TIFF label stack (channels named 'Mask: ' / 'Cell: ' "
            "keep that role; unnamed ones become the kind asked for); types: a cell-type mask "
            "stack; regions: GeoJSON regions (QuPath annotations); contours: GeoJSON outlines, "
            "each feature one object of a new mask; phenotypes: a phenotype CSV (replaces the "
            "table)."))],
        path: Annotated[str, Field(description="The file to read.")],
        dataset: DatasetRef = None,
        wait_seconds: Annotated[float, Field(ge=0, le=120)] = DEFAULT_WAIT,
    ) -> str:
        """Add layers from a file, as the GUI's File > Import menu: label masks, cell
        types, regions or outlines (e.g. from QuPath), or phenotype definitions. Files
        are in full-image coordinates; a cropped dataset takes its part."""
        from pathlib import Path

        import numpy as np

        from opal_studio.core import io_formats as fmt
        from opal_studio.core.channels import generate_spaced_colors
        from opal_studio.core.dataset import Layer

        ds_id, ds = app.store.dataset(dataset)
        src = Path(path).expanduser()
        if not src.exists():
            raise ValueError(f"no file {src}")
        H, W = ds.source.height, ds.source.width

        if kind in ("masks", "cells", "types"):
            def work(job):
                job.step(f"reading {src.name}")
                if kind == "types":
                    data, names = fmt.read_label_stack(str(src), fallback="Type {}")
                    data = _cut_to_dataset(ds, data, src.name)
                    colors = generate_spaced_colors(data.shape[0])
                    made = [app.store.add_layer(ds, Layer(name, "type", data=np.ascontiguousarray(m),
                                                          color=tuple(colors[i % len(colors)]),
                                                          origin=f"imported from {src.name}"), unique=False)
                            for i, (name, m) in enumerate(fmt.type_entries(data, names))]
                else:
                    data, names = fmt.read_label_stack(str(src))
                    data = _cut_to_dataset(ds, data, src.name)
                    made = [app.store.add_layer(ds, Layer(name, "positivity" if is_cell else "mask",
                                                          data=np.ascontiguousarray(m), color=(255, 255, 255),
                                                          origin=f"imported from {src.name}"), unique=False)
                            for name, is_cell, m in fmt.mask_entries(data, names, "cell" if kind == "cells" else "mask")]
                lines = [f"Imported {len(made)} layer(s) from {src.name} into {ds_id}:"]
                for l in made:
                    n = len(np.unique(l.data)) - (1 if (l.data == 0).any() else 0)
                    role = {"mask": "mask", "positivity": "cell mask", "type": "cell type"}[l.kind]
                    lines.append(f"  {l.id} '{l.name}' ({role}, {n} {'labels' if l.kind != 'type' else 'values'})")
                return "\n".join(lines)

        elif kind == "regions":
            def work(job):
                features = fmt.read_geojson_features(str(src))
                if not features:
                    raise ValueError("No features found in GeoJSON file.")
                existing = len(ds.layers_of("region"))
                parts = fmt.region_parts(features, existing)
                colors = generate_spaced_colors(len(parts) + existing + 1)
                shift = np.array([ds.x0, ds.y0], dtype=np.float64)
                made = []
                for i, (name, ring) in enumerate(parts):
                    made.append(app.store.add_layer(ds, Layer(
                        name, "region", rings={1: [np.asarray(ring, dtype=np.float64) - shift]},
                        color=tuple(colors[(existing + i) % len(colors)]),
                        origin=f"imported from {src.name}")))
                return (f"Loaded {len(made)} regions from {src.name} into {ds_id}: "
                        + ", ".join(f"{l.id} '{l.name}'" for l in made) + ".")

        elif kind == "contours":
            def work(job):
                features = fmt.read_geojson_features(str(src))
                if not features:
                    raise ValueError("No features found in GeoJSON file.")
                job.step(f"filling {len(features)} outlines")
                labels, rings = fmt.contours_from_features(features, H, W)
                if not rings:
                    raise ValueError("No valid polygons found in the GeoJSON file.")
                layer = app.store.add_layer(ds, Layer(
                    src.stem, "mask", data=np.ascontiguousarray(_cut_to_dataset(ds, labels, src.name)),
                    color=(255, 255, 255), origin=f"outlines from {src.name}"))
                return f"Loaded {len(rings)} contours as mask {layer.id} '{layer.name}' in {ds_id}."

        else:  # phenotypes
            def work(job):
                from opal_studio.core.phenotype import read_csv, state_to_dict
                markers = [l.name for l in ds.layers if l.kind in ("channel", "derived")]
                types, states, ignored = read_csv(str(src), markers)
                ds.phenotypes = state_to_dict(types, states)
                msg = f"Imported {len(types)} cell type(s) from {src.name}: {', '.join(types) or 'none'}."
                if ignored:
                    shown = ", ".join(ignored[:5])
                    more = f" and {len(ignored) - 5} more" if len(ignored) > 5 else ""
                    msg += f" Ignored {len(ignored)} marker(s) not in the channel list: {shown}{more}."
                return msg

        return run_or_job(app, f"import {kind} into {ds_id}", work, wait_seconds)
