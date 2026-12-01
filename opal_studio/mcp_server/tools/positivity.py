"""Regions, per-cell measurements and cell positivity (AI and thresholds)."""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import Field

from opal_studio.mcp_server.tools._common import DEFAULT_WAIT, App, run_or_job, tool
from opal_studio.mcp_server.tools.data import DatasetRef

AreaArg = Annotated[Literal["full", "box", "region", "regions"], Field(description=(
    "Which cells: 'full' (all), 'box' (centre in box=[x, y, width, height] px), 'region' "
    "(centre inside region=<layer>), 'regions' (inside any region). Cells outside are left "
    "unclassified, and automatic thresholds come from the cells inside."))]


def positivity_report(result: dict, ds) -> str:
    import numpy as np
    lines = []
    for layer in result["layers"]:
        lut = np.asarray(layer.pos_lut)
        pos, neg = int((lut == 2).sum()), int((lut == 1).sum())
        note = ""
        if "thresholds" in result and layer.name in result["thresholds"]:
            note = f", threshold {result['thresholds'][layer.name]:.4g}"
        elif layer.name in result.get("inactive", []):
            note = ", inactive: all negative"
        lines.append(f"  {layer.id} {layer.name}: {pos:,}/{pos + neg:,} positive ({pos / max(1, pos + neg):.1%}){note}")
    return "\n".join(lines)


def register(server, app: App) -> None:

    @tool(server)
    def add_region(
        dataset: DatasetRef = None,
        points: Annotated[Optional[list[list[float]]], Field(description=(
            "The outline as [[x, y], ...] (three or more points)."))] = None,
        box: Annotated[Optional[list[float]], Field(description=(
            "Or a rectangle: [x, y, width, height]."))] = None,
        units: Annotated[Literal["px", "um"], Field(description=(
            "'px' (this dataset's pixels) or 'um' (needs a pixel size)."))] = "px",
        name: Annotated[Optional[str], Field(description=(
            "Region name. Default as a drawn region: Region1, Region2, ..."))] = None,
    ) -> str:
        """Add a region (an outline), as drawing one in the GUI. Regions limit
        segmentation, positivity and measurements (area='region' / 'regions') and
        group cells in summaries."""
        import numpy as np
        from opal_studio.core.channels import generate_spaced_colors
        from opal_studio.core.dataset import Layer

        ds_id, ds = app.store.dataset(dataset)
        if (points is None) == (box is None):
            raise ValueError("give either points or box")
        if box is not None:
            if len(box) != 4 or box[2] <= 0 or box[3] <= 0:
                raise ValueError("box is [x, y, width, height] with a positive size")
            x, y, w, h = box
            pts = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        else:
            pts = [list(p) for p in points]
            if len(pts) < 3 or any(len(p) != 2 for p in pts):
                raise ValueError("points needs three or more [x, y] pairs")
        ring = np.asarray(pts, dtype=np.float64)
        if units == "um":
            if not ds.pixel_size:
                raise ValueError(f"{ds_id} has no known pixel size; set it with set_options or use px")
            ring = ring / ds.pixel_size
        if not np.array_equal(ring[0], ring[-1]):
            ring = np.vstack([ring, ring[:1]])          # closed, as the GUI's regions
        n_regions = len(ds.layers_of("region"))
        colors = generate_spaced_colors(n_regions + 1)
        layer = Layer(name or ds.unique_name("Region", always_suffix=True), "region",
                      rings={1: [ring]}, color=tuple(colors[n_regions % len(colors)]),
                      origin="added" + (f" from {units}" if units == "um" else ""))
        layer = app.store.add_layer(ds, layer, unique=name is not None)
        xs, ys = ring[:, 0], ring[:, 1]
        area_px = 0.5 * abs(np.dot(xs[:-1], ys[1:]) - np.dot(ys[:-1], xs[1:]))
        text = (f"Added region {layer.id} '{layer.name}' to {ds_id}: {len(ring) - 1} points, "
                f"bounds x[{xs.min():.1f}, {xs.max():.1f}] y[{ys.min():.1f}, {ys.max():.1f}], "
                f"{area_px:,.0f} px²")
        if ds.pixel_size:
            text += f" ({area_px * ds.pixel_size ** 2 / 1e6:.4g} mm²)"
        return text + "."

    @tool(server)
    def edit_layers(
        dataset: DatasetRef = None,
        active: Annotated[Optional[list[str]], Field(description=(
            "Channels to make active (included in positivity, clustering defaults); ['all'] for "
            "every channel."))] = None,
        inactive: Annotated[Optional[list[str]], Field(description=(
            "Channels to make inactive; ['all'] for every channel."))] = None,
        rename: Annotated[Optional[dict[str, str]], Field(description=(
            "{layer: new name}."))] = None,
        delete: Annotated[Optional[list[str]], Field(description="Layers to delete.")] = None,
    ) -> str:
        """Change layers: which channels are active (the GUI's checkboxes), names,
        and removing layers. Only original and derived channels can be active."""
        from opal_studio.core.positivity import can_be_active

        ds_id, ds = app.store.dataset(dataset)
        done = []

        def channels(refs):
            if refs == ["all"]:
                return [l for l in ds.layers if can_be_active(l)]
            out = [app.store.layer(ds, r, kind="image") for r in refs]
            bad = [l.name for l in out if not can_be_active(l)]
            if bad:
                raise ValueError(f"{', '.join(bad)} cannot be active")
            return out
        for flag, refs in ((True, active), (False, inactive)):
            if refs:
                layers = channels(refs)
                for l in layers:
                    l.active = flag
                done.append(f"{len(layers)} channel(s) {'active' if flag else 'inactive'}")
        for ref, new in (rename or {}).items():
            layer = app.store.layer(ds, ref)
            if any(l is not layer and l.name == new for l in ds.layers):
                raise ValueError(f"a layer is already called {new!r}")
            old, layer.name = layer.name, new
            if layer.kind == "positivity":
                layer.source_marker = new
            if layer.kind == "type" and ds.clustering is not None:
                # A cluster's mask: its name is the cluster's (the GUI's heatmap).
                cl = ds.clustering
                for cid in cl.heatmap_cluster_ids or [int(c) for c in set(cl.labels) if c >= 0]:
                    if cl.names.get(int(cid), f"Cluster {cid}") == old:
                        cl.names[int(cid)] = new
            done.append(f"renamed {old} to {new}")
        for ref in delete or []:
            layer = app.store.layer(ds, ref)
            ds.layers.remove(layer)
            done.append(f"deleted {layer.id} {layer.name}")
        if not done:
            raise ValueError("nothing to change: give active, inactive, rename or delete")
        n = sum(l.active for l in ds.layers if can_be_active(l))
        return f"{ds_id}: " + "; ".join(done) + f". Active channels now: {n}."

    def _area(ds, area, box, region):
        from opal_studio.mcp_server.tools.segment import resolve_area
        return resolve_area(app, ds, area, box, region)

    @tool(server)
    def measure(
        mask: Annotated[str, Field(description="The cell mask whose cells to measure.")],
        dataset: DatasetRef = None,
        area: AreaArg = "full",
        box: Annotated[Optional[list[float]], Field(description="area='box': [x, y, width, height] px.")] = None,
        region: Annotated[Optional[str], Field(description="area='region': the region layer.")] = None,
        threshold_method: Annotated[Literal["otsu", "triangle", "li", "yen", "isodata"], Field(
            description="Automatic threshold to compute per channel.")] = "otsu",
        wait_seconds: Annotated[float, Field(ge=0, le=120)] = DEFAULT_WAIT,
    ) -> str:
        """Per-cell mean intensity of every active channel, and an automatic threshold
        for each, without classifying cells (positivity does both). Kept on the
        server for set_thresholds, the cell table and exports."""
        import numpy as np
        from opal_studio.core.dataset import Measurements
        from opal_studio.core.positivity import area_args, can_be_active, measure_means

        ds_id, ds = app.store.dataset(dataset)
        mask_layer = app.store.layer(ds, mask, kind="mask")
        the_area = _area(ds, area, box, region)
        active = [l for l in ds.layers if can_be_active(l) and l.active]
        if not active:
            raise ValueError("No channel is active (edit_layers)")

        def work(job):
            mode, viewport, polygons = area_args(the_area)
            labels = mask_layer.labels()
            cell_ids, means, thresholds = measure_means(
                labels, [(l.name, (lambda l=l: ds.read_channel(l))) for l in active],
                image_hw=(ds.height, ds.width), area_mode=mode, viewport=viewport, polygons=polygons,
                method=threshold_method, mask_name=mask_layer.name,
                progress=lambda d, t: job.step(f"channel {d}/{t}") if d else None, log=job.step)
            ds.measurements = Measurements(mask=mask_layer.name, labels=labels, cell_ids=cell_ids,
                                           means=means, thresholds=dict(thresholds), method=threshold_method)
            lines = [f"Measured {len(cell_ids):,} cells of {mask_layer.name} in {ds_id} "
                     f"({the_area.mode}), {len(active)} channels:"]
            for name, lut in means.items():
                vals = lut[cell_ids]
                t = thresholds.get(name)
                lines.append(f"  {name}: median {np.median(vals):.4g}, mean {vals.mean():.4g}, max "
                             f"{vals.max():.4g}; {threshold_method} threshold "
                             + (f"{t:.4g} ({(vals >= t).mean():.1%} above)" if t is not None else "n/a"))
            return "\n".join(lines)

        return run_or_job(app, f"measure {mask_layer.name} in {ds_id}", work, wait_seconds)

    @tool(server)
    def positivity(
        mask: Annotated[str, Field(description="The cell mask whose cells to classify.")],
        method: Annotated[Literal["threshold", "ai"], Field(description=(
            "'threshold': per-cell mean vs an automatic threshold per marker (adjust with "
            "set_thresholds). 'ai': Opal Studio's positivity CNN (TensorFlow, worker process)."))] = "threshold",
        threshold_method: Annotated[Literal["otsu", "triangle", "li", "yen", "isodata"], Field(
            description="method='threshold': the automatic threshold.")] = "otsu",
        dataset: DatasetRef = None,
        area: AreaArg = "full",
        box: Annotated[Optional[list[float]], Field(description="area='box': [x, y, width, height] px.")] = None,
        region: Annotated[Optional[str], Field(description="area='region': the region layer.")] = None,
        wait_seconds: Annotated[float, Field(ge=0, le=120)] = DEFAULT_WAIT,
    ) -> str:
        """Classify every cell of a mask positive or negative for each active channel,
        as the GUI's Cell positivity panel: one positivity layer per marker, named after
        it. Replaces all existing positivity layers. Inactive original channels get
        every cell negative; inactive derived channels get no layer. Choose channels
        with edit_layers (active/inactive)."""
        from opal_studio.core.positivity import ai_positivity, can_be_active, threshold_positivity

        ds_id, ds = app.store.dataset(dataset)
        mask_layer = app.store.layer(ds, mask, kind="mask")
        the_area = _area(ds, area, box, region)
        if not any(can_be_active(l) and l.active for l in ds.layers):
            raise ValueError("No channel is active. Make the channels to classify active with edit_layers.")

        def register(layer):
            return app.store.add_layer(ds, layer, unique=False)

        def work(job):
            if method == "threshold":
                result = threshold_positivity(
                    ds, mask_layer, method=threshold_method, area=the_area, register=register,
                    progress=lambda d, t: job.step(f"channel {d}/{t}") if d else None, log=job.step)
                head = (f"Threshold positivity ({threshold_method}) on {result['cells']:,} cells of "
                        f"{mask_layer.name} in {ds_id}:")
                if result["unthresholded"]:
                    head += f"\n  No threshold (too few cells with signal): {', '.join(result['unthresholded'])}"
            else:
                from opal_studio import model_store
                job.step("resolving the positivity model")
                path = model_store.resolve(model_store.ref("cellpos"))
                from opal_studio.mcp_server.tools.segment import watch_cancel
                result = ai_positivity(
                    ds, mask_layer, path, area=the_area, register=register,
                    on_progress=lambda v, t: job.lines.append(f"progress {v * 100 // t}%") if v else None,
                    on_start=lambda proc: watch_cancel(job)(proc, _NoStop()), log=job.step)
                head = f"AI positivity on {result['cells']:,} cells of {mask_layer.name} in {ds_id}:"
            job.check()
            return head + "\n" + positivity_report(result, ds)

        return run_or_job(app, f"{method} positivity on {mask_layer.name}", work, wait_seconds)

    @tool(server)
    def set_thresholds(
        thresholds: Annotated[dict[str, float], Field(description=(
            "{marker: threshold}, in the marker's mean intensity units."))],
        dataset: DatasetRef = None,
    ) -> str:
        """Re-classify markers at new thresholds (the GUI's threshold slider), using
        the means from the last threshold positivity or measure."""
        import numpy as np
        from opal_studio.core.positivity import set_threshold

        ds_id, ds = app.store.dataset(dataset)
        if ds.measurements is None:
            raise ValueError("no measurements: run positivity (method='threshold') or measure first")
        lines = []
        for ref, value in thresholds.items():
            marker = ref if ref in ds.measurements.means else app.store.layer(ds, ref, kind="image").name
            layer = set_threshold(ds, marker, value)
            if not layer.id:
                app.store._assign(layer)
            lut = np.asarray(layer.pos_lut)
            pos, neg = int((lut == 2).sum()), int((lut == 1).sum())
            lines.append(f"  {marker}: threshold {value:g} -> {pos:,}/{pos + neg:,} positive "
                         f"({pos / max(1, pos + neg):.1%})")
        return f"Updated {ds_id}:\n" + "\n".join(lines)


class _NoStop:
    """The AI worker has no stop event; cancelling terminates it."""
    def set(self):
        pass
