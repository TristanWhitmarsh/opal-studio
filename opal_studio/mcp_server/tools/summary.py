"""Summaries of a dataset's layers."""

from __future__ import annotations

from typing import Annotated, Optional

from pydantic import Field

from opal_studio.mcp_server.tools._common import App, describe_dataset, fmt_um, layer_summary, tool
from opal_studio.mcp_server.tools.data import DatasetRef


def mask_line(l, ds) -> str:
    from opal_studio.core.dataset import label_stats
    st = label_stats(l.labels(), ds.pixel_size)
    line = f"{l.id} {l.name}: {st['objects']:,} objects, {st['covered_fraction']:.1%} of the area"
    if st["objects"]:
        a = st["area_px"]
        line += f"; area px min {a['min']}, median {a['median']:.0f}, mean {a['mean']:.1f}, max {a['max']}"
        if "area_um2" in st:
            u = st["area_um2"]
            line += f"; median {fmt_um(u['median'])} µm², mean {fmt_um(u['mean'])} µm²"
            per_mm2 = st["objects"] / (ds.width * ds.height * ds.pixel_size ** 2) * 1e6
            line += f"; density {per_mm2:,.0f}/mm²"
    if l.origin:
        line += f"  [{l.origin}]"
    return line


def type_counts(ds):
    """(counts, total, label source) of cells per type, as the GUI's cell export
    assigns them, or None when there is no cell label map to count with."""
    import numpy as np
    from opal_studio.core.cell_table import cell_phenotypes
    from opal_studio.core.project import working_labels_of

    types = [l for l in ds.layers if l.kind == "type" and l.data is not None]
    if not types:
        return None
    labels = working_labels_of(ds)
    if labels is None:
        return None
    ids = np.unique(labels)
    ids = ids[ids > 0]
    assigned = cell_phenotypes(labels, [(l.name, l.data) for l in types])
    counts: dict[str, int] = {l.name: 0 for l in types}
    for cid in ids:
        name = assigned.get(int(cid), "Unknown")
        counts[name] = counts.get(name, 0) + 1
    source = ("the clustering's cell map" if ds.clustering is not None and ds.clustering.working_labels is not None
              else "the cell map of the positivity layers")
    return counts, int(ids.size), source


def register(server, app: App) -> None:

    @tool(server)
    def summarize(
        dataset: DatasetRef = None,
        layers: Annotated[Optional[list[str]], Field(description=(
            "Layers to summarise (IDs or names). Default: every mask, positivity layer, "
            "cell type and region. Naming a channel gives its intensity statistics "
            "(reads its pixels)."))] = None,
    ) -> str:
        """Summarise a dataset: object counts and sizes per mask, % positive per marker,
        the number of cells of each type, and intensity statistics for channels you
        name. Text only, no arrays."""
        import numpy as np

        ds_id, ds = app.store.dataset(dataset)
        lines = [describe_dataset(ds_id, ds)]
        if layers:
            chosen = [app.store.layer(ds, r) for r in layers]
        else:
            chosen = [l for l in ds.layers if l.kind in ("mask", "positivity", "region")]
        masks = [l for l in chosen if l.kind == "mask"]
        positivity = [l for l in chosen if l.kind == "positivity"]
        images = [l for l in chosen if l.kind in ("channel", "derived")]
        regions = [l for l in chosen if l.kind == "region"]
        types = [l for l in chosen if l.kind == "type"] if layers else ds.layers_of("type")

        if masks:
            lines.append("Masks:")
            lines += [f"  {mask_line(l, ds)}" for l in masks]
        if positivity:
            lines.append("Positivity (positive / cells classified):")
            lines += [f"  {l.id} {l.source_marker or l.name}: {layer_summary(l)}" for l in positivity]
        if types:
            tc = type_counts(ds)
            if tc is None:
                lines.append("Cell types (no cell label map to count cells with; area shown):")
                lines += [f"  {l.id} {l.name}: {layer_summary(l)}" for l in types]
            else:
                counts, total, source = tc
                lines.append(f"Cells per type ({total:,} cells, from {source}; a cell in "
                             f"several types counts for the last):")
                wanted = {l.name for l in types}
                for name, n in counts.items():
                    if name in wanted or name == "Unknown":
                        lines.append(f"  {name}: {n:,} ({n / max(1, total):.1%})")
                missing = [t for t in ds.phenotypes.get("cell_types", []) if t not in counts]
                for name in missing:
                    lines.append(f"  {name}: 0 (no cell matched its definition)")
        if regions:
            lines.append("Regions:")
            lines += [f"  {l.id} {l.name}: {layer_summary(l)}" for l in regions]
        for l in images:
            data = ds.read_channel(l)
            p1, p50, p99 = np.percentile(data, (1, 50, 99))
            lines.append(f"{l.id} {l.name}: min {data.min():.4g}, p1 {p1:.4g}, median {p50:.4g}, "
                         f"mean {data.mean():.4g}, p99 {p99:.4g}, max {data.max():.4g}")
        if len(lines) == 1:
            lines.append("Nothing to summarise yet: segment a channel first.")
        return "\n".join(lines)
