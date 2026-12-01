"""Summaries of a dataset's layers."""

from __future__ import annotations

from typing import Annotated, Optional

from pydantic import Field

from opal_studio.mcp_server.tools._common import tool, App, describe_dataset, fmt_um
from opal_studio.mcp_server.tools.data import DatasetRef


def register(server, app: App) -> None:

    @tool(server)
    def summarize(
        dataset: DatasetRef = None,
        layers: Annotated[Optional[list[str]], Field(description=(
            "Layers to summarise (IDs or names). Default: every mask. Naming a "
            "channel gives its intensity statistics (reads its pixels)."))] = None,
    ) -> str:
        """Summarise a dataset: object counts and sizes per mask, and intensity
        statistics for channels you name. Text only, no arrays."""
        import numpy as np
        from opal_studio.core.dataset import label_stats

        ds_id, ds = app.store.dataset(dataset)
        chosen = ([app.store.layer(ds, r) for r in layers] if layers
                  else [l for l in ds.layers if l.kind == "mask"])
        lines = [describe_dataset(ds_id, ds)]
        if not chosen:
            lines.append("No masks yet: segment a channel first.")
        for l in chosen:
            if l.kind == "mask":
                st = label_stats(l.data, ds.pixel_size)
                line = f"{l.id} {l.name}: {st['objects']:,} objects, {st['covered_fraction']:.1%} of the area"
                if st["objects"]:
                    a = st["area_px"]
                    line += (f"; area px min {a['min']}, median {a['median']:.0f}, "
                             f"mean {a['mean']:.1f}, max {a['max']}")
                    if "area_um2" in st:
                        u = st["area_um2"]
                        line += f"; median {fmt_um(u['median'])} µm², mean {fmt_um(u['mean'])} µm²"
                    if ds.width * ds.height:
                        per_mm2 = (st["objects"] / (ds.width * ds.height * ds.pixel_size ** 2) * 1e6
                                   if ds.pixel_size else None)
                        if per_mm2:
                            line += f"; density {per_mm2:,.0f}/mm²"
                if l.origin:
                    line += f"  [{l.origin}]"
                lines.append(line)
            else:
                data = ds.read_channel(l)
                p1, p50, p99 = np.percentile(data, (1, 50, 99))
                lines.append(f"{l.id} {l.name}: min {data.min():.4g}, p1 {p1:.4g}, median {p50:.4g}, "
                             f"mean {data.mean():.4g}, p99 {p99:.4g}, max {data.max():.4g}")
        return "\n".join(lines)
