"""Operations on mask layers."""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import Field

from opal_studio.mcp_server.tools._common import tool, DEFAULT_WAIT, App, run_or_job
from opal_studio.mcp_server.tools.data import DatasetRef


def register(server, app: App) -> None:

    @tool(server)
    def mask_op(
        mask: Annotated[str, Field(description="The mask layer: ID or name.")],
        op: Annotated[Literal["expand"], Field(description=(
            "'expand': grow every object by `pixels`, keeping its ID (e.g. nuclei to cells)."))] = "expand",
        pixels: Annotated[int, Field(ge=1, le=200, description=(
            "expand: how far to grow each object, in pixels. GUI default 6."))] = 6,
        mode: Annotated[Literal["watershed", "labelmap"], Field(description=(
            "expand: 'watershed' keeps a one-pixel gap between touching objects "
            "(the GUI's Binary Mask mode); 'labelmap' lets them meet (Label Map mode)."))] = "watershed",
        dataset: DatasetRef = None,
        name: Annotated[Optional[str], Field(description=(
            "Name of the new mask layer. Default: '<mask>_Expand'."))] = None,
        wait_seconds: Annotated[float, Field(ge=0, le=120, description=(
            "How long to wait for the result before returning a job ID."))] = DEFAULT_WAIT,
    ) -> str:
        """Make a new mask layer from an existing one. The original is kept.

        Ops: 'expand' (more ops — size filter, merge — will follow)."""
        from opal_studio.core.dataset import Layer, expand, label_stats

        ds_id, ds = app.store.dataset(dataset)
        src = app.store.layer(ds, mask, kind="mask")

        def work(job):
            job.step(f"expanding {src.name} by {pixels} px ({mode})")
            labels = expand(src.labels(), pixels, mode)
            job.check()
            layer = app.store.add_layer(ds, Layer(
                name or f"{src.name}_Expand", "mask", data=labels,
                origin=f"{src.name} expanded {pixels} px ({mode})"))
            before, after = label_stats(src.labels()), label_stats(labels, ds.pixel_size)
            text = (f"Created mask {layer.id} '{layer.name}' in {ds_id}: {after['objects']:,} objects "
                    f"(from {before['objects']:,}).")
            if after["objects"] and before["objects"]:
                text += (f"\nMedian area {before['area_px']['median']:.0f} -> "
                         f"{after['area_px']['median']:.0f} px; coverage "
                         f"{before['covered_fraction']:.1%} -> {after['covered_fraction']:.1%}.")
            return text

        return run_or_job(app, f"expand {src.name} in {ds_id}", work, wait_seconds)
