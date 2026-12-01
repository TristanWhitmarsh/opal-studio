"""Operations on mask layers: expand, filter by size, merge (CellSampler)."""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import Field

from opal_studio.mcp_server.tools._common import DEFAULT_WAIT, App, run_or_job, tool
from opal_studio.mcp_server.tools.data import DatasetRef


def register(server, app: App) -> None:

    @tool(server)
    def mask_op(
        op: Annotated[Literal["expand", "filter_size", "merge"], Field(description=(
            "'expand': grow every object by `pixels`, keeping its ID (e.g. nuclei to cells). "
            "'filter_size': keep objects whose area is within [min_size, max_size] px. "
            "'merge': combine several masks into one (`masks`, `strategy`)."))],
        mask: Annotated[Optional[str], Field(description=(
            "expand / filter_size: the mask layer (ID or name)."))] = None,
        masks: Annotated[Optional[list[str]], Field(description=(
            "merge: two or more mask layers, in order (for 'simple', later masks win overlaps)."))] = None,
        pixels: Annotated[int, Field(ge=1, le=200, description=(
            "expand: how far to grow each object, in pixels. GUI default 6."))] = 6,
        mode: Annotated[Literal["watershed", "labelmap"], Field(description=(
            "expand: 'watershed' keeps a one-pixel gap between touching objects "
            "(the GUI's Binary Mask mode); 'labelmap' lets them meet (Label Map mode)."))] = "watershed",
        min_size: Annotated[int, Field(ge=0, description="filter_size: smallest area kept (px).")] = 0,
        max_size: Annotated[int, Field(ge=0, description="filter_size: largest area kept (px).")] = 10**9,
        strategy: Annotated[Literal["simple", "pop", "j1", "cstd"], Field(description=(
            "merge: 'simple' (lay the masks down in order, a later cell evicting any earlier "
            "cell it overlaps), or CellSampler's 'pop' (largest cell count), 'j1' (highest "
            "Jaccard), 'cstd' (minimum area variance), which choose the best mask "
            "neighbourhood by neighbourhood."))] = "pop",
        nsize: Annotated[int, Field(ge=4, le=10000, description=(
            "merge (CellSampler): neighbourhood size in pixels. GUI default 40."))] = 40,
        dataset: DatasetRef = None,
        name: Annotated[Optional[str], Field(description=(
            "Name of the new mask. Default as the GUI: '<mask>_Expand', '<mask>_Filter', "
            "'Merged' or 'Sampled_Count/_Jac/_Var'."))] = None,
        wait_seconds: Annotated[float, Field(ge=0, le=120, description=(
            "How long to wait for the result before returning a job ID."))] = DEFAULT_WAIT,
    ) -> str:
        """Make a new mask layer from existing ones; the originals are kept.

        Works on each mask's label map (for the GUI's binary expanded masks, the
        label map kept beside them). CellSampler numbers its cells in a random
        order: the same objects, different IDs, on every run.
        """
        from opal_studio.core.dataset import Layer, expand, label_stats
        from opal_studio.core.masks import filter_size, merge_masks

        ds_id, ds = app.store.dataset(dataset)
        if op in ("expand", "filter_size"):
            if not mask:
                raise ValueError(f"{op} needs mask")
            src = app.store.layer(ds, mask, kind="mask")
            sources = [src]
        else:
            if not masks or len(masks) < 2:
                raise ValueError("merge needs masks: two or more mask layers")
            sources = [app.store.layer(ds, m, kind="mask") for m in masks]
        if op == "filter_size" and min_size > max_size:
            raise ValueError("min_size is larger than max_size")

        def work(job):
            if op == "expand":
                job.step(f"expanding {sources[0].name} by {pixels} px ({mode})")
                labels = expand(sources[0].labels(), pixels, mode)
                default = f"{sources[0].name}_Expand"
                how = f"{sources[0].name} expanded {pixels} px ({mode})"
            elif op == "filter_size":
                job.step(f"filtering {sources[0].name} to {min_size}-{max_size} px")
                labels = filter_size(sources[0].labels(), min_size, max_size).astype("int32")
                default = f"{sources[0].name}_Filter"
                how = f"{sources[0].name} filtered to {min_size}-{max_size} px"
            else:
                job.step(f"merging {', '.join(s.name for s in sources)} ({strategy})")
                labels, default = merge_masks([s.labels() for s in sources], strategy, nsize)
                how = f"{strategy} merge of {', '.join(s.name for s in sources)}"
            job.check()
            layer = app.store.add_layer(ds, Layer(name or default, "mask", data=labels, origin=how))
            after = label_stats(labels, ds.pixel_size)
            befores = ", ".join(f"{s.name} {label_stats(s.labels())['objects']:,}" for s in sources)
            text = (f"Created mask {layer.id} '{layer.name}' in {ds_id}: {after['objects']:,} objects "
                    f"(from {befores}).")
            if after["objects"]:
                text += (f"\nMedian area {after['area_px']['median']:.0f} px; coverage "
                         f"{after['covered_fraction']:.1%}.")
            return text

        what = sources[0].name if op != "merge" else f"{len(sources)} masks"
        return run_or_job(app, f"{op} {what} in {ds_id}", work, wait_seconds)
