"""Segmentation."""

from __future__ import annotations

from typing import Annotated, Any, Optional

from pydantic import Field

from opal_studio.core.segment import METHODS, describe_methods
from opal_studio.mcp_server.tools._common import tool, DEFAULT_WAIT, App, run_or_job
from opal_studio.mcp_server.tools.data import DatasetRef


def register(server, app: App) -> None:

    description = (
        "Segment cells or nuclei in a dataset; the result is a new mask layer.\n\n"
        "Each input channel is scaled to 0..1 between its 1st and 99.8th percentiles "
        "and the channels are summed, as in the GUI. Runs over the dataset's whole "
        "region: crop first to segment part of an image.\n\n"
        "Runs as a background job: if it finishes within wait_seconds the result is "
        "returned directly, otherwise a job ID (check it with the job tool).\n\n"
        "Methods and their params (pass params as an object; unknown names are "
        "rejected, missing ones take the default):\n" + describe_methods())

    @tool(server, description=description)
    def segment(
        channels: Annotated[list[str], Field(min_length=1, description=(
            "Input channel(s): layer IDs, names, or a unique part of a name "
            "(e.g. '191Ir' or 'DNA')."))],
        method: Annotated[str, Field(description=(
            "Segmentation method: " + ", ".join(METHODS) + "."))] = "watershed",
        params: Annotated[Optional[dict[str, Any]], Field(description=(
            "Method parameters; see the method list in this tool's description."))] = None,
        dataset: DatasetRef = None,
        name: Annotated[Optional[str], Field(description=(
            "Name of the new mask layer. Default: the method's name."))] = None,
        wait_seconds: Annotated[float, Field(ge=0, le=120, description=(
            "How long to wait for the result before returning a job ID."))] = DEFAULT_WAIT,
    ) -> str:
        from opal_studio.core.dataset import Layer, label_stats, segment as run_segment

        ds_id, ds = app.store.dataset(dataset)
        if ds.source.is_rgb:
            raise ValueError("segmenting brightfield RGB scans is not supported by the server yet")
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; available: {', '.join(METHODS)}")
        layers = [app.store.layer(ds, c, kind="channel") for c in channels]
        used = METHODS[method].resolve(params)      # check params before starting the job

        def work(job):
            labels, used_ = run_segment(ds, layers, method, used, progress=job.step)
            job.check()
            layer = app.store.add_layer(ds, Layer(
                name or method.capitalize(), "mask", data=labels,
                origin=f"{method} on {', '.join(l.name for l in layers)}"))
            st = label_stats(labels, ds.pixel_size)
            text = [f"Created mask {layer.id} '{layer.name}' in {ds_id}: {st['objects']:,} objects."]
            if st["objects"]:
                a = st["area_px"]
                text.append(f"Area px: median {a['median']:.0f}, mean {a['mean']:.1f}, "
                            f"range {a['min']}-{a['max']}.")
            text.append("Params: " + ", ".join(f"{k}={v!r}" for k, v in used_.items()))
            return "\n".join(text)

        title = f"{method} on {ds_id} ({', '.join(l.name for l in layers)})"
        return run_or_job(app, title, work, wait_seconds)
