"""Images for the agent to look at: channels with the GUI's overlays."""

from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from mcp.server.mcpserver import Image
from pydantic import Field

from opal_studio.core.render import DEFAULT_SIZE, MAX_PANELS, MAX_SIZE
from opal_studio.mcp_server.tools._common import App, tool
from opal_studio.mcp_server.tools.data import DatasetRef

Limit = Union[float, str]


def register(server, app: App) -> None:

    @tool(server)
    def render(
        channels: Annotated[Optional[list[str]], Field(description=(
            "Image channels to show (IDs, names or a unique part of a name). Omit for a "
            "brightfield scan to see the RGB scan itself."))] = None,
        mode: Annotated[Literal["panels", "composite"], Field(description=(
            "'panels': each channel in grey in its own panel, same area, own limits (up to "
            f"{MAX_PANELS}); usually the clearest. 'composite': channels added in colour, as "
            "the GUI shows them."))] = "panels",
        box: Annotated[Optional[list[float]], Field(min_length=4, max_length=4, description=(
            "[x, y, width, height] in dataset pixels (the tick labels of an earlier image). "
            "Omit for the whole dataset."))] = None,
        region: Annotated[Optional[str], Field(description=(
            "Instead of box: the bounding box of this region layer."))] = None,
        overlays: Annotated[Optional[list[str]], Field(description=(
            "Layers drawn on top: masks (each object its GUI colour), positivity layers "
            "(positive green, negative red), cell types (their colour), regions."))] = None,
        style: Annotated[Literal["outline", "fill"], Field(description=(
            "Overlays as outlines (traced at full resolution) or filled. Objects too small to "
            "outline at the chosen scale are filled, and the reply says so."))] = "outline",
        limits: Annotated[Optional[dict[str, list[Limit]]], Field(description=(
            "Display limits per channel name, or 'default' for all: [low, high], each an "
            "intensity value or a percentile such as '95%'. Omitted: the project's saved "
            "limits, else the GUI's 1% to 99.9% of the whole image."))] = None,
        basis: Annotated[Literal["image", "crop"], Field(description=(
            "What percentile limits are taken over: the whole image (same brightness in every "
            "crop; an empty crop looks empty) or this crop (stretched to its own contrast)."))] = "image",
        colors: Annotated[Optional[dict[str, str]], Field(description=(
            "composite: colour per channel name (red, green, blue, cyan, magenta, yellow, "
            "white, orange, grey or #rrggbb). Default: the channel's own colour."))] = None,
        size: Annotated[int, Field(ge=128, le=MAX_SIZE, description=(
            "Longest side of the image in pixels; picks the pyramid level."))] = DEFAULT_SIZE,
        level: Annotated[Optional[int], Field(ge=0, description=(
            "Force a pyramid level (0 = full resolution). Default: the most detailed level "
            "that fits size."))] = None,
        brightness: Annotated[float, Field(gt=0, le=20, description=(
            "composite: overall brightness, as the GUI's slider."))] = 1.0,
        dataset: DatasetRef = None,
    ) -> list[Union[str, Image]]:
        """Look at the data: an image of channels with masks, positivity, cell types or
        regions drawn on top, as the GUI shows them, plus the numbers behind it.

        Pixels come from a stored pyramid level, never interpolated; the most detailed
        level that fits `size` is used. If none fits (e.g. no pyramid), the coarsest
        level is block-averaged and the reply says RESAMPLED: an overview, not for
        judging cells. Small crops are enlarged by whole-pixel replication. Tick labels
        are dataset pixel coordinates: zoom in by passing a box read off them.

        The reply lists, per channel, the limits used and the crop's and the whole
        image's min / median / 99th percentile / max, and says when a crop looks
        empty. Start with an overview of the whole dataset, then zoom in; use panels
        to judge single markers and adjust limits between calls.
        """
        from opal_studio.core.render import render_image

        ds_id, ds = app.store.dataset(dataset)
        if box is not None and region is not None:
            raise ValueError("give box or region, not both")
        window = None
        if box is not None:
            window = tuple(box)
        elif region is not None:
            import numpy as np
            r = app.store.layer(ds, region, kind="region")
            pts = np.concatenate([np.asarray(x, dtype=np.float64) for rs in (r.rings or {}).values() for x in rs])
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            window = (x0, y0, x1 - x0, y1 - y0)
        rgb = not channels
        if rgb and not getattr(ds.source, "is_rgb", False):
            raise ValueError("give channels to show; " + ", ".join(
                l.name for l in ds.layers if l.kind in ("channel", "derived"))[:600])
        chosen = [app.store.layer(ds, c, kind="image") for c in (channels or [])]
        over = [app.store.layer(ds, o, kind=("mask", "positivity", "type", "region")) for o in (overlays or [])]
        # Limits and colours may name a channel by any of its references.
        by_ref = {}
        for ref, layer in zip(channels or [], chosen):
            by_ref[ref] = layer.name
            by_ref[layer.name] = layer.name
            by_ref[layer.id] = layer.name

        def rekey(d):
            if not d:
                return d
            out = {}
            for k, v in d.items():
                if k == "default":
                    out[k] = v
                elif k in by_ref:
                    out[by_ref[k]] = v
                else:
                    out[app.store.layer(ds, k, kind="image").name] = v
            return out

        png, text = render_image(ds, channels=chosen, rgb=rgb, mode=mode, overlays=over, style=style,
                                 limits=rekey(limits), basis=basis, colors=rekey(colors), window=window,
                                 size=size, level=level, brightness=brightness)
        return [f"{ds_id}: {text}", Image(data=png, format="png")]
