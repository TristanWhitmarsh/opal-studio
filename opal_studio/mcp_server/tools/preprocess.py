"""Channel preprocessing and virtual brightfield."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from pydantic import Field

from opal_studio.core.preprocess import BRIGHTFIELD_PRESETS, FILTERS
from opal_studio.mcp_server.tools._common import DEFAULT_WAIT, App, run_or_job, tool
from opal_studio.mcp_server.tools.data import DatasetRef

_FILTER_DOC = "; ".join(f"{k}: " + ", ".join(f"{p}={v!r}" for p, v in d.items()) for k, d in FILTERS.items())


def register(server, app: App) -> None:

    @tool(server)
    def preprocess(
        channels: Annotated[list[str], Field(min_length=1, max_length=2, description=(
            "The channel to filter; for method='merge', the two channels to average."))],
        method: Annotated[Literal["median", "opening", "clahe", "subtract background", "remove hotpixels",
                                  "intensity rescale", "equalize", "merge"], Field(description=(
            "Filter, as the GUI's Filter tab; 'equalize' is percentile rescaling plus CLAHE; 'merge' "
            "averages two channels (the Merge tab)."))],
        params: Annotated[Optional[dict[str, Any]], Field(description=(
            "The filter's parameters, defaults as the GUI: " + _FILTER_DOC
            + "; equalize: as clahe."))] = None,
        dataset: DatasetRef = None,
        wait_seconds: Annotated[float, Field(ge=0, le=120)] = DEFAULT_WAIT,
    ) -> str:
        """Filter a channel (or average two) into a new derived channel, named as in
        the GUI (e.g. '191Ir_DNA_Median1'). Derived channels start inactive: make one
        active with edit_layers to include it in positivity. Segment, measure and
        cluster on it like any channel."""
        from opal_studio.core.dataset import Layer
        from opal_studio.core.preprocess import apply_filter, equalize, merge

        ds_id, ds = app.store.dataset(dataset)
        layers = [app.store.layer(ds, c, kind="image") for c in channels]
        if method == "merge" and len(layers) != 2:
            raise ValueError("merge takes two channels")
        if method != "merge" and len(layers) != 1:
            raise ValueError(f"{method} takes one channel")
        defaults = FILTERS.get("clahe" if method == "equalize" else method, {})
        given = dict(params or {})
        unknown = sorted(set(given) - set(defaults))
        if unknown:
            raise ValueError(f"{method} has no parameter(s) {', '.join(unknown)}; valid: "
                             f"{', '.join(defaults) or 'none'}")
        used = dict(defaults, **given)
        if "clahe_kernel" in used and not isinstance(used["clahe_kernel"], (tuple, list)):
            k = int(used["clahe_kernel"])
            used["clahe_kernel"] = (k, k)
        if "clahe_kernel" in used:
            used["clahe_kernel"] = tuple(used["clahe_kernel"])

        def work(job):
            import numpy as np
            job.step(f"{method} on {', '.join(l.name for l in layers)}")
            if method == "merge":
                x, suffix = merge(ds.read_channel(layers[0]), ds.read_channel(layers[1]))
                base = f"{layers[0].name}_{layers[1].name}"
            elif method == "equalize":
                x, suffix = equalize(ds.read_channel(layers[0]), used)
                base = layers[0].name
            else:
                x, suffix = apply_filter(ds.read_channel(layers[0]), method, used)
                base = layers[0].name
            job.check()
            name = ds.unique_name(f"{base}{suffix}", always_suffix=True)
            layer = app.store.add_layer(ds, Layer(name, "derived", data=np.asarray(x), active=False,
                                                  origin=f"{method} of {', '.join(l.name for l in layers)}"),
                                        unique=False)
            x = np.asarray(x)
            return (f"Created derived channel {layer.id} '{layer.name}' in {ds_id} (inactive): min {x.min():.4g}, "
                    f"mean {x.mean():.4g}, max {x.max():.4g}. Params: "
                    + (", ".join(f"{k}={v!r}" for k, v in used.items()) or "none"))

        return run_or_job(app, f"{method} in {ds_id}", work, wait_seconds)

    @tool(server)
    def make_brightfield(
        dataset: DatasetRef = None,
        preset: Annotated[str, Field(description="Stain preset: " + ", ".join(BRIGHTFIELD_PRESETS) + ".")] = "H&E",
        config_json: Annotated[Optional[str], Field(description=(
            "A full multiplex2brightfield configuration as JSON, instead of a preset."))] = None,
        wait_seconds: Annotated[float, Field(ge=0, le=120)] = DEFAULT_WAIT,
    ) -> str:
        """Generate a virtual brightfield (e.g. H&E) image from all image channels, as
        the GUI's Brightfield tab. It is kept with the dataset, saved in projects and
        exported with export(kind='brightfield')."""
        from opal_studio.core.preprocess import brightfield

        ds_id, ds = app.store.dataset(dataset)
        if not config_json and preset not in BRIGHTFIELD_PRESETS:
            raise ValueError(f"unknown preset {preset!r}; presets: {', '.join(BRIGHTFIELD_PRESETS)}")
        images = [l for l in ds.layers if l.kind in ("channel", "derived") and not (l.kind == "channel" and l.channel < 0)]
        if not images:
            raise ValueError("No image channels found for brightfield generation.")

        def work(job):
            job.step(f"reading {len(images)} channels")
            data = [ds.read_channel(l) for l in images]
            job.step(f"generating {preset if not config_json else 'custom'} brightfield")
            rgb = brightfield([l.name for l in images], data, preset, config_json)
            ds.brightfield = rgb
            return (f"Generated a {'custom' if config_json else preset} virtual brightfield for {ds_id}: "
                    f"{rgb.shape[1]} x {rgb.shape[0]} px RGB, mean colour "
                    f"({', '.join(f'{v:.0f}' for v in rgb.reshape(-1, 3).mean(axis=0))}).")

        return run_or_job(app, f"brightfield for {ds_id}", work, wait_seconds)
