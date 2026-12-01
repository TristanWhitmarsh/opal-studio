"""Segmentation, and the models it uses."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from pydantic import Field

from opal_studio.core.segment import METHODS, describe_methods
from opal_studio.mcp_server.tools._common import DEFAULT_WAIT, App, run_or_job, tool
from opal_studio.mcp_server.tools.data import DatasetRef

RGB_NAMES = {"rgb", "brightfield", "brightfield (rgb)"}


def resolve_area(app, ds, area, box, region):
    """core.dataset.Area for the tool's area arguments."""
    from opal_studio.core.dataset import Area
    if area == "full":
        if box or region:
            raise ValueError("box and region need area='box' / area='region'")
        return Area.full()
    if area == "box":
        if not box or len(box) != 4:
            raise ValueError("area='box' needs box=[x, y, width, height] in pixels")
        return Area.of_box(*box)
    if area == "region":
        if not region:
            raise ValueError("area='region' needs region (a region layer's ID or name)")
        layer = app.store.layer(ds, region, kind="region")
        return Area.of_regions([r for rs in (layer.rings or {}).values() for r in rs], True)
    regions = ds.layers_of("region")
    if not regions:
        raise ValueError("there are no regions: add one with add_region, or open a project that has some")
    return Area.of_regions([r for l in regions for rs in (l.rings or {}).values() for r in rs], False)


def watch_cancel(job):
    """on_start for run_worker: stop the worker process when the job is cancelled."""
    import threading

    def on_start(proc, stop_event):
        def watch():
            while proc.is_alive():
                if job._cancel.wait(0.5):
                    job.lines.append("stopping the worker process")
                    stop_event.set()
                    proc.terminate()
                    return
        threading.Thread(target=watch, daemon=True).start()
    return on_start


def register(server, app: App) -> None:

    description = (
        "Segment cells or nuclei; each result is a new mask layer (or overwrites `target`).\n\n"
        "Input channels are scaled to 0..1 between their 1st and 99.8th percentiles, as in the "
        "GUI. channels=['rgb'] gives the brightfield scan itself to the models that take RGB; a "
        "brightfield scan also has a Hematoxylin channel. area: 'full' (default), 'box' with "
        "box=[x, y, width, height] px (cells cut by its edge are dropped), 'region' with region="
        "<region layer> or 'regions' (all regions; only cells whose centre is inside are kept). "
        "target=<mask layer> merges into that mask instead (the GUI's 'overwrite selected mask'): "
        "its cells in the area are replaced.\n\n"
        "Deep-learning methods run in a worker process, as a background job: if it finishes "
        "within wait_seconds the result is returned, otherwise a job ID (check it with the job "
        "tool). Models download on first use (or ahead with download_models).\n\n"
        "Methods, their input channels, models and params (pass params as an object; unknown "
        "names are rejected, missing ones take the default):\n" + describe_methods())

    @tool(server, description=description)
    def segment(
        channels: Annotated[list[str], Field(min_length=1, description=(
            "Input channel(s): layer IDs, names, or a unique part of a name (e.g. 'DNA1'); "
            "or ['rgb'] for the brightfield scan."))],
        method: Annotated[str, Field(description="Method: " + ", ".join(METHODS) + ".")] = "watershed",
        model: Annotated[Optional[str], Field(description=(
            "Model name (see list_models). Default: the method's first model."))] = None,
        params: Annotated[Optional[dict[str, Any]], Field(description=(
            "Method parameters; see this tool's description."))] = None,
        area: Annotated[Literal["full", "box", "region", "regions"], Field(description=(
            "Where to segment."))] = "full",
        box: Annotated[Optional[list[float]], Field(description=(
            "area='box': [x, y, width, height] in pixels of this dataset."))] = None,
        region: Annotated[Optional[str], Field(description="area='region': the region layer.")] = None,
        target: Annotated[Optional[str], Field(description=(
            "A mask layer to merge the result into instead of making a new one."))] = None,
        dataset: DatasetRef = None,
        name: Annotated[Optional[str], Field(description=(
            "Name of the new mask layer. Default: the method's (e.g. 'StarDist')."))] = None,
        wait_seconds: Annotated[float, Field(ge=0, le=120, description=(
            "How long to wait for the result before returning a job ID."))] = DEFAULT_WAIT,
    ) -> str:
        from opal_studio.core.dataset import (
            Layer, check_inputs, label_stats, model_entry, run_segmentation,
        )

        ds_id, ds = app.store.dataset(dataset)
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; available: {', '.join(METHODS)}")
        rgb = [c for c in channels if c.strip().casefold() in RGB_NAMES]
        if rgb and not ds.source.is_rgb:
            raise ValueError(f"{ds_id} is not a brightfield RGB scan")
        layers = [app.store.layer(ds, c, kind="image") for c in channels if c not in rgb]
        the_area = resolve_area(app, ds, area, box, region)
        target_layer = app.store.layer(ds, target, kind="mask") if target else None
        model_name = None if method == "watershed" else model_entry(method, model)[0]
        # Check everything that can be checked before starting the job.
        check_inputs(method, model_name, layers, bool(rgb))
        METHODS[method].resolve(params, {"model": model_name, "rgb": bool(rgb)})

        inputs = "the RGB scan" if rgb else ", ".join(l.name for l in layers)

        def work(job):
            existing = target_layer.data if target_layer is not None else None
            results, used, info = run_segmentation(
                ds, layers, method, params, model=model_name, rgb=bool(rgb), area=the_area,
                existing=existing, progress=job.step, on_start=watch_cancel(job),
                cancelled=lambda: job._cancel.is_set())
            job.check()
            if not results:
                return f"{method} found nothing to return."
            lines = []
            where = "" if the_area.mode == "full" else f" in {the_area.mode} {box or region or ''}".rstrip()
            for labels, result_name, _is_cell in results:
                st = label_stats(labels, ds.pixel_size)
                if target_layer is not None:
                    target_layer.data, target_layer.aux = labels, None
                    target_layer.origin = f"{target_layer.origin}; {method} merged{where}"
                    lines.append(f"Updated mask {target_layer.id} '{target_layer.name}': {st['objects']:,} objects.")
                    continue
                label = name if name and len(results) == 1 else (f"{name} {result_name}" if name else result_name)
                layer = app.store.add_layer(ds, Layer(
                    label, "mask", data=labels,
                    origin=f"{method}{f' ({model_name})' if model_name else ''} on {inputs}{where}"))
                line = f"Created mask {layer.id} '{layer.name}' in {ds_id}: {st['objects']:,} objects"
                if st["objects"]:
                    a = st["area_px"]
                    line += f"; area px median {a['median']:.0f}, mean {a['mean']:.1f}"
                lines.append(line + ".")
            shown = {k: ("(token)" if k == "api_key" else v) for k, v in used.items()}
            lines.append(f"Method {method}{f', model {model_name}' if model_name else ''}; params: "
                         + ", ".join(f"{k}={v!r}" for k, v in shown.items()))
            return "\n".join(lines)

        title = f"{method} on {ds_id} ({inputs})"
        return run_or_job(app, title, work, wait_seconds)

    @tool(server)
    def list_models(
        method: Annotated[Optional[str], Field(description=(
            "A segmentation method (" + ", ".join(m for m in METHODS if m != "watershed")
            + "). Omit for all."))] = None,
    ) -> str:
        """The models each segmentation method offers, whether each is downloaded,
        what input it takes, and (for one method) its parameters with defaults."""
        from opal_studio.core import models as M

        methods = [method] if method else [m for m in METHODS if m != "watershed"]
        out = []
        for m in methods:
            if m not in METHODS or m == "watershed":
                raise ValueError(f"{m!r} has no models; methods with models: "
                                 + ", ".join(x for x in METHODS if x != "watershed"))
            out.append(f"{m}:")
            for name, data in M.catalog(m):
                note = ""
                if name in M.RGB_MODELS.get(m, set()):
                    note = " [brightfield RGB]"
                elif name in M.CHANNEL_ONLY_MODELS.get(m, set()):
                    note = " [fluorescence]"
                elif m == "cellpose" and name in M.CELLPOSE_TWO_CHANNEL:
                    note = " [membrane + optional nuclear channel]"
                elif m == "instanseg" and name in M.INSTANSEG_MULTICHANNEL:
                    note = " [any number of channels]"
                out.append(f"  {name}{note}: {M.model_status(data)}")
            if method:
                out.append(METHODS[m].describe())
        return "\n".join(out)

    @tool(server)
    def download_models(
        models: Annotated[list[str], Field(min_length=1, description=(
            "Models as 'method/name' (e.g. 'stardist/IMC', 'cellpose/cyto3'), or ['all'] for "
            "every model Opal Studio can use (for working offline later)."))],
        wait_seconds: Annotated[float, Field(ge=0, le=120)] = DEFAULT_WAIT,
    ) -> str:
        """Download models ahead of use, as a background job."""
        from opal_studio import model_store
        from opal_studio.core.models import catalog

        everything = [m.strip().lower() for m in models] == ["all"]
        wanted = []
        if not everything:
            for ref in models:
                if "/" not in ref:
                    raise ValueError(f"give models as 'method/name', not {ref!r}")
                method, name = ref.split("/", 1)
                entry = next((e for e in catalog(method) if e[0].casefold() == name.casefold()), None)
                if entry is None:
                    raise ValueError(f"{method} has no model {name!r}; see list_models")
                wanted.append((method, entry[0], entry[1]))

        def work(job):
            if everything:
                results = model_store.download_all(log=job.step)
                failed = [k for k, v in results.items() if str(v).startswith("FAILED")]
                return (f"{len(results) - len(failed)} of {len(results)} models available."
                        + (f" Failed: {', '.join(failed)}" if failed else ""))
            lines = []
            for method, name, data in wanted:
                job.check()
                if model_store.is_ref(data):
                    key = data[len(model_store.STORE_PREFIX):]
                    job.step(f"{key}: downloading if needed")
                    path = model_store.ensure(key)
                    lines.append(f"{method}/{name}: installed at {path}")
                elif data is None:
                    family = {"stardist": "stardist", "cellpose": "cellpose", "instanseg": "instanseg"}.get(method)
                    if family is None:
                        lines.append(f"{method}/{name}: fetched by {method} itself on first use")
                        continue
                    import multiprocessing
                    ctx = multiprocessing.get_context("spawn")
                    queue = ctx.Queue()
                    job.step(f"{method}/{name}: fetching through {method}")
                    proc = ctx.Process(target=model_store._prefetch_worker, args=(family, [name], queue))
                    proc.start()
                    _key, status, detail = queue.get(timeout=1800)
                    proc.join(30)
                    lines.append(f"{method}/{name}: {'ready' if status == 'ok' else 'FAILED ' + detail}")
                else:
                    lines.append(f"{method}/{name}: a local file ({data})")
            return "\n".join(lines)

        return run_or_job(app, "download models", work, wait_seconds)
