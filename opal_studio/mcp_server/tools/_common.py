"""Shared state and helpers for the tool modules."""

from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass, field
from typing import Callable

from opal_studio.core.dataset import Dataset, label_stats
from opal_studio.mcp_server.jobs import Job, JobManager
from opal_studio.mcp_server.store import Store

#: Default for wait_seconds: how long a tool waits for its job before handing
#: back the job ID instead.
DEFAULT_WAIT = 20.0


@dataclass
class App:
    store: Store = field(default_factory=Store)
    jobs: JobManager = field(default_factory=JobManager)


#: Failures caused by the call itself (a wrong path, layer or parameter). Their
#: message goes back to the client so it can correct the call; anything else is
#: a bug, which the SDK reports without detail and logs with its traceback.
EXPECTED_ERRORS = (ValueError, LookupError, OSError)


def tool(server, **kwargs):
    """Register a tool, reporting EXPECTED_ERRORS to the client as tool errors.

    The SDK withholds the message of any exception but ToolError, so without
    this a caller would see "Error executing tool segment" instead of, say,
    which parameter names are valid.
    """
    from mcp.server.mcpserver.exceptions import ToolError

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kw):
            try:
                return fn(*args, **kw)
            except ToolError:
                raise
            except EXPECTED_ERRORS as exc:
                raise ToolError(str(exc)) from exc

        # The SDK builds the tool's schema from this; resolve the string
        # annotations here, in the tool's own module.
        wrapper.__signature__ = inspect.signature(fn, eval_str=True)
        server.tool(**kwargs)(wrapper)
        return wrapper

    return decorate


def fmt_um(value: float) -> str:
    return f"{value:.3g}"


_KIND_LABEL = {"channel": "channels", "derived": "derived channels", "mask": "masks",
               "positivity": "positivity layers", "type": "cell types", "region": "regions"}


def describe_dataset(ds_id: str, ds: Dataset, detail: bool = False) -> str:
    src = ds.source
    size = f"{ds.width} x {ds.height} px"
    if ds.pixel_size:
        size += (f" ({fmt_um(ds.width * ds.pixel_size)} x {fmt_um(ds.height * ds.pixel_size)} µm"
                 f" at {fmt_um(ds.pixel_size)} µm/px)")
    else:
        size += " (pixel size unknown: set it with set_options for µm values)"
    window = ""
    if not ds.is_full_image:
        window = f"; window x[{ds.x0}:{ds.x1}] y[{ds.y0}:{ds.y1}] of {src.width} x {src.height}"
    lines = [f"Dataset {ds_id}: {src.description}, {size}{window}"]
    if ds.project_path:
        lines.append(f"From project {ds.project_path}")
    if src.is_rgb:
        lines.append("Brightfield RGB scan: its Hematoxylin channel is computed from the RGB.")
    counts = []
    for kind, label in _KIND_LABEL.items():
        layers = ds.layers_of(kind)
        if not layers:
            continue
        if kind == "channel":
            counts.append(f"{len(layers)} channels ({sum(l.active for l in layers)} active)")
        else:
            counts.append(f"{len(layers)} {label}")
    lines.append(", ".join(counts) or "no layers")
    if ds.phenotypes.get("cell_types"):
        lines.append(f"Phenotypes defined: {', '.join(ds.phenotypes['cell_types'])}")
    if ds.clustering is not None:
        n = len(set(int(c) for c in ds.clustering.labels if c >= 0))
        lines.append(f"Clustering: {n} clusters over {len(ds.clustering.cell_ids):,} cells")
    if ds.brightfield is not None:
        lines.append("Virtual brightfield image: yes")
    if detail:
        lines.append(layer_table(ds))
    return "\n".join(lines)


def layer_table(ds: Dataset) -> str:
    """Channels as a compact list, then one line per other layer."""
    import textwrap
    rows = []
    channels = ds.layers_of("channel")
    if channels:
        items = [f"{l.id} {l.name}{'' if l.active else ' (inactive)'}" for l in channels]
        rows.append(textwrap.fill("; ".join(items), width=110,
                                  initial_indent="  Channels: ", subsequent_indent="    "))
    for l in ds.layers:
        if l.kind == "channel":
            continue
        rows.append(f"  {l.id:<5} {l.kind:<10} {l.name}: {layer_summary(l)}")
    return "\n".join(rows) if rows else "  (no layers)"


def layer_summary(l) -> str:
    """One line on what a layer holds."""
    import numpy as np
    if l.kind == "derived":
        text = f"image {l.data.shape[1]}x{l.data.shape[0]}{'' if l.active else ' (inactive)'}"
    elif l.kind in ("mask", "positivity"):
        st = label_stats(l.labels() if l.kind == "mask" else l.data)
        text = f"{st['objects']:,} objects"
        if l.kind == "positivity" and l.pos_lut is not None:
            lut = np.asarray(l.pos_lut)
            pos, neg = int((lut == 2).sum()), int((lut == 1).sum())
            text = f"{pos:,} positive / {pos + neg:,} cells ({pos / max(1, pos + neg):.1%})"
    elif l.kind == "type":
        text = f"{float((np.asarray(l.data) > 0).mean()):.1%} of the area"
    elif l.kind == "region":
        n = sum(len(r) for r in (l.rings or {}).values())
        text = f"{n} outline{'s' if n != 1 else ''}"
    else:
        text = ""
    return text + (f"  [{l.origin}]" if l.origin else "")


def run_or_job(app: App, title: str, work: Callable[[Job], str], wait_seconds: float) -> str:
    """Run *work* as a job; its result if done within wait_seconds, else the job ID."""
    job = app.jobs.submit(title, work)
    job.wait(wait_seconds)
    if not job.done:
        return (f"Started job {job.id} ({title}); still running after {wait_seconds:g}s. "
                f"Check it with job(id='{job.id}') — the result comes back from there.")
    if job.state == "failed":
        raise ValueError(f"{title} failed: {job.error}")
    if job.state == "cancelled":
        return f"Job {job.id} ({title}) was cancelled."
    return job.result
