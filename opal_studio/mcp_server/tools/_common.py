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


def describe_dataset(ds_id: str, ds: Dataset, detail: bool = False) -> str:
    src = ds.source
    channels = [l for l in ds.layers if l.kind == "channel"]
    masks = [l for l in ds.layers if l.kind == "mask"]
    size = f"{ds.width} x {ds.height} px"
    if ds.pixel_size:
        size += (f" ({fmt_um(ds.width * ds.pixel_size)} x {fmt_um(ds.height * ds.pixel_size)} µm"
                 f" at {fmt_um(ds.pixel_size)} µm/px)")
    else:
        size += " (pixel size unknown)"
    window = ""
    if (ds.y0, ds.x0, ds.y1, ds.x1) != (0, 0, src.height, src.width):
        window = f"; window x[{ds.x0}:{ds.x1}] y[{ds.y0}:{ds.y1}] of {src.width} x {src.height}"
    lines = [f"Dataset {ds_id}: {src.description}, {size}{window}"]
    if src.is_rgb:
        lines.append("Brightfield RGB scan (no marker channels; not segmentable by the server yet).")
    n_active = sum(l.active for l in channels)
    lines.append(f"{len(channels)} channels ({n_active} active), {len(masks)} masks")
    if detail:
        lines.append(layer_table(ds))
    return "\n".join(lines)


def layer_table(ds: Dataset) -> str:
    rows = []
    for l in ds.layers:
        if l.kind == "channel":
            rows.append(f"  {l.id:<5} channel  {l.name}{'' if l.active else '  (inactive)'}")
        else:
            st = label_stats(l.data)
            rows.append(f"  {l.id:<5} mask     {l.name}: {st['objects']:,} objects"
                        + (f"  [{l.origin}]" if l.origin else ""))
    return "\n".join(rows) if rows else "  (no layers)"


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
