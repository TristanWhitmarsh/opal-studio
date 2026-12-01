"""The job tool: status, result and cancellation of background jobs."""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import Field

from opal_studio.mcp_server.tools._common import tool, App


def register(server, app: App) -> None:

    @tool(server)
    def job(
        id: Annotated[Optional[str], Field(description="Job ID such as 'J3'. Omit to list all jobs.")] = None,
        action: Annotated[Literal["status", "wait", "cancel"], Field(description=(
            "'status': state, recent log, and the result once done; 'wait': like status "
            "but first waits up to wait_seconds for it to finish; 'cancel': stop it at "
            "its next step."))] = "status",
        wait_seconds: Annotated[float, Field(ge=0, le=120)] = 30.0,
    ) -> str:
        """Check, wait for, or cancel a background job started by a long tool call."""
        if id is None:
            jobs = app.jobs.all()
            if not jobs:
                return "No jobs."
            return "\n".join(f"{j.id}: {j.title} — {j.state}, {j.elapsed():.1f}s" for j in jobs)
        if action == "cancel":
            j = app.jobs.cancel(id)
            return j.status_text()
        j = app.jobs.get(id)
        if action == "wait":
            j.wait(wait_seconds)
        return j.status_text()
