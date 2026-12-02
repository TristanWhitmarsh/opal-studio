"""The server's tools, one module per area."""

from __future__ import annotations


def register_all(server, app) -> None:
    from opal_studio.mcp_server.tools import (
        cluster, data, files, jobs, masks, phenotypes, positivity, preprocess, render, segment,
        summary,
    )
    for module in (data, preprocess, segment, masks, positivity, phenotypes, cluster, files, render, summary, jobs):
        module.register(server, app)
