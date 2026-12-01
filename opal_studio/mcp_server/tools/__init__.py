"""The server's tools, one module per area."""

from __future__ import annotations


def register_all(server, app) -> None:
    from opal_studio.mcp_server.tools import data, jobs, masks, phenotypes, positivity, segment, summary
    for module in (data, segment, masks, positivity, phenotypes, summary, jobs):
        module.register(server, app)
