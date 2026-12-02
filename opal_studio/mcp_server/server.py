"""The Opal Studio MCP server: tool registration and the stdio transport."""

from __future__ import annotations

import logging
import sys
from typing import BinaryIO

INSTRUCTIONS = """\
Opal Studio image analysis (multiplexed IMC / fluorescence images) without the GUI.

Data stays on the server: open_data returns a dataset ID (D1, ...), and layers
(channels and masks) have IDs (L1, ...); refer to them by ID or name. Tools return
short text summaries, never pixel data.

Typical chain: open_data (an image or a saved project) -> crop (optional) ->
preprocess (optional) -> segment -> mask_op (e.g. expand nuclei to cells) ->
positivity (per-marker calls on the cell mask) -> phenotypes + identify_cells
(cell types) and/or cluster -> summarize / export / save_project (opens in the GUI).
Look at the data with render: an overview of the whole dataset first, then zoom in
with a box read off its tick labels to check segmentation, positivity and types.
Long operations run as jobs: if a tool replies with a job ID, poll it with
job(id=..., action='wait'). Close datasets you no longer need with close_dataset.
"""


def build_server():
    """The MCPServer with every tool registered (no transport started)."""
    from mcp.server.mcpserver import MCPServer

    from opal_studio import __version__
    from opal_studio.mcp_server.tools import register_all
    from opal_studio.mcp_server.tools._common import App

    server = MCPServer(name="opal-studio", version=__version__, instructions=INSTRUCTIONS)
    register_all(server, App())
    return server


def _configure_logging() -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)


def serve(wire: BinaryIO, server=None) -> None:
    """Serve MCP over stdin and *wire*, the saved real stdout (see stdio_guard).

    The transport is given *wire* explicitly, so it never writes to file
    descriptor 1, which now points at stderr.
    """
    from io import TextIOWrapper

    import anyio
    from mcp.server.stdio import stdio_server

    _configure_logging()
    if server is None:
        server = build_server()
    lowlevel = server._lowlevel_server     # MCPServer.run_stdio_async, with our stdout

    async def run():
        stdout = anyio.wrap_file(TextIOWrapper(wire, encoding="utf-8", newline="\n"))
        async with stdio_server(stdout=stdout) as (read_stream, write_stream):
            await lowlevel.run(read_stream, write_stream, lowlevel.create_initialization_options())

    anyio.run(run)
