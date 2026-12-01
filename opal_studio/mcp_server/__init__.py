"""MCP server: Opal Studio's analysis as tools, without the GUI.

Run with ``opal-studio-mcp`` (or ``python -m opal_studio.mcp_server``); it speaks
MCP over stdio. Needs the ``mcp`` extra: ``pip install -e ".[mcp]"``.

Nothing is imported here, so the stdout guard in __main__ runs before any other
module can write to stdout.
"""
