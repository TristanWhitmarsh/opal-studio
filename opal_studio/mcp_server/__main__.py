"""Entry point: ``opal-studio-mcp`` / ``python -m opal_studio.mcp_server``."""

from __future__ import annotations


def main() -> None:
    # First, before importing anything that might print: stdout belongs to the
    # protocol from here on (see stdio_guard).
    from opal_studio.mcp_server.stdio_guard import claim_stdout
    wire = claim_stdout()

    from opal_studio.mcp_server.server import serve
    serve(wire)


if __name__ == "__main__":
    main()
