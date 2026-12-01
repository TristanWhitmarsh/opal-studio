"""The Opal Studio MCP server plus a tool that writes to stdout every way it can.

Used by test_mcp_server.py to check that only protocol messages reach stdout.
Starts exactly as the real entry point does: the stdout guard first.
"""

import sys

from opal_studio.mcp_server.stdio_guard import claim_stdout

wire = claim_stdout()
print("NOISE-after-claim-print")            # module level, before the server exists

import multiprocessing  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402


def _child():
    print("NOISE-multiprocessing-child", flush=True)


def main():
    from opal_studio.mcp_server.server import build_server, serve

    server = build_server()

    @server.tool()
    def make_noise() -> str:
        """Write to stdout through every route there is."""
        print("NOISE-print", flush=True)
        sys.__stdout__.write("NOISE-sys-dunder-stdout\n")
        sys.__stdout__.flush()
        os.write(1, b"NOISE-fd1-write\n")
        subprocess.run([sys.executable, "-c", "print('NOISE-subprocess', flush=True)"], check=True)
        proc = multiprocessing.get_context("spawn").Process(target=_child)
        proc.start()
        proc.join(60)
        return "noise made"

    serve(wire, server)


if __name__ == "__main__":
    main()
