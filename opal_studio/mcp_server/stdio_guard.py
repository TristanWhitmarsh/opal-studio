"""Keep the process's stdout for MCP protocol messages alone.

With the stdio transport, stdout *is* the protocol: one stray line from a
print(), a library's progress bar, TensorFlow's C++ logging or a worker process
breaks the client's parser. So, before anything else is imported:

1. the real stdout is duplicated onto a private descriptor — the *wire*, which
   only the MCP transport writes to;
2. file descriptor 1 (and, on Windows, the process's standard output handle,
   which child processes inherit) is pointed at stderr;
3. Python's sys.stdout is pointed at stderr.

Anything written to "stdout" afterwards — by Python, by C code or by child
processes — lands on stderr, which MCP clients show as the server's log.
"""

from __future__ import annotations

import os
import sys
from typing import BinaryIO

_wire: BinaryIO | None = None


def claim_stdout() -> BinaryIO:
    """Divert stdout to stderr and return a binary stream on the real stdout.

    Call once, first thing in the process. The returned stream is the only way
    left to write to the original stdout.
    """
    global _wire
    if _wire is not None:
        return _wire
    try:
        sys.stdout.flush()
    except Exception:
        pass
    wire_fd = os.dup(1)          # the real stdout; not inheritable (PEP 446)
    os.dup2(2, 1)                # fd 1 now writes to stderr
    if sys.platform == "win32":
        # dup2 changes only the C runtime's table. Child processes and native
        # code that asks Windows for "standard output" use the handle slot.
        try:
            import msvcrt
            import win32api
            win32api.SetStdHandle(win32api.STD_OUTPUT_HANDLE, msvcrt.get_osfhandle(1))
        except Exception as exc:     # pywin32 missing: best effort
            print(f"[opal-studio-mcp] could not redirect the Windows stdout handle: {exc}",
                  file=sys.stderr)
    sys.stdout = sys.stderr
    _wire = os.fdopen(wire_fd, "wb")
    return _wire
