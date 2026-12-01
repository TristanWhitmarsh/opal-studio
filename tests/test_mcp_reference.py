"""MCP_TOOLS.md matches the tools (regenerate with python tools/mcp_reference.py)."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:
    import mcp  # noqa: F401
    HAVE_MCP = True
except ImportError:
    HAVE_MCP = False


@unittest.skipUnless(HAVE_MCP, "needs the mcp extra")
class Reference(unittest.TestCase):

    def test_tool_reference_is_up_to_date(self):
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "mcp_reference.py"), "--check"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
