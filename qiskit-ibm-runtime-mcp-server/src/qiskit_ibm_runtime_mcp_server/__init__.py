# This code is part of Qiskit.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""MCP server for the IBM Quantum Platform APIs."""

import importlib.metadata


__version__ = importlib.metadata.version("qiskit-ibm-runtime-mcp-server")


def main() -> None:
    """Run the server.

    The import is lazy so that the decode worker, which imports this package, does not load the
    whole server (fastmcp and its dependencies).
    """
    from qiskit_ibm_runtime_mcp_server.server import main as _main  # noqa: PLC0415

    _main()


__all__ = ["main"]
