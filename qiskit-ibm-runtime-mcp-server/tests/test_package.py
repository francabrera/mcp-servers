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
"""Tests for the package entry point."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import qiskit_ibm_runtime_mcp_server
from qiskit_ibm_runtime_mcp_server import server


if TYPE_CHECKING:
    import pytest


def test_main_runs_the_server_main(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[None] = []
    monkeypatch.setattr(server, "main", lambda: calls.append(None))

    qiskit_ibm_runtime_mcp_server.main()

    assert calls == [None]


def test_the_package_keeps_its_version_and_exports() -> None:
    assert isinstance(qiskit_ibm_runtime_mcp_server.__version__, str)
    assert qiskit_ibm_runtime_mcp_server.__all__ == ["main"]


def test_server_json_fits_the_mcp_registry_and_the_readme_names_the_server() -> None:
    """The registry rejects a description over 100 characters, and checks the PyPI description
    (the README) for an ``mcp-name`` line with the server.json name before it publishes."""
    root = Path(__file__).resolve().parent.parent
    server = json.loads((root / "server.json").read_text())
    assert len(server["description"]) <= 100
    assert f"<!-- mcp-name: {server['name']} -->" in (root / "README.md").read_text()
