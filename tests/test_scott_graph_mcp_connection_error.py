"""Regression test: a dead Neo4j must produce a plain-text reply, never an exception.

Provenance: restored from commit b35adc5 (origin/test/scott-graph-mcp-edge-20261129),
which was not present on HEAD.

``scott_graph_mcp`` advertises a "dummy-proof" contract: every DB-touching tool is
wrapped in ``@_safe`` so connection/query failures become readable text instead of
a stack trace. The existing tests only exercise empty-input guards with a driver
that always succeeds, so the connection-failure path had no coverage.

The optional ``mcp`` SDK is not installed in CI, so we stub ``FastMCP`` at import
time. Everything else is mocked; no Neo4j service or model is involved.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _load_graph_module():
    """Import scott_graph_mcp with a stub MCP SDK so the test runs anywhere."""
    if "scott_graph_mcp" in sys.modules:
        return sys.modules["scott_graph_mcp"]

    fastmcp_mod = types.ModuleType("mcp.server.fastmcp")

    class FastMCP:
        def __init__(self, name):
            self.name = name

        def tool(self, *args, **kwargs):
            return lambda fn: fn

        def run(self, *args, **kwargs):
            return None

    fastmcp_mod.FastMCP = FastMCP
    mcp_pkg = types.ModuleType("mcp")
    server_pkg = types.ModuleType("mcp.server")

    with mock.patch.dict(
        sys.modules,
        {
            "mcp": mcp_pkg,
            "mcp.server": server_pkg,
            "mcp.server.fastmcp": fastmcp_mod,
        },
    ):
        import scott_graph_mcp as graph_mod

    return graph_mod


def test_driver_connection_error_is_converted_to_plain_text():
    graph_mod = _load_graph_module()

    with mock.patch.object(graph_mod, "_driver", side_effect=OSError("connection refused")):
        result = graph_mod.find_speaker("Scott")

    assert isinstance(result, str)
    assert result.startswith("[scott-graph error]")
    assert "OSError" in result
    assert "connection refused" in result
    assert "scott_help" in result


def test_timeline_failure_returns_error_envelope_without_raising():
    """The @_safe envelope is a server-wide contract, not a find_speaker special
    case: scott_timeline must also turn a dead Neo4j into readable plain text
    (prefix + exception reason + scott_help hint) and never leak an exception.
    """
    graph_mod = _load_graph_module()

    with mock.patch.object(
        graph_mod,
        "_driver",
        side_effect=RuntimeError("Neo4j bolt handshake failed"),
    ):
        try:
            result = graph_mod.scott_timeline()
        except Exception as exc:  # noqa: BLE001 - assert nothing escapes @_safe
            pytest.fail(f"scott_timeline leaked an exception: {exc!r}")

    assert isinstance(result, str)
    assert result.startswith("[scott-graph error] Could not answer. Reason: ")
    assert "RuntimeError" in result
    assert "Neo4j bolt handshake failed" in result
    assert "Try a simpler query, or call scott_help." in result
