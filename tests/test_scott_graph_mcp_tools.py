"""
Tests for the new per-trip / co-occurrence MCP tools in scott_graph_mcp.

Verifies the tool functions are importable and callable. The DB-touching body
is wrapped by ``@_safe``; we monkeypatch ``_driver`` so no live Neo4j is
contacted and assert the tools return a plain string result.

NOTE: scott_graph_mcp imports the optional ``mcp`` SDK at module load. When the
SDK is absent we stand in for its registration decorator only; the tool bodies
under test are the real functions, called with a fake Neo4j driver.
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _FakeRows:
    def __init__(self, rows):
        self._rows = rows

    def data(self):
        return self._rows


class _FakeSession:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def run(self, query, **params):
        return _FakeRows([])


class _FakeDriver:
    def session(self, database=None):
        return _FakeSession()

    def close(self):
        pass


def _load(monkeypatch):
    try:
        return importlib.import_module("scott_graph_mcp")
    except ModuleNotFoundError as exc:
        if exc.name != "mcp":
            raise

    # Only the SDK's @tool() bookkeeping is stubbed; no tool logic is replaced.
    # Install the real server with `pip install -e ".[mcp]"`.
    mcp = types.ModuleType("mcp")
    server = types.ModuleType("mcp.server")
    fastmcp = types.ModuleType("mcp.server.fastmcp")

    class FastMCP:
        def __init__(self, name=None):
            self.name = name

        def tool(self, fn=None):
            return fn if fn is not None else (lambda f: f)

        def run(self, *args, **kwargs):
            raise RuntimeError("mcp SDK required to serve: pip install -e '.[mcp]'")

    fastmcp.FastMCP = FastMCP
    server.fastmcp = fastmcp
    mcp.server = server
    for name, module in (("mcp", mcp), ("mcp.server", server),
                         ("mcp.server.fastmcp", fastmcp)):
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules.pop("scott_graph_mcp", None)
    return importlib.import_module("scott_graph_mcp")


@pytest.fixture
def fake_driver(monkeypatch):
    mcp_mod = _load(monkeypatch)
    with mock.patch.object(mcp_mod, "_driver", return_value=_FakeDriver()):
        yield mcp_mod


def test_find_speaker_importable_and_callable(fake_driver):
    assert callable(fake_driver.find_speaker)
    out = fake_driver.find_speaker("Scott")
    assert isinstance(out, str)


def test_who_was_with_importable_and_callable(fake_driver):
    assert callable(fake_driver.who_was_with)
    out = fake_driver.who_was_with("2026-06-14")
    assert isinstance(out, str)


def test_find_speaker_empty_name(fake_driver):
    assert "give a speaker name" in fake_driver.find_speaker("")


def test_who_was_with_empty_date(fake_driver):
    assert "give a date" in fake_driver.who_was_with("")


# --- read-only enforcement -------------------------------------------------

@pytest.mark.parametrize("query", [
    "MATCH (n) RETURN n LIMIT 1",
    "MATCH (s:Person {name:'Scott'})-[:SPOKE]->(u:Utterance) RETURN u.text",
    "WITH $d AS d MATCH (n) WHERE substring(toString(n.created_at),0,10) = d RETURN n",
])
def test_assert_readonly_accepts_read_queries(fake_driver, query):
    assert fake_driver._assert_readonly(query) == query


@pytest.mark.parametrize("keyword", [
    "CREATE", "MERGE", "DELETE", "DETACH DELETE", "SET", "REMOVE", "DROP", "LOAD CSV",
])
def test_assert_readonly_rejects_mutating_queries(fake_driver, keyword):
    with pytest.raises(ValueError, match="read-only violation"):
        fake_driver._assert_readonly(f"MATCH (n) {keyword} n")


def test_assert_readonly_ignores_benign_identifiers(fake_driver):
    # 'created_at' must not trip the CREATE guard (word-boundary matching).
    assert fake_driver._assert_readonly("RETURN n.created_at") == "RETURN n.created_at"


def test_assert_readonly_rejects_non_string(fake_driver):
    with pytest.raises(ValueError, match="must be a string"):
        fake_driver._assert_readonly(None)


def test_readonly_session_blocks_writes_before_driver(fake_driver):
    class RecordingSession:
        def __init__(self):
            self.calls = []

        def run(self, query, **params):
            self.calls.append((query, params))
            return "ok"

    inner = RecordingSession()
    guarded = fake_driver._ReadOnlySession(inner)
    assert guarded.run("MATCH (n) RETURN n", lim=1) == "ok"
    assert len(inner.calls) == 1
    with pytest.raises(ValueError, match="read-only violation"):
        guarded.run("CREATE (n:Bad)")
    assert len(inner.calls) == 1, "write query reached the underlying session"


def test_readonly_driver_wraps_sessions_and_delegates_close(fake_driver):
    closed = []

    class BareDriver:
        def session(self, **kwargs):
            return object()

        def close(self):
            closed.append(True)

    wrapped = fake_driver._ReadOnlyDriver(BareDriver())
    assert isinstance(wrapped.session(database="neo4j"), fake_driver._ReadOnlySession)
    wrapped.close()
    assert closed == [True]


def test_every_tool_query_passes_the_readonly_guard(monkeypatch):
    """End-to-end: all real tool queries must survive the guard (no false
    positives), and none may be rejected into a masked _safe error string."""
    mcp_mod = _load(monkeypatch)
    seen = []

    class RecordingSession:
        def run(self, query, **params):
            seen.append(query)
            return _FakeRows([])

    class RecordingDriver:
        def session(self, database=None):
            return RecordingSession()

        def close(self):
            pass

    guarded = mcp_mod._ReadOnlyDriver(RecordingDriver())
    with mock.patch.object(mcp_mod, "_driver", return_value=(guarded, None)):
        results = [
            mcp_mod.scott_said_about("audio"),
            mcp_mod.scott_said_at("Boone"),
            mcp_mod.scott_activity_on("2026-06-14"),
            mcp_mod.scott_search_said("ski"),
            mcp_mod.scott_timeline(),
            mcp_mod.find_speaker("Scott"),
            mcp_mod.who_was_with("2026-06-14"),
        ]

    assert len(seen) >= 7, "expected every tool to issue at least one query"
    for out in results:
        assert isinstance(out, str)
        assert not out.startswith("[scott-graph error]"), out

