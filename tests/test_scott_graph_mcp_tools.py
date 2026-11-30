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
import inspect
import re
import sys
import types
from pathlib import Path
from typing import get_type_hints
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
            self.registered_tools = []

        def tool(self, fn=None):
            if fn is not None:
                self.registered_tools.append(fn)
                return fn

            def register(tool_fn):
                self.registered_tools.append(tool_fn)
                return tool_fn

            return register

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


def _registered_tool_functions(mcp_mod):
    """Underlying functions of every tool registered on the server.

    Works with the real FastMCP SDK (tool manager registry) and with the
    recording stub installed by ``_load`` when the SDK is absent.
    """
    manager = getattr(mcp_mod.mcp, "_tool_manager", None)
    tools = getattr(manager, "_tools", None)
    if tools:
        return [getattr(tool, "fn", tool) for tool in tools.values()]
    return list(getattr(mcp_mod.mcp, "registered_tools", []))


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


@pytest.mark.parametrize("query", [
    "MATCH (n) /* CREATE */ RETURN n",
    "MATCH (n) // MERGE (x)\nRETURN n",
    "/* only a comment mentioning DELETE */ MATCH (n) RETURN n",
    "MATCH (n) RETURN n /* SET n.pwned = true */",
])
def test_assert_readonly_rejects_keyword_hidden_in_comment(fake_driver, query):
    """A mutating keyword tucked inside a Cypher comment must still trip the
    guard: it scans the raw query text, so obfuscating the write as a comment
    (e.g. a prompt-injected tool result) cannot smuggle it past the choke point.
    """
    with pytest.raises(ValueError, match="read-only violation"):
        fake_driver._assert_readonly(query)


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


# --- tool surface contract -------------------------------------------------

_WRITE_KEYWORDS = re.compile(
    r"\b(?:CREATE|MERGE|DELETE|DETACH|REMOVE|DROP|INSERT|UPDATE|UPSERT|"
    r"TRUNCATE|ALTER|SET)\b",
    re.IGNORECASE,
)


def test_every_registered_tool_is_documented_read_only(monkeypatch):
    """Every registered tool must advertise usage with an example and must not
    promise any write-enabling operation in its agent-facing docstring."""
    mcp_mod = _load(monkeypatch)
    tools = _registered_tool_functions(mcp_mod)
    names = {getattr(tool, "__name__", repr(tool)) for tool in tools}
    assert names == {
        "scott_help", "scott_said_about", "scott_said_at", "scott_activity_on",
        "scott_search_said", "scott_timeline", "find_speaker", "who_was_with",
    }, f"unexpected registered tool set: {sorted(names)}"

    for tool in tools:
        name = getattr(tool, "__name__", repr(tool))
        doc = inspect.getdoc(tool) or ""
        assert doc, f"{name} has no docstring (agents have no usage guidance)"
        assert "use" in doc.lower(), f"{name} lacks USE WHEN guidance"
        assert re.search(r"\bexample", doc, re.IGNORECASE), f"{name} has no example"
        hit = _WRITE_KEYWORDS.search(doc)
        assert hit is None, f"{name} advertises write-enabling keyword {hit.group(0)!r}"

# Provenance: schema-contract block restored from commit d70240a
# (origin/test/graph-mcp-tool-contract), which was not present on HEAD.
_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _load_with_recording_mcp(monkeypatch):
    """Load scott_graph_mcp with a FastMCP stub that records @tool registrations.

    The stub mirrors the real SDK's bookkeeping: it captures each tool's name,
    docstring and a JSON-schema-shaped view of its signature. Because the schema
    is derived from the *real* decorated functions, the advertised contract can
    be asserted without installing the optional ``mcp`` SDK.
    """
    mcp = types.ModuleType("mcp")
    server = types.ModuleType("mcp.server")
    fastmcp = types.ModuleType("mcp.server.fastmcp")

    class RecordingFastMCP:
        def __init__(self, name=None):
            self.name = name
            self.tools = {}

        def tool(self, fn=None):
            def register(f):
                hints = get_type_hints(f)
                properties = {}
                required = []
                for pname, param in inspect.signature(f).parameters.items():
                    json_type = _JSON_TYPES.get(hints.get(pname, str), "string")
                    properties[pname] = {"type": json_type}
                    if param.default is inspect.Parameter.empty:
                        required.append(pname)
                schema = {"type": "object", "properties": properties}
                if required:
                    schema["required"] = required
                self.tools[f.__name__] = {
                    "description": (f.__doc__ or "").strip(),
                    "inputSchema": schema,
                }
                return f

            return register(fn) if fn is not None else register

    fastmcp.FastMCP = RecordingFastMCP
    server.fastmcp = fastmcp
    mcp.server = server
    for name, module in (("mcp", mcp), ("mcp.server", server),
                         ("mcp.server.fastmcp", fastmcp)):
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules.pop("scott_graph_mcp", None)
    return importlib.import_module("scott_graph_mcp")


def test_advertised_tool_names_and_schema_contract(monkeypatch):
    """Pin the contract small models discover from the MCP server: the exact
    tool names, a non-empty human-readable description for every tool, and a
    declared input schema naming each tool's arguments."""
    mod = _load_with_recording_mcp(monkeypatch)
    tools = mod.mcp.tools

    assert set(tools) == {
        "scott_help",
        "scott_said_about",
        "scott_said_at",
        "scott_activity_on",
        "scott_search_said",
        "scott_timeline",
        "find_speaker",
        "who_was_with",
    }

    expected_params = {
        "scott_help": set(),
        "scott_said_about": {"concept", "limit"},
        "scott_said_at": {"place", "limit"},
        "scott_activity_on": {"date_str", "limit"},
        "scott_search_said": {"query", "limit"},
        "scott_timeline": {"limit"},
        "find_speaker": {"name", "trip"},
        "who_was_with": {"scott_date", "limit"},
    }

    for name, meta in tools.items():
        assert meta["description"], f"{name}: empty description"
        schema = meta["inputSchema"]
        assert schema, f"{name}: empty input schema"
        assert schema["type"] == "object", name
        assert set(schema["properties"]) == expected_params[name], name
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2026-06-14", "2026-06-14"),
        ("2026-06-14T12:34:56", "2026-06-14"),
        ("June 14 2026", "2026-06-14"),
        ("Jun 14, 2026", "2026-06-14"),
        ("06/14/2026", "2026-06-14"),
        ("2026/06/14", "2026-06-14"),
        ("2026-13-45", ""),  # impossible month/day -> no silent query
        ("2026-02-30", ""),  # impossible calendar day
        ("not a date", ""),
        ("", ""),
    ],
)
def test_norm_date(fake_driver, raw, expected):
    assert fake_driver._norm_date(raw) == expected


def test_activity_on_invalid_date_gives_friendly_hint(fake_driver):
    # Weak models sometimes emit ISO-shaped garbage; it must not reach Neo4j.
    assert "give a date" in fake_driver.scott_activity_on("2026-13-45")
    assert "give a date" in fake_driver.who_was_with("June 32 2026")
def test_scott_help_lists_every_tool(fake_driver):
    """scott_help is the discovery entry point for small models: every callable
    tool must be named in it, otherwise a weak model can never find that tool."""
    help_text = fake_driver.scott_help()
    assert isinstance(help_text, str)

    # Every tool body is wrapped by @_safe (functools.wraps sets __wrapped__).
    tools = [
        name for name, obj in vars(fake_driver).items()
        if not name.startswith("_") and callable(obj) and hasattr(obj, "__wrapped__")
    ]
    assert tools, "no MCP tools discovered"
    missing = [name for name in tools if name not in help_text]
    assert not missing, f"scott_help does not mention tools: {missing}"


def test_scott_help_matches_registered_tools_exactly(monkeypatch):
    """The help text must track the committed tool registry in both directions.

    Expected names come from the ``@mcp.tool()`` registrations captured by the
    recording FastMCP stub, not from a hand-maintained list: adding a registered
    tool without documenting it, or removing one but leaving its help entry,
    both fail here. Fully offline — no MCP SDK, and the Neo4j driver is mocked.
    """
    mod = _load_with_recording_mcp(monkeypatch)
    with mock.patch.object(mod, "_driver", return_value=(_FakeDriver(), None)):
        help_text = mod.scott_help()

    assert isinstance(help_text, str)
    registered = set(mod.mcp.tools)
    assert registered, "no MCP tools registered"

    # Numbered entries are the tool list a model reads; every call-shaped name
    # in the text (including examples) must belong to the registry as well.
    listed = set(re.findall(r"^\s*\d+\)\s+([a-z][a-z0-9_]*)\s*\(", help_text, re.MULTILINE))
    assert listed == registered, (
        "scott_help tool list out of sync with registry: "
        f"missing={sorted(registered - listed)}, stale={sorted(listed - registered)}"
    )
    # Repo tool names contain an underscore, so this ignores prose like
    # "Keep limit small (5-20)." while catching stale names anywhere in the text.
    mentioned = set(re.findall(r"\b([a-z][a-z0-9_]*_[a-z0-9_]+)\s*\(", help_text))
    assert mentioned == registered, (
        "scott_help advertises stale or missing tool names: "
        f"missing={sorted(registered - mentioned)}, stale={sorted(mentioned - registered)}"
    )


# --- dummy-proof limit clamping -------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        (9999, 100),  # above ceiling -> clamped to documented max
        (0, 1),       # below floor -> clamped to min
        (-5, 1),      # negative -> floor
        ("abc", 20),  # non-integer -> safe fallback
        (None, 20),   # missing/garbage -> safe fallback
    ],
)
def test_tool_clamps_limit_before_query(monkeypatch, raw, expected):
    """A weak model often emits absurd or non-numeric ``limit`` values. The tool
    must clamp/fallback before the value reaches Neo4j, so a runaway query cannot
    be requested — part of the module's documented dummy-proof design."""
    mcp_mod = _load(monkeypatch)
    seen = []

    class RecordingSession:
        def run(self, query, **params):
            seen.append(params.get("lim"))
            return _FakeRows([])

    class RecordingDriver:
        def session(self, database=None):
            return RecordingSession()

        def close(self):
            pass

    with mock.patch.object(mcp_mod, "_driver", return_value=(RecordingDriver(), None)):
        out = mcp_mod.scott_said_about("audio", limit=raw)

    assert isinstance(out, str)
    assert not out.startswith("[scott-graph error]"), out
    assert seen == [expected], f"limit {raw!r} reached Neo4j as {seen!r}, expected {expected}"


def test_timeline_clamps_limit_before_query(monkeypatch):
    """scott_timeline advertises a higher ceiling (max 200) than the other tools.
    Pin that its limit is clamped to that ceiling — and raised to the floor — by
    the tool itself, before any value reaches the Neo4j driver."""
    mcp_mod = _load(monkeypatch)
    seen = []

    class RecordingSession:
        def run(self, query, **params):
            seen.append(params.get("lim"))
            return _FakeRows([])

    class RecordingDriver:
        def session(self, database=None):
            return RecordingSession()

        def close(self):
            pass

    with mock.patch.object(mcp_mod, "_driver", return_value=(RecordingDriver(), None)):
        out = mcp_mod.scott_timeline(limit=9999)
        mcp_mod.scott_timeline(limit=0)

    assert isinstance(out, str)
    assert not out.startswith("[scott-graph error]"), out
    assert seen == [200, 1], f"limit reached Neo4j as {seen!r}, expected [200, 1]"


def test_search_said_clamps_limit_before_query(monkeypatch):
    """scott_search_said shares the 1..100 cap with scott_said_about but has no
    pin of its own. Weak models often emit absurd or non-numeric limits; the tool
    must clamp/fallback before the value reaches Neo4j. A recording fake driver
    proves no raw value reaches the query — no Neo4j service or MCP SDK is used.
    """
    mcp_mod = _load(monkeypatch)
    seen = []

    class RecordingSession:
        def run(self, query, **params):
            seen.append(params.get("lim"))
            return _FakeRows([])

    class RecordingDriver:
        def session(self, database=None):
            return RecordingSession()

        def close(self):
            pass

    with mock.patch.object(mcp_mod, "_driver", return_value=(RecordingDriver(), None)):
        for raw in (9999, 0, "abc"):
            out = mcp_mod.scott_search_said("ski", limit=raw)

    assert isinstance(out, str)
    assert not out.startswith("[scott-graph error]"), out
    assert seen == [100, 1, 20], f"limit reached Neo4j as {seen!r}, expected [100, 1, 20]"


def test_activity_on_rejects_malformed_date_before_query(monkeypatch):
    """Date validation pin for the *other* date-taking tool (cf. who_was_with).

    Weak models often emit ISO-shaped garbage such as '2026-13-45'. The tool's
    own date guard must reject it with the plain-text 'give a date' hint before
    any value reaches Neo4j — neither a bad query nor a fall-through into the
    @_safe '[scott-graph error]' envelope. A recording fake driver proves the
    malformed date never reaches the DB; no Neo4j service or MCP SDK is used.
    """
    mcp_mod = _load(monkeypatch)
    seen = []

    class RecordingSession:
        def run(self, query, **params):
            seen.append(params.get("d"))
            return _FakeRows([])

    class RecordingDriver:
        def session(self, database=None):
            return RecordingSession()

        def close(self):
            pass

    with mock.patch.object(mcp_mod, "_driver", return_value=(RecordingDriver(), None)):
        out = mcp_mod.scott_activity_on("2026-13-45")

    assert isinstance(out, str)
    assert not out.startswith("[scott-graph error]"), out
    assert "give a date" in out, out
    assert seen == [], f"malformed date reached Neo4j as {seen!r}"


def test_who_was_with_rejects_malformed_date_before_query(monkeypatch):
    """Date-validation pin for who_was_with, the *other* date-taking tool.

    scott_activity_on already has its malformed-date pin; who_was_with takes the
    same kind of date but only had a friendly-hint assertion, with nothing
    proving the bad value never reaches Neo4j. Weak models emit ISO-shaped
    garbage ('2026-13-45') and impossible month-name dates ('June 32 2026').
    The tool's own date guard must reject them with the plain-text 'give a date'
    hint before any query — never a fall-through into the @_safe
    '[scott-graph error]' envelope. A recording fake driver proves no query is
    issued at all; no Neo4j service or MCP SDK is used.
    """
    mcp_mod = _load(monkeypatch)
    seen = []

    class RecordingSession:
        def run(self, query, **params):
            seen.append((query, params))
            return _FakeRows([])

    class RecordingDriver:
        def session(self, database=None):
            return RecordingSession()

        def close(self):
            pass

    with mock.patch.object(mcp_mod, "_driver", return_value=(RecordingDriver(), None)):
        for bad in ("2026-13-45", "June 32 2026"):
            out = mcp_mod.who_was_with(bad)
            assert isinstance(out, str)
            assert not out.startswith("[scott-graph error]"), out
            assert "give a date" in out, (bad, out)

    assert seen == [], f"malformed date reached Neo4j as {seen!r}"
