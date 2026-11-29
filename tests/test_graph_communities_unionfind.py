"""Hermetic tests for the pure union-find helper in ``graph_communities.py``.

``UnionFind`` is what ``graph_communities.main`` uses to fold ANN
nearest-neighbour pairs into connected components ("communities") before it
writes ``community_id`` back to nodes. It is pure Python: no Neo4j driver, no
I/O, no config. These tests exercise the helper directly. The module's optional
top-level imports (``neo4j``, ``auto_ingest_config``) are stubbed so collection
and the tests work without a database or the full dependency stack.
"""
import importlib
import sys
import unittest.mock as mock

import pytest

_STUBS = {
    "neo4j": mock.MagicMock(),
    "auto_ingest_config": mock.MagicMock(),
}


@pytest.fixture(scope="module")
def UnionFind():
    with mock.patch.dict(sys.modules, _STUBS):
        mod = importlib.import_module("graph_communities")
    return mod.UnionFind


def test_add_is_idempotent(UnionFind):
    uf = UnionFind()
    uf.add("n1")
    uf.add("n1")
    assert uf.p == {"n1": "n1"}


def test_find_auto_adds_unknown_node(UnionFind):
    uf = UnionFind()
    assert uf.find("x") == "x"
    assert uf.p == {"x": "x"}


def test_find_compresses_long_chain(UnionFind):
    uf = UnionFind()
    # A chain built by hand: a -> b -> c -> d -> d.
    uf.p = {"a": "b", "b": "c", "c": "d", "d": "d"}
    assert uf.find("a") == "d"
    # Each find halves the path; repeated finds reach the root directly.
    assert uf.find("a") == "d"
    assert uf.p["a"] == "d"
    assert uf.find("b") == "d"
    assert uf.p["b"] == "d"


def test_union_merges_two_components(UnionFind):
    uf = UnionFind()
    uf.union("a", "b")
    assert uf.find("a") == uf.find("b")


def test_union_is_transitive(UnionFind):
    uf = UnionFind()
    uf.union("a", "b")
    uf.union("b", "c")
    uf.union("c", "d")
    assert uf.find("a") == uf.find("d")
    assert uf.find("b") == uf.find("c")


def test_disjoint_components_stay_separate(UnionFind):
    uf = UnionFind()
    uf.union("a", "b")
    uf.union("c", "d")
    assert uf.find("a") != uf.find("c")
    assert len({uf.find(x) for x in ("a", "b", "c", "d")}) == 2


def test_union_of_already_joined_nodes_is_noop(UnionFind):
    uf = UnionFind()
    uf.union("a", "b")
    before = dict(uf.p)
    uf.union("a", "b")
    assert uf.p == before


def test_supports_mixed_hashable_keys(UnionFind):
    """main() unions ``elementId`` strings, but the helper is key-agnostic."""
    uf = UnionFind()
    uf.union(1, "1")
    uf.union((1, 2), 1)
    assert uf.find("1") == uf.find((1, 2)) == uf.find(1)


def test_community_grouping_and_sizes(UnionFind):
    """The grouping ``main`` computes: roots -> sequential ids, sizes per id.

    Node ids here stand in for the ``elementId(n)`` values main walks. The
    exact numeric ids depend on dict iteration order, so assert the grouping
    and component sizes -- the contract main relies on -- not specific ids.
    """
    uf = UnionFind()
    for a, b in (("e1", "e2"), ("e2", "e3"), ("e4", "e5")):
        uf.union(a, b)

    root_to_cid = {}
    nid_to_cid = {}
    for nid in uf.p:
        root = uf.find(nid)
        if root not in root_to_cid:
            root_to_cid[root] = len(root_to_cid)
        nid_to_cid[nid] = root_to_cid[root]
    sizes = {}
    for cid in nid_to_cid.values():
        sizes[cid] = sizes.get(cid, 0) + 1

    assert set(nid_to_cid) == {"e1", "e2", "e3", "e4", "e5"}
    assert nid_to_cid["e1"] == nid_to_cid["e2"] == nid_to_cid["e3"]
    assert nid_to_cid["e4"] == nid_to_cid["e5"]
    assert nid_to_cid["e1"] != nid_to_cid["e4"]
    assert sorted(sizes.values()) == [2, 3]
