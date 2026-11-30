"""Hermetic tests for the pure content helpers in ``auto_ingest.knowledge_map``.

The module's sync command needs a live Neo4j and a real vault, but the helpers
that shape graph nodes into safe markdown filenames/documents are pure string
functions: no DB, no network, no filesystem, no GPU. The existing
``test_knowledge_map.py`` covers config/path resolution and the dry-run CLI;
these helpers (filename sanitisation, node->markdown rendering, heading
extraction and content hashing) were previously untested.

``auto_ingest.knowledge_map`` is import-light by design (neo4j is imported
lazily inside the sync subcommands), so importing it here stays hermetic.
"""
from __future__ import annotations

from auto_ingest.knowledge_map import (
    _doc_hash,
    _first_heading,
    _node_to_markdown,
    _safe_filename,
)


# --------------------------------------------------------------------------- #
# _safe_filename
# --------------------------------------------------------------------------- #
def test_safe_filename_replaces_unsafe_characters():
    out = _safe_filename("Entity/Foo: Bar!?")
    assert out == "Entity_Foo__Bar.md"
    assert "/" not in out and ":" not in out and "!" not in out
    # allowed punctuation survives
    assert _safe_filename("node-1_v2.0") == "node-1_v2.0.md"


def test_safe_filename_trims_edges_and_adds_md_suffix():
    assert _safe_filename("..__hello__.md__") == "hello__.md.md"
    # a name made only of stripped characters still gets a usable name
    assert _safe_filename("///___...") == "node.md"
    assert _safe_filename("") == "node.md"


def test_safe_filename_is_bounded_and_deterministic():
    long_name = "a" * 200
    out = _safe_filename(long_name)
    assert out == "a" * 120 + ".md"
    assert len(out) == 123  # 120 chars + ".md"
    assert out == _safe_filename(long_name)
    assert _safe_filename("same name") == _safe_filename("same name")


# --------------------------------------------------------------------------- #
# _node_to_markdown
# --------------------------------------------------------------------------- #
def test_node_to_markdown_renders_props_and_body():
    md = _node_to_markdown("Entity", {"name": "x", "n": 3, "text": "body line"})
    assert md == (
        "# Entity\n\n"
        "- **name**: x\n"
        "- **n**: 3\n\n"
        "## Body\n\n"
        "body line\n"
    )


def test_node_to_markdown_omits_body_section_without_text():
    md = _node_to_markdown("VaultDocument", {"key": "docs/a.md"})
    assert md.startswith("# VaultDocument\n\n- **key**: docs/a.md\n")
    assert "## Body" not in md


def test_node_to_markdown_is_stable_and_keeps_prop_order():
    props = {"z": "last", "a": "first"}
    md = _node_to_markdown("Label", props)
    assert md.index("**z**") < md.index("**a**")
    assert md == _node_to_markdown("Label", dict(props))
    # the text key is special-cased and never appears as a bullet
    assert "**text**" not in _node_to_markdown("L", {"text": "t", "k": "v"})


# --------------------------------------------------------------------------- #
# _first_heading
# --------------------------------------------------------------------------- #
def test_first_heading_picks_first_level_one_heading():
    text = "intro\n#  The Title  \n## subsection\n# Second"
    assert _first_heading(text, "fallback") == "The Title"


def test_first_heading_ignores_level_two_and_deeper():
    assert _first_heading("## sub\n### deep\nbody", "FB") == "FB"


def test_first_heading_handles_empty_and_leading_whitespace():
    assert _first_heading("", "FB") == "FB"
    assert _first_heading("   # Spaced\n", "FB") == "Spaced"
    assert _first_heading("#\n", "FB") == "FB"  # bare '#' is not a '# ' heading


# --------------------------------------------------------------------------- #
# _doc_hash
# --------------------------------------------------------------------------- #
def test_doc_hash_is_stable_and_fixed_width():
    h = _doc_hash("hello world")
    assert len(h) == 64
    assert h == _doc_hash("hello world")
    assert h != _doc_hash("hello worlds")


def test_doc_hash_handles_unicode_without_error():
    h = _doc_hash("café ☕")
    assert len(h) == 64
    assert h == _doc_hash("café ☕")
    int(h, 16)  # valid hexadecimal digest
