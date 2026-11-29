"""Hermetic tests for the two config-parsing primitives in ``auto_ingest_config``.

``_resolve_env`` turns ``${NAME}`` placeholders in config.yaml values into
environment lookups; ``_load_env`` merges the repo-local ``.env`` into the
process environment without ever overriding an explicit export. Both are pure
in the sense that their behaviour is a function of a path and the environment,
so everything below is driven by ``tmp_path`` + ``monkeypatch``: no real config,
no mount, no Neo4j, no network, no GPU.

The higher-level config helpers (layout, Neo4j, Nextcloud, artifact refs) are
covered in ``tests/test_config.py``. These two primitives are the shared
building blocks underneath them and had no direct edge-case coverage.
"""
from __future__ import annotations

import os

import pytest

import auto_ingest_config as cfg


# --------------------------------------------------------------------------- #
# _resolve_env: ${NAME} placeholder expansion
# --------------------------------------------------------------------------- #
def test_resolve_env_expands_placeholder(monkeypatch):
    monkeypatch.setenv("AI_TEST_TOKEN", "s3cr3t")
    assert cfg._resolve_env("${AI_TEST_TOKEN}") == "s3cr3t"
    # An explicit default is ignored when the variable exists.
    assert cfg._resolve_env("${AI_TEST_TOKEN}", "fallback") == "s3cr3t"


def test_resolve_env_missing_placeholder(monkeypatch):
    monkeypatch.delenv("AI_TEST_MISSING", raising=False)
    assert cfg._resolve_env("${AI_TEST_MISSING}") is None
    assert cfg._resolve_env("${AI_TEST_MISSING}", "fallback") == "fallback"


def test_resolve_env_empty_env_value_is_not_a_fallback(monkeypatch):
    # A variable that is explicitly set to "" is a defined value: os.environ.get
    # returns it rather than the default, matching the shell export semantics.
    monkeypatch.setenv("AI_TEST_EMPTY", "")
    assert cfg._resolve_env("${AI_TEST_EMPTY}", "fallback") == ""


def test_resolve_env_passthrough_and_defaults(monkeypatch):
    literal = "bolt://db.example:7687"
    assert cfg._resolve_env(literal, "fallback") == literal
    # Only None and "" fall back; other falsy values are meaningful config.
    assert cfg._resolve_env(None, "fallback") == "fallback"
    assert cfg._resolve_env("", "fallback") == "fallback"
    assert cfg._resolve_env(0, "fallback") == 0
    assert cfg._resolve_env(False, "fallback") is False
    assert cfg._resolve_env([], "fallback") == []


def test_resolve_env_requires_exact_placeholder(monkeypatch):
    monkeypatch.setenv("AI_TEST_TOKEN", "s3cr3t")
    # The whole string must be a single ${...}; embedded or suffixed
    # placeholders are literal config, not an indirection.
    assert cfg._resolve_env("${AI_TEST_TOKEN}/path", "fallback") == "${AI_TEST_TOKEN}/path"
    assert cfg._resolve_env("prefix-${AI_TEST_TOKEN}", "fallback") == "prefix-${AI_TEST_TOKEN}"
    assert cfg._resolve_env("${AI_TEST_TOKEN} and more", "fallback") == (
        "${AI_TEST_TOKEN} and more"
    )


def test_resolve_env_name_is_case_sensitive(monkeypatch):
    monkeypatch.setenv("AI_TEST_CASE", "lower")
    monkeypatch.delenv("ai_test_case", raising=False)
    assert cfg._resolve_env("${AI_TEST_CASE}") == "lower"
    # The name is the literal text between the braces (no uppercasing).
    assert cfg._resolve_env("${ai_test_case}", "fallback") == "fallback"


# --------------------------------------------------------------------------- #
# _load_env: .env file parsing
# --------------------------------------------------------------------------- #
@pytest.fixture
def env_module(tmp_path, monkeypatch):
    """Point the module's .env lookup at a temp directory.

    monkeypatch.delenv for every key a test expects the loader to set, so the
    globals _load_env writes are restored automatically at teardown.
    """
    monkeypatch.setattr(cfg, "__file__", str(tmp_path / "auto_ingest_config.py"))
    return tmp_path


def test_load_env_missing_file_is_noop(env_module, monkeypatch):
    monkeypatch.setenv("AI_TEST_EXISTING", "original")
    cfg._load_env()
    assert os.environ["AI_TEST_EXISTING"] == "original"


def test_load_env_parses_simple_pairs(env_module, monkeypatch):
    (env_module / ".env").write_text(
        "\n".join([
            "# a comment",
            "",
            "   ",
            "NO_EQUALS_SIGN",
            "AI_TEST_ONE=first",
            "  AI_TEST_TWO = second  ",
            "AI_TEST_EQ=a=b=c",
        ]),
        encoding="utf-8",
    )
    for key in ("AI_TEST_ONE", "AI_TEST_TWO", "AI_TEST_EQ", "NO_EQUALS_SIGN"):
        monkeypatch.delenv(key, raising=False)

    cfg._load_env()
    assert os.environ["AI_TEST_ONE"] == "first"
    assert os.environ["AI_TEST_TWO"] == "second"
    assert os.environ["AI_TEST_EQ"] == "a=b=c"
    assert "NO_EQUALS_SIGN" not in os.environ


def test_load_env_strips_matching_quotes(env_module, monkeypatch):
    (env_module / ".env").write_text(
        'AI_TEST_DQ="double"\n'
        "AI_TEST_SQ='single'\n"
        'AI_TEST_MIX="\'quoted\'"\n',
        encoding="utf-8",
    )
    for key in ("AI_TEST_DQ", "AI_TEST_SQ", "AI_TEST_MIX"):
        monkeypatch.delenv(key, raising=False)

    cfg._load_env()
    assert os.environ["AI_TEST_DQ"] == "double"
    assert os.environ["AI_TEST_SQ"] == "single"
    assert os.environ["AI_TEST_MIX"] == "quoted"


def test_load_env_never_overrides_existing_export(env_module, monkeypatch):
    (env_module / ".env").write_text(
        "AI_TEST_KEEP=from_file\nAI_TEST_EMPTY=\n", encoding="utf-8"
    )
    monkeypatch.setenv("AI_TEST_KEEP", "from_shell")
    monkeypatch.delenv("AI_TEST_EMPTY", raising=False)

    cfg._load_env()
    assert os.environ["AI_TEST_KEEP"] == "from_shell"
    # An empty value cannot create a variable either.
    assert "AI_TEST_EMPTY" not in os.environ


def test_load_env_and_resolve_env_compose(env_module, monkeypatch):
    """The .env parser feeds the placeholder resolver - the real config path."""
    (env_module / ".env").write_text("AI_TEST_SECRET=from_dotenv\n", encoding="utf-8")
    monkeypatch.delenv("AI_TEST_SECRET", raising=False)

    cfg._load_env()
    assert cfg._resolve_env("${AI_TEST_SECRET}", "fallback") == "from_dotenv"
