"""Unit tests for the W-53 secrets linter's allow/deny rules.

``tests/test_no_hardcoded_secrets.py`` is the repo-level guard: the real tree
must be clean. These tests exercise the *rules* on a throwaway tree instead, so
a loosened allowlist, a lost scan glob or a broken skip-list fails here rather
than quietly letting a bare literal back into the codebase.
"""
from __future__ import annotations

import importlib.util
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest

LINT_PATH = Path(__file__).resolve().parents[1] / "tools" / "lint_no_hardcoded_secrets.py"


@pytest.fixture
def lint():
    """Load the standalone linter script (tools/ is not an importable package)."""
    loader = SourceFileLoader("lint_no_hardcoded_secrets", str(LINT_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


@pytest.fixture
def fake_root(tmp_path, monkeypatch, lint):
    """Point main() at a throwaway tree shaped like the repository root."""
    tools = tmp_path / "tools"
    tools.mkdir()
    stub = tools / "lint_no_hardcoded_secrets.py"
    stub.write_text("", encoding="utf-8")
    monkeypatch.setattr(lint, "__file__", str(stub))
    return tmp_path


@pytest.mark.parametrize(
    "line, expected",
    [
        ('password = os.getenv("NEO4J_PASSWORD_DEFAULT", "knowledge_graph_2026")', True),
        ('# legacy default is "knowledge_graph_2026"', True),
        ('    # "knowledge_graph_2026" is only valid via NEO4J_PASSWORD_DEFAULT', True),
        ('password = "knowledge_graph_2026"  # legacy default', False),
        ('f"neo4j://user:knowledge_graph_2026@host"', False),
        ("NEO4J_PASSWORD=knowledge_graph_2026", False),
    ],
)
def test_is_allowed_line(lint, line, expected):
    """A bare literal is only fine on the documented fallback/comment line."""
    assert lint._is_allowed_line(line) is expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("auto_ingest_config.py", True),
        ("tools/lint_no_hardcoded_secrets.py", True),
        ("tests/test_something.py", True),
        (".env", True),
        (".env.example", True),
        (".env.bak", True),
        (".env.local", True),
        ("scripts/ingest.py", False),
        ("run_ingest_all.sh", False),
        ("README.md", False),
    ],
)
def test_is_allowed_file(lint, name, expected):
    """Only the canonical definition sites and templates may define the literal."""
    assert lint._is_allowed_file(Path(name)) is expected


def test_main_flags_unrouted_literal_and_accepts_the_canonical_fallback(fake_root, lint, capsys):
    (fake_root / "ingest.py").write_text(
        "from auto_ingest_config import get_neo4j_password\n"
        'password = "knowledge_graph_2026"\n',
        encoding="utf-8",
    )
    (fake_root / "config.py").write_text(
        'default = os.getenv("NEO4J_PASSWORD_DEFAULT", "knowledge_graph_2026")\n',
        encoding="utf-8",
    )
    (fake_root / ".env.example").write_text(
        "NEO4J_PASSWORD=knowledge_graph_2026\n", encoding="utf-8"
    )

    assert lint.main() == 1
    out = capsys.readouterr().out
    assert "ingest.py:2:" in out, f"flagged line missing from linter output: {out}"
    assert "config.py" not in out
    assert ".env.example" not in out

    (fake_root / "ingest.py").write_text(
        'password = os.getenv("NEO4J_PASSWORD_DEFAULT", "knowledge_graph_2026")\n',
        encoding="utf-8",
    )
    assert lint.main() == 0
    assert "lint OK" in capsys.readouterr().out


def test_main_scans_shell_scripts_too(fake_root, lint, capsys):
    """Coverage must include .sh: the ingest launchers carry credentials."""
    (fake_root / "run_ingest.sh").write_text(
        "export NEO4J_PASSWORD=knowledge_graph_2026\n", encoding="utf-8"
    )
    assert lint.main() == 1
    assert "run_ingest.sh:1:" in capsys.readouterr().out


def test_main_skips_vendored_archived_and_non_source_files(fake_root, lint):
    """A false positive in archives/.venv/docs would make the gate unusable."""
    skipped = [
        "archive/legacy.py",
        ".venv/lib/site-packages/client.py",
        "__pycache__/compiled.py",
        "node_modules/pkg/index.py",
        "README.md",
    ]
    for rel in skipped:
        path = fake_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('password = "knowledge_graph_2026"\n', encoding="utf-8")
    assert lint.main() == 0
