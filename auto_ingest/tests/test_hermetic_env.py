"""Guard the hermetic config shim in conftest.py.

Mock-import tests here import modules that resolve fileserver paths at import
time. If FILESERVER_ROOT is not pinned to a live local directory, that
resolution probes dead mount points with Path.exists() and the suite hangs
rather than failing, so check the pin directly and cheaply.
"""
from __future__ import annotations

import os
from pathlib import Path


def test_fileserver_root_is_pinned_to_a_local_dir():
    root = os.environ.get("FILESERVER_ROOT")
    assert root and Path(root).is_dir(), (
        "conftest's hermetic_fileserver_root fixture must pin FILESERVER_ROOT "
        "to an existing local directory"
    )
