"""Read-only JSON report wrapper for the landed Neo4j backup receipt verifier.

Additive CLI only: every verdict is produced by neo4j_backup_receipt_verifier
through import; no verification logic is duplicated here. Never writes and
never performs database, NAS, network or model I/O. All reads are bounded and
opened O_NOFOLLOW where the platform supports it.
"""
import argparse
import json
import os
from pathlib import Path
import stat
import sys

# Make the sibling verifier importable as a script or by path-based import.
_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import neo4j_backup_receipt_verifier as verifier  # noqa: E402

# Only an independent byte match is a successful report. Every other state is
# unverified / non-matching and must exit non-zero.
_MATCH_STATES = frozenset((
    "local-hash-matched-writer-and-restore-unverified",
    "readback-byte-identical-writer-and-restore-unverified",
))
_MAX_JSON_LINE = 4096


def _load_pair(path):
    """Bounded O_NOFOLLOW read of a paired receipt; (None, None) on refusal.

    Accepts either {"primary": <claim>, "mirror": <claim>} or a two-element
    list of claims. All verdict decisions stay in the verifier module.
    """
    try:
        target = Path(path)
        meta = target.lstat()
        if not stat.S_ISREG(meta.st_mode) or not 0 < meta.st_size <= verifier.MAX_RECEIPT:
            return None, None
        fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            before = os.fstat(fd)
            if (not stat.S_ISREG(before.st_mode)
                    or (before.st_size, before.st_ino) != (meta.st_size, meta.st_ino)):
                return None, None
            data = os.read(fd, verifier.MAX_RECEIPT + 1)
            after = os.fstat(fd)
            if (len(data) != meta.st_size
                    or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)):
                return None, None
        finally:
            os.close(fd)
        obj = json.loads(data.decode("utf8"), object_pairs_hook=verifier.unique_pairs)
        if isinstance(obj, dict):
            primary, mirror = obj.get("primary"), obj.get("mirror")
        elif isinstance(obj, list) and len(obj) == 2:
            primary, mirror = obj
        else:
            return None, None
        if not isinstance(primary, dict) or not isinstance(mirror, dict):
            return None, None
        return primary, mirror
    except (OSError, UnicodeError, ValueError, TypeError):
        return None, None


def build_verdict(receipt, primary=None, mirror=None):
    """Return a verifier-produced verdict dict; fail closed on bad input."""
    if primary and mirror:
        primary_claim, mirror_claim = _load_pair(receipt)
        if primary_claim is None or mirror_claim is None:
            return verifier.report(reason="paired-receipt-unavailable-or-invalid")
        return verifier.compare_independently_read_files(
            primary_claim, primary, mirror_claim, mirror)
    claim = verifier.load(receipt)
    if claim is None:
        return verifier.report(reason="receipt-unavailable-or-invalid")
    if primary:
        return verifier.check_selected_archive(claim, primary)
    if mirror:
        return verifier.check_selected_archive(claim, mirror)
    return verifier.validate(claim)


def _json_line(verdict):
    line = json.dumps(verdict, sort_keys=True, separators=(",", ":"))
    if len(line) > _MAX_JSON_LINE:
        line = json.dumps(verifier.report(reason="verdict-output-cap-exceeded"),
                          sort_keys=True, separators=(",", ":"))
    return line


def main(argv=None):
    cli = argparse.ArgumentParser(
        description="Bounded read-only JSON report from the Neo4j backup receipt verifier")
    cli.add_argument("--receipt", required=True,
                     help="receipt JSON (single claim or paired primary/mirror container)")
    cli.add_argument("--primary", help="optional explicitly selected primary backup file")
    cli.add_argument("--mirror", help="optional explicitly selected mirror backup file")
    args = cli.parse_args(argv)
    verdict = build_verdict(args.receipt, args.primary, args.mirror)
    # Pass the verifier's fixed-shape report through unchanged so every
    # not_certified flag is preserved; cap the single stdout line.
    print(_json_line(verdict))
    return 0 if verdict.get("state") in _MATCH_STATES else 1


if __name__ == "__main__":
    raise SystemExit(main())
