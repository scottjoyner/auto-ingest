"""Hermetic tests for the receipt report CLI. Temp files only; no DB/NAS/network."""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_TOOLS = str(Path(__file__).resolve().parents[1] / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import neo4j_backup_receipt_report as report  # noqa: E402
import neo4j_backup_receipt_verifier as verifier  # noqa: E402

DATA = b"synthetic report-wrapper backup bytes\n" * 64
SHA = hashlib.sha256(DATA).hexdigest()
FLAGS = ("contentDigestIndependentlyVerified", "primarySourceBytesIndependentlyVerified",
         "mirrorSourceByteIdentityVerified", "writerSignatureVerified",
         "databaseConsistencyVerified", "restoreVerified", "deleteAuthorized",
         "backupChangeAuthorized")


def claim(role="primary", **overrides):
    out = {
        "schema": verifier.SCHEMA, "role": role, "runId": "bodycam-20261027T0227",
        "startUtc": "2026-10-27T06:27:01Z",
        "finishUtc": ("2026-10-27T07:01:02Z" if role == "primary"
                      else "2026-10-27T07:52:02Z"),
        "exitCode": 0, "archiveBytes": len(DATA), "archiveSha256": SHA,
    }
    out.update(overrides)
    return out


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj), encoding="utf-8")


def run_cli(*args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = report.main(list(args))
    lines = buf.getvalue().strip().splitlines()
    assert len(lines) == 1, "report must emit exactly one bounded JSON line"
    return code, json.loads(lines[0])


class ReportCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_single_claim_unverified_and_flags_preserved(self):
        receipt = self.dir / "receipt.json"
        write_json(receipt, claim())
        before = set(os.listdir(self.dir))
        code, verdict = run_cli("--receipt", str(receipt))
        self.assertEqual(code, 1)
        self.assertEqual(set(verdict), set(verifier.report()))
        self.assertEqual(verdict["state"], "unsigned-success-claim-not-certified")
        for flag in FLAGS:
            self.assertFalse(verdict[flag])
        self.assertEqual(set(os.listdir(self.dir)), before)  # never writes

    def test_primary_archive_match_exits_zero_and_stays_not_certified(self):
        receipt = self.dir / "receipt.json"
        archive = self.dir / "primary.backup"
        write_json(receipt, claim())
        archive.write_bytes(DATA)
        before = set(os.listdir(self.dir))
        code, verdict = run_cli("--receipt", str(receipt), "--primary", str(archive))
        self.assertEqual(code, 0)
        self.assertEqual(verdict["state"],
                         "local-hash-matched-writer-and-restore-unverified")
        self.assertTrue(verdict["contentDigestIndependentlyVerified"])
        self.assertEqual(verdict["archiveReads"], len(DATA))
        self.assertFalse(verdict["writerSignatureVerified"])
        self.assertFalse(verdict["restoreVerified"])
        self.assertFalse(verdict["deleteAuthorized"])
        self.assertEqual(set(os.listdir(self.dir)), before)

    def test_hash_mismatch_exits_one(self):
        receipt = self.dir / "receipt.json"
        archive = self.dir / "primary.backup"
        write_json(receipt, claim())
        archive.write_bytes(DATA[:-1] + b"X")
        code, verdict = run_cli("--receipt", str(receipt), "--primary", str(archive))
        self.assertEqual(code, 1)
        self.assertEqual(verdict["state"], "local-archive-hash-mismatch")
        self.assertFalse(verdict["contentDigestIndependentlyVerified"])

    def test_paired_container_match_exits_zero(self):
        receipt = self.dir / "pair.json"
        primary = self.dir / "primary.backup"
        mirror = self.dir / "mirror.backup"
        write_json(receipt, {"primary": claim(), "mirror": claim("mirror")})
        primary.write_bytes(DATA)
        mirror.write_bytes(DATA)
        code, verdict = run_cli("--receipt", str(receipt),
                                "--primary", str(primary), "--mirror", str(mirror))
        self.assertEqual(code, 0)
        self.assertEqual(verdict["state"],
                         "readback-byte-identical-writer-and-restore-unverified")
        self.assertTrue(verdict["primarySourceBytesIndependentlyVerified"])
        self.assertTrue(verdict["mirrorSourceByteIdentityVerified"])
        self.assertEqual(verdict["archiveReads"], 2 * len(DATA))
        for flag in ("writerSignatureVerified", "databaseConsistencyVerified",
                     "restoreVerified", "deleteAuthorized", "backupChangeAuthorized"):
            self.assertFalse(verdict[flag])

    def test_pair_rejects_same_inode_and_changed_mirror(self):
        receipt = self.dir / "pair.json"
        primary = self.dir / "primary.backup"
        mirror = self.dir / "mirror.backup"
        write_json(receipt, [claim(), claim("mirror")])
        primary.write_bytes(DATA)
        os.link(primary, mirror)
        code, verdict = run_cli("--receipt", str(receipt),
                                "--primary", str(primary), "--mirror", str(mirror))
        self.assertEqual(code, 1)
        self.assertEqual(verdict["reason"], "source-and-mirror-not-distinct-regular-files")
        mirror.unlink()
        mirror.write_bytes(DATA[:-1] + b"X")
        code, verdict = run_cli("--receipt", str(receipt),
                                "--primary", str(primary), "--mirror", str(mirror))
        self.assertEqual(code, 1)
        self.assertFalse(verdict["mirrorSourceByteIdentityVerified"])

    def test_symlink_receipt_and_single_claim_with_pair_paths_fail_closed(self):
        receipt = self.dir / "receipt.json"
        target = self.dir / "real.json"
        link = self.dir / "link.json"
        write_json(target, claim())
        link.symlink_to(target)
        code, verdict = run_cli("--receipt", str(link))
        self.assertEqual(code, 1)
        self.assertEqual(verdict["archiveReads"], 0)
        primary = self.dir / "primary.backup"
        mirror = self.dir / "mirror.backup"
        primary.write_bytes(DATA)
        mirror.write_bytes(DATA)
        code, verdict = run_cli("--receipt", str(receipt),
                                "--primary", str(primary), "--mirror", str(mirror))
        self.assertEqual(code, 1)
        self.assertEqual(verdict["reason"], "paired-receipt-unavailable-or-invalid")
        self.assertEqual(verdict["archiveReads"], 0)

    def test_missing_and_invalid_inputs_never_read_archives(self):
        receipt = self.dir / "receipt.json"
        write_json(receipt, claim())
        archive = self.dir / "absent.backup"
        for args in (("--receipt", str(self.dir / "missing.json")),
                     ("--receipt", str(receipt), "--primary", str(archive))):
            with self.subTest(args=args):
                code, verdict = run_cli(*args)
                self.assertEqual(code, 1)
                self.assertEqual(verdict["archiveReads"], 0)
                self.assertFalse(verdict["contentDigestIndependentlyVerified"])

    def test_standalone_script_subprocess(self):
        receipt = self.dir / "receipt.json"
        archive = self.dir / "primary.backup"
        write_json(receipt, claim())
        archive.write_bytes(DATA)
        proc = subprocess.run(
            [sys.executable, str(Path(_TOOLS) / "neo4j_backup_receipt_report.py"),
             "--receipt", str(receipt), "--primary", str(archive)],
            cwd=str(self.dir), capture_output=True, text=True, timeout=30, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = proc.stdout.strip().splitlines()
        self.assertEqual(len(lines), 1)
        verdict = json.loads(lines[0])
        self.assertEqual(set(verdict), set(verifier.report()))
        self.assertTrue(verdict["contentDigestIndependentlyVerified"])
        self.assertFalse(verdict["restoreVerified"])


class PairedContainerHermeticTests(unittest.TestCase):
    """Paired primary/mirror claims arrive in one JSON container.

    Both accepted shapes (object with primary/mirror keys and two-element
    array) are exercised, and every malformed container must fail closed
    without reading either archive or writing to the temp directory.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.primary = self.dir / "primary.backup"
        self.mirror = self.dir / "mirror.backup"
        self.primary.write_bytes(DATA)
        self.mirror.write_bytes(DATA)

    def _write_receipt(self, obj=None, raw=None):
        receipt = self.dir / "pair.json"
        if raw is not None:
            receipt.write_bytes(raw)
        else:
            write_json(receipt, obj)
        return receipt

    def _run_pair(self, receipt):
        return run_cli("--receipt", str(receipt),
                       "--primary", str(self.primary), "--mirror", str(self.mirror))

    def assert_fail_closed(self, verdict):
        self.assertEqual(set(verdict), set(verifier.report()))
        self.assertEqual(verdict["state"], "unverified")
        self.assertEqual(verdict["reason"], "paired-receipt-unavailable-or-invalid")
        self.assertEqual(verdict["archiveReads"], 0)
        self.assertEqual(verdict["remoteWrites"], 0)
        self.assertEqual(verdict["nasWrites"], 0)
        self.assertEqual(verdict["modelRequestsSent"], 0)
        self.assertFalse(verdict["claimedExitZero"])
        for flag in FLAGS:
            self.assertFalse(verdict[flag], flag)

    def test_both_container_shapes_match_and_keep_not_certified_flags(self):
        containers = ({"primary": claim(), "mirror": claim("mirror")},
                      [claim(), claim("mirror")])
        for container in containers:
            with self.subTest(shape=type(container).__name__):
                receipt = self._write_receipt(obj=container)
                before = set(os.listdir(self.dir))
                code, verdict = self._run_pair(receipt)
                self.assertEqual(code, 0)
                self.assertEqual(set(verdict), set(verifier.report()))
                self.assertEqual(
                    verdict["state"],
                    "readback-byte-identical-writer-and-restore-unverified")
                self.assertTrue(verdict["contentDigestIndependentlyVerified"])
                self.assertTrue(verdict["primarySourceBytesIndependentlyVerified"])
                self.assertTrue(verdict["mirrorSourceByteIdentityVerified"])
                self.assertEqual(verdict["archiveReads"], 2 * len(DATA))
                for flag in ("writerSignatureVerified", "databaseConsistencyVerified",
                             "restoreVerified", "deleteAuthorized",
                             "backupChangeAuthorized"):
                    self.assertFalse(verdict[flag], flag)
                self.assertEqual(set(os.listdir(self.dir)), before)

    def test_malformed_containers_fail_closed_without_reading_archives(self):
        primary, mirror = claim(), claim("mirror")
        cases = {
            "empty-array": [],
            "one-element-array": [primary],
            "three-element-array": [primary, mirror, primary],
            "object-missing-mirror": {"primary": primary},
            "object-missing-primary": {"mirror": mirror},
            "object-non-dict-primary": {"primary": "not-a-claim", "mirror": mirror},
            "object-non-dict-mirror": {"primary": primary, "mirror": 42},
            "single-claim-as-container": primary,
            "top-level-string": "not-a-container",
            "top-level-number": 7,
            "top-level-null": None,
        }
        for name, obj in cases.items():
            with self.subTest(case=name):
                receipt = self._write_receipt(obj=obj)
                before = set(os.listdir(self.dir))
                code, verdict = self._run_pair(receipt)
                self.assertEqual(code, 1)
                self.assert_fail_closed(verdict)
                self.assertEqual(set(os.listdir(self.dir)), before)

    def test_duplicate_keys_and_bad_encoding_fail_closed(self):
        primary = json.dumps(claim())
        mirror = json.dumps(claim("mirror"))
        cases = {
            "duplicate-primary-key": (
                '{"primary":' + primary + ',"primary":' + primary
                + ',"mirror":' + mirror + '}').encode("utf-8"),
            "duplicate-mirror-key": (
                '{"primary":' + primary + ',"mirror":' + mirror
                + ',"mirror":' + mirror + '}').encode("utf-8"),
            "truncated-json": b'{"primary": {"role":',
            "not-json": b"this is not json",
            "invalid-utf8": b"\xff\xfe\x00",
        }
        for name, raw in cases.items():
            with self.subTest(case=name):
                receipt = self._write_receipt(raw=raw)
                before = set(os.listdir(self.dir))
                code, verdict = self._run_pair(receipt)
                self.assertEqual(code, 1)
                self.assert_fail_closed(verdict)
                self.assertEqual(set(os.listdir(self.dir)), before)

    def test_symlinked_pair_container_fails_closed(self):
        target = self.dir / "real-pair.json"
        write_json(target, {"primary": claim(), "mirror": claim("mirror")})
        link = self.dir / "pair.json"
        link.symlink_to(target)
        before = set(os.listdir(self.dir))
        code, verdict = self._run_pair(link)
        self.assertEqual(code, 1)
        self.assert_fail_closed(verdict)
        self.assertEqual(set(os.listdir(self.dir)), before)


if __name__ == "__main__":
    unittest.main()
