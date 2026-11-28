#!/usr/bin/env python3
# DEPRECATED: see docs/PLAN_orchestration.md (O-G1/O-G3). This HTTP trigger API
# is a stub-grade, unauthenticated enqueue/run surface with no in-repo caller.
# It is kept only as a possible future bridge to the ingest_claim protocol; do
# NOT expose it in production until its auth story (Caddy + bearer/mTLS, noted
# in main()) is implemented. No logic in this file was changed for deprecation.
"""
Auto-Ingest Job Trigger API
Lightweight HTTP server that exposes endpoints to enqueue jobs
into the distributed worker queue.

Usage:
    # Enqueue a job
    curl -X POST http://localhost:8765/api/enqueue -H "Content-Type: application/json" \
         -d '{"kind": "all", "scan_roots": "/nas/fileserver/dashcam"}'

    # Check worker queue status
    curl http://localhost:8765/api/status

    # Trigger a one-shot ingest run
    curl -X POST http://localhost:8765/api/run -H "Content-Type: application/json" \
         -d '{"type": "ingest"}'
"""

import hmac
import http.server
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

# Path configuration — single source of truth is `.env` (NAS_ROOT / DROP_ROOT),
# which docker-compose.yml injects into the container environment. The defaults
# below MUST match `.env` + `docker-compose.yml` (W-46). The host mount
# `${NAS_ROOT}` (= NAS4) is bound into the container at `/nas`, so DROP_ROOT
# resolves to `/nas/drop` inside the container. Do NOT reintroduce the old
# `/media/scott/NAS1` default — that was a stale path (NAS1 no longer exists).
DROP_ROOT = os.environ.get("DROP_ROOT", "/nas/drop")
NAS_ROOT = os.environ.get("NAS_ROOT", "/media/scott/NAS4")
APP_DIR = "/app"  # mounted as /app in container


def _truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _api_token() -> str:
    return os.environ.get("JOB_TRIGGER_API_TOKEN", "").strip()


def _insecure_opt_in() -> bool:
    # Explicit opt-in only; default is fail-closed.
    return _truthy_env("JOB_TRIGGER_API_ALLOW_INSECURE")


def _insecure_mode_warning() -> str:
    return (
        "WARNING: JOB_TRIGGER_API_ALLOW_INSECURE=1 is set; the job trigger API is "
        "running WITHOUT authentication. This is unsafe on any non-loopback or shared "
        "network. Remediation: unset JOB_TRIGGER_API_ALLOW_INSECURE and set "
        "JOB_TRIGGER_API_TOKEN to a strong secret; expose the API only behind TLS "
        "termination and an authenticated reverse proxy; restrict network exposure to "
        "trusted hosts; and configure JOB_TRIGGER_ALLOWED_ROOTS to the minimum required "
        "scan roots."
    )


def _auth_mode_ok() -> bool:
    return bool(_api_token()) or _insecure_opt_in()


def _allowed_scan_roots() -> list[Path]:
    raw = os.environ.get("JOB_TRIGGER_ALLOWED_ROOTS", "")
    roots: list[Path] = []
    for part in raw.replace(":", ",").split(","):
        part = part.strip()
        if not part:
            continue
        p = Path(part).expanduser()
        try:
            roots.append(p.resolve())
        except Exception:
            continue
    return roots


def _is_under(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except Exception:
        return False

class JobTriggerHandler(http.server.BaseHTTPRequestHandler):
    """HTTP handler for job trigger endpoints."""

    def log_message(self, format, *args):
        """Suppress default logging to stderr."""
        pass

    def _require_auth(self) -> bool:
        """Fail closed: require explicit auth token or explicit insecure opt-in."""
        token = _api_token()
        if token:
            auth = self.headers.get("Authorization", "")
            expected = f"Bearer {token}"
            if not hmac.compare_digest(auth, expected):
                self._send_json(401, {"error": "unauthorized"})
                return False
            return True
        if _insecure_opt_in():
            return True
        self._send_json(503, {"error": "job trigger API is not configured; set JOB_TRIGGER_API_TOKEN or explicit insecure opt-in"})
        return False

    def _send_json(self, status, data):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data, indent=2).encode())

    def do_GET(self):
        if not self._require_auth():
            return
        parsed = urlparse(self.path)
        if parsed.path == "/api/status":
            self._handle_status()
        elif parsed.path == "/api/health":
            self._send_json(200, {"status": "ok", "drop_root": DROP_ROOT})
        else:
            self._send_json(404, {"error": "not found", "endpoints": [
                "GET /api/status",
                "GET /api/health",
                "POST /api/enqueue",
                "POST /api/run"
            ]})

    def do_POST(self):
        if not self._require_auth():
            return
        parsed = urlparse(self.path)
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode() if content_length > 0 else "{}"

        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            self._send_json(400, {"error": "invalid JSON"})
            return

        if parsed.path == "/api/enqueue":
            self._handle_enqueue(data)
        elif parsed.path == "/api/run":
            self._handle_run(data)
        else:
            self._send_json(404, {"error": "not found"})

    def _handle_status(self):
        """Return queue status."""
        drop = Path(DROP_ROOT)
        if not drop.exists():
            self._send_json(200, {"drop_root": str(drop), "exists": False, "message": "drop root not mounted yet"})
            return

        pending = list(drop.glob("*.job"))
        claimed = list((drop / "claimed").glob("*")) if (drop / "claimed").exists() else []
        done = list((drop / "done").glob("*")) if (drop / "done").exists() else []
        failed = list((drop / "failed").glob("*")) if (drop / "failed").exists() else []

        self._send_json(200, {
            "drop_root": str(drop),
            "pending_jobs": len(pending),
            "claimed_jobs": len(claimed),
            "done_jobs": len(done),
            "failed_jobs": len(failed),
            "pending_files": [p.name for p in sorted(pending)[-10:]],
            "failed_files": [f.name for f in sorted(failed)[-10:]]
        })

    def _safe_scan_roots(self, raw):
        """Validate scan_roots against shell metacharacters and allowlist/root containment.

        scan_roots is forwarded to worker scripts via environment variables. Reject
        shell metacharacters, require absolute paths, and require each root to be
        contained within JOB_TRIGGER_ALLOWED_ROOTS. Fail closed when no allowlist
        is configured.
        """
        if raw is None:
            return ""
        if isinstance(raw, (list, tuple)):
            parts = [str(p).strip() for p in raw if str(p).strip()]
        else:
            s = str(raw).strip()
            if not s:
                return ""
            parts = [p.strip() for p in s.split(",") if p.strip()]
        if not parts:
            return ""

        if any(ch in s for p in parts for s in [p] for ch in ";|&$()`<>{}*?[]!#\\'\"\n"):
            raise ValueError("scan_roots contains disallowed characters")

        allowed = _allowed_scan_roots()
        if not allowed:
            raise ValueError("scan_roots rejected: JOB_TRIGGER_ALLOWED_ROOTS is not configured")

        validated = []
        for part in parts:
            cand = Path(part).expanduser()
            if not cand.is_absolute():
                raise ValueError(f"scan_roots must be absolute paths: {part!r}")
            try:
                resolved = cand.resolve()
            except Exception as exc:
                raise ValueError(f"invalid scan_roots path {part!r}: {exc}") from exc
            if not any(_is_under(resolved, root) for root in allowed):
                raise ValueError(f"scan_roots path is outside allowed roots: {part!r}")
            validated.append(str(resolved))
        return ",".join(validated)

    def _handle_enqueue(self, data):
        """Create a .job file in the drop queue."""
        kind = data.get("kind", "all")
        try:
            scan_roots = self._safe_scan_roots(data.get("scan_roots"))
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        # Validate kind
        if kind not in ("audio", "dashcam", "bodycam", "all"):
            self._send_json(400, {"error": f"invalid kind: {kind}. Must be audio|dashcam|bodycam|all"})
            return

        # Create job file via the existing create_job.sh
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_name = f"{ts}_{kind}.job"
        job_path = Path(DROP_ROOT) / job_name

        # Build job script — roots are passed via ENV (exported), never
        # interpolated into the command string (W-47 shell-injection fix).
        roots_export = f'export SCAN_ROOTS="{scan_roots}"\n' if scan_roots else ""
        dashcam_export = f'export DASHCAM_ROOT="{scan_roots}"\n' if (kind == "dashcam" and scan_roots) else ""
        cmd = "cd /app && /usr/bin/env bash run_ingest_all.sh"
        job_content = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"{roots_export}{dashcam_export}{cmd}\n"
        )

        # Ensure drop dirs exist
        drop = Path(DROP_ROOT)
        drop.mkdir(parents=True, exist_ok=True)
        (drop / "claimed").mkdir(exist_ok=True)
        (drop / "done").mkdir(exist_ok=True)
        (drop / "failed").mkdir(exist_ok=True)

        job_path.write_text(job_content)
        job_path.chmod(0o755)

        self._send_json(201, {
            "status": "queued",
            "job_file": str(job_path),
            "kind": kind,
            "message": "Job created. Worker will pick it up automatically."
        })

    def _handle_run(self, data):
        """Trigger an immediate one-shot run."""
        run_type = data.get("type", "ingest")
        if run_type not in ("ingest", "sync"):
            self._send_json(400, {"error": f"unknown run type: {run_type}"})
            return

        try:
            scan_roots = self._safe_scan_roots(os.environ.get("SCAN_ROOTS", ""))
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        if run_type == "ingest":
            # Run ingest directly (not via job queue). SCAN_ROOTS is passed via
            # env, not interpolated into the bash command (W-47).
            env = dict(os.environ)
            if scan_roots:
                env["SCAN_ROOTS"] = scan_roots
            result = subprocess.run(
                ["bash", "-c", f"cd {APP_DIR} && /app/run_ingest_all.sh"],
                capture_output=True, text=True, timeout=3600, env=env,
            )
            self._send_json(200, {
                "status": "completed" if result.returncode == 0 else "failed",
                "stdout": result.stdout[-2000:] if result.stdout else "",
                "stderr": result.stderr[-2000:] if result.stderr else "",
                "return_code": result.returncode
            })
        elif run_type == "sync":
            result = subprocess.run(
                ["bash", "-c", f"cd {APP_DIR} && /app/deploy/sync_from_legacy_drop.sh"],
                capture_output=True, text=True, timeout=600
            )
            self._send_json(200, {
                "status": "completed" if result.returncode == 0 else "failed",
                "stdout": result.stdout[-2000:] if result.stdout else "",
                "return_code": result.returncode
            })
        else:
            self._send_json(400, {"error": f"unknown run type: {run_type}"})


def main():
    host = os.environ.get("JOB_API_HOST", "0.0.0.0")
    port = int(os.environ.get("JOB_API_PORT", "8765"))
    if not _auth_mode_ok():
        raise SystemExit(
            "Refusing to start job trigger API without auth. Set JOB_TRIGGER_API_TOKEN "
            "or explicitly opt in with JOB_TRIGGER_API_ALLOW_INSECURE=1."
        )
    if _insecure_opt_in():
        print(_insecure_mode_warning(), file=sys.stderr)
    server = http.server.HTTPServer((host, port), JobTriggerHandler)
    print(f"Job Trigger API listening on {host}:{port}")
    print(f"Drop root: {DROP_ROOT}")
    print("Endpoints:")
    print("  GET  /api/status  - Queue status")
    print("  GET  /api/health  - Health check")
    print("  POST /api/enqueue - Enqueue a job (body: {kind, scan_roots})")
    print("  POST /api/run     - One-shot run (body: {type: ingest|sync})")
    server.serve_forever()


if __name__ == "__main__":
    main()
