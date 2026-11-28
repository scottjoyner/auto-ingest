# Deploy

Operational deployment assets for Auto-Ingest live under `deploy/`. This directory contains worker scripts, cron definitions, Compose-adjacent helpers, and the optional job trigger API.

## Job Trigger API (`deploy/job_trigger_api.py`)

`job_trigger_api.py` is a lightweight HTTP enqueue/run surface for the drop queue. It is **deprecated as a production surface** unless its deployment requirements are satisfied (see `docs/PLAN_orchestration.md`).

### Security and deployment requirements

The API is **fail-closed by default**. It refuses to start unless one of these is explicitly configured:

- `JOB_TRIGGER_API_TOKEN`: required for normal operation. Requests must send `Authorization: Bearer <token>`.
- `JOB_TRIGGER_API_ALLOW_INSECURE=1`: explicit break-glass opt-in for local debugging only. Do **not** use this as a normal deployment mode.

When insecure mode is opted into, startup emits a clear warning to stderr with remediation guidance. The warning is diagnostic only; it does not weaken the fail-closed gate.

Required deployment controls:

- **TLS termination and authentication:** Expose the API only behind TLS termination and an authenticated reverse proxy (for example Caddy/nginx with bearer auth or mTLS). Do not expose the raw HTTP listener directly to untrusted networks.
- **Network exposure:** Bind/listen on trusted interfaces only. Keep the service on a private network segment or localhost; restrict ingress with firewall rules to known operator/dispatcher hosts. `JOB_API_HOST` defaults to `0.0.0.0` for container use, so external exposure must be controlled by container/network policy.
- **Allowed scan roots:** Set `JOB_TRIGGER_ALLOWED_ROOTS` to a comma- or colon-separated allowlist of absolute scan roots. `scan_roots` in API requests are rejected unless every resolved path is contained within an allowed root. If `JOB_TRIGGER_ALLOWED_ROOTS` is unset, scan roots are rejected.

### Environment variables

| Variable | Purpose | Default / behavior |
| --- | --- | --- |
| `JOB_TRIGGER_API_TOKEN` | Bearer token required by API requests. | Unset. If set, requests must include `Authorization: Bearer <token>`. |
| `JOB_TRIGGER_API_ALLOW_INSECURE` | Explicit insecure opt-in. | Unset/false. `1/true/yes/on` allows startup without a token **and emits a startup warning**. |
| `JOB_TRIGGER_ALLOWED_ROOTS` | Allowlist for `scan_roots`. | Unset. When unset, scan-root requests are rejected. |
| `JOB_API_HOST` | Listen address. | `0.0.0.0` |
| `JOB_API_PORT` | Listen port. | `8765` |
| `DROP_ROOT` | Job drop queue root. | `/nas/drop` |

### Recommended startup

```bash
export JOB_TRIGGER_API_TOKEN="$(openssl rand -hex 32)"
export JOB_TRIGGER_ALLOWED_ROOTS="/nas/fileserver/dashcam,/nas/fileserver/bodycam"
export JOB_API_HOST="127.0.0.1"
export JOB_API_PORT="8765"
python3 deploy/job_trigger_api.py
```

Place TLS termination and auth in front of the service before exposing it beyond localhost/trusted internal networks.

### Break-glass local debugging

```bash
export JOB_TRIGGER_API_ALLOW_INSECURE=1
export JOB_TRIGGER_ALLOWED_ROOTS="/nas/fileserver/dashcam"
python3 deploy/job_trigger_api.py
```

Use only on a trusted local machine/network. The process prints a remediation warning to stderr on startup. Unset the insecure opt-in and configure `JOB_TRIGGER_API_TOKEN` before any shared or non-loopback deployment.
