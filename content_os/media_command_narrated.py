"""Pinned narrated producer receipt adapter; no network or publication."""
from pathlib import Path
import hashlib,json
from .media_command import parse_manifest,require,sha

def consumer(candidate: Path,raw: bytes,pin: str,audit):
    spec=parse_manifest(raw,pin)
    require(spec["kind"]=="narrated","narrated admission")
    def consume(job,expected_pin):
        require(job==spec["job"] and expected_pin==pin,"consumer manifest pin")
        require((candidate/"manifest.json").read_bytes()==raw,"candidate manifest binding")
        observed=audit(candidate,pin)
        require(observed["manifest_pin"]==pin and observed["status"]=="PASS" and observed["publication"]=="HOLD" and observed["human_approved"] is False,"physical audit receipt")
        obs=dict(observed,sha256=spec["pins"]["delivery.mp4"],caption_sha256=spec["pins"]["captions.vtt"],seconds=spec["seconds"])
        return dict(job=job,manifest_pin=pin,fence=0,receipt_kind="read-only-narrated-audit",observed=obs,publication="HOLD")
    return consume

def import_narrated(root,candidate,pin,audit,crash="none"):
    from .media_command_durable import import_once
    raw=(candidate/"manifest.json").read_bytes()
    return import_once(root,candidate/"delivery.mp4",raw,pin,consumer(candidate,raw,pin,audit),crash=crash,caption_path=candidate/"captions.vtt")
