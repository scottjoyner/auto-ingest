"""Media Command verified-media handoff for Content OS.

The producer supplies a local, independently verifying consume(job, pin)
callable. Only synthetic qualification is admitted by this adapter.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Callable
from . import core

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def parse_manifest(raw, pin):
    require(len(raw)<=8192 and sha(raw)==pin, "manifest pin")
    spec=json.loads(raw)
    if spec.get("schema")=="mc-settle-job-v1":
        require(set(spec)=={"schema","job","seconds","pins","publication"},"manifest schema")
        require(type(spec["seconds"]) is int and spec["seconds"] in (30,60) and spec["job"]==f"synthetic-{spec['seconds']}","synthetic admission")
        spec["kind"]="synthetic"
    elif spec.get("schema")=="mc016a-original-narrated-v1":
        require(spec.get("human_approved") is False and spec.get("seconds")==18 and len(spec.get("pages",[]))==3,"narrated profile")
        require(set(spec.get("pins",{}))=={"master.mp4","delivery.mp4","reference.pcm","captions.vtt"},"artifact census")
        spec["job"]="narrated-"+pin
        spec["kind"]="narrated"
    else:
        raise ValueError("manifest schema")
    require(spec["publication"]=="HOLD","publication gate")
    return spec

def attach(root: Path, media: Path, raw: bytes, pin: str, consume: Callable):
    spec=parse_manifest(raw,pin)
    require(media.name=="delivery.mp4" and media.is_file() and not media.is_symlink() and 0<media.stat().st_size<=32*1024**2,"media bounds")
    require(sha(media.read_bytes())==spec["pins"]["delivery.mp4"],"media pin")
    receipt=consume(spec["job"],pin)
    require(receipt["job"]==spec["job"] and receipt["manifest_pin"]==pin and receipt["publication"]=="HOLD","receipt binding")
    obs=receipt["observed"]
    require(obs["status"]=="PASS" and obs["sha256"]==spec["pins"]["delivery.mp4"] and obs["caption_sha256"]==spec["pins"]["captions.vtt"] and obs["seconds"]==spec["seconds"] and obs["publication"]=="HOLD","receipt media binding")
    if spec["kind"]=="narrated":
        captions=media.parent/"captions.vtt"
        require(captions.is_file() and 0<captions.stat().st_size<=65536 and sha(captions.read_bytes())==spec["pins"]["captions.vtt"],"caption pin")
    # Canonical import creates proof, source manifest, and a human-reviewable run.
    # This path assumes an isolated, cooperative local workspace.
    run, proof, source=core.import_source(root,media,title=(spec["title"] if spec["kind"]=="narrated" else f"Media Command {spec['seconds']}s synthetic candidate"),fmt="custom")
    require(run is not None and proof is not None and source.sha256==obs["sha256"],"import binding")
    obj=core.load_object(run)
    require(not obj.human_approved and obj.state=="idea_review","unexpected approval state")
    obj.attribution["media_command"]={"manifest_pin":pin,"job":spec["job"],"fence":receipt["fence"],"receipt":receipt,"publication":"HOLD","rights":"UNVERIFIED","privacy":"SYNTHETIC_FIXTURE"}
    if spec["kind"]=="narrated":
        obj.attribution["media_command"].update(privacy="GENERATED_MEDIA_REVIEW_PENDING",captions_path=str(captions),caption_sha256=spec["pins"]["captions.vtt"],provenance=spec["provenance"])
    obj.next_action="Review media evidence; no publication or scheduler handoff."
    core.save_object(run,obj)
    return run
