"""MC-015D.2: deterministic local Content OS import with resumable evidence."""
from pathlib import Path
import fcntl, hashlib, json, os, tempfile
from . import core
from .media_command import attach, require, sha, parse_manifest

def syncdir(p):
    fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def put(p,raw):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        require(p.read_bytes()==raw,"existing evidence mismatch")
        return
    tmp=p.with_name(p.name+".pending")
    with tmp.open("wb") as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p);syncdir(p.parent)

def canon(obj):return json.dumps(obj,sort_keys=True,separators=(",",":")).encode()

def import_once(root,media,raw,pin,consume,crash="none",caption_path=None):
    spec=parse_manifest(raw,pin)
    root.mkdir(parents=True,exist_ok=True)
    managed=root/"integrations"/"media-command"
    managed.mkdir(parents=True,exist_ok=True)
    with (managed/"import.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        # Revalidate live producer even on replay; never treat a journal as approval.
        receipt=consume(spec["job"],pin)
        require(receipt["manifest_pin"]==pin and receipt["publication"]=="HOLD","receipt binding")
        ident=sha(canon({"pin":pin,"job":spec["job"]}))
        job=managed/ident
        job.mkdir(exist_ok=True)
        require(media.is_file() and media.stat().st_size<=32*1024**2,"media bounds")
        b=media.read_bytes()
        require(sha(b)==spec["pins"]["delivery.mp4"],"media pin")
        put(job/"delivery.mp4",b)
        if spec["kind"]=="narrated":
            require(caption_path is not None and caption_path.is_file() and 0<caption_path.stat().st_size<=65536,"caption bounds")
            captions=caption_path.read_bytes()
            require(sha(captions)==spec["pins"]["captions.vtt"],"caption pin")
            put(job/"captions.vtt",captions)
        put(job/"manifest.json",raw)
        put(job/"receipt.json",canon(receipt))
        rid="mc-"+ident
        final=root/"runs"/"active"/rid
        proof=root/"stores"/"proof"/(rid+".md")
        require(not (job/"intent.json").exists(),"legacy intent requires migration")
        package=job/"package"
        journal=package/"intent.json"
        if not package.exists():
            # Canonical importer runs inside private staging; partial staging
            # is never visible to canonical workspace readers.
            attempt=Path(tempfile.mkdtemp(prefix="attempt-",dir=job))
            staging=attempt/"staging"
            candidate=attempt/"package"
            candidate.mkdir()
            core.init(staging)
            run=attach(staging,job/"delivery.mp4",raw,pin,lambda j,p:receipt)
            obj=core.load_object(run)
            oldproof=staging/obj.files["imported_proof"]
            obj.id=rid;obj.slug=rid
            obj.files["imported_proof"]=str(proof.relative_to(root))
            core.save_object(run,obj)
            idea=run/"idea.md"
            idea.write_text(idea.read_text().replace(str(oldproof.relative_to(staging)),str(proof.relative_to(root))))
            # Prepare deterministic final projection and pin its complete contents.
            payload=candidate/"prepared";payload.mkdir()
            for n in ("content-object.yaml","idea.md"):
                put(payload/n,(run/n).read_bytes())
                if crash=="early":os._exit(80)
            put(candidate/"proof.md",oldproof.read_bytes())
            source=core.extract_source(job/"delivery.mp4")
            record={"source_id":source.source_id,"sha256":source.sha256,"path":str(source.path),"title":obj.title,"source_type":source.source_type,"adapter":source.adapter,"proof_path":str(proof.relative_to(root)),"run_id":rid,"imported_at":obj.attribution["imported_at"],"warnings":source.warnings}
            intent={"id":rid,"manifest_pin":pin,"receipt_pin":sha(canon(receipt)),"record":record,"proof":sha((candidate/"proof.md").read_bytes()),"files":{n:sha((payload/n).read_bytes()) for n in ("content-object.yaml","idea.md")}}
            put(candidate/"intent.json",canon(intent))
            syncdir(payload);syncdir(candidate);syncdir(attempt)
            os.rename(candidate,package);syncdir(job)
            if crash=="package":os._exit(84)
        intent=json.loads(journal.read_bytes())
        require(intent["id"]==rid and intent["record"]["sha256"]==sha(b) and intent["manifest_pin"]==pin and intent["receipt_pin"]==sha(canon(receipt)),"intent binding")
        require(set(intent["files"])=={"content-object.yaml","idea.md"},"intent file census")
        marker=canon({"id":rid,"pin":pin,"intent_pin":sha(journal.read_bytes())})
        payload=package/"prepared"
        if not final.exists():
            for n,h in intent["files"].items():require(sha((payload/n).read_bytes())==h,"prepared pin")
        require(sha((package/"proof.md").read_bytes())==intent["proof"],"proof pin")
        if (job/"complete").exists():
            require((job/"complete").read_bytes()==marker,"completion pin")
            require(final.is_dir() and proof.is_file() and sha(proof.read_bytes())==intent["proof"],"completed projection missing")
            obj=core.load_object(final)
            require(obj.attribution["media_command"]["manifest_pin"]==pin and obj.attribution["sha256"]==sha(b),"completed binding")
            records=core.load_yaml(core.source_manifest_path(root)).get("sources",[])
            require(sum(r==intent["record"] for r in records)==1,"completed manifest mismatch")
            return final
        put(proof,(package/"proof.md").read_bytes())
        if crash=="proof":os._exit(81)
        mp=core.source_manifest_path(root)
        records=core.load_yaml(mp).get("sources",[])
        matches=[r for r in records if r.get("source_id")==intent["record"]["source_id"]]
        require(not matches or matches==[intent["record"]],"source conflict")
        if not matches:
            core.atomic_write(mp,json.dumps({"sources":records+[intent["record"]]},indent=2)+"\n")
            with mp.open("rb") as f:os.fsync(f.fileno())
            syncdir(mp.parent)
        if crash=="manifest":os._exit(82)
        final.parent.mkdir(parents=True,exist_ok=True)
        if not final.exists():
            os.rename(payload,final);syncdir(final.parent);syncdir(package)
        # A crash after rename leaves no payload; recovery validates final instead.
        for n,h in intent["files"].items():require(sha((final/n).read_bytes())==h,"final pin")
        if crash=="run":os._exit(83)
        put(job/"complete",marker)
        return final
