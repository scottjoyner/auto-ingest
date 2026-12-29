from pathlib import Path
import json,sys
from content_os import core
from content_os.media_command import attach
from settlement_queue import Queue,sha

src,archive,root=map(Path,sys.argv[1:])
root.mkdir()
q=Queue(root/"queue",src)
workspace=root/"content"
core.init(workspace)
def reject(fn,reason):
    try:fn()
    except ValueError as e:
        assert reason in str(e),(reason,str(e));print("REJECTED",str(e),flush=True)
    else:raise AssertionError("unexpected acceptance")
for d in (30,60):
    raw=(archive/f"job-{d}.json").read_bytes()
    pin=sha(raw);job=f"synthetic-{d}"
    # Pins are separately fixed by MC-015C.2 evidence.
    assert pin=={30:"6761443b295e2fc918fbf8fbb059a8a74f3093679b7cb43dee529750b4af61d9",60:"dbab1898a67931ff3c96a04a7075961f0b392a578bfeced1cab8d397fcec3c61"}[d]
    q.admit(raw,pin);f=q.claim(job)
    stage=q.stage(job,f,archive/"parallel"/f"{job}-1")
    reject(lambda:attach(workspace,stage/"delivery.mp4",raw,pin,q.consume),"not settled")
    q.settle(job,f)
    reject(lambda:attach(workspace,stage/"delivery.mp4",raw,"0"*64,q.consume),"manifest pin")
    run=attach(workspace,stage/"delivery.mp4",raw,pin,q.consume)
    obj=core.load_object(run)
    assert obj.state=="idea_review" and obj.human_approved is False
    assert obj.attribution["sha256"]==json.loads(raw)["pins"]["delivery.mp4"]
    assert obj.attribution["media_command"]["manifest_pin"]==pin
    reject(lambda:core.scheduler_handoff(workspace,run.name,"youtube"),"requires approved run")
    print(json.dumps({"job":job,"run":run.name,"state":obj.state,"approved":obj.human_approved,"media_sha256":obj.attribution["sha256"]}),flush=True)
manifest=json.loads(core.source_manifest_path(workspace).read_text())
assert len(manifest["sources"])==2
assert len(list((workspace/"runs/active").iterdir()))==2
print("2/2 real Content OS imports; 6/6 refusal controls; source manifest 2/2; publication HOLD",flush=True)
