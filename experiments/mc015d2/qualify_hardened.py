from pathlib import Path
import sys,subprocess,json,time
from content_os import core
src,arc,root=map(Path,sys.argv[1:])
root.mkdir()
script=Path(__file__).with_name("check_durable.py")
def args(p,mode):return [sys.executable,str(script),str(src),str(arc),str(p),mode]
def run(p,mode,code=0,reason=None):
    r=subprocess.run(args(p,mode),capture_output=True,text=True,timeout=45)
    assert r.returncode==code,(r.returncode,r.stdout,r.stderr)
    if reason:assert reason in r.stderr,(reason,r.stderr)
    return r.stdout.strip()
def init(name):
    p=root/name;p.mkdir();run(p,"setup");return p
def census(p,rid):
    w=p/"content";active=w/"runs/active"
    assert len(list(active.iterdir()))==1
    assert len(core.load_yaml(core.source_manifest_path(w))["sources"])==1
    assert len(list((w/"stores/proof").glob("mc-*.md")))==1
    obj=core.load_object(active/rid);assert obj.state=="idea_review" and not obj.human_approved
    return w
start=time.monotonic()
for boundary,code in [("early",80),("package",84),("proof",81),("manifest",82),("run",83)]:
    p=init(boundary);run(p,boundary,code)
    active=p/"content/runs/active"
    assert (len(list(active.iterdir())) if active.exists() else 0)==(1 if boundary=="run" else 0)
    rid=run(p,"none");assert run(p,"none")==rid;census(p,rid)
    print(boundary,"recovered; replay stable",flush=True)
p=init("concurrent")
workers=[subprocess.Popen(args(p,"none"),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for _ in range(2)]
results=[]
for w in workers:
    out,err=w.communicate(timeout=45);assert w.returncode==0,(out,err);results.append(out.strip())
assert len(set(results))==1
w=census(p,results[0]);print("2 concurrent same-job processes -> one canonical record",flush=True)
job=next(d for d in (w/"integrations/media-command").iterdir() if d.is_dir())
(job/"complete").write_text("{}")
run(p,"none",1,"completion pin");print("corrupt completion rejected",flush=True)
p=init("conflict");run(p,"package",84)
w=p/"content";j=next(d for d in (w/"integrations/media-command").iterdir() if d.is_dir())
intent=json.loads((j/"package/intent.json").read_text())
proof=w/intent["record"]["proof_path"];proof.parent.mkdir(parents=True,exist_ok=True);proof.write_text("conflicting proof")
run(p,"none",1,"existing evidence mismatch");assert proof.read_text()=="conflicting proof"
print("conflicting proof refused and preserved",flush=True)
p=init("corrupt");run(p,"package",84)
j=next(d for d in (p/"content/integrations/media-command").iterdir() if d.is_dir())
(j/"package/prepared/idea.md").write_text("tampered")
run(p,"none",1,"prepared pin");print("corrupted prepared projection rejected",flush=True)
print("5/5 crash recoveries; 5/5 replays; concurrent convergence PASS; 3/3 conflict controls; elapsed",round(time.monotonic()-start,3),"s",flush=True)
