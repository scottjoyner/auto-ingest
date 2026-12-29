from pathlib import Path
import sys,subprocess,json,sqlite3
from content_os import core
src,arc,root=map(Path,sys.argv[1:])
root.mkdir()
script=Path(__file__).with_name("check_durable.py")
def run(p,mode,code=0):
    r=subprocess.run([sys.executable,str(script),str(src),str(arc),str(p),mode],capture_output=True,text=True,timeout=45)
    assert r.returncode==code,(r.returncode,r.stdout,r.stderr)
    return r.stdout.strip()
for boundary,code in [("proof",81),("manifest",82),("run",83)]:
    p=root/boundary;p.mkdir();run(p,"setup");run(p,boundary,code)
    active=p/"content/runs/active"
    assert (len(list(active.iterdir())) if active.exists() else 0)==(1 if boundary=="run" else 0)
    rid=run(p,"none");assert run(p,"none")==rid
    workspace=p/"content";obj=core.load_object(workspace/"runs/active"/rid)
    assert not obj.human_approved and obj.state=="idea_review"
    assert len(list(active.iterdir()))==1
    assert len(core.load_yaml(core.source_manifest_path(workspace))["sources"])==1
    assert len(list((workspace/"stores/proof").glob("mc-*.md")))==1
    try:core.scheduler_handoff(workspace,rid,"youtube")
    except ValueError as e:assert "requires approved run" in str(e)
    else:raise AssertionError("scheduler accepted")
    print(boundary,"interruption recovered; one run, one proof, one manifest row; replay stable; scheduler refused",flush=True)
print("3/3 crash boundaries; 3/3 replay checks; 3/3 scheduler refusals; 0 duplicate runs",flush=True)
