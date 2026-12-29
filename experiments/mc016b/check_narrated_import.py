from pathlib import Path
import json,subprocess,sys,time,shutil
from content_os import core
from content_os.media_command_narrated import import_narrated
from audit_narrated import audit
src,root=map(Path,sys.argv[1:])
pin="c2993ff6dd12245bb2dcdd0f4ae7db2d5cd6314cc2726e735fdd2b4da61f1509"
start=time.monotonic()
def verify(w):
    runs=list((w/"runs/active").iterdir());assert len(runs)==1
    obj=core.load_object(runs[0]);assert obj.state=="idea_review" and not obj.human_approved
    a=obj.attribution["media_command"]
    assert a["manifest_pin"]==pin and a["publication"]=="HOLD" and a["rights"]=="UNVERIFIED"
    assert Path(a["captions_path"]).read_bytes()==(src/"captions.vtt").read_bytes()
    assert a["receipt"]["observed"]["distinct_decoded_scenes"]==3
    assert len(core.load_yaml(core.source_manifest_path(w))["sources"])==1
    try:core.scheduler_handoff(w,runs[0].name,"youtube")
    except ValueError as e:assert "requires approved run" in str(e)
    else:raise AssertionError("scheduler accepted")
    return runs[0]
def invoke(w,mode,expected=0):
    cmd=[sys.executable,"-c","import sys;from pathlib import Path;from content_os.media_command_narrated import import_narrated;from audit_narrated import audit;print(import_narrated(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],audit,sys.argv[4]))",str(w),str(src),pin,mode]
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
    assert p.returncode==expected,(p.returncode,p.stdout,p.stderr)
    return p.stdout.strip()
root.mkdir()
for boundary,rc in [("package",84),("manifest",82),("run",83)]:
    w=root/boundary;invoke(w,boundary,rc);rid=invoke(w,"none");assert invoke(w,"none")==rid
    assert str(verify(w))==rid
    print(boundary,"recovered; replay stable; caption retained; scheduler refused",flush=True)
w=root/"bad"
try:import_narrated(w,src,"0"*64,audit)
except ValueError as e:assert "manifest pin" in str(e)
else:raise AssertionError("bad pin accepted")
assert not w.exists()
bad=root/"tampered";shutil.copytree(src,bad)
(bad/"captions.vtt").write_text("WEBVTT\n\nchanged")
try:import_narrated(root/"badcaption",bad,pin,audit)
except ValueError as e:assert "pin mismatch: captions.vtt" in str(e)
else:raise AssertionError("bad caption accepted")
assert not (root/"badcaption/runs/active").exists()
print("3/3 recovery; 3/3 replay; 3/3 scheduler refusals; 2/2 input refusals; elapsed",round(time.monotonic()-start,3),flush=True)
