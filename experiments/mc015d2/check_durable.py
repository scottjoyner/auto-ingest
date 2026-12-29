"""Process recovery and duplicate import controls on real Content OS API."""
from pathlib import Path
import os,sys,subprocess,json
from content_os import core
from content_os.media_command_durable import import_once
from settlement_queue import Queue,sha
src,archive,root=map(Path,sys.argv[1:4])
mode=sys.argv[4]
q=Queue(root/"queue",src)
raw=(archive/"job-30.json").read_bytes();pin=sha(raw)
assert pin=="6761443b295e2fc918fbf8fbb059a8a74f3093679b7cb43dee529750b4af61d9"
job="synthetic-30"
if mode=="setup":
    q.admit(raw,pin);f=q.claim(job);q.stage(job,f,archive/"parallel/synthetic-30-1");q.settle(job,f)
else:
    run=import_once(root/"content",root/"queue/synthetic-30-1/delivery.mp4",raw,pin,q.consume,mode)
    obj=core.load_object(run);assert obj.state=="idea_review" and not obj.human_approved
    print(run.name,flush=True)
