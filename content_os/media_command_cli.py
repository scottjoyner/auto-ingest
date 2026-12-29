"""Explicit local CLI for the MC-015D.2 synthetic handoff.
Run with the trusted pinned producer checkout on PYTHONPATH.
"""
import argparse
from pathlib import Path
from .media_command_durable import import_once
from .media_command import sha

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","master","queue","media","manifest"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--pin",required=True)
    a=parser.parse_args()
    if not a.manifest.is_file() or not 0<a.manifest.stat().st_size<=8192:
        parser.error("manifest bounds")
    raw=a.manifest.read_bytes()
    if sha(raw)!=a.pin:
        parser.error("manifest pin")
    if not (a.queue/"queue.sqlite3").is_file():
        parser.error("existing settled queue required")
    # Explicit trusted producer dependency; no network or automatic publishing.
    from settlement_queue import Queue
    q=Queue(a.queue.resolve(),a.master.resolve())
    run=import_once(a.root.resolve(),a.media.resolve(),raw,a.pin,q.consume)
    print(run)

if __name__=="__main__":
    main()
