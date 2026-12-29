"""Explicit local narrated candidate import. Use pinned auditor on PYTHONPATH."""
import argparse
from pathlib import Path
from .media_command_narrated import import_narrated

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--pin",required=True)
    a=p.parse_args()
    from audit_narrated import audit
    print(import_narrated(a.root.resolve(),a.candidate.resolve(),a.pin,audit))
if __name__=="__main__":main()
