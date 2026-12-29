# MC-015D Content OS handoff

Pinned producer: scottjoyner/video-automation commit 22be4480fbfeebb6fc4268b34acca11bf8bfaa5e, experiments/mc015c2. This opt-in adapter calls the existing Content OS import_source and save_object APIs, preserving review gates. The producer's independently verifying consume callable is injected; no automatic scheduling or publication. Only the fixed synthetic 30/60-second jobs are admitted.

Reproduce on a disposable local workspace with Python 3 and FFmpeg/ffprobe: set PYTHONPATH to this checkout and the pinned producer's experiments/mc015c2 directory, then run python3 experiments/mc015d/check_handoff.py <MC-015B physical master directory> <MC-015C.2 NAS archive> <new local workspace>. The archive contains job-30.json, job-60.json and parallel/synthetic-{30,60}-1. Use the known NAS checkpoint paths, not arbitrary private media. Tests performed against exact upstream Content OS blobs from 7032d5f8108b4a3d1168557a1949f49640b70a4c. Expected: two real imports, six refusal checks, both unapproved. Production HOLD.

Known limitations: no default CLI/daemon routing, no atomic cross-file Content OS transaction or idempotent import, no distinct media generation, no public delivery. Local cooperative filesystem only; independently trusted manifest pin and consume implementation required.
