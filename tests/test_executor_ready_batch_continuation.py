"""A selected READY candidate that cannot be read must not consume the batch.

`execute_ready` selects a bounded batch once, then reads each candidate. A
candidate that cannot be read is skipped inside that invocation: it is neither
claimed nor finished, and the remaining candidates still run. No retry, no
mutation of the skipped candidate and no fresh selection are involved.

This pins the invocation-local continuation contract that the corrupt-READY
exclusion builds on, using the already-landed "not found" branch (the missing
candidate is the smallest unreadable-candidate edge on current main).
"""
from contextlib import nullcontext

import summarize_from_segments as executor


class _Driver:
    """Stand in for the Neo4j driver; no real sessions are opened."""

    def session(self):
        return nullcontext(object())


def test_unreadable_candidate_does_not_starve_rest_of_execution_batch(
    monkeypatch, capsys, tmp_path
):
    selected = []
    claimed = []
    finished = []

    def pick(session, limit):
        selected.append(limit)
        return ["missing", "good"]

    def read(session, task_id):
        if task_id == "missing":
            return None
        return {"task": {"id": task_id, "acceptance": []}}

    monkeypatch.setattr(executor, "neo_driver", _Driver)
    monkeypatch.setattr(executor, "q_pick_ready", pick)
    monkeypatch.setattr(executor, "q_get_task", read)
    monkeypatch.setattr(executor, "q_attach_run", lambda s, tid, run: claimed.append(tid))
    monkeypatch.setattr(
        executor,
        "execute_task_minimal",
        lambda task, **kw: {"steps": [], "artifacts_dir": str(tmp_path)},
    )
    monkeypatch.setattr(executor, "run_acceptance", lambda *a, **kw: [])
    monkeypatch.setattr(
        executor,
        "q_finish_run",
        lambda s, tid, run_id, success, manifest: finished.append((tid, success)),
    )

    executor.execute_ready(2)

    out = capsys.readouterr().out
    assert "missing: not found" in out
    # One bounded selection for the whole invocation; no re-selection or retry.
    assert selected == [2]
    # The unreadable candidate is left alone, and does not block the next one.
    assert claimed == ["good"]
    assert finished == [("good", True)]


def test_failed_acceptance_does_not_starve_the_rest_of_the_batch(
    monkeypatch, capsys, tmp_path
):
    """A task that fails its own acceptance is still finished, then the next runs.

    Failure is a per-task outcome, not an invocation-level stop: the batch was
    selected once and the remaining candidates must still be claimed/finished.
    """
    selected = []
    claimed = []
    finished = []

    def pick(session, limit):
        selected.append(limit)
        return ["failing", "good"]

    def read(session, task_id):
        return {"task": {"id": task_id, "acceptance": []}}

    def acceptance(task, task_id, **kwargs):
        return [{"passed": task["id"] != "failing"}]

    monkeypatch.setattr(executor, "neo_driver", _Driver)
    monkeypatch.setattr(executor, "q_pick_ready", pick)
    monkeypatch.setattr(executor, "q_get_task", read)
    monkeypatch.setattr(executor, "q_attach_run", lambda s, tid, run: claimed.append(tid))
    monkeypatch.setattr(
        executor,
        "execute_task_minimal",
        lambda task, **kw: {"steps": [], "artifacts_dir": str(tmp_path)},
    )
    monkeypatch.setattr(executor, "run_acceptance", acceptance)
    monkeypatch.setattr(
        executor,
        "q_finish_run",
        lambda s, tid, run_id, success, manifest: finished.append((tid, success)),
    )

    executor.execute_ready(2)

    out = capsys.readouterr().out
    assert "failing: FAILED" in out
    assert "good: DONE" in out
    assert selected == [2]
    assert claimed == ["failing", "good"]
    assert finished == [("failing", False), ("good", True)]
