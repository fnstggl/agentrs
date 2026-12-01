"""cam_live.runtime.carried_notes — CAM's own notes continue with its lifetime (operator decision 2026-11-30).

A lifetime continued into a new run (``cam-live run --init-from RUN --init-mode lifetime``) carries its weights,
optimizer states, calibration, retention replay and learning obligations; until now not the notebook CAM wrote in
the earlier run (its research, hypotheses, plans and lessons), so it began each run without its own written record.

At staging (``runtime.cli._stage_warm_start``, root) the notes of the source run - those it was itself carried from
its predecessors, then its own (the text as the notebook saved it, joined to the decision that wrote it, with the
run's redaction rules: ``runtime.plan_report.build_report``) - are written to ``<run>/carried_notes.jsonl``
(0644: the learner and the executor services read it):

* the internal executor adds them, once, to the new run's notebook (``internal.inspect`` what=notes returns them);
* the learner shows them as the digest block ``earlier_notes`` (``agent.proposer_carried_notes_chars``): all of them
  in full when they fit, else the newest in full and the others as an index (each note's real time - the runtime's
  clock when it was written, not any date inside the text - its run and its beginning).

Only what CAM wrote is carried; nothing is added, summarised or selected by anyone else. Weights-only starts carry
nothing (deliberate evaluation)."""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

CARRIED_NOTES = "carried_notes.jsonl"


def _rows(path: str) -> List[Dict[str, Any]]:
    try:
        with open(path) as f:
            return [json.loads(x) for x in f if x.strip()]
    except (OSError, ValueError):
        return []


def source_run_dir(path: str) -> Optional[str]:
    """The run directory a warm-start source belongs to (a run directory or a checkpoint inside one)."""
    d = os.path.abspath(path)
    for _ in range(4):
        if os.path.isfile(os.path.join(d, "state.json")) and os.path.isfile(os.path.join(d, "task.yaml")):
            return d
        d = os.path.dirname(d)
    return None


def collect_notes(src_run: str) -> List[Dict[str, Any]]:
    """The notes a continued lifetime takes from ``src_run``: those carried into it, then its own saved notes,
    oldest first."""
    out: List[Dict[str, Any]] = list(_rows(os.path.join(src_run, CARRIED_NOTES)))
    from .plan_report import build_report
    rep = build_report(src_run)
    run = os.path.basename(os.path.normpath(src_run))
    oid = (rep.get("objective") or {}).get("objective_id", "")
    for n in rep.get("notes") or []:
        if (n.get("result") or {}).get("status") != "ok" or not str(n.get("text", "")).strip():
            continue                              # a note the notebook refused or never wrote is not CAM's record
        pv = n.get("provenance") or {}
        out.append({"note_id": n.get("note_id") or f"carried-{pv.get('action_id', '')}", "ts": pv.get("time"),
                    "time_utc": pv.get("time_utc", ""), "text": n["text"], "tags": list(n.get("tags") or []),
                    "run": run, "objective_id": oid, "decision_id": pv.get("decision_id", ""), "carried": True})
    seen, uniq = set(), []
    for r in out:
        k = (r.get("run"), r.get("note_id"), r.get("text", "")[:200])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq


def write_carried(run_dir: str, notes: List[Dict[str, Any]]) -> str:
    path = os.path.join(os.path.abspath(run_dir), CARRIED_NOTES)
    tmp = path + f".tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        for r in notes:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)
    return path


def stage(src_path: str, run_dir: str) -> Dict[str, Any]:
    """Write ``<run_dir>/carried_notes.jsonl`` from the warm-start source; returns provenance counts."""
    src = source_run_dir(src_path)
    if src is None:
        return {"carried_notes": 0, "carried_notes_source": ""}
    notes = collect_notes(src)
    if notes:
        write_carried(run_dir, notes)
    return {"carried_notes": len(notes), "carried_notes_source": src}


def read(run_dir: str) -> List[Dict[str, Any]]:
    return _rows(os.path.join(os.path.abspath(run_dir), CARRIED_NOTES))


def adopt_into_notebook(notebook: str, run_dir: str) -> int:
    """Append carried notes the notebook does not hold yet (by note id); returns how many were added."""
    notes = read(run_dir)
    if not notes:
        return 0
    have = {r.get("note_id") for r in _rows(notebook)}
    new = [r for r in notes if r.get("note_id") not in have]
    if not new:
        return 0
    os.makedirs(os.path.dirname(notebook), exist_ok=True)
    created = not os.path.exists(notebook)
    with open(notebook, "a") as f:
        for r in new:
            f.write(json.dumps({"note_id": r.get("note_id"), "ts": r.get("ts"), "text": r.get("text", ""),
                                "tags": list(r.get("tags") or []), "action_id": "", "carried_from": {
                                    "run": r.get("run", ""), "objective_id": r.get("objective_id", ""),
                                    "time_utc": r.get("time_utc", ""), "decision_id": r.get("decision_id", "")}},
                               sort_keys=True) + "\n")
    if created and os.geteuid() == 0:             # the executor's service user keeps writing CAM's notes there
        st = os.stat(os.path.dirname(notebook))
        os.chown(notebook, st.st_uid, st.st_gid)
        os.chmod(notebook, 0o600)
    return len(new)


def digest_index(run_dir: str, budget: int, full_share: float = 0.55) -> str:
    """The ``earlier_notes`` digest block: CAM's newest notes in full (up to ``full_share`` of ``budget`` - its latest
    consolidated state, without re-reading), then one line per older note (real time, beginning), newest kept within
    the rest, printed oldest first."""
    notes = read(run_dir)
    if not notes or budget <= 0:
        return ""
    runs = list(dict.fromkeys(str(r.get("run", "")) for r in notes))

    def when(r: Dict[str, Any]) -> str:
        return r.get("time_utc") or (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(r["ts"]))) if r.get("ts")
                                     else "")
    # the whole notebook when it fits (live run 6, 2026-12-01: 20 short notes, 12 k characters; an index of their
    # beginnings sent CAM back to read them a page at a time, 30 of 60 decisions, until the stall review stopped it)
    every = [f"[note {i + 1}, written {when(r)}, in full]\n{str(r.get('text', '')).strip()}"
             for i, r in enumerate(notes)]
    head_all = (f"{len(notes)} notes CAM wrote in earlier runs of this lifetime ({', '.join(runs)}), every one of them "
                f"in full below (the notebook holds no other notes from those runs). Each records what CAM observed or "
                f"believed when it was written; the resources and permissions in force now are the [task] lines. Times "
                f"are when each was written:")
    if len(head_all) + sum(len(b) + 1 for b in every) <= budget:
        return "\n".join([head_all] + every)
    full: List[str] = []
    used, k = 0, len(notes)
    for r in reversed(notes):                         # the newest notes, complete
        body = str(r.get("text", "")).strip()
        blk = f"[note {k}, written {when(r)}, in full]\n{body}"
        # the newest note always (CAM's latest consolidated state) unless it alone nearly fills the budget
        if full and used + len(blk) > full_share * budget or not full and len(blk) > 0.9 * budget:
            break
        full.insert(0, blk)
        used += len(blk) + 2
        k -= 1
    head = (f"{len(notes)} notes CAM wrote in earlier runs of this lifetime ({', '.join(runs)}); the newest "
            f"{len(full)} in full below, the others as their beginnings (each in full: internal.inspect what=notes "
            f"offset=<n - 1>). Each records what CAM observed or believed when it was written; the resources and "
            f"permissions in force now are the [task] lines. Times are when each was written:")
    lines: List[str] = []
    rest = budget - used - len(head)
    for i in range(k - 1, -1, -1):
        r = notes[i]
        body = " ".join(str(r.get("text", "")).split())
        ln = f"[note {i + 1}] {when(r)}: {body[:150]}{' ...' if len(body) > 150 else ''}"
        if len(ln) + 20 > rest:
            break
        lines.insert(0, ln)
        rest -= len(ln) + 20
    return "\n".join([head] + lines + full)
