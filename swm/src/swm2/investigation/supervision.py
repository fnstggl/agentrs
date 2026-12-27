"""Contact with the external supervisor: fetch its branch, compare reviews with our answers, stop a long run while something is unanswered.

Reviews are data. Nothing in them is executed, and this module cannot record that a finding was resolved: ``answer`` writes our own statement
(OPEN, IN_PROGRESS, ADDRESSED, DISPUTED, BLOCKED); whether it holds is for a later review to say.
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys

ROOT = os.environ.get("AGENTRS_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))      # set for frozen copies of the code, which are no repositories
STATUS = os.path.join(ROOT, "coordination", "CPU_STATUS.json")            # this worker's file; the A40 worker writes AGENTRS_STATUS.json (coordination/WORK_SPLIT.md)
REF, REMOTE = "refs/remotes/origin/codex/agentrs-supervisor", "refs/heads/codex/agentrs-supervisor"
STATES = ("OPEN", "IN_PROGRESS", "ADDRESSED", "DISPUTED", "BLOCKED")
FIELDS = ("schema", "base_sha", "worker_branch", "run_id", "updated_utc", "phase", "last_review_id", "last_review_blob", "evaluated_code_sha", "config_path", "evidence_paths", "acknowledged", "compute", "blocker", "next_test")


def git(*a, root=ROOT, ok=False, timeout=60):
    r = subprocess.run(["git", "-C", root, *a], capture_output=True, text=True, timeout=timeout)
    if r.returncode and not ok:
        raise RuntimeError(r.stderr.strip()[:300])
    return r.stdout if r.returncode == 0 else None


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def reviews(root=ROOT, ref=REF):
    """All reviews on the fetched branch, in order: [{id, blob, items}]."""
    out = []
    for l in (git("ls-tree", "-r", ref, "--", "supervision/REVIEWS", root=root, ok=True) or "").splitlines():
        meta, path = l.split("\t")
        blob = meta.split()[2]
        d = json.loads(git("cat-file", "blob", blob, root=root))
        out.append({"id": d["id"], "blob": blob, "items": [f["item"] for f in d.get("findings", [])], "severity": {f["item"]: f.get("severity") for f in d.get("findings", [])}, "verdict": d.get("verdict")})
    return sorted(out, key=lambda r: r["id"])


def resolved(root=ROOT, ref=REF):
    """Findings a later review closed itself: listed under ``resolved`` / ``closed`` there. Nothing we write can add to this set."""
    out = set()
    for l in (git("ls-tree", "-r", ref, "--", "supervision/REVIEWS", root=root, ok=True) or "").splitlines():
        d = json.loads(git("cat-file", "blob", l.split("\t")[0].split()[2], root=root))
        for k in ("resolved", "closed", "resolutions"):
            for x in d.get(k) or []:
                x = x if isinstance(x, str) else f"{x.get('review_id', x.get('id', ''))}/{x.get('item', '')}"
                out.add(x)
    return out


def check(root=ROOT, ref=REF, status=STATUS, fetch=True):
    """{online, unseen, unanswered, blockers, proposed, stale}. ``online`` False = the list may be old and must not be called a fresh review.

    ``blockers`` keeps every blocking finding until an independent review closes it. ``proposed`` = those we call ADDRESSED with evidence that is unchanged
    since; they are still blockers for claims."""
    online = False
    if fetch:
        try:
            online = git("fetch", "-q", "origin", f"{REMOTE}:{ref}", root=root, ok=True) is not None
        except subprocess.TimeoutExpired:
            pass
    s = json.load(open(status)) if os.path.exists(status) else {"acknowledged": [], "last_review_id": None}
    ack = {(a["review_id"], a["item"]): a for a in s["acknowledged"]}
    R, done = reviews(root, ref), resolved(root, ref)
    last = s.get("last_review_id") or ""
    stale = []
    for a in s["acknowledged"]:                                                               # evidence that was changed after it was cited
        if a.get("evidence_path") and a.get("evidence_sha"):
            p = os.path.join(root, a["evidence_path"])
            h = git("hash-object", p, root=root, ok=True) if os.path.exists(p) else None
            if h is None or not h.startswith(a["evidence_sha"]):
                stale.append(f"{a['review_id']}/{a['item']}")
    return {"online": online, "unseen": [r["id"] for r in R if r["id"] > last], "unanswered": [f"{r['id']}/{i}" for r in R for i in r["items"] if (r["id"], i) not in ack],
            "blockers": [f"{r['id']}/{i}: {r['severity'][i]}" for r in R for i in r["items"] if "BLOCK" in (r["severity"][i] or "") and f"{r['id']}/{i}" not in done],
            "proposed": [f"{r['id']}/{i}" for r in R for i in r["items"] if ack.get((r["id"], i), {}).get("state") == "ADDRESSED" and f"{r['id']}/{i}" not in stale], "stale": stale}


def gate(claim_only=True, **kw):
    """Called before a long run and a release. Unread or unanswered findings stop it; open blockers are reported, they forbid claims and not work."""
    c = check(**kw)
    print("supervisor:", "ONLINE" if c["online"] else "OFFLINE, the list below may be old", json.dumps({k: (len(v) if k == "blockers" else v) for k, v in c.items() if k != "online"}), flush=True)
    if c["unseen"] or c["unanswered"]:
        raise SystemExit("read the new reviews and record an answer to every finding first")
    return c


def breathe(wait=120, least=1200, clock=[0.0]):
    """For long jobs, called between parts of the work (R000004/F13): at most every ``least`` seconds the reviews are fetched; an unread one stops the job here until it is answered."""
    import time
    if time.time() - clock[0] < least:
        return
    while True:
        try:
            gate()
            break
        except SystemExit as e:
            print("waiting inside the job:", e, flush=True)
            time.sleep(wait)
    clock[0] = time.time()


def update(**fields):
    """Rewrite the status file. Unknown fields are refused so that the format stays the agreed one."""
    s = json.load(open(STATUS)) if os.path.exists(STATUS) else dict.fromkeys(FIELDS)
    if set(fields) - set(FIELDS):
        raise ValueError(f"not in the agreed format: {set(fields) - set(FIELDS)}")
    s.update(fields, schema="agentrs-rsi-v2/1", updated_utc=now())
    s["acknowledged"] = s.get("acknowledged") or []
    R = reviews()
    if R:
        s["last_review_id"], s["last_review_blob"] = R[-1]["id"], R[-1]["blob"]
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    json.dump(s, open(STATUS, "w"), indent=1)
    return s


def answer(review, item, state, reason, evidence=None):
    if state not in STATES:
        raise ValueError(state)
    s = json.load(open(STATUS)) if os.path.exists(STATUS) else {}
    A = [a for a in s.get("acknowledged") or [] if (a["review_id"], a["item"]) != (review, item)]
    old = [a for a in s.get("acknowledged") or [] if (a["review_id"], a["item"]) == (review, item)]
    sha = git("hash-object", os.path.join(ROOT, evidence)).strip()[:12] if evidence else None
    A.append({"review_id": review, "item": item, "state": state, "reason": reason, "evidence_path": evidence, "evidence_sha": sha, "earlier": (old[0].get("earlier", []) + [{"state": old[0]["state"], "reason": old[0]["reason"]}]) if old else []})
    return update(acknowledged=sorted(A, key=lambda a: (a["review_id"], a["item"])))


if __name__ == "__main__":
    c = check()
    print(json.dumps(c, indent=1))
    sys.exit(1 if c["unseen"] or c["unanswered"] else 0)
