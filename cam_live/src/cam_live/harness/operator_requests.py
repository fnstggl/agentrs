"""cam_live.harness.operator_requests — CAM asks the operator for something it cannot obtain itself. MASTER-OWNED.

During its lifetime the learner may conclude that it needs a capability, permission, credential, resource, piece of
information or decision that only the operator can provide. The tool ``internal.request_operator`` (see
``harness/internal.py``) records such a request here; nothing is sent anywhere. The operator reads and answers:

    python -m cam_live.harness.operator_requests --run-dir R list [--all]
    python -m cam_live.harness.operator_requests --run-dir R grant  <request id> --note "what was provided"
    python -m cam_live.harness.operator_requests --run-dir R deny   <request id> --note "why not"
    python -m cam_live.harness.operator_requests --run-dir R answer <request id> --note "the information"

The answer comes back to the learner as an ordinary event observation at its next poll. An answer **grants nothing
by itself**: authorization is decided only by the authorization service, credentials only enter through
``cam_live.harness.credentials``. The file is append-only; every change appends a new revision of the request.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional

#: ``account``: an account the operator would create or that CAM may register only with the operator's approval;
#: ``verification``: a step only a person may take (a human-verification challenge, an e-mail or phone confirmation,
#: an identity check) -- CAM never answers those itself (hard constraint X-HUMAN-VERIFICATION)
KINDS = ("capability", "permission", "credential", "resource", "information", "decision", "account", "verification")
#: the tool through which the learner records a request (``harness/internal.py``); under the autonomy profile
#: (``agent.operator_requests = "passive"``, operator redirection 2026-11-28b section 3) it is not part of the decision
#: loop's action space
REQUEST_TOOL = "internal.request_operator"
#: the passive operator-visible report of exceptional resource limitations (CB): written once per distinct limitation,
#: read by the operator only (``... report``), never by the learner, never waited on, never counted as progress
REPORT_FILE = "operator_report.jsonl"
STATUSES = ("open", "granted", "denied", "answered", "withdrawn", "notice")
#: optional structured fields of a request (what the operator needs to provision a resource; 2026-11-30)
REQUEST_DETAILS = {"service": 300, "permissions": 1500, "essential": 0, "expected_cost": 600, "operator_setup": 2000}
FILE = "operator_requests.jsonl"


#: share of the smaller request's distinct words found in the other above which a new request is an open one reworded
SAME_REQUEST = 0.6
#: ... or whose title's distinct words (>= 4) are this share of the other title's (live run 8: "Discoverable public
#: domain for the community content funnel" re-asked, its description worded anew: full-text overlap 0.46)
SAME_TITLE = 0.8
#: an answer this recent is returned for the same request asked again; an older one lets it be asked anew
ANSWER_FRESH_S = 6 * 3600.0
#: new requests recorded per rolling hour (repeats of an open or recently answered request are not new); live run 8,
#: 2026-12-01: 31 of 162 decisions were requests, most re-asking settled questions in other words
MAX_PER_HOUR = 4
_STOP = frozenset("a an and are as at be by for from i in into is it its my of on or that the this to with without "
                  "can not no so which would will we".split())


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if len(w) > 2 and w not in _STOP}


def _overlap(a: set, b: set) -> float:
    """Shared share of the smaller set; 0 below 6 distinct words (too little text to call two requests the same)."""
    return len(a & b) / min(len(a), len(b)) if min(len(a), len(b)) >= 6 else 0.0


def _key(kind: str, title: str) -> str:
    return kind + ":" + re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


class OperatorRequests:
    """Append-only request file in ``directory``. Safe for one writer process per side (executor / operator)."""

    def __init__(self, directory: str, now: Any = time.time, max_open: int = 20, max_per_hour: int = MAX_PER_HOUR):
        self.dir, self.now, self.max_open = os.path.abspath(directory), now, max_open
        self.max_per_hour = int(max_per_hour)
        self.path = os.path.join(self.dir, FILE)
        self._lock = threading.Lock()

    # ---- storage -------------------------------------------------------------------------------------------
    def _rows(self) -> List[Dict[str, Any]]:
        try:
            with open(self.path) as f:
                return [json.loads(x) for x in f if x.strip()]
        except OSError:
            return []

    def _append(self, rec: Dict[str, Any]) -> None:
        os.makedirs(self.dir, exist_ok=True)
        created = not os.path.exists(self.path)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if created and os.geteuid() == 0:                # the operator's command (root) created it: the executor's
            st = os.stat(self.dir)                       # service user (the directory's owner) keeps writing it
            os.chown(self.path, st.st_uid, st.st_gid)
            os.chmod(self.path, 0o600)

    def all(self) -> List[Dict[str, Any]]:
        """Latest revision of every request, oldest first."""
        latest: Dict[str, Dict[str, Any]] = {}
        for r in self._rows():
            latest[r["request_id"]] = dict(latest.get(r["request_id"], {}), **r)
        return sorted(latest.values(), key=lambda r: r.get("ts", 0.0))

    def open_requests(self) -> List[Dict[str, Any]]:
        return [r for r in self.all() if r.get("status") == "open"]

    # ---- learner side --------------------------------------------------------------------------------------
    def request(self, kind: str, title: str, description: str, justification: str = "", *, blocking: bool = False,
                action_id: str = "", source: str = "learner", details: Optional[Dict[str, Any]] = None
                ) -> Dict[str, Any]:
        """Record a request. An identical open request is returned instead of being duplicated."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        with self._lock:
            existing = self.all()
            key = _key(kind, title)
            for r in existing:
                if r.get("status") == "open" and r.get("key") == key:
                    return dict(r, duplicate=True)
            # the same request reworded (live run 8, 2026-12-01: 9 of 41 decisions asked again, in other words, for
            # what was already open): an open request whose title and description share most of their words is it
            mine, mine_t = _words(title + " " + description), _words(title)
            for r in existing:
                if r.get("status") != "open":
                    continue
                theirs_t = _words(r.get("title", ""))
                same_title = min(len(mine_t), len(theirs_t)) >= 4 and \
                    len(mine_t & theirs_t) / min(len(mine_t), len(theirs_t)) >= SAME_TITLE
                if same_title or _overlap(mine, _words(r.get("title", "") + " " + r.get("description", ""))) \
                        >= SAME_REQUEST:
                    return dict(r, duplicate=True, reworded=True)
            # the same request answered earlier in this run: its answer, not a new record (live run 8 asked a third
            # time for a permission it had been told twice it held, its own calls of it returning ok)
            now = float(self.now())
            for r in reversed(existing):
                if r.get("status") not in ("answered", "granted", "denied") or not r.get("resolution_note") or \
                        now - float(r.get("resolved_at") or 0.0) > ANSWER_FRESH_S:
                    continue
                theirs_t = _words(r.get("title", ""))
                same_title = min(len(mine_t), len(theirs_t)) >= 4 and \
                    len(mine_t & theirs_t) / min(len(mine_t), len(theirs_t)) >= SAME_TITLE
                if same_title or _overlap(mine, _words(r.get("title", "") + " " + r.get("description", ""))) \
                        >= SAME_REQUEST:
                    return dict(r, duplicate=True, answered_before=True)
            if sum(1 for r in existing if r.get("status") == "open") >= self.max_open:
                raise PermissionError(f"{self.max_open} requests are already waiting for the operator")
            now = float(self.now())
            recent = sorted(float(r.get("ts", 0.0)) for r in existing
                            if str(r.get("request_id", "")).startswith("req_") and r.get("title")
                            and now - float(r.get("ts", 0.0)) < 3600.0)
            if self.max_per_hour > 0 and len(recent) >= self.max_per_hour:
                retry = 3600.0 - (now - recent[-self.max_per_hour])
                raise PermissionError(f"{len(recent)} new requests were recorded in the last hour (at most "
                                      f"{self.max_per_hour} per hour); the operator has them. This one was not "
                                      f"recorded; a new request can be recorded in {retry / 60.0:.0f} min.")
            rec = {"request_id": "req_" + os.urandom(6).hex(), "ts": float(self.now()), "status": "open", "kind": kind,
                   "key": key, "title": title[:200], "description": description[:4000],
                   "justification": justification[:4000], "blocking": bool(blocking), "action_id": action_id,
                   "source": source, "delivered": False}
            for k, n in REQUEST_DETAILS.items():
                v = (details or {}).get(k)
                if v is None:
                    continue
                rec[k] = bool(v) if n == 0 else str(v)[:n]
            self._append(rec)
            return rec

    def undelivered_answers(self) -> List[Dict[str, Any]]:
        """Resolved requests whose answer the learner has not seen yet; marks them delivered."""
        with self._lock:
            out = [r for r in self.all() if r.get("status") in ("granted", "denied", "answered", "notice")
                   and not r.get("delivered")]
            for r in out:
                self._append({"request_id": r["request_id"], "delivered": True, "delivered_at": float(self.now())})
            return out

    # ---- operator side -------------------------------------------------------------------------------------
    def notify(self, text: str, by: str = "operator") -> Dict[str, Any]:
        """An operator notice CAM did not ask for (environmental information: a repaired interface, a provisioned
        resource, a changed limit). Delivered once as an ``operator.notice`` observation; grants nothing."""
        text = str(text or "").strip()
        if not text:
            raise ValueError("a notice needs text")
        with self._lock:
            now = float(self.now())
            rec = {"request_id": "ntc_" + os.urandom(6).hex(), "ts": now, "status": "notice", "kind": "information",
                   "key": "", "title": "operator notice", "description": "", "resolution_note": text[:6000],
                   "resolved_at": now, "resolved_by": by, "source": "operator", "delivered": False}
            self._append(rec)
            return rec

    def resolve(self, request_id: str, status: str, note: str = "", by: str = "operator") -> Dict[str, Any]:
        if status not in ("granted", "denied", "answered", "withdrawn"):
            raise ValueError("status must be granted, denied, answered or withdrawn")
        with self._lock:
            cur = {r["request_id"]: r for r in self.all()}.get(request_id)
            if cur is None:
                raise KeyError(f"no request {request_id}")
            if cur.get("status") != "open":
                raise ValueError(f"request {request_id} is already {cur.get('status')}")
            upd = {"request_id": request_id, "status": status, "resolution_note": note[:4000], "resolved_by": by,
                   "resolved_at": float(self.now()), "delivered": False}
            self._append(upd)
            return dict(cur, **upd)


#: volatile parts of a text: ISO times, hex ids of >= 8 characters with a digit (also inside identifiers such as
#: ``note_3fa2...``), numbers of >= 5 digits, decimals with >= 3 places
_VOLATILE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?Z?|(?=[0-9a-f]*\d)[0-9a-f]{8,}|\d{5,}|\d+\.\d{3,}")


def limitation_key(operation: str, failure_class: str, detail: str) -> str:
    """Identity of a limitation: the operation, the failure class and the detail with volatile parts (times, ids,
    long numbers, retry-after seconds) removed, lower-cased and whitespace-collapsed."""
    d = _VOLATILE.sub("#", str(detail or "").lower())
    d = re.sub(r"\bin \d+ s\b", "in # s", d)
    return f"{operation}|{failure_class}|{' '.join(d.split())[:300]}"


class PassiveReport:
    """Append-only, operator-visible record of exceptional resource limitations the learner met (operator
    redirection 2026-11-28b section 3: "Exceptional resource limitations may be recorded in a passive operator-visible
    report, without making operator interaction a normal dependency"). One entry per distinct limitation
    (:func:`limitation_key`); a repeated limitation only increments its count (a revision row ``{"key", "count",
    "last_seen"}``). Nothing is sent anywhere, nothing waits on it, nothing reads it back into the learner, and it is
    never progress. ``python -m cam_live.harness.operator_requests --run-dir R report`` lists it."""

    def __init__(self, directory: str, now: Any = time.time):
        self.dir, self.now = os.path.abspath(directory), now
        self.path = os.path.join(self.dir, REPORT_FILE)
        self._lock = threading.Lock()
        self._counts: Optional[Dict[str, int]] = None

    def rows(self) -> List[Dict[str, Any]]:
        """Latest state of every entry, oldest first."""
        latest: Dict[str, Dict[str, Any]] = {}
        try:
            with open(self.path) as f:
                for x in f:
                    if x.strip():
                        r = json.loads(x)
                        latest[r["key"]] = dict(latest.get(r["key"], {}), **r)
        except (OSError, ValueError):
            pass
        return sorted(latest.values(), key=lambda r: r.get("first_seen", 0.0))

    def add(self, operation: str, failure_class: str, detail: str, *, status: str = "", action_id: str = "",
            objective_id: str = "") -> Dict[str, Any]:
        """Record one occurrence; returns the entry with ``new`` (True only for a first occurrence)."""
        key = limitation_key(operation, failure_class, detail)
        with self._lock:
            if self._counts is None:
                self._counts = {r["key"]: int(r.get("count", 1)) for r in self.rows()}
            n = self._counts.get(key, 0) + 1
            self._counts[key] = n
            t = float(self.now())
            rec: Dict[str, Any] = ({"key": key, "operation": operation, "failure_class": failure_class,
                                    "detail": str(detail or "")[:600], "status": status, "first_seen": t,
                                    "last_seen": t, "count": 1, "action_id": action_id, "objective_id": objective_id}
                                   if n == 1 else {"key": key, "count": n, "last_seen": t})
            try:
                os.makedirs(self.dir, exist_ok=True)
                with open(self.path, "a") as f:
                    f.write(json.dumps(rec, sort_keys=True) + "\n")
            except OSError as e:                     # a report is an aid: its failure never stops the learner
                return {"key": key, "new": n == 1, "error": f"{type(e).__name__}: {e}"}
            return dict(rec, new=n == 1)


def find_file(run_dir: str) -> str:
    """The request file of a run: the executor's state directory in separated mode, else the run directory."""
    R = os.path.abspath(run_dir)
    for d in (os.path.join(R, "exec"), R, os.path.join(R, "workspace")):
        if os.path.exists(os.path.join(d, FILE)):
            return d
    return os.path.join(R, "exec") if os.path.isdir(os.path.join(R, "exec")) else R


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="cam_live.harness.operator_requests")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("command", choices=["list", "grant", "deny", "answer", "report", "notify"])
    ap.add_argument("request_id", nargs="?", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    if a.command == "report":                      # the passive report (CB): what CAM could not do, once each
        print(json.dumps(PassiveReport(os.path.abspath(a.run_dir)).rows(), indent=1, sort_keys=True))
        return 0
    reqs = OperatorRequests(find_file(a.run_dir))
    if a.command == "list":
        rows = reqs.all() if a.all else reqs.open_requests()
        print(json.dumps(rows, indent=1, sort_keys=True))
        return 0
    if a.command == "notify":                      # information CAM did not ask for, delivered as an observation
        try:
            out = reqs.notify(a.note)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 2
        print(json.dumps(out, indent=1, sort_keys=True))
        return 0
    if not a.request_id:
        ap.error("a request id is required")
    try:
        out = reqs.resolve(a.request_id, {"grant": "granted", "deny": "denied", "answer": "answered"}[a.command], a.note)
    except (KeyError, ValueError) as e:
        print(str(e), file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
