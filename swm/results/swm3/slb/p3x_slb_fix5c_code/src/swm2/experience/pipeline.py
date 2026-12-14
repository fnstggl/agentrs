"""The experience pipeline: raw episode record -> durable jobs -> structured experiences in the knowledge repository.

    xp = ExperiencePipeline(root, repo, known=..., learner_llm=...)
    xp.recover()                     # at load: verify done jobs, deal with records of killed tasks, drain
    xp.record(raw)                   # before L0/L2/L3: raw record + jobs, atomically, idempotently
    xp.drain(kinds=("extract",))     # after L0: deterministic extraction (no LLM)
    xp.drain(kinds=("enrich",))      # after L2: optional LLM enrichment, own budget, validated

Order of durable writes for one episode (a kill between any two is completed by ``recover`` + ``drain``)::

    raw record -> job files -> [repository commit per experience -> association file] -> outcome file -> job done

Every step is idempotent: the raw record and job ids are functions of the episode id; an experience entry's id is a
function of its pattern signature, and adding a source episode that the entry already lists changes nothing. A job
is ``done`` only after its repository commit and outcome file exist; ``recover`` re-checks that for every done job
(``SWMv2`` moves the repository back to the checkpoint when a task was killed) and re-opens the job otherwise.

Records of killed tasks. ``SWMv2`` re-runs a task that was killed before its checkpoint under the same episode id
(criterion I: the restarted system equals the checkpoint byte for byte). A raw record whose episode the checkpoint
does not know is therefore, by default, *parked* under ``orphans/`` (kept on disk, not learned from; the re-run
writes a fresh record under the same id). With ``recover_orphans=True`` it is *adopted* instead: re-keyed to
``<episode>-k<hash>``, given its own ``episode`` entry (author ``learner/L0``) and learned from, so the trajectory
of the killed run is not lost even if the task is never run again.

Hygiene: entries are kind ``example`` and are written only when ``gate`` passes -- the checks the learner write
tools apply (``knowledge/hygiene.py``): no identifiers in anything that can be served (brief, goal, body, rendered
steps, payload strings), the outcome gate (only full-score episodes, or a full-score / lower-score contrast on the
same scope), no scope widening, the promotion check before ``confirmed`` -- plus the independent re-scan of the
payload against the raw records of its source episodes (``leaks.scan``), which judges structural constants by
its own evidence recomputed from the raw records (``evidence()``), not by the extractor's index (``attest()``). A negative experience from a failed
episode passes the outcome gate only together with a full-score episode whose own trace shows the same error->fix
signature; until one exists it is kept under ``held/`` and retried on every drain (in whatever order the episodes
arrive). A positive experience that fails the gate fails its job (retryable); a negative one that fails the
hygiene checks is refused (outcome ``refused``).

Dedup and entry status. An episode is deduplicated only into a *served* experience (status ``hypothesis`` or
``confirmed``) with the same signature: it becomes a supporting source, and the pitfalls its own trace shows are
added to the experience (each source lists the pitfall signatures of its own trace). When the experience of a
signature was retired or contradicted by someone else, the next matching episode creates a fresh experience
``x-exp-<signature>-r<n>`` (the old entry stays as history with its sources); an association that points at an
experience retired later is re-homed the same way on the next drain.

Retraction. What an episode contributed is taken back when its record is delivered again with different content,
when the structural constants the store attests change what its extraction yields (``Attest``; checked after every
extract drain), and on ``reextract`` (an older extraction version): the episode leaves the source lists; an
experience that loses its origin (or a negative that loses its contrast) becomes a retired tombstone (payload type
``swm3.experience_tombstone/1``, no content, not an experience any more) and the extract jobs of its other source
episodes are re-opened, so they re-create it from their own records. A tombstone is revived in place when its
signature is extracted again.

Queue robustness. ``drain`` first heals the queue: malformed job files go to ``quarantine/`` (reported by
``status`` and the audit), copies are removed, and a raw record without an extract job gets one (a torn job file
is recovered without a restart). A job file is only ever written after its episode's raw record, so a job whose
episode has no raw record is quarantined (``job_without_raw_record``), and so is any job that already names an
episode when its record is delivered for the first time (``job_predates_raw_record``): a file planted for a
predictable future episode id never becomes that episode's job. ``recover`` also removes orphan temp files. An extraction-version bump never
re-runs episodes by itself (a job of any version satisfies the queue); ``reextract`` does that explicitly.
"""
from __future__ import annotations

import copy
import os
import re
import signal
from pathlib import Path
from typing import Any, Callable

from swm2.knowledge.hygiene import (EpisodeIndex, identifier_reason, identifier_tokens, is_episode_scoped,
                                    outcome_gate, policy_of, promotion_check, support_episodes, widening_check)
from swm2.knowledge.schema import Entry, Scope, norm_path, union

from . import decision as _decision
from . import enrich as _enrich
from . import leaks as _leaks
from .extract import PAYLOAD_TYPE, SKIP_FAILED_NO_ERRORS, VERSION, Attest, extract, reusable_part
from .serving import SERVED_STATUSES, all_experiences, body_of, brief_of, is_experience, render
from .store import (RAW_FORMAT, ExperienceFiles, atomic_write_json, content_hash, job_id, read_json, record_id_of,
                    remove, safe_name)

AUTHOR = "learner/XP"
HIDDEN_CONTEXT = {"experience": "hidden"}  # situation of every ordinary retrieval: experiences are not served there
POINTS = ("raw_written", "job_enqueued", "extracted", "entry_committed", "association_written", "outcome_written",
          "job_done")
DEDUP_REASON = "same_pattern_signature"
TOMBSTONE_TYPE = "swm3.experience_tombstone/1"
_SLOT_NAME = re.compile(r"<([a-z]+)_\d+>")


class Deferred(Exception):
    """The job cannot run yet (no learner LLM, budget spent, input not ready): it stays pending, no attempt counted."""


class Fatal(Exception):
    """The job can never succeed (its raw record is gone): failed, not retryable."""


class GateRefusal(Exception):
    def __init__(self, reasons: list[str]) -> None:
        self.reasons = reasons
        super().__init__("; ".join(reasons))

    @property
    def hygiene(self) -> bool:
        return any(r.startswith(("ids:", "leak:")) for r in self.reasons)


def _anonymous(x: Any) -> Any:
    """A parameterized value with its slot numbers dropped (``<id_3>`` -> ``<id>``): for pitfalls taken over from
    another episode, whose slot numbering is not the experience's."""
    if isinstance(x, dict):
        return {_anonymous(k): _anonymous(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_anonymous(v) for v in x]
    return _SLOT_NAME.sub(r"<\1>", x) if isinstance(x, str) else x


def experience_id(signature: str) -> str:
    return f"x-exp-{signature[:16]}"


def experience_scope(scope: str) -> str:
    """Experiences live one level below the task scope, so L3's per-scope briefings of facts and rules do not list
    them and the scope's own entries are not displaced."""
    s = norm_path(scope)
    return f"{s}/experience" if s else "experience"


def stable_content(raw: dict[str, Any]) -> str:
    """Hash of what the episode was (not when it ran): duplicate deliveries of one episode compare equal."""
    tr = [{k: t.get(k) for k in ("step", "action", "args", "ok", "observation")} for t in raw.get("transitions") or []]
    fb = raw.get("feedback") or {}
    return content_hash([raw.get("episode_id"), raw.get("ref"), raw.get("instruction"), tr, fb.get("score"),
                         fb.get("success")] + ([False] if raw.get("learn") is False else []))


def build_raw(*, episode_id: str, env: str, ref: str, t: Any, scope: str, instruction: str,
              transitions: list[dict[str, Any]], feedback: dict[str, Any], final: str = "", stopped: str = "",
              usage: Any = None, provenance: dict[str, Any] | None = None, keyer: Callable[..., Any] | None = None,
              is_read: Callable[[str], bool] | None = None, ids: dict[int, str] | None = None,
              learn: bool = True) -> dict[str, Any]:
    """The raw episode record (``swm3.episode_raw/1``). ``transitions``: ``Transition.as_dict()`` items; each gets
    its evidence id, world-model action key, parsed arguments and read/write flag. ``learn=False`` marks a frozen
    (probe) run: the record is kept, no experience is extracted from it (skip reason ``frozen``)."""
    from swm2.wm.features import is_read_action  # noqa: PLC0415
    out = []
    for n, tr in enumerate(transitions):
        step = int(tr.get("step", n))
        key, kargs = (keyer(tr.get("action"), dict(tr.get("args") or {})) if keyer is not None
                      else (tr.get("key") or tr.get("action"), tr.get("kargs") or tr.get("args") or {}))
        out.append({"id": (ids or {}).get(step) or f"{episode_id}:{step}", "step": step, "action": tr.get("action"),
                    "args": tr.get("args") or {}, "key": key, "kargs": kargs,
                    "read": bool((is_read or is_read_action)(str(key))), "ok": bool(tr.get("ok")),
                    "observation": str(tr.get("observation") or ""), "source": tr.get("source"),
                    "turn": tr.get("turn"), "t": tr.get("t")})
    fb = dict(feedback or {})
    fb.setdefault("id", f"{episode_id}:feedback")
    raw = {"format": RAW_FORMAT, "episode_id": episode_id, "episode": record_id_of(episode_id), "env": env,
           "ref": ref, "t": t, "scope": scope, "instruction": instruction, "transitions": out,
           "errors": [{"id": x["id"], "step": x["step"], "key": x["key"], "observation": x["observation"][:500]}
                      for x in out if not x["ok"]],
           "final": final, "stopped": stopped, "feedback": fb, "usage": usage, "provenance": provenance or {}}
    raw["learn"] = bool(learn)  # always recorded (XP2-F1); the content hash only changes for a frozen run
    raw["content_sha"] = stable_content(raw)
    return raw


def trace_learn(trace: dict[str, Any]) -> bool | None:
    """The ``learn`` flag a saved trace recorded (``SWMv2.run_task`` writes it); None for a trace that has none
    (written before the flag existed): whether that run was a frozen probe is then not known from the trace."""
    v = trace.get("learn")
    return v if isinstance(v, bool) else None


def raw_from_trace(trace: dict[str, Any], *, source: str = "backfill", learn: bool | None = None) -> dict[str, Any]:
    """Raw record of a saved episode trace (``<root>/episodes/epNNNN.json``). The trace's own ``learn`` flag
    decides whether the record is a frozen probe run; ``learn`` is used only for a trace without the flag (None:
    ``ValueError`` -- the caller has to say what it assumes, see ``backfill``)."""
    own = trace_learn(trace)
    if own is None and learn is None:
        raise ValueError("the trace has no learn flag and none was given")
    learn = own if own is not None else bool(learn)
    ev = str(trace.get("evidence_id") or trace.get("episode"))
    env = ev.split(":")[0] if ":" in ev else ""
    steps = {int(s["step"]): s for s in (trace.get("wm") or {}).get("steps", []) if "step" in s}
    keyer = is_read = None
    if env == "automationbench":
        from swm2.envs.ab import ab_action_key, ab_is_read  # noqa: PLC0415
        keyer, is_read = ab_action_key, ab_is_read
    trs = []
    for n, tr in enumerate(trace.get("transitions") or []):
        d = dict(tr)
        s = steps.get(int(tr.get("step", n)))
        if keyer is None and s is not None:
            d["key"], d["kargs"] = s.get("key"), s.get("args")
        trs.append(d)
    ids = {k: str(s["id"]) for k, s in steps.items() if s.get("id")}
    fb = dict(trace.get("feedback") or {})
    return build_raw(episode_id=ev, env=env, ref=str(trace.get("ref") or ""), t=trace.get("t"),
                     scope=str(trace.get("scope") or ""), instruction=str(trace.get("instruction") or ""),
                     transitions=trs, feedback=fb, final=str(trace.get("final") or ""),
                     stopped=str(trace.get("stopped") or ""), usage=(trace.get("usage_delta") or {}).get("executor"),
                     provenance={"source": source, "trace": f"episodes/{trace.get('episode')}.json"},
                     keyer=keyer, is_read=is_read, ids=ids, learn=learn)


class ExperiencePipeline:
    def __init__(self, root: str | Path, repo: Any, *, known: Callable[[str], bool] | None = None,
                 learner_llm: Any = None, journal: Callable[..., None] | None = None, recover_orphans: bool = False,
                 enrich: bool = False, enrich_max_tokens: int = 700, enrich_calls_per_drain: int = 2,
                 enrich_max_attempts: int = 3, max_attempts: int = 5,
                 fault: Callable[[str], None] | None = None) -> None:
        self.files = ExperienceFiles(root)
        self.files.ensure()
        self.repo = repo
        self._known = known
        self.learner_llm = learner_llm
        self.journal = journal or (lambda kind, **data: None)
        self.recover_orphans = recover_orphans
        self.enrich = enrich
        self.enrich_max_tokens = enrich_max_tokens
        self.enrich_calls_per_drain = enrich_calls_per_drain
        self.enrich_max_attempts = enrich_max_attempts
        self.max_attempts = max_attempts
        self.fault = fault
        self._steps: dict[str, int] = {}
        self._attest: Attest | None = None
        self._evidence: dict[str, tuple[str, Any]] = {}  # episode -> (content hash, its leaks.Evidence)

    # ------------------------------------------------------------------ fault injection (tests)
    def _point(self, name: str) -> None:
        if os.environ.get("SWM_XP_KILL_AT") == name:
            os.kill(os.getpid(), signal.SIGKILL)
        if self.fault is not None:
            self.fault(name)

    # ------------------------------------------------------------------ evidence
    def known(self, episode_id: str) -> bool:
        if self._known is not None:
            return bool(self._known(episode_id))
        st = read_json(self.files.root / "ckpt" / "state.json") or {}
        return episode_id in set(st.get("episode_ids") or [])

    def resolves(self, eid: str) -> bool:
        """Does ``eid`` name an adopted episode record, its feedback, or one of its transitions? (Evidence of
        ordinary episodes resolves through the system; adopted records exist only here.)"""
        parts = str(eid).split(":")
        if len(parts) < 2:
            return False
        ev = ":".join(parts[:2])
        if ev not in self._steps:
            raw = self.files.raw(ev)
            self._steps[ev] = len(raw.get("transitions") or []) if raw is not None and raw.get("adopted") else -1
        n = self._steps[ev]
        if n < 0:
            return False
        if len(parts) == 2:
            return True
        return len(parts) == 3 and (parts[2] == "feedback" or (parts[2].isdigit() and int(parts[2]) < n))

    # ------------------------------------------------------------------ record
    def record(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Persist the raw record and enqueue its jobs. A second delivery of the same episode is a no-op; a
        delivery with different content replaces the first one (what it contributed is retracted)."""
        ev = raw["episode_id"]
        cur = self.files.raw(ev)
        duplicate = cur is not None and cur.get("content_sha") == raw.get("content_sha")
        if cur is not None and not duplicate:  # an earlier (killed, or superseded) attempt under the same episode id
            for other in self._retract([ev], "redelivered_with_different_content"):
                self._reopen(other)
            self._displace(cur)
        if cur is None:  # a job file never precedes its raw record: one that does was not written by this pipeline
            for name in self.files.quarantine_jobs_of(ev, "job_predates_raw_record"):
                self.journal("experience_queue_healed", file=name, problem="job_predates_raw_record")
        if not duplicate:
            atomic_write_json(self.files.raw_path(ev), raw)
        self._point("raw_written")
        created = self._enqueue(raw, fresh=cur is None)
        self._point("job_enqueued")
        return {"episode": ev, "duplicate": duplicate, "jobs_created": created}

    def _enqueue(self, raw: dict[str, Any], fresh: bool = False) -> list[str]:
        """Create the episode's jobs unless they exist. A job of another extraction version counts (a version
        bump alone re-runs nothing; ``reextract`` does)."""
        order = f"{int(raw.get('t') or 0):010d}-{raw.get('episode')}"
        ev = raw["episode_id"]
        kinds = ("extract",) + (("enrich",) if self.enrich else ())
        missing = [k for k in kinds if self.files.job(job_id(ev, k, VERSION)) is None]
        if missing and not fresh:
            have = {j["kind"] for j in self.files.jobs() if j["episode_id"] == ev}
            missing = [k for k in missing if k not in have]
        out = []
        for kind in missing:
            job, created = self.files.enqueue(ev, kind, VERSION, order)
            if created:
                out.append(job["id"])
        return out

    # ------------------------------------------------------------------ recovery
    def recover(self) -> dict[str, Any]:
        self.files.clean_tmp()
        healed = self._heal_queue()
        reopened = self.reconcile()
        parked, adopted = [], []
        for raw in list(self.files.raws()):
            if raw.get("adopted") or self.known(raw["episode_id"]):
                self._enqueue(raw)  # a kill between the raw record and its job files
                continue
            for other in self._retract([raw["episode_id"]], "record_of_a_killed_task"):
                self._reopen(other)
            (adopted if self.recover_orphans else parked).append(self._displace(raw))
        out = {"reopened": reopened, "parked": parked, "adopted": adopted, **self.drain()}
        if reopened or parked or adopted or out["failed"] or healed:
            self.journal("experience_recover", reopened=reopened, parked=parked, adopted=adopted,
                         done=out["done"], failed=out["failed"], healed=healed)
        return out

    def _heal_queue(self) -> list[dict[str, str]]:
        """Malformed job files -> quarantine; copies removed; raw records without an extract job get one."""
        healed = self.files.heal_jobs()
        # a job whose episode has no raw record can never run; when the episode is one the system has not run yet
        # (a planted file for a predictable future id) it would otherwise be adopted and block that episode
        recorded = {p.stem for p in (self.files.dir / "raw").glob("*.json")}
        for job in self.files.jobs():
            if safe_name(record_id_of(job["episode_id"])) not in recorded:
                p = self.files.job_path(job["id"])
                self.files.quarantine(p, "job_without_raw_record")
                healed.append({"file": p.name, "problem": "job_without_raw_record"})
        for h in healed:
            self.journal("experience_queue_healed", **h)
        have = {safe_name(record_id_of(j["episode_id"])) for j in self.files.jobs() if j["kind"] == "extract"}
        for p in sorted((self.files.dir / "raw").glob("*.json")):
            if p.stem in have:
                continue
            raw = read_json(p)
            if isinstance(raw, dict) and raw.get("format") == RAW_FORMAT and isinstance(raw.get("episode_id"), str) \
                    and (raw.get("adopted") or self.known(raw["episode_id"])):
                self._enqueue(raw)
        return healed

    def reconcile(self) -> list[str]:
        """Done jobs whose output is not in the repository / on disk any more go back to pending."""
        reopened = []
        for job in self.files.jobs():
            if job.get("state") != "done":
                continue
            if not self._output_present(job):
                job.update(state="pending", reason="output_missing_after_restart", retryable=True)
                self.files.save_job(job)
                reopened.append(job["id"])
        return reopened

    @staticmethod
    def _lists(e: Any, ev: str, contrast: bool = False) -> bool:
        return is_experience(e) and any(s.get("episode") == ev and (contrast or s.get("role") != "contrast")
                                        for s in e.payload.get("sources", []))

    def _output_present(self, job: dict[str, Any]) -> bool:
        ep = job["episode_id"]
        view = self.repo.view
        if job["kind"] == "extract":
            oc = self.files.outcome(ep)
            if oc is None:
                return False
            for r in oc.get("results", []):
                if r.get("outcome") == "refused":
                    continue
                if r.get("outcome") == "contrast":  # a labelled contrast record of a decision group
                    e = view.peek(r["experience_id"])
                    if not (is_experience(e) and any(x.get("episode") == ep
                                                     for x in e.payload.get("decision_evidence") or [])):
                        return False
                    continue
                listed = self._lists(view.peek(r["experience_id"]), ep)
                if r["outcome"] == "held":
                    if not listed and not self.files.held_path(r["experience_id"], ep).exists():
                        return False
                elif not listed:
                    return False
            return True
        res = job.get("result") or {}
        if res.get("outcome") != "enriched":
            return True
        e = view.peek(res.get("experience_id", ""))
        return is_experience(e) and (e.payload.get("enrichment") or {}).get("source") == ep

    def _displace(self, raw: dict[str, Any]) -> str:
        ev = raw["episode_id"]
        tag = str(raw.get("content_sha") or stable_content(raw))
        if not self.recover_orphans:
            for p in self.files.derived_paths(ev):
                remove(p)
            dest = self.files.dir / "orphans" / f"{record_id_of(ev)}.{tag[:8]}.json"
            os.replace(self.files.raw_path(ev), dest)
            return dest.name
        rid = f"{record_id_of(ev)}-k{tag[:6]}"
        new_ev = (ev.rsplit(":", 1)[0] + ":" + rid) if ":" in ev else rid
        new = copy.deepcopy(raw)
        new.update(episode_id=new_ev, episode=rid, adopted=True, adopted_from=ev)
        new["feedback"] = {**(raw.get("feedback") or {}), "id": f"{new_ev}:feedback"}
        for tr in new["transitions"]:
            tr["id"] = f"{new_ev}:{tr['step']}"
        for er in new.get("errors", []):
            er["id"] = f"{new_ev}:{er['step']}"
        atomic_write_json(self.files.raw_path(new_ev), new)
        self._enqueue(new)
        for p in self.files.derived_paths(ev):
            remove(p)
        remove(self.files.raw_path(ev))
        self._steps.pop(new_ev, None)
        return new_ev

    # ------------------------------------------------------------------ retraction
    def _retract(self, evs: list[str], reason: str, *, stale_only: frozenset[str] | None = None) -> list[str]:
        """Take back what the episodes ``evs`` contributed to the repository (module docstring). With
        ``stale_only`` (the signatures the episode yields now) only origin / support listings under another
        signature are taken back. -> the other episodes whose extract job must run again (not re-opened here)."""
        gone = set(evs)
        hits = []
        for e in all_experiences(self.repo, None):
            roles = {s.get("role", "origin") for s in e.payload.get("sources", []) if s.get("episode") in gone}
            roles |= {"contrast" for s in e.payload.get("contrast", []) if s.get("episode") in gone}
            if stale_only is not None:
                roles.discard("contrast")
                if e.payload.get("signature") in stale_only:
                    roles = set()
            if roles:
                hits.append((e.id, roles))
        if not hits:
            return []
        others: list[str] = []
        unlinked: list[tuple[str, str]] = []
        tx = self.repo.transaction(f"XP retract {', '.join(sorted(gone))[:120]} ({reason})", author=AUTHOR)
        try:
            for xid, roles in hits:
                e = tx.get(xid)
                p = e.payload
                rest = [s for s in p.get("sources", []) if s.get("episode") not in gone]
                unlinked += [(s["episode"], xid) for s in p.get("sources", []) if s.get("episode") in gone]
                if roles == {"support"} and any(s.get("role") == "origin" for s in rest):
                    p = copy.deepcopy(p)
                    p["sources"] = rest
                    if all("pitfalls" in s for s in rest) and p.get("polarity") == "positive":
                        shown = {x for s in rest for x in s["pitfalls"]}
                        p["pitfalls"] = [pf for pf in p.get("pitfalls", []) if pf.get("signature") in shown]
                    self._fill(e, p)
                    if e.status == "confirmed" and self.gate(tx, e, p.get("scope") or "", scan=False):
                        e.status = "hypothesis"
                    tx.put(e)
                    continue
                others += [s["episode"] for s in rest if s.get("role") != "contrast"]
                e.status = "retired"
                e.payload_type = TOMBSTONE_TYPE
                e.payload = {"format": TOMBSTONE_TYPE, "signature": p.get("signature"), "polarity": p.get("polarity"),
                             "retracted": reason, "extraction_version": p.get("extraction_version")}
                e.brief = "Retracted experience (its source episode was re-extracted)"
                e.body = ""
                e.evidence_for, e.derived_from = [], []
                e.meta = {**e.meta, "retired_reason": f"experience retracted: {reason}"}
                tx.put(e)
            tx.note(provenance={"level": "XP", "outcome": "retracted", "episodes": sorted(gone), "reason": reason})
            tx.commit()
        finally:
            if tx.state == "open":
                tx.rollback()
        for ev, xid in unlinked:
            remove(self.files.assoc_path(ev, xid))
        self.journal("experience_retracted", episodes=sorted(gone), reason=reason, entries=[x for x, _ in hits])
        return [x for x in dict.fromkeys(others) if x not in gone]

    def _reopen(self, ev: str) -> None:
        """The extract job of ``ev`` runs again: its job goes back to pending, then its outcome, association and
        hold files go (a kill in between is completed by ``reconcile``)."""
        jobs = [j for j in self.files.jobs() if j["episode_id"] == ev and j["kind"] == "extract"]
        for j in jobs:
            j.update(state="pending", reason="reopened", retryable=True)
            self.files.save_job(j)
        if not jobs:
            raw = self.files.raw(ev)
            if raw is not None:
                self._enqueue(raw)
        rid = safe_name(record_id_of(ev))
        for p in [self.files.outcome_path(ev)] + sorted((self.files.dir / "associations").glob(f"{rid}__*.json")) \
                + sorted((self.files.dir / "held").glob(f"*__{rid}.json")):
            remove(p)

    def reextract(self, force: bool = False) -> dict[str, Any]:
        """Bring a store written by an older extraction version to this one: every experience of another version
        becomes a tombstone, every episode's derived files are dropped and its extract job is enqueued again (the
        caller drains). Idempotent; a no-op when nothing is stale (unless ``force``)."""
        stale = [e.id for e in all_experiences(self.repo, None)
                 if force or e.payload.get("extraction_version") != VERSION]
        old_jobs = [j for j in self.files.jobs() if str(j.get("version")) != VERSION]
        old_out = [o for o in self.files.outcomes() if o.get("extraction_version") != VERSION]
        if not (stale or old_jobs or old_out or force):
            return {"stale_experiences": 0, "episodes": 0}
        if stale:
            with self.repo.transaction(f"XP re-extraction to version {VERSION}: {len(stale)} experiences retracted",
                                       author=AUTHOR) as tx:
                for xid in stale:
                    e = tx.get(xid)
                    p = e.payload
                    e.status, e.payload_type = "retired", TOMBSTONE_TYPE
                    e.payload = {"format": TOMBSTONE_TYPE, "signature": p.get("signature"),
                                 "polarity": p.get("polarity"), "retracted": "extraction_version",
                                 "extraction_version": p.get("extraction_version")}
                    e.brief, e.body = "Retracted experience (re-extracted by a newer extraction version)", ""
                    e.evidence_for, e.derived_from = [], []
                    e.meta = {**e.meta, "retired_reason": "experience retracted: extraction_version"}
                    tx.put(e)
                tx.note(provenance={"level": "XP", "outcome": "retracted", "reason": "extraction_version"})
        n = 0
        for raw in list(self.files.raws()):
            for p in self.files.derived_paths(raw["episode_id"]):
                remove(p)
            self._enqueue(raw, fresh=True)
            n += 1
        self.journal("experience_reextract", version=VERSION, experiences=len(stale), episodes=n)
        return {"stale_experiences": len(stale), "episodes": n}

    # ------------------------------------------------------------------ attestation
    def _load_attest(self) -> Attest:
        idx = Attest()
        for oc in self.files.outcomes():
            if oc.get("episode_id"):
                idx.add(str(oc.get("ref") or oc["episode_id"]), oc.get("attest"))
        return idx

    def attest(self) -> Attest:
        if self._attest is None:
            self._attest = self._load_attest()
        return self._attest

    def evidence(self) -> Any:
        """What the raw records of the store attest (``leaks.Evidence``), recomputed from the records for the
        hygiene gate -- independent of the extractor's index (``attest``), which is built from outcome files."""
        cur: dict[str, tuple[str, Any]] = {}
        out = _leaks.Evidence()
        for path in sorted((self.files.dir / "raw").glob("*.json")):
            try:
                st = path.stat()
            except OSError:
                continue
            tag = f"{st.st_mtime_ns}:{st.st_size}:{st.st_ino}"  # every write is a rename of a new file
            c = self._evidence.get(path.name)
            if c is None or c[0] != tag:
                raw = read_json(path)
                ok = isinstance(raw, dict) and raw.get("format") == RAW_FORMAT and isinstance(raw.get("transitions"), list)
                c = (tag, _leaks.Evidence([raw] if ok else []))
            cur[path.name] = c
            out.merge(c[1])
        self._evidence = cur
        return out

    def _refresh(self, skip: set[str]) -> list[str]:
        """Episodes whose extraction is out of date: a value they had to slot is attested as structural now (or
        one they kept on the strength of other episodes is not any more), or they are associated with an
        experience that is not served any more. Retracted and re-opened."""
        idx = self.attest()
        redo = []
        for oc in self.files.outcomes():
            ev = oc.get("episode_id")
            ref = str(oc.get("ref") or ev)
            at = oc.get("attest") or {}

            def ok(p: list[str]) -> bool:
                return idx.ok(tuple(p[:4]), ref, p[4] == "seen", p[5] == "enum", str(p[6]) if len(p) > 6 else "")
            if ev and ev not in skip and (any(len(p) >= 6 and ok(p) for p in at.get("provisional") or [])
                                          or any(len(p) >= 6 and not ok(p) for p in at.get("relied") or [])):
                redo.append(ev)
        view = self.repo.view
        for a in self.files.associations():
            e = view.peek(str(a.get("experience_id")))
            ev = a.get("episode_id")
            if ev and ev not in skip and self._lists(e, ev) and e.status not in SERVED_STATUSES:
                redo.append(ev)
        redo = list(dict.fromkeys(redo))
        if not redo:
            return []
        out = redo + [x for x in self._retract(redo, "re-extraction") if x not in redo]
        for ev in out:
            self._reopen(ev)
        return out

    # ------------------------------------------------------------------ drain
    def drain(self, kinds: tuple[str, ...] | None = None) -> dict[str, Any]:
        done, failed, deferred, promoted = [], [], [], []
        budget = {"enrich_calls": self.enrich_calls_per_drain}
        self._heal_queue()
        self._attest = self._load_attest()
        extracting = not kinds or "extract" in kinds
        only: set[str] | None = None
        refreshed: set[str] = set()
        for _round in range(4):
            for job in self.files.jobs():
                if job.get("state") == "done" or (kinds and job.get("kind") not in kinds):
                    continue
                if job.get("state") == "failed" and not job.get("retryable"):
                    continue
                if only is not None and job["episode_id"] not in only:
                    continue
                try:
                    result = self._run(job, budget)
                except Deferred as d:
                    deferred.append(job["id"])
                    if job.get("reason") != str(d):
                        job["reason"] = str(d)
                        self.files.save_job(job)
                    continue
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception as ex:  # noqa: BLE001 -- recorded on the job; the pipeline never breaks the run
                    job["attempts"] = int(job.get("attempts", 0)) + 1
                    cap = self.enrich_max_attempts if job["kind"] == "enrich" else self.max_attempts
                    job.update(state="failed", reason=f"{type(ex).__name__}: {ex}"[:500],
                               retryable=not isinstance(ex, Fatal) and job["attempts"] < cap)
                    self.files.save_job(job)
                    failed.append(job["id"])
                    self.journal("experience_job_failed", job=job["id"], job_kind=job["kind"],
                                 episode=job["episode_id"], reason=job["reason"], attempts=job["attempts"],
                                 retryable=job["retryable"])
                    continue
                job["attempts"] = int(job.get("attempts", 0)) + 1
                job.update(state="done", reason="", retryable=False, result=result)
                self.files.save_job(job)
                self._point("job_done")
                done.append(job["id"])
            if not extracting:
                break
            promoted += self.promote_held()
            try:
                self.decision_pass()
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as ex:  # noqa: BLE001 -- reported; conditions stay as they were
                self.journal("experience_decision_pass_failed", reason=f"{type(ex).__name__}: {ex}"[:300])
            again = self._refresh(refreshed)
            if not again:
                break
            refreshed.update(again)
            only = set(again)
        return {"done": list(dict.fromkeys(done)), "failed": list(dict.fromkeys(failed)),
                "deferred": list(dict.fromkeys(deferred)), "promoted": promoted}

    def retry_failed(self) -> list[str]:
        """Make every failed job retryable again with a fresh attempt count (operator action)."""
        out = []
        for job in self.files.jobs():
            if job.get("state") == "failed":
                job.update(state="pending", attempts=0, retryable=True)
                self.files.save_job(job)
                out.append(job["id"])
        return out

    def _run(self, job: dict[str, Any], budget: dict[str, int]) -> dict[str, Any]:
        raw = self.files.raw(job["episode_id"])
        if raw is None:
            raise Fatal("raw_record_missing")
        if job["kind"] == "extract":
            return self._extract_job(raw)
        if job["kind"] == "enrich":
            return self._enrich_job(raw, budget)
        raise Fatal(f"unknown job kind {job['kind']!r}")

    # ------------------------------------------------------------------ extract job
    def _extract_job(self, raw: dict[str, Any]) -> dict[str, Any]:
        ev = raw["episode_id"]
        res = extract(raw, full_score=policy_of(self.repo).full_score, attest=self.attest())
        self._point("extracted")
        # what an earlier run of this job stored under a signature the episode does not yield any more
        for other in self._retract([ev], "extraction_changed",
                                   stale_only=frozenset(c["signature"] for c in res["experiences"])):
            self._reopen(other)
        results = []
        for cand in res["experiences"]:
            try:
                results.append(self._store(raw, cand))
            except GateRefusal as g:
                if cand["polarity"] != "negative":
                    raise
                xid = experience_id(cand["signature"])
                if g.hygiene:  # nothing that fails the leak checks is kept, not even on hold
                    results.append({"experience_id": xid, "polarity": "negative", "outcome": "refused",
                                    "reason": "hygiene: " + "; ".join(g.reasons)[:300], "signature": cand["signature"]})
                else:
                    atomic_write_json(self.files.held_path(xid, ev), {"experience_id": xid, "episode_id": ev,
                                                                      "reasons": g.reasons, "candidate": cand})
                    results.append({"experience_id": xid, "polarity": "negative", "outcome": "held",
                                    "reason": "outcome_gate_needs_full_score_contrast",
                                    "signature": cand["signature"]})
            self._point("entry_committed")
        outcome = {"episode_id": ev, "ref": raw.get("ref"), "score": (raw.get("feedback") or {}).get("score"),
                   "polarity": res["polarity"], "skip_reason": res["skip_reason"], "results": results,
                   "extraction_version": VERSION, "stats": res["stats"], "attest": res["attest"],
                   "decision": res.get("decision"), "t": raw.get("t"),
                   "feedback_id": (raw.get("feedback") or {}).get("id")}
        atomic_write_json(self.files.outcome_path(ev), outcome)
        self.attest().add(str(raw.get("ref") or ev), res["attest"])
        self._point("outcome_written")
        return {"skip_reason": res["skip_reason"], "results": [{k: r[k] for k in ("experience_id", "outcome")}
                                                               for r in results]}

    def _episode_entry(self, tx: Any, raw: dict[str, Any]) -> None:
        """An adopted record is its own evidence: it gets the ``episode`` entry L0 would have written."""
        if not raw.get("adopted"):
            return
        eid = f"e-{raw['episode']}"
        if tx.exists(eid):
            return
        fb = raw.get("feedback") or {}
        ok = bool(fb.get("success"))
        tx.add(Entry(id=eid, kind="episode", status="confirmed", scope=Scope(paths=[raw["scope"]] if raw.get("scope") else []),
                     brief=f"Episode {raw['episode']} (killed before its checkpoint, recovered): "
                           f"{' '.join(str(raw.get('instruction') or '').split())[:160]} -> success={ok} "
                           f"score={float(fb.get('score') or 0.0):.2f}",
                     derived_from=[fb.get("id"), raw["episode_id"]], payload_type="swm2.episode/1",
                     payload={"evidence_id": raw["episode_id"], "feedback_id": fb.get("id"),
                              "feedback": {k: fb.get(k) for k in ("success", "score", "text")},
                              "transitions": [t["id"] for t in raw["transitions"]], "recovered_from": raw.get("adopted_from")},
                     meta={"reward": 1.0 if ok else 0.0, "score": float(fb.get("score") or 0.0), "t": raw.get("t"),
                           "recovered": True}))

    @staticmethod
    def served_strings(entry: Entry) -> list[str]:
        """Everything of an experience entry that can be shown to a later task: brief, goal, body (without its
        provenance lines), the full rendering, and every string and key of the payload's reusable part (hashes
        and the format / scope fields excluded)."""
        out = [entry.brief, str(entry.body or "").split("\n\nSources:")[0]]
        if not isinstance(entry.payload, dict):
            return out
        p = entry.payload
        out += [str(p.get("goal") or ""), render(p, 100000)]

        def walk(x: Any) -> None:
            if isinstance(x, dict):
                for k, v in x.items():
                    if k in ("signature", "format", "scope", "env", "extraction_version", "code", "shape", "group",
                             "write", "task_keys"):
                        continue
                    out.append(str(k))
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
            elif isinstance(x, str):
                out.append(x)
        walk(reusable_part(p))
        return out

    def gate(self, tx: Any, entry: Entry, ref_scope: str, *, scan: bool = True) -> list[str]:
        """Reasons why ``entry`` may not be written (the learner write policy, R2.2-R2.4, applied to everything
        that can be served, plus the independent leak re-scan against the source records); [] = it may."""
        pol = policy_of(self.repo)
        idx = EpisodeIndex(tx, pol)
        out = []
        if not is_episode_scoped(entry.scope, pol):
            toks = identifier_tokens("\n".join(self.served_strings(entry) if scan else [entry.brief]),
                                     idx.local_ids())
            if toks:
                out.append("ids: " + identifier_reason(toks))
            if scan and isinstance(entry.payload, dict):
                srcs = [s for s in entry.payload.get("sources", []) if s.get("role") != "contrast"]
                srcs.sort(key=lambda s: s.get("role") != "origin")
                raws = [r for r in (self.files.raw(s["episode"]) for s in srcs[:8]) if r is not None]
                extra = []
                if _leaks.has_enum_condition(entry.payload):  # the episodes that attest an enum value
                    have = {r["episode_id"] for r in raws}
                    extra = [r for r in (self.files.raw(str(x.get("episode")))
                                         for x in entry.payload.get("decision_evidence") or []
                                         if x.get("episode") not in have) if r is not None]
                found = _leaks.scan(entry.payload, entry.brief, entry.body, raws, self.evidence(),
                                    render(entry.payload, 100000), evidence_raws=extra)
                if found:
                    out.append("leak: " + ", ".join(sorted({f"{f['class']}@{f['where']}" for f in found}))[:400])
        eps = support_episodes(entry, idx)
        ok, detail = outcome_gate(eps, idx)
        if not ok:
            out.append("outcome: " + detail)
        w = widening_check(entry.scope, Scope(paths=[ref_scope] if ref_scope else []), eps, pol)
        if w:
            out.append("scope: " + w)
        if entry.status == "confirmed":
            out += ["promotion: " + r for r in promotion_check(tx, entry, pol, idx)]
        return out

    def _contrast(self, tx: Any, signature: str, full: float) -> list[dict[str, Any]]:
        """Full-score source episodes whose own trace shows the same error->fix signature."""
        out = []
        for e in tx.entries(kinds=("example",)):
            if not is_experience(e) or e.payload.get("polarity") != "positive":
                continue
            if signature not in [p.get("signature") for p in e.payload.get("pitfalls", [])]:
                continue
            for s in e.payload.get("sources", []):
                own = s["pitfalls"] if "pitfalls" in s else ([signature] if s.get("role") == "origin" else [])
                if float(s.get("score") or 0.0) >= full - 1e-9 and signature in own:
                    out.append({**{k: s.get(k) for k in ("episode", "feedback", "ref", "t", "score")},
                                "role": "contrast", "transitions": [], "via": e.id})
        seen: set[str] = set()
        return [s for s in out if not (s["episode"] in seen or seen.add(s["episode"]))][:2]

    @staticmethod
    def _fill(entry: Entry, payload: dict[str, Any]) -> None:
        """Entry fields that are functions of the payload."""
        payload["support"] = len({s["episode"] for s in payload["sources"]})
        entry.payload = payload
        cited = payload["sources"] + list(payload.get("contrast") or []) + \
            [r for r in payload.get("decision_evidence") or [] if str(r.get("label", "")).startswith("contrast")]
        entry.evidence_for = list(dict.fromkeys(s["episode"] for s in cited))
        entry.derived_from = list(dict.fromkeys(x for s in cited
                                                for x in [s.get("feedback")] + list(s.get("transitions") or [])
                                                if x))[:120]
        entry.brief = brief_of(payload)
        entry.body = body_of(payload)

    def _store(self, raw: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
        ev = raw["episode_id"]
        base_id = experience_id(cand["signature"])
        pol = policy_of(self.repo)
        neg = cand["polarity"] == "negative"
        base = {"polarity": cand["polarity"], "signature": cand["signature"]}
        tx = self.repo.transaction(f"XP {cand['polarity']} experience from {ev}", t=raw.get("t"), author=AUTHOR)
        try:
            self._episode_entry(tx, raw)
            gens = []  # the entries of this signature: x-exp-<sig>, x-exp-<sig>-r1, ...
            while True:
                e = tx.peek(base_id if not gens else f"{base_id}-r{len(gens)}")
                if e is None:
                    break
                if not is_experience(e) and e.payload_type != TOMBSTONE_TYPE:
                    raise Fatal(f"{e.id} exists and is not an experience entry")
                gens.append(e)
            cur = next((e for e in gens if self._lists(e, ev)), None)
            if cur is not None:  # already stored (duplicate event, or a job re-run after a kill): nothing to add
                role = next(s.get("role") for s in cur.payload["sources"] if s["episode"] == ev)
                tx.rollback()
                outcome = "created" if role == "origin" else "associated"
                if outcome == "associated":
                    self._associate(ev, cur.id, cand["signature"])
                return {**base, "experience_id": cur.id, "outcome": outcome,
                        "reason": DEDUP_REASON if outcome == "associated" else ""}
            cur = next((e for e in gens if is_experience(e) and e.status in SERVED_STATUSES), None)
            src = dict(cand["sources"][0])
            if cur is None:
                tomb = next((e for e in gens if e.payload_type == TOMBSTONE_TYPE), None)
                xid = tomb.id if tomb is not None else (base_id if not gens else f"{base_id}-r{len(gens)}")
                payload = copy.deepcopy(cand)
                entry = Entry(id=xid, kind="example", status="hypothesis", brief=brief_of(payload),
                              scope=Scope(paths=[experience_scope(raw.get("scope") or "")],
                                          where={"experience": [cand["signature"][:12]]}),
                              tags=["experience", cand["polarity"]], owner="experience", payload_type=PAYLOAD_TYPE,
                              meta={"experience": {"polarity": cand["polarity"], "extraction_version": VERSION}})
                outcome = "created"
            else:
                xid = cur.id
                entry = cur.copy()
                payload = copy.deepcopy(cur.payload)
                src["role"] = "support"
                payload["sources"].append(src)
                if not neg:  # the pitfalls this episode's own trace shows are kept (anonymous slots)
                    have = {p.get("signature") for p in payload.get("pitfalls", [])}
                    for pf in cand.get("pitfalls", []):
                        if pf.get("signature") not in have and len(payload.setdefault("pitfalls", [])) < 8:
                            payload["pitfalls"].append(_anonymous(pf))
                outcome = "associated"
            if neg and not payload.get("contrast"):  # the full-score episodes that show the same error -> fix
                have = {s["episode"] for s in payload["sources"]}
                payload["contrast"] = [s for s in self._contrast(tx, cand["signature"], pol.full_score)
                                       if s["episode"] not in have]
            self._fill(entry, payload)
            ts = [int(s["t"]) for s in payload["sources"] if isinstance(s.get("t"), int)]
            if ts:
                entry.last_confirmed_t = max(ts + ([entry.last_confirmed_t] if entry.last_confirmed_t is not None else []))
                if entry.first_seen_t is not None:
                    entry.first_seen_t = min(entry.first_seen_t, min(ts))
            if entry.status == "hypothesis":
                trial = entry.copy()
                trial.status = "confirmed"
                if not self.gate(tx, trial, raw.get("scope") or "", scan=False):
                    entry.status = "confirmed"
            reasons = self.gate(tx, entry, raw.get("scope") or "")
            if reasons:
                raise GateRefusal(reasons)
            tx.put(entry)
            tx.note(provenance={"episode": ev, "level": "XP", "experience": xid, "outcome": outcome})
            tx.commit()
        finally:
            if tx.state == "open":
                tx.rollback()
        if outcome == "associated":
            self._associate(ev, xid, cand["signature"])
        return {**base, "experience_id": xid, "outcome": outcome,
                "reason": DEDUP_REASON if outcome == "associated" else ""}

    def _associate(self, ev: str, xid: str, signature: str) -> None:
        atomic_write_json(self.files.assoc_path(ev, xid), {"episode_id": ev, "experience_id": xid,
                                                           "reason": DEDUP_REASON, "signature": signature})
        self._point("association_written")

    def promote_held(self) -> list[str]:
        """Retry every held negative experience; one that now passes the gate is stored and its hold released."""
        out = []
        for path, h in self.files.held():
            raw = self.files.raw(h.get("episode_id", ""))
            if raw is None or not isinstance(h.get("candidate"), dict):
                continue
            try:
                r = self._store(raw, h["candidate"])
            except GateRefusal:
                continue
            except Exception as ex:  # noqa: BLE001 -- stays held; reported, never raised into the run
                self.journal("experience_hold_error", experience=h.get("experience_id"), reason=str(ex)[:300])
                continue
            oc = self.files.outcome(raw["episode_id"])
            if oc is not None:
                for x in oc.get("results", []):
                    if x.get("signature") == r["signature"] or x["experience_id"] == r["experience_id"]:
                        x.update(experience_id=r["experience_id"], outcome=r["outcome"],
                                 reason=r["reason"] or "released_from_hold")
                atomic_write_json(self.files.outcome_path(raw["episode_id"]), oc)
            remove(path)
            out.append(r["experience_id"])
        return out

    # ------------------------------------------------------------------ decision groups
    def decision_pass(self) -> dict[str, Any]:
        """Group the decision cases of every extracted episode by (scope, shape), induce the conditions of each
        served positive experience (``decision.induce``) and store them; attach lower-score episodes of a group as
        labelled contrast records (their outcome then lists ``contrast`` results instead of the skip
        ``failed_no_errors``). A pure function of the outcome files and the served experiences: idempotent."""
        outcomes = [oc for oc in self.files.outcomes() if oc.get("episode_id")]
        cases = [_decision.case_row(oc.get("decision"), oc["episode_id"], oc.get("ref"), oc.get("t"),
                                    oc.get("feedback_id"))
                 for oc in outcomes if oc.get("extraction_version") == VERSION]
        exps = [e for e in all_experiences(self.repo, SERVED_STATUSES)
                if e.payload.get("polarity") == "positive" and e.payload.get("extraction_version") == VERSION]
        by_write = _decision.groups_of([c for c in cases if c is not None])
        groups = {id(g) for g in by_write.values()}
        todo = []
        for e in exps:
            new = _decision.apply(e.payload, by_write.get(str(e.payload.get("signature"))))
            if new != e.payload:
                todo.append((e.id, new))
        updated, refused = [], []
        for xid, new in todo:
            tx = self.repo.transaction(f"XP decision conditions of {xid}", author=AUTHOR)
            try:
                entry = tx.get(xid).copy()
                scope = str(new.get("scope") or "")
                self._fill(entry, copy.deepcopy(new))
                reasons = self.gate(tx, entry, scope)
                if reasons and entry.status == "confirmed" and all(r.startswith("promotion:") for r in reasons):
                    entry.status = "hypothesis"
                    reasons = self.gate(tx, entry, scope)
                if reasons:  # conditions that do not pass the hygiene gate are not stored: check-first, no values
                    bare = _decision.apply({**new, "decision": {**new["decision"], "reads": [
                        {**r, "observed": {}} for r in new["decision"].get("reads") or []]}}, None)
                    bare.update(decision_state="ambiguous", decision_ambiguous=True, conditional_unknown=False)
                    self._fill(entry, bare)
                    refused.append({"experience": xid, "reasons": reasons[:3]})
                    if self.gate(tx, entry, scope) or entry.payload == tx.get(xid).payload:
                        tx.rollback()
                        continue
                tx.put(entry)
                tx.note(provenance={"level": "XP", "experience": xid, "outcome": "decision_conditions"})
                tx.commit()
                updated.append(xid)
            finally:
                if tx.state == "open":
                    tx.rollback()
        # ---- contrast records: lower-score episodes that a served experience's decision evidence lists
        listed: dict[str, list[dict[str, Any]]] = {}
        for e in all_experiences(self.repo, SERVED_STATUSES):
            for r in e.payload.get("decision_evidence") or []:
                if str(r.get("label", "")).startswith("contrast"):
                    listed.setdefault(str(r.get("episode")), []).append(
                        {"experience_id": e.id, "polarity": "negative", "outcome": "contrast",
                         "reason": f"decision_{r['label']}", "signature": e.payload.get("signature"),
                         "group": (e.payload.get("decision") or {}).get("group")})
        contrasts = 0
        for oc in outcomes:
            ev = oc["episode_id"]
            want = sorted(listed.get(ev, []), key=lambda r: r["experience_id"])
            rest = [r for r in oc.get("results", []) if r.get("outcome") != "contrast"]
            new_oc = {**oc, "results": rest + want}
            if want and oc.get("skip_reason") == SKIP_FAILED_NO_ERRORS:
                new_oc.update(skip_reason=None, skip_cleared=SKIP_FAILED_NO_ERRORS)
            elif not want and oc.get("skip_cleared") and not oc.get("skip_reason"):
                new_oc["skip_reason"] = new_oc.pop("skip_cleared")
            contrasts += bool(want)
            if new_oc != oc:
                atomic_write_json(self.files.outcome_path(ev), new_oc)
        if refused:  # conditions the hygiene gate did not accept (stored without values, check-first)
            self.journal("experience_decision_refused", updated=updated, refused=refused, groups=len(groups))
        return {"groups": len(groups), "updated": updated, "refused": refused, "contrast_episodes": contrasts}

    # ------------------------------------------------------------------ enrich job
    def _enrich_job(self, raw: dict[str, Any], budget: dict[str, int]) -> dict[str, Any]:
        ev = raw["episode_id"]
        oc = self.files.outcome(ev)
        if oc is None:
            raise Deferred("extract_not_done")
        target = next((r for r in oc.get("results", []) if r["outcome"] == "created"), None)
        if target is None:
            return {"outcome": "nothing_to_enrich"}
        e = self.repo.view.peek(target["experience_id"])
        if not is_experience(e):
            raise Deferred("experience_not_in_repository")
        if (e.payload.get("enrichment") or {}).get("source") == ev:
            return {"outcome": "enriched", "experience_id": e.id}
        if self.learner_llm is None:
            raise Deferred("no_learner_llm")
        if budget["enrich_calls"] <= 0:
            raise Deferred("enrich_budget_spent")
        budget["enrich_calls"] -= 1
        res = self.learner_llm.chat(_enrich.build_prompt(raw, e.payload, render(e.payload, 600)),
                                    purpose="experience_enrich", max_tokens=self.enrich_max_tokens)
        enr = _enrich.validate(_enrich.parse(getattr(res, "text", "")), raw, e.payload)
        with self.repo.transaction(f"XP enrich {e.id} from {ev}", t=raw.get("t"), author=AUTHOR) as tx:
            cur = tx.get(e.id)
            cur.payload = {**cur.payload, "enrichment": {**enr, "source": ev, "version": _enrich.ENRICH_VERSION}}
            cur.body = body_of(cur.payload)
            tx.put(cur)
            tx.note(provenance={"episode": ev, "level": "XP", "experience": e.id, "outcome": "enriched"})
        return {"outcome": "enriched", "experience_id": e.id}

    # ------------------------------------------------------------------ reports
    def status(self) -> dict[str, Any]:
        jobs, bad = self.files.scan_jobs()
        by: dict[str, int] = {}
        for j in jobs:
            k = f"{j['kind']}:{j.get('state')}"
            by[k] = by.get(k, 0) + 1
        return {"jobs": by, "raw": sum(1 for _ in self.files.raws()), "held": len(self.files.held()),
                "associations": len(self.files.associations()),
                "orphans": len(list((self.files.dir / "orphans").glob("*.json"))),
                "malformed_jobs": [{"file": p.name, "problem": why} for p, why in bad],
                "quarantined": self.files.quarantined(), "unreadable_raw": self.files.unreadable_raws()}
