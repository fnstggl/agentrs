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

Hygiene: entries are kind ``example`` and are written only when ``gate`` passes -- the same checks the learner
write tools apply (``knowledge/hygiene.py``): no identifiers in the brief, the outcome gate (only full-score
episodes, or a full-score / lower-score contrast on the same scope), no scope widening, and the promotion check
before ``confirmed``. A negative experience from a failed episode passes the outcome gate only together with a
full-score episode that shows the same error->fix signature; until one exists it is kept under ``held/`` and
retried on every drain. A positive experience that fails the gate fails its job (retryable).
"""
from __future__ import annotations

import copy
import os
import signal
from pathlib import Path
from typing import Any, Callable

from swm2.knowledge.hygiene import (EpisodeIndex, identifier_reason, identifier_tokens, is_episode_scoped,
                                    outcome_gate, policy_of, promotion_check, support_episodes, widening_check)
from swm2.knowledge.schema import Entry, Scope, norm_path, union

from . import enrich as _enrich
from .extract import PAYLOAD_TYPE, VERSION, extract
from .serving import body_of, brief_of, is_experience, render
from .store import (RAW_FORMAT, ExperienceFiles, atomic_write_json, content_hash, record_id_of, remove)

AUTHOR = "learner/XP"
HIDDEN_CONTEXT = {"experience": "hidden"}  # situation of every ordinary retrieval: experiences are not served there
POINTS = ("raw_written", "job_enqueued", "extracted", "entry_committed", "association_written", "outcome_written",
          "job_done")
DEDUP_REASON = "same_pattern_signature"


class Deferred(Exception):
    """The job cannot run yet (no learner LLM, budget spent, input not ready): it stays pending, no attempt counted."""


class Fatal(Exception):
    """The job can never succeed (its raw record is gone): failed, not retryable."""


class GateRefusal(Exception):
    def __init__(self, reasons: list[str]) -> None:
        self.reasons = reasons
        super().__init__("; ".join(reasons))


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
                         fb.get("success")])


def build_raw(*, episode_id: str, env: str, ref: str, t: Any, scope: str, instruction: str,
              transitions: list[dict[str, Any]], feedback: dict[str, Any], final: str = "", stopped: str = "",
              usage: Any = None, provenance: dict[str, Any] | None = None, keyer: Callable[..., Any] | None = None,
              is_read: Callable[[str], bool] | None = None, ids: dict[int, str] | None = None) -> dict[str, Any]:
    """The raw episode record (``swm3.episode_raw/1``). ``transitions``: ``Transition.as_dict()`` items; each gets
    its evidence id, world-model action key, parsed arguments and read/write flag."""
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
    raw["content_sha"] = stable_content(raw)
    return raw


def raw_from_trace(trace: dict[str, Any], *, source: str = "backfill") -> dict[str, Any]:
    """Raw record of a saved episode trace (``<root>/episodes/epNNNN.json``)."""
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
                     keyer=keyer, is_read=is_read, ids=ids)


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
        from .store import read_json  # noqa: PLC0415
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
        """Persist the raw record and enqueue its jobs. A second delivery of the same episode is a no-op."""
        ev = raw["episode_id"]
        cur = self.files.raw(ev)
        duplicate = cur is not None and cur.get("content_sha") == raw.get("content_sha")
        if cur is not None and not duplicate:  # an earlier, killed attempt under the same episode id
            self._displace(cur)
        if not duplicate:
            atomic_write_json(self.files.raw_path(ev), raw)
        self._point("raw_written")
        created = self._enqueue(raw)
        self._point("job_enqueued")
        return {"episode": ev, "duplicate": duplicate, "jobs_created": created}

    def _enqueue(self, raw: dict[str, Any]) -> list[str]:
        order = f"{int(raw.get('t') or 0):010d}-{raw.get('episode')}"
        out = []
        for kind in ("extract",) + (("enrich",) if self.enrich else ()):
            job, created = self.files.enqueue(raw["episode_id"], kind, VERSION, order)
            if created:
                out.append(job["id"])
        return out

    # ------------------------------------------------------------------ recovery
    def recover(self) -> dict[str, Any]:
        reopened = self.reconcile()
        parked, adopted = [], []
        for raw in list(self.files.raws()):
            if raw.get("adopted") or self.known(raw["episode_id"]):
                self._enqueue(raw)  # a kill between the raw record and its job files
                continue
            (adopted if self.recover_orphans else parked).append(self._displace(raw))
        out = {"reopened": reopened, "parked": parked, "adopted": adopted, **self.drain()}
        if reopened or parked or adopted or out["failed"]:
            self.journal("experience_recover", reopened=reopened, parked=parked, adopted=adopted,
                         done=out["done"], failed=out["failed"])
        return out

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

    def _output_present(self, job: dict[str, Any]) -> bool:
        ep = job["episode_id"]
        view = self.repo.view
        if job["kind"] == "extract":
            oc = self.files.outcome(ep)
            if oc is None:
                return False
            for r in oc.get("results", []):
                e = view.peek(r["experience_id"])
                listed = is_experience(e) and ep in [s["episode"] for s in e.payload.get("sources", [])]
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

    # ------------------------------------------------------------------ drain
    def drain(self, kinds: tuple[str, ...] | None = None) -> dict[str, Any]:
        done, failed, deferred = [], [], []
        budget = {"enrich_calls": self.enrich_calls_per_drain}
        for job in self.files.jobs():
            if job.get("state") == "done" or (kinds and job.get("kind") not in kinds):
                continue
            if job.get("state") == "failed" and not job.get("retryable"):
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
                self.journal("experience_job_failed", job=job["id"], job_kind=job["kind"], episode=job["episode_id"],
                             reason=job["reason"], attempts=job["attempts"], retryable=job["retryable"])
                continue
            job["attempts"] = int(job.get("attempts", 0)) + 1
            job.update(state="done", reason="", retryable=False, result=result)
            self.files.save_job(job)
            self._point("job_done")
            done.append(job["id"])
        promoted = self.promote_held() if (not kinds or "extract" in kinds) else []
        return {"done": done, "failed": failed, "deferred": deferred, "promoted": promoted}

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
        res = extract(raw, full_score=policy_of(self.repo).full_score)
        self._point("extracted")
        results = []
        for cand in res["experiences"]:
            try:
                results.append(self._store(raw, cand))
            except GateRefusal as g:
                if cand["polarity"] != "negative":
                    raise
                xid = experience_id(cand["signature"])
                atomic_write_json(self.files.held_path(xid, ev), {"experience_id": xid, "episode_id": ev,
                                                                  "reasons": g.reasons, "candidate": cand})
                results.append({"experience_id": xid, "polarity": "negative", "outcome": "held",
                                "reason": "outcome_gate_needs_full_score_contrast", "signature": cand["signature"]})
            self._point("entry_committed")
        outcome = {"episode_id": ev, "ref": raw.get("ref"), "score": (raw.get("feedback") or {}).get("score"),
                   "polarity": res["polarity"], "skip_reason": res["skip_reason"], "results": results,
                   "extraction_version": VERSION, "stats": res["stats"]}
        atomic_write_json(self.files.outcome_path(ev), outcome)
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

    def gate(self, tx: Any, entry: Entry, ref_scope: str) -> list[str]:
        """Reasons why ``entry`` may not be written (the learner write policy, R2.2-R2.4); [] = it may."""
        pol = policy_of(self.repo)
        idx = EpisodeIndex(tx, pol)
        out = []
        if not is_episode_scoped(entry.scope, pol):
            toks = identifier_tokens(entry.brief, idx.local_ids())
            if toks:
                out.append("ids: " + identifier_reason(toks))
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
                if float(s.get("score") or 0.0) >= full - 1e-9:
                    out.append({**{k: s.get(k) for k in ("episode", "feedback", "ref", "t", "score")},
                                "role": "contrast", "transitions": [], "via": e.id})
        seen: set[str] = set()
        return [s for s in out if not (s["episode"] in seen or seen.add(s["episode"]))][:2]

    def _store(self, raw: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
        ev = raw["episode_id"]
        xid = experience_id(cand["signature"])
        pol = policy_of(self.repo)
        neg = cand["polarity"] == "negative"
        base = {"experience_id": xid, "polarity": cand["polarity"], "signature": cand["signature"]}
        tx = self.repo.transaction(f"XP {cand['polarity']} experience from {ev}", t=raw.get("t"), author=AUTHOR)
        try:
            self._episode_entry(tx, raw)
            cur = tx.peek(xid)
            if cur is not None and not is_experience(cur):
                raise Fatal(f"{xid} exists and is not an experience entry")
            src = dict(cand["sources"][0])
            if cur is None:
                payload = copy.deepcopy(cand)
                entry = Entry(id=xid, kind="example", status="hypothesis", brief=brief_of(payload),
                              scope=Scope(paths=[experience_scope(raw.get("scope") or "")],
                                          where={"experience": [cand["signature"][:12]]}),
                              tags=["experience", cand["polarity"]], owner="experience", payload_type=PAYLOAD_TYPE,
                              meta={"experience": {"polarity": cand["polarity"], "extraction_version": VERSION}})
                outcome = "created"
            else:
                entry = cur.copy()
                payload = copy.deepcopy(cur.payload)
                listed = {s["episode"]: s for s in payload.get("sources", [])}
                if ev in listed:  # already stored (duplicate event, or a job re-run after a kill): nothing to add
                    tx.rollback()
                    outcome = "created" if listed[ev].get("role") == "origin" else "associated"
                    if outcome == "associated":
                        self._associate(ev, xid, cand["signature"])
                    return {**base, "outcome": outcome, "reason": DEDUP_REASON if outcome == "associated" else ""}
                src["role"] = "support"
                payload["sources"].append(src)
                outcome = "associated"
            if neg:
                have = {s["episode"] for s in payload["sources"]}
                if not any(float(s.get("score") or 0.0) >= pol.full_score - 1e-9 for s in payload["sources"]):
                    payload["sources"] += [s for s in self._contrast(tx, cand["signature"], pol.full_score)
                                           if s["episode"] not in have]
            payload["support"] = len({s["episode"] for s in payload["sources"]})
            entry.payload = payload
            entry.evidence_for = union(entry.evidence_for, [s["episode"] for s in payload["sources"]])
            entry.derived_from = union(entry.derived_from, [x for s in payload["sources"]
                                                            for x in [s.get("feedback")] + list(s.get("transitions") or [])
                                                            if x])[:120]
            entry.body = body_of(payload)
            ts = [int(s["t"]) for s in payload["sources"] if isinstance(s.get("t"), int)]
            if ts:
                entry.last_confirmed_t = max(ts + ([entry.last_confirmed_t] if entry.last_confirmed_t is not None else []))
                if entry.first_seen_t is not None:
                    entry.first_seen_t = min(entry.first_seen_t, min(ts))
            if entry.active:
                if entry.status == "hypothesis":
                    trial = entry.copy()
                    trial.status = "confirmed"
                    if not self.gate(tx, trial, raw.get("scope") or ""):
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
        return {**base, "outcome": outcome, "reason": DEDUP_REASON if outcome == "associated" else ""}

    def _associate(self, ev: str, xid: str, signature: str) -> None:
        atomic_write_json(self.files.assoc_path(ev, xid), {"episode_id": ev, "experience_id": xid,
                                                           "reason": DEDUP_REASON, "signature": signature})
        self._point("association_written")

    def promote_held(self) -> list[str]:
        """Retry every held negative experience; one that now passes the gate is stored and its hold released."""
        out = []
        for path, h in self.files.held():
            raw = self.files.raw(h.get("episode_id", ""))
            if raw is None:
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
                    if x["experience_id"] == r["experience_id"]:
                        x.update(outcome=r["outcome"], reason=r["reason"] or "released_from_hold")
                atomic_write_json(self.files.outcome_path(raw["episode_id"]), oc)
            remove(path)
            out.append(r["experience_id"])
        return out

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
        jobs = self.files.jobs()
        by: dict[str, int] = {}
        for j in jobs:
            k = f"{j['kind']}:{j['state']}"
            by[k] = by.get(k, 0) + 1
        return {"jobs": by, "raw": sum(1 for _ in self.files.raws()), "held": len(self.files.held()),
                "associations": len(self.files.associations()),
                "orphans": len(list((self.files.dir / "orphans").glob("*.json")))}
