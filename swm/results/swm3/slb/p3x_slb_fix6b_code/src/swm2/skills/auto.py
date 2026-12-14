"""Automatic skill acquisition: a post-task pipeline job, independent of what the post-task learner LLM chooses to do.

    acq = SkillAcquisition(component, max_synth_per_task=1, budget_usd=0.5)
    acq.recover()                    # at bind: checkpointed state back in force, reconciled with the library
    acq.enqueue(episode_id)          # after the episode's trace was captured: one durable job per episode
    acq.drain()                      # runs every pending job (also the ones a budget or a kill left behind)

One job, for the episode that was just captured (``SWMConfig.skills_auto``; wired into ``SWMv2.run_task`` after L2)::

    discovery (LLM-free)   effect units (discovery.discover) grouped by unit key, plus the recurring multi-action
                           patterns of mining.mine whose last write is such a unit. A key with real captured
                           instances >= ``min_instances`` (default: record.L2_MIN_INSTANCES) is READY; one instance
                           short is PENDING (listed, nothing is paid for it).
    lift (LLM-free)        an ``admitted_L1`` record whose unit gained instances gets the new L2 cases
                           (admission.lift_l2: the same ladder as admit; L2_MIN_INSTANCES unchanged).
    synthesis              ONE focused learner call per ready candidate (SkillsKit.synthesize / synthesize_mined:
                           the existing prompt, call log and provenance path), at most ``max_synth_per_task`` per
                           job and never beyond ``budget_usd`` for the run.
    validation             SkillsKit.admit: static gate -> L1 replay on the source instance -> effect contract,
                           parameter and read-back rules -> first-class contract derived from the validation logs
                           and checked non-vacuous on them -> L2 on the other captured instances -> admitted_L1 /
                           admitted_L2. Nothing here is a second ladder: it is the ladder of ``skill_admit``.
    retest (LLM-free)      a version quarantined only because the episode it was used in failed, while its own
                           run and contract checks were TRUE, is retested on its regression cases at once
                           (maintain.recover, the L3 recovery) instead of at the next L3; bounded per version.
    repair                 a candidate that fails gets ONE automatic repair call with the validator's concrete
                           failure message (repair.repair, 1 round x 1 draw); if the repaired version is not
                           admitted either, the candidate is PARKED with a machine-readable reason code and the
                           validator's message. A parked candidate is not retried, except that a unit whose real
                           instances have at least doubled since it was parked is re-opened (a fresh synthesis from
                           another source unit, with its own single repair), at most ``max_reopens`` times.

Only real captured task instances count anywhere (``TraceStore`` holds episodes of ``run_task``; synthetic practice
never writes there), every record enters the library through ``propose`` (provenance: the logged LLM call) and moves
through ``set_status`` (lifecycle history, integrity anchor, resolvable evidence). No threshold is read from here.

Durability. The state (``<system root>/skills/auto/state.json``: jobs, candidates, spend) is rewritten atomically
after every step and copied into the system checkpoint (``SkillsComponent.save``). ``SWMv2`` re-runs a task that was
killed before its checkpoint and moves the repository back to the checkpoint; ``recover`` therefore puts the
CHECKPOINTED state back in force (nothing later is trusted), drops a candidate's link to a record the library no
longer holds, and re-opens what was in flight. The one thing that survives outside the checkpoint is the append-only
LLM call log: a synthesis or repair request identical to one already answered there is served from the log
(``synthesis.logged_answer``), so a kill between the paid call and the checkpoint does not pay twice. A job is
``done`` at most once; draining a done job is a no-op.

Reason codes of a parked candidate: SYNTHESIS_FAILED, PROVENANCE_REFUSED, STATIC_GATE, L1_FAILED, WRITE_UNEXERCISED,
CONTRACT, HELD, L2_FAILED, RETIRED, ERROR. Events go to ``<root>/skills/events.jsonl`` (kinds ``auto_*``).
"""
from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from typing import Any, Callable

from .discovery import rank_units
from .record import ADMITTED, L2_MIN_INSTANCES

FORMAT = "swm2.skills.auto/1"
POINTS = ("job_enqueued", "candidates_listed", "synth_started", "synth_called", "proposed", "validated",
          "repair_called", "candidate_settled", "job_done")
REASON_CODES = ("SYNTHESIS_FAILED", "PROVENANCE_REFUSED", "STATIC_GATE", "L1_FAILED", "WRITE_UNEXERCISED",
                "CONTRACT", "HELD", "L2_FAILED", "RETIRED", "ERROR")
RUNGS = ("synthesis", "static_gate", "L1", "rules", "contract", "L2")
MAX_INFRA_FAILURES = 3            # API errors (network, provider) on one candidate before it is parked


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
    os.replace(tmp, path)


def _empty() -> dict[str, Any]:
    return {"format": FORMAT, "jobs": {}, "candidates": {}, "retests": {}, "spent_usd": 0.0, "synth_calls": 0, "repair_calls": 0,
            "reused_calls": 0, "budget_exhausted": False}


def classify(summary: dict[str, Any]) -> tuple[str, str, str]:
    """(reason code, the rung where the candidate stopped, the validator's message) of a ladder summary
    (``LadderResult.summary()``) whose record was not admitted at L2."""
    reasons = [str(r) for r in summary.get("reasons") or []]
    msg = "; ".join(reasons)[:1200]
    if summary.get("gate_passed") is False or any(r.startswith("static gate") for r in reasons):
        return "STATIC_GATE", "static_gate", msg or "; ".join(summary.get("rejections") or [])[:1200]
    if any(r.startswith("L1: write call site") for r in reasons):
        return "WRITE_UNEXERCISED", "rules", msg
    if any(r.startswith(("L1 ", "no L1 case")) for r in reasons):
        return "L1_FAILED", "L1", msg
    if any("contract" in r for r in reasons if r.startswith(("held at", "L2 not granted"))):
        return "CONTRACT", "contract", msg
    if any(r.startswith("held at") for r in reasons):
        return "HELD", "rules", msg
    if any(r.startswith(("L2 blocked", "L2 not granted")) for r in reasons):
        return "L2_FAILED", "L2", msg
    return "ERROR", "L1", msg or "the ladder stopped without a reason"


class SkillAcquisition:
    def __init__(self, component: Any, *, max_synth_per_task: int = 1, budget_usd: float = 0.5,
                 min_instances: int = L2_MIN_INSTANCES, use_mining: bool = True, repair_attempts: int = 1,
                 successful_sources_only: bool = False, max_retests: int = 3, max_reopens: int = 2,
                 fault: Callable[[str], None] | None = None, compile: bool = False,  # noqa: A002
                 subfamilies: bool = False) -> None:
        self.c = component
        # SWM3 thick skills: ``compile`` -- deterministic gather / act candidates (compile.py) are proposed and
        # validated first, without any model call; ``subfamilies`` -- decision 1 (a unit is its sub-family)
        self.compile = bool(compile)
        self.subfamilies = bool(subfamilies)
        component.kit.subfamilies = self.subfamilies
        self.max_synth_per_task = int(max_synth_per_task)
        self.budget_usd = float(budget_usd)
        self.min_instances = max(1, int(min_instances))
        self.use_mining = bool(use_mining)
        self.repair_attempts = int(repair_attempts)
        self.successful_sources_only = bool(successful_sources_only)
        self.max_retests = int(max_retests)
        self.max_reopens = int(max_reopens)
        self.fault = fault
        self.dir = Path(component.data) / "auto"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "state.json"
        self.state = self._read()

    # ------------------------------------------------------------------------------------------ durable state
    def _read(self) -> dict[str, Any]:
        try:
            st = json.loads(self.path.read_text())
            if isinstance(st, dict) and st.get("format") == FORMAT:
                return {**_empty(), **st}
        except (OSError, ValueError):
            pass
        return _empty()

    def _write(self) -> None:
        _atomic_write(self.path, self.state)

    def _point(self, name: str) -> None:
        """Fault injection (tests): SWM_SKILLS_AUTO_KILL_AT=<point> kills the process right after that step's
        durable write."""
        if os.environ.get("SWM_SKILLS_AUTO_KILL_AT") == name:
            os.kill(os.getpid(), signal.SIGKILL)
        if self.fault is not None:
            self.fault(name)

    def _event(self, kind: str, **data: Any) -> None:
        self.c._event(kind, **data)

    def snapshot(self) -> dict[str, Any]:
        """What the system checkpoint keeps (``SkillsComponent.save``)."""
        return json.loads(json.dumps(self.state, default=str))

    def recover(self, checkpoint: dict[str, Any] | None = None, *, have_checkpoint: bool = False) -> dict[str, Any]:
        """Bring the durable state in line with the system that was loaded. With a system checkpoint
        (``have_checkpoint``) the state is the checkpointed one (empty if that checkpoint had none): what a killed
        task wrote after it is not trusted. Then every candidate is reconciled with the library."""
        if have_checkpoint:
            self.state = {**_empty(), **(checkpoint or {})}
        reopened, dropped = [], []
        lib = self.c.library
        for key, cd in self.state["candidates"].items():
            name = cd.get("record")
            if name and lib.get(name) is None:
                dropped.append(cd.get("record_id") or name)
                for k in ("record", "record_id", "status"):
                    cd.pop(k, None)
                cd["stage"] = "ready"
            if cd.get("compiled"):
                # a compiled candidate has no model call to reuse: what was in flight is compiled again from the
                # same traces (deterministic), or -- when its candidate record survived -- validated as it is
                if cd.get("stage") in ("validating", "ready", "validate"):
                    cd["stage"] = "validate" if cd.get("record") else "seen"
                    if not cd.get("record"):
                        cd.pop("spec", None)
                    reopened.append(key)
                continue
            if cd.get("stage") in ("synthesizing", "validating", "repairing"):
                cd["stage"] = "ready" if not cd.get("record") else "validate"
                reopened.append(key)
        known = getattr(self.c, "known_episode", None)
        for ep in list(self.state["jobs"]):
            if callable(known) and not known(ep):
                del self.state["jobs"][ep]         # the job of a task the checkpoint does not know: its re-run
        self._write()                              # enqueues it again under the same id
        out = {"reopened": reopened, "dropped_records": dropped,
               "pending_jobs": [e for e, j in self.state["jobs"].items() if j.get("status") != "done"]}
        if reopened or dropped or out["pending_jobs"]:
            self._event("auto_recover", **out)
        return out

    # ------------------------------------------------------------------------------------------ jobs
    def enqueue(self, episode: str, *, learn: bool = True) -> str:
        """One job per captured episode (idempotent). A frozen episode (``learn=False``) gets none."""
        if not learn or not episode:
            return ""
        if episode not in self.state["jobs"]:
            self.state["jobs"][episode] = {"status": "pending", "enqueued": time.time()}
            self._write()
            self._point("job_enqueued")
        return episode

    def drain(self) -> list[dict[str, Any]]:
        out = []
        for ep, job in list(self.state["jobs"].items()):
            if job.get("status") == "done":
                continue
            out.append(self._run(ep))
        return out

    def _run(self, episode: str) -> dict[str, Any]:
        t0 = time.time()
        rep: dict[str, Any] = {"episode": episode, "lifted": [], "synthesized": [], "admitted": [], "parked": [],
                               "deferred": [], "cost_usd": 0.0}
        try:
            self._retest(rep)
            self._lift(rep)
            if self.compile:
                self._compile(rep)
            cands = self.candidates()
            self._merge(cands)
            self._write()
            self._point("candidates_listed")
            n = 0
            for key in [c["key"] for c in cands]:
                cd = self.state["candidates"][key]
                if cd.get("stage") not in ("ready", "validate"):
                    continue
                if cd.get("stage") == "ready":
                    why = self._may_spend(n)
                    if why:
                        rep["deferred"].append({"key": key, "why": why})
                        continue
                    n += 1
                self._acquire(key, rep)
        except Exception as e:  # noqa: BLE001 -- the job never breaks the task: it stays pending for the next drain
            rep["error"] = f"{type(e).__name__}: {e}"[:500]
            self.state["jobs"][episode].update(status="pending", error=rep["error"],
                                               attempts=int(self.state["jobs"][episode].get("attempts", 0)) + 1)
            if self.state["jobs"][episode]["attempts"] >= 3:      # a job that keeps raising is closed, not looped
                self.state["jobs"][episode]["status"] = "done"
            self._write()
            self._event("auto_job", **rep)
            return rep
        rep["cost_usd"] = round(rep["cost_usd"], 6)
        rep["seconds"] = round(time.time() - t0, 2)
        rep["library"] = self.library_counts()
        self.state["jobs"][episode] = {"status": "done", "report": {k: rep[k] for k in (
            "lifted", "synthesized", "admitted", "parked", "deferred", "cost_usd", "seconds", "library")}}
        self._write()
        self._point("job_done")
        self._event("auto_job", **rep)
        return rep

    def _may_spend(self, n_this_job: int) -> str:
        if self.c.llm is None:
            return "no synthesis model"
        if n_this_job >= self.max_synth_per_task:
            return f"at most {self.max_synth_per_task} synthesis call(s) per task"
        if self.state.get("budget_exhausted") or float(self.state["spent_usd"]) >= self.budget_usd:
            return f"run budget for skill acquisition spent ({self.state['spent_usd']:.4f} of {self.budget_usd})"
        return ""

    # ------------------------------------------------------------------------------------------ discovery
    def candidates(self) -> list[dict[str, Any]]:
        """Deterministic candidate list, best first: one per unit key seen in the captured traces, with its real
        instances, the source unit a synthesis call would be given, and the mined pattern (if any) it closes."""
        kit = self.c.kit
        kit._units = None
        units = kit.units()
        by: dict[str, list[Any]] = {}
        for u in units:
            by.setdefault(kit.subkey(u), []).append(u)       # decision 1: one candidate per sub-family
        mined: dict[str, Any] = {}
        if self.use_mining and by:
            known = {u.unit_id: u for u in units}
            try:
                pats = kit.mined(k=40, min_support=self.min_instances)
            except Exception as e:  # noqa: BLE001 -- mining is an ordering aid; units alone still make candidates
                pats = []
                self._event("auto_mining_error", error=f"{type(e).__name__}: {e}"[:300])
            for p in pats:
                occ = p.occurrences[0]
                anchors = [f"{occ['trace_id']}#{i}" for i, s in zip(occ["steps"], p.sigs) if s.startswith("W:")]
                anchors = [a for a in anchors if a in known]
                if anchors and len(p.sigs) > 1:
                    mined.setdefault(kit.subkey(known[anchors[-1]]), p)   # best pattern first (mine() is ranked)
        out = []
        for key, us in by.items():
            inst = sorted({u.instance_ref for u in us})
            ranked = [u for u in rank_units(us) if u.episode_success or not self.successful_sources_only]
            p = mined.get(key)
            src = ranked[0] if ranked else None
            if p is not None:
                occ = p.occurrences[0]
                a = [f"{occ['trace_id']}#{i}" for i, s in zip(occ["steps"], p.sigs) if s.startswith("W:")]
                src = next((u for u in us if u.unit_id == a[-1]), src)
            out.append({"key": key, "unit_key": us[0].key, "instances": inst, "n_instances": len(inst),
                        "readback": us[0].has_readback,
                        "source_unit": src.unit_id if src is not None else "",
                        "sources": [u.unit_id for u in ranked][:12],
                        "pattern": p.pattern_id if p is not None else "",
                        "pattern_len": len(p.sigs) if p is not None else 1,
                        "score": float(p.score) if p is not None else 0.0})
        out.sort(key=lambda c: (-int(c["readback"]), -c["score"], -c["n_instances"], c["key"]))
        return out

    def _merge(self, cands: list[dict[str, Any]]) -> None:
        """Fold the fresh candidate list into the durable table (stage transitions seen -> pending -> ready)."""
        have = self.c.kit._skills_by_key()
        table = self.state["candidates"]
        if self.subfamilies:
            # decision 1: a key that has since been split into sub-families (or merged back) is no candidate any
            # more; its entry is kept, marked, and never paid for
            now = {c["key"] for c in cands}
            for key, cd in table.items():
                if key not in now and not cd.get("compiled") and not cd.get("record") and \
                        cd.get("stage") in ("seen", "pending", "ready", "covered"):
                    cd["stage"] = "regrouped"
        for c in cands:
            cd = table.setdefault(c["key"], {"key": c["key"], "stage": "seen", "first_seen": time.time(),
                                             "infra_failures": 0, "repairs": 0, "rungs": {}})
            cd.update(instances=c["instances"], n_instances=c["n_instances"], readback=c["readback"],
                      pattern=c["pattern"], pattern_len=c["pattern_len"])
            if cd["stage"] == "regrouped":
                cd["stage"] = "seen"
            # decision 4 (one active skill per unit): an admitted skill for this sub-family, or a FAMILY-LEVEL one
            # for its whole key (a compiled act skill: every field is a parameter), covers the candidate; and while
            # a compiled act candidate for the key is on its way, no model call is spent on the unit
            ukey = str(c.get("unit_key") or c["key"])
            existing = [x for x in have.get(c["key"], []) if x.get("status") in ADMITTED] + \
                ([x for x in have.get(ukey, []) if x.get("status") in ADMITTED and x.get("family_level")]
                 if ukey != c["key"] else [])
            comp = table.get("act:" + ukey)
            if cd["stage"] in ("seen", "pending", "ready") and not cd.get("record") and comp is not None \
                    and comp.get("stage") != "parked":
                cd.update(stage="covered", covered_by="act:" + ukey)
                continue
            if cd["stage"] == "covered" and str(cd.get("covered_by", "")).startswith("act:") and \
                    (comp is None or comp.get("stage") == "parked"):
                cd["stage"] = "seen"                       # the compiled route failed: the model may try this unit
            if cd["stage"] in ("seen", "pending"):
                if existing and not cd.get("record"):
                    cd.update(stage="covered", covered_by=existing[0]["record_id"])   # e.g. the learner's own tools
                elif c["n_instances"] >= self.min_instances and c["source_unit"]:
                    cd.update(stage="ready", source_unit=c["source_unit"])
                elif c["n_instances"] >= self.min_instances - 1:
                    cd["stage"] = "pending"
            elif cd["stage"] == "ready" and c["source_unit"]:
                cd["source_unit"] = c["source_unit"]
            elif cd["stage"] == "parked" and self._may_reopen(cd, c):
                # NEW EVIDENCE: the unit has at least twice the real instances it had when it was parked. One more
                # synthesis (from another source unit when there is one) with its own single repair; at most
                # ``max_reopens`` times per unit. The parked version stays in the library as it is.
                tried = list(cd.get("tried_sources") or []) + [cd.get("source_unit")]
                src = next((u for u in c.get("sources") or [] if u not in tried), c["source_unit"])
                cd.setdefault("parked_history", []).append({**(cd.get("failure") or {}), "rung": cd.get("failed_rung"),
                                                            "record_id": cd.get("record_id"),
                                                            "n_instances": cd.get("parked_at")})
                for k in ("record", "record_id", "status", "failure", "failed_rung", "repair", "note"):
                    cd.pop(k, None)
                cd.update(stage="ready", source_unit=src, tried_sources=[t for t in tried if t], attempts=0,
                          repairs=0, rungs={}, reopens=int(cd.get("reopens", 0)) + 1, pattern="")
                self._event("auto_reopened", key=cd["key"], reopens=cd["reopens"], n_instances=c["n_instances"],
                            source_unit=src)

    # ------------------------------------------------------------------------------------------ compile (no LLM)
    def _compile(self, rep: dict[str, Any]) -> None:
        """SWM3 thick skills. Every deterministically compiled candidate (``SkillsKit.compiled_candidates``: gather
        skills from the recurring lookups, act skills from the recurring decision writes) is proposed and taken
        through the SAME ladder as a model-written one (``SkillsKit.admit``); nothing is paid. Keys ``gather:<root
        operation>`` and ``act:<unit key>`` in the candidate table (``compiled`` = its kind).

        One active skill per unit, supersession only after the ladder (decision 4): a unit whose spec changed (more
        lookups with support, a new allowed value) gets a NEW VERSION only when the new spec is thicker than the
        admitted one and the unit has at least two more real instances than when that one was compiled; the old
        version stays in service until the new one is admitted at least as high (``SkillLibrary.set_status``)."""
        kit, lib = self.c.kit, self.c.library
        kit._units = None
        table = self.state["candidates"]
        for cand in kit.compiled_candidates(min_support=self.min_instances):
            key = cand["ckey"]
            cd = table.setdefault(key, {"key": key, "stage": "seen", "compiled": cand["kind"],
                                        "first_seen": time.time(), "rungs": {}, "repairs": 0, "infra_failures": 0})
            cd.update(n_instances=cand["n_instances"], thickness=cand["thickness"])
            stage, same = cd.get("stage"), cd.get("spec") == cand["digest"]
            name = cand["spec"]["name"]
            if cand["n_instances"] < self.min_instances + 1:
                cd["stage"] = "waiting" if stage in ("seen", "waiting") else stage
                continue                                   # the L1 source and two other instances are needed
            if stage in ("admitted", "admitted_L1"):
                grown = cand["n_instances"] >= int(cd.get("spec_n") or 0) + 2
                if same or not grown or cand["thickness"] <= int(cd.get("spec_thickness") or 0):
                    continue
            elif stage == "parked":
                if same or cand["n_instances"] < int(cd.get("parked_at") or 0) + 2 \
                        or int(cd.get("reopens", 0)) >= self.max_reopens + 2:
                    continue
                cd["reopens"] = int(cd.get("reopens", 0)) + 1
                cd.setdefault("parked_history", []).append({**(cd.get("failure") or {}), "spec": cd.get("spec")})
            prev = {k: cd.get(k) for k in ("record", "record_id", "status", "stage", "route", "spec")} \
                if stage in ("admitted", "admitted_L1") else None
            try:
                held = lib._by_id(str(cd.get("record_id"))) if stage == "validate" and same else None
                if held is not None and held.status == "candidate":
                    out = {"ok": True, "name": held.name, "record_id": held.record_id}   # proposed before a restart
                elif held is not None and held.status in ADMITTED:
                    cd.update(stage="admitted" if held.status in ("admitted_L2", "trusted") else "admitted_L1",
                              status=held.status, route=held.route_default)
                    continue
                else:
                    out = kit.propose_compiled(cand)
                if not out.get("ok"):
                    code = "PROVENANCE_REFUSED" if "Provenance" in str(out.get("error")) else "SYNTHESIS_FAILED"
                    if prev is None:
                        self._park(cd, code, str(out.get("error"))[:600], rep, rung="synthesis")
                    continue
                cd.update(stage="validating", record=out["name"], record_id=out["record_id"], spec=cand["digest"],
                          spec_n=cand["n_instances"], spec_thickness=cand["thickness"], rungs={"synthesis": "pass"})
                for k in ("failure", "failed_rung", "note"):
                    cd.pop(k, None)
                rep["synthesized"].append({"key": key, "record_id": out["record_id"], "cost_usd": 0.0,
                                           "compiled": cand["kind"]})
                self._write()
                self._point("proposed")
                rec = lib.get(name)
                summary = kit.admit(name, int(out["record_id"].rsplit("-v", 1)[1]))
                rec = lib.get(name, int(out["record_id"].rsplit("-v", 1)[1])) or rec
                self._rungs(cd, kit.last_ladder if summary.get("ok") else None, rec.status)
                cd.update(status=rec.status, record_id=rec.record_id)
                self._write()
                self._point("validated")
                if rec.status in ADMITTED and (cd.get("rungs") or {}).get("L2") != "fail":
                    if prev is not None and rec.status == "admitted_L1" and prev.get("status") != "admitted_L1":
                        # the thicker version did not reach the level of the one in service: that one stays
                        cd.update({**{k: v for k, v in prev.items() if v is not None}, "superseded_attempt": {
                            "record_id": rec.record_id, "status": rec.status}})
                        self._write()
                        continue
                    cd.update(stage="admitted" if rec.status in ("admitted_L2", "trusted") else "admitted_L1",
                              record=rec.name, route=rec.route_default)
                    rep["admitted"].append({"record_id": rec.record_id, "status": rec.status,
                                            "route": rec.route_default, "via": "compile", "kind": cand["kind"]})
                    self._write()
                    self._point("candidate_settled")
                    self._event("auto_admitted", key=key, record_id=rec.record_id, status=rec.status,
                                route=rec.route_default, instances=cand["n_instances"], compiled=cand["kind"])
                    continue
                code, rung, msg = classify(summary) if summary.get("ok") else \
                    ("ERROR", "static_gate", str(summary.get("error"))[:600])
                if prev is not None:                       # the version in service stays; the attempt is recorded
                    cd.update({**{k: v for k, v in prev.items() if v is not None}, "spec_n": cand["n_instances"],
                               "superseded_attempt": {"record_id": rec.record_id, "code": code, "message": msg[:300]}})
                    self._write()
                    self._event("auto_parked", key=key, code=code, rung=rung, record_id=rec.record_id,
                                message=msg[:600], kept=prev.get("record_id"))
                else:
                    self._park(cd, code, msg, rep, rung=rung)
            except Exception as e:  # noqa: BLE001 -- one candidate's failure is recorded on it; the job goes on
                if prev is not None:
                    cd.update({k: v for k, v in prev.items() if v is not None})
                    self._write()
                else:
                    self._park(cd, "ERROR", f"{type(e).__name__}: {e}"[:600], rep, rung="synthesis")

    def _may_reopen(self, cd: dict[str, Any], c: dict[str, Any]) -> bool:
        code = (cd.get("failure") or {}).get("code")
        if code not in ("SYNTHESIS_FAILED", "STATIC_GATE", "L1_FAILED", "WRITE_UNEXERCISED", "CONTRACT", "HELD"):
            return False                           # an admitted_L1 record with a failing L2 case, a retired skill,
        if int(cd.get("reopens", 0)) >= self.max_reopens or not c.get("source_unit"):     # an error: stay parked
            return False
        return int(c["n_instances"]) >= 2 * max(1, int(cd.get("parked_at") or 1))

    # ------------------------------------------------------------------------------------------ retest
    def _retest(self, rep: dict[str, Any]) -> None:
        """A version quarantined ONLY because the episode it was used in did not succeed -- its own run was ok, its
        read-backs held and its contract's postconditions were checked TRUE (quarantine code USE_FAILED without a
        failure of the use itself) -- is retested now on its regression cases (``maintain.recover``: the recovery
        the L3 hook runs every K tasks, same cases, same verdict rule) instead of waiting out of service until the
        next L3. At most ``max_retests`` CONSECUTIVE such quarantines per version (the count starts again after a
        verified use in a successful episode); after that it stays out of service until L3. A use whose own checks
        failed is never retested here."""
        if self.max_retests <= 0:
            return
        from .maintain import recover
        counts = self.state.setdefault("retests", {})
        for rec in self.c.library.records(["suspect"]):
            q = rec.meta.get("quarantine") or {}
            last = next((e for e in reversed(rec.evidence) if e.level == "L3"), None)
            d = (last.detail if last is not None else {}) or {}
            own_ok = bool(d.get("ok")) and d.get("post") == "TRUE" and d.get("readbacks_hold") is not False \
                and not d.get("failure") and not d.get("contract_violations")
            if q.get("code") != "USE_FAILED" or (q.get("detail") or {}).get("failure") or last is None \
                    or last.verdict != "fail" or not own_ok or rec.meta.get("contract_violation"):
                continue
            c = counts.get(rec.record_id)
            c = c if isinstance(c, dict) else {"n": 0, "uses_ok": 0, "total": 0}
            if int(rec.uses_ok) > int(c["uses_ok"]):          # a verified use in a successful episode since then:
                c.update(n=0, uses_ok=int(rec.uses_ok))       # the strikes are consecutive ones
            if int(c["n"]) >= self.max_retests:
                counts[rec.record_id] = c
                continue
            c.update(n=int(c["n"]) + 1, total=int(c["total"]) + 1)
            counts[rec.record_id] = c
            with self.c._author("learner/L3"):
                new, fails = recover(self.c.library, rec, self.c.validator)
            row = {"record_id": rec.record_id, "status": new.status, "retest": c["n"], "retests_total": c["total"],
                   "fails": [str(f)[:200] for f in fails][:3]}
            rep.setdefault("retested", []).append(row)
            self._write()
            self._event("auto_retest", **row)

    # ------------------------------------------------------------------------------------------ lift
    def _lift(self, rep: dict[str, Any]) -> None:
        """New real instances for records that are admitted_L1 (LLM-free; any failure leaves the record as it was)."""
        kit = self.c.kit
        kit._units = None
        for rec in self.c.library.records(["admitted_L1"]):
            cd = next((x for x in self.state["candidates"].values() if x.get("record") == rec.name), None)
            if cd is None or cd.get("stage") == "parked" or int(cd.get("lift_blocked", 0)) >= 2:
                continue
            try:
                out = kit.lift(rec.name, rec.version)
            except Exception as e:  # noqa: BLE001 -- e.g. the source unit is not in the trace store any more
                out = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
            if not out.get("ok") or out.get("lift") == "no new L2 case":
                continue
            now = self.c.library.get(rec.name, rec.version)
            status = now.status if now is not None else rec.status
            row = {"record_id": rec.record_id, "status": status, "lift": out.get("lift"),
                   "reasons": [str(r)[:300] for r in out.get("reasons") or []][:3]}
            rep["lifted"].append(row)
            cd.update(status=status, lifted=int(cd.get("lifted", 0)) + 1)
            if str(out.get("lift", "")).startswith("blocked"):
                cd["lift_blocked"] = int(cd.get("lift_blocked", 0)) + 1
            cd.setdefault("rungs", {})["L2"] = "pass" if status == "admitted_L2" else \
                ("fail" if str(out.get("lift", "")).startswith("blocked") or any(
                    str(r).startswith("L2 blocked") for r in out.get("reasons") or []) else "short")
            if status == "admitted_L2":
                cd.update(stage="admitted", route=now.route_default if now is not None else "")
                rep["admitted"].append({"record_id": rec.record_id, "status": status, "via": "lift",
                                        "route": cd["route"]})
            self._write()
            self._event("auto_lift", **row)
            if status == "admitted_L2" and now is not None:
                try:
                    self._upgrade_advise(cd, now, rep)
                except Exception as e:  # noqa: BLE001 -- the admitted version stays as it is
                    self._event("auto_error", error=f"advise repair: {type(e).__name__}: {e}"[:300])
            if cd["rungs"]["L2"] == "fail" and not str(out.get("lift", "")).startswith("blocked") \
                    and now is not None and status == "admitted_L1":
                # the new real instance is a FAILING L2 case of this version: the validator's message goes to the
                # one repair the candidate is allowed (if it is not spent and the budget allows), else it is parked
                msg = "; ".join(str(r) for r in out.get("reasons") or [])[:1200]
                cd.update(failed_rung="L2", failure={"code": "L2_FAILED", "message": msg})
                kit.reuse_calls = True
                try:
                    if cd.get("compiled") or int(cd.get("repairs", 0)) >= self.repair_attempts or self._may_spend(0):
                        # (a compiled record is never handed to the model for repair: its code is its spec's)
                        self._settle_admitted(cd, now, rep, note=f"L2_FAILED: {msg}")
                    else:
                        self._repair(cd, now, kit.last_ladder, "L2_FAILED", "L2", msg, rep)
                except Exception as e:  # noqa: BLE001
                    self._park(cd, "ERROR", f"{type(e).__name__}: {e}"[:600], rep, rung="L2")
                finally:
                    kit.reuse_calls = False

    # ------------------------------------------------------------------------------------------ one candidate
    def _acquire(self, key: str, rep: dict[str, Any]) -> None:
        kit = self.c.kit
        cd = self.state["candidates"][key]
        # a re-opened candidate asks the model again even when its prompt is the one already answered (that answer
        # is the version that was parked); otherwise an identical logged request is served from the log
        kit.reuse_calls = not cd.get("reopens")
        kit.default_unbound_optionals = True
        try:
            if cd["stage"] == "ready":
                cd.update(stage="synthesizing", attempts=int(cd.get("attempts", 0)) + 1)
                self._write()
                self._point("synth_started")
                n_before = len(self.c.log.all())
                out = (kit.synthesize_mined(cd["pattern"], min_support=self.min_instances) if cd.get("pattern")
                       else kit.synthesize(cd["source_unit"]))
                if not out.get("ok") and cd.get("pattern") and "no mined pattern" in str(out.get("error", "")):
                    out = kit.synthesize(cd["source_unit"])
                cost = float(out.get("cost") or 0.0)
                fresh = len(self.c.log.all()) > n_before
                self.state["spent_usd"] = round(float(self.state["spent_usd"]) + cost, 6)
                self.state["synth_calls" if fresh else "reused_calls"] += 1
                rep["cost_usd"] += cost
                self._write()
                self._point("synth_called")
                if not out.get("ok"):
                    self._synth_failed(cd, out, rep)
                    return
                cd.update(stage="validate", record=out["name"], record_id=out["record_id"],
                          synth_call=(out.get("calls") or [""])[-1])
                cd.setdefault("rungs", {})["synthesis"] = "pass"
                rep["synthesized"].append({"key": key, "record_id": out["record_id"], "cost_usd": cost,
                                           "reused_logged_call": not fresh})
                self._write()
                self._point("proposed")
            self._validate(cd, rep)
        except Exception as e:  # noqa: BLE001 -- one candidate's failure is recorded on it; the job goes on
            self._park(cd, "ERROR", f"{type(e).__name__}: {e}"[:600], rep, rung=cd.get("failed_rung") or "synthesis")
        finally:
            kit.reuse_calls = False
            kit.default_unbound_optionals = False

    def _synth_failed(self, cd: dict[str, Any], out: dict[str, Any], rep: dict[str, Any]) -> None:
        err = str(out.get("error") or "")
        if "BudgetExceeded" in err:
            cd["stage"] = "ready"
            cd["attempts"] = max(0, int(cd.get("attempts", 1)) - 1)
            self.state["budget_exhausted"] = True
            rep["deferred"].append({"key": cd["key"], "why": "the model's own spending cap was reached"})
            self._write()
            return
        if err.startswith("truncated or unparsable") or "not derivable" in err or "no mined pattern" in err \
                or "no write that is an effect unit" in err:
            # the model answered and the answer is not a skill: one more attempt on a later job, then parked
            if int(cd.get("attempts", 1)) >= 2:
                self._park(cd, "SYNTHESIS_FAILED", err, rep, rung="synthesis")
            else:
                cd["stage"] = "ready"
                self._write()
            return
        if "ProvenanceError" in err or "provenance" in err:
            self._park(cd, "PROVENANCE_REFUSED", err, rep, rung="synthesis")
            return
        # an API / network error: infrastructure, not a result (the attempt is not counted)
        cd["attempts"] = max(0, int(cd.get("attempts", 1)) - 1)
        cd["infra_failures"] = int(cd.get("infra_failures", 0)) + 1
        cd["last_infra_error"] = err[:300]
        if cd["infra_failures"] >= MAX_INFRA_FAILURES:
            self._park(cd, "SYNTHESIS_FAILED", f"{cd['infra_failures']} API failures: {err}", rep, rung="synthesis")
        else:
            cd["stage"] = "ready"
            rep["deferred"].append({"key": cd["key"], "why": "infrastructure: " + err[:160]})
            self._write()

    def _rungs(self, cd: dict[str, Any], ladder: Any, status: str) -> None:
        """Per-rung outcome of the last ladder run, for the "where do candidates die" count."""
        r = cd.setdefault("rungs", {})
        if ladder is None:
            return
        gate = ladder.gate or {}
        r["static_gate"] = "pass" if gate.get("passed") else "fail"
        if ladder.l1:
            r["L1"] = "pass" if all(c.verdict == "pass" for c in ladder.l1) else "fail"
        reasons = [str(x) for x in ladder.reasons]
        if status in ADMITTED:
            r["rules"] = r["contract"] = "pass"
        elif r.get("L1") == "pass":
            r["contract"] = "fail" if any("contract" in x for x in reasons) else r.get("contract", "pass")
            r["rules"] = "fail" if any(x.startswith(("held at", "L1: write call site")) and "contract" not in x
                                       for x in reasons) else "pass"
        if ladder.l2:
            bad = [c for c in ladder.l2 if c.verdict == "fail"]
            r["L2"] = "fail" if bad or any(x.startswith("L2 not granted") for x in reasons) else \
                ("pass" if status == "admitted_L2" else "short")
            cd["l2_cases"] = {"pass": sum(1 for c in ladder.l2 if c.verdict == "pass"), "fail": len(bad),
                              "inconclusive": sum(1 for c in ladder.l2 if c.verdict not in ("pass", "fail"))}

    def _validate(self, cd: dict[str, Any], rep: dict[str, Any]) -> None:
        kit, lib = self.c.kit, self.c.library
        name = cd["record"]
        rec = lib.get(name)
        if rec is None:
            cd.update(stage="ready")
            cd.pop("record", None)
            self._write()
            return
        if rec.status == "candidate":
            cd["stage"] = "validating"
            self._write()
            summary = kit.admit(name, rec.version)
            ladder = kit.last_ladder if summary.get("ok") else None
            if not summary.get("ok"):
                self._park(cd, "ERROR", str(summary.get("error"))[:600], rep, rung="static_gate")
                return
            rec = lib.get(name, rec.version) or rec
            self._rungs(cd, ladder, rec.status)
        else:
            summary, ladder = {"reasons": [], "status": rec.status}, None
        cd.update(status=rec.status, record_id=rec.record_id)
        self._write()
        self._point("validated")
        failing_l2 = (cd.get("rungs") or {}).get("L2") == "fail"
        if rec.status in ADMITTED and not failing_l2:
            self._settle_admitted(cd, rec, rep)
            return
        code, rung, msg = classify(summary) if not (rec.status in ADMITTED and failing_l2) else \
            ("L2_FAILED", "L2", "; ".join(str(x) for x in summary.get("reasons") or [])[:1200])
        cd.update(failed_rung=rung, failure={"code": code, "message": msg})
        if int(cd.get("repairs", 0)) >= self.repair_attempts or self._may_spend(0):
            why = "" if int(cd.get("repairs", 0)) >= self.repair_attempts else f" (no repair: {self._may_spend(0)})"
            if rec.status in ADMITTED:
                self._settle_admitted(cd, rec, rep, note=f"{code}: {msg}{why}")
            else:
                self._park(cd, code, msg + why, rep, rung=rung)
            return
        self._repair(cd, rec, ladder, code, rung, msg, rep)

    def _repair(self, cd: dict[str, Any], rec: Any, ladder: Any, code: str, rung: str, msg: str,
                rep: dict[str, Any]) -> None:
        """ONE repair call with the validator's message; the repaired version goes through the same ladder."""
        from .repair import repair
        kit = self.c.kit
        cd.update(stage="repairing", repairs=int(cd.get("repairs", 0)) + 1)
        self._write()
        failing = [r for r in ((ladder.l1 + ladder.l2) if ladder is not None else []) if r.verdict != "pass"]
        unit_id = rec.meta.get("unit")
        traces = []
        if unit_id and not str(unit_id).startswith("seq:"):
            try:
                traces = [kit.traces.get(kit.unit(unit_id).trace_id)]
            except KeyError:
                traces = []
        n_before = len(self.c.log.all())
        out = repair(self.c.llm, self.c.log, self.c.library, rec, failing, self.c.validator,
                     learner_run=kit.learner_run, traces=traces, mode=kit.mode, l2_cases=kit.l2_cases(rec),
                     rounds=1, draws=1, budget=kit.budget, retry_budget=kit.retry_budget,
                     extra_failures=f"Validator ({code} at rung {rung}): {msg}", reuse=True)
        fresh = len(self.c.log.all()) > n_before
        self.state["spent_usd"] = round(float(self.state["spent_usd"]) + float(out.cost_usd), 6)
        if fresh or out.attempts:
            self.state["repair_calls" if fresh else "reused_calls"] += 1
        rep["cost_usd"] += float(out.cost_usd)
        cd["repair"] = {"attempts": out.attempts[:4], "retired": out.retired,
                        "fixed": out.fixed.record_id if out.fixed is not None else None}
        self._write()
        self._point("repair_called")
        if out.fixed is not None:
            kit.unit_of[out.fixed.name] = str(unit_id or "")
            cd.update(record=out.fixed.name, record_id=out.fixed.record_id, status=out.fixed.status)
            l2 = [e.verdict for e in out.fixed.evidence if e.level == "L2" and e.case and e.case != "parameters"]
            cd.setdefault("rungs", {}).update({"static_gate": "pass", "L1": "pass", "rules": "pass",
                                               "contract": "pass",
                                               "L2": "pass" if out.fixed.status in ("admitted_L2", "trusted") else
                                               ("fail" if "fail" in l2 else "short")})
            cd.pop("failure", None)
            cd.pop("failed_rung", None)
            self._settle_admitted(cd, out.fixed, rep, note="after one repair")
            return
        if out.retired:
            self._park(cd, "RETIRED", "the repair budget of the skill is spent (third repair retires it)", rep,
                       rung=rung)
            return
        last = (out.attempts or [{}])[-1]
        detail = "; ".join(str(x) for x in last.get("reasons") or []) or str(last.get("error") or last.get("status"))
        if rec.status in ADMITTED:
            self._settle_admitted(cd, self.c.library.get(rec.name, rec.version) or rec, rep,
                                  note=f"{code}: {msg} | repair not admitted: {detail}"[:1200])
        else:
            self._park(cd, code, f"{msg} | after one repair: {detail}"[:1500], rep, rung=rung)

    ADVISE_MSG = ("the skill passed every case but can only be shown as advice, never executed: no check() is a "
                  "read-back of its write. A read-back check compares a value read AFTER the write, from the object "
                  "that was written, with (a) a value sent in that write (==) or (b) the same field read BEFORE the "
                  "write (!=); a comparison with a constant does not count. Keep the behaviour and the parameters; "
                  "add or change the check accordingly.")

    def _upgrade_advise(self, cd: dict[str, Any], rec: Any, rep: dict[str, Any]) -> bool:
        """An ``admitted_L2`` version that is routed ``advise`` only because none of its checks is a read-back of
        its write (record.route_for: such a skill is never executed) gets the candidate's ONE repair with exactly
        that message, when the environment does offer a read-back for the write. The repaired version replaces it
        only if it is itself admitted at L2 through the whole ladder. -> whether a repair was attempted."""
        if rec.status != "admitted_L2" or rec.route_default != "advise" or cd.get("advise_repair") \
                or cd.get("compiled"):
            return False
        if int(cd.get("repairs", 0)) >= self.repair_attempts or self._may_spend(0):
            return False
        if not any(self.c.adapter.has_readback(e.catalogue_id) for e in rec.writes() if e.catalogue_id):
            return False
        cd["advise_repair"] = True
        self.c.kit.reuse_calls = True
        try:
            self._repair(cd, rec, None, "ADVISE_ONLY", "rules", self.ADVISE_MSG, rep)
        finally:
            self.c.kit.reuse_calls = False
        return True

    def _settle_admitted(self, cd: dict[str, Any], rec: Any, rep: dict[str, Any], note: str = "") -> None:
        if not note and self._upgrade_advise(cd, rec, rep):
            return
        cd.update(stage="admitted" if rec.status in ("admitted_L2", "trusted") else "admitted_L1",
                  status=rec.status, record=rec.name, record_id=rec.record_id, route=rec.route_default)
        if note:
            cd["note"] = note[:1500]
        if rec.status == "admitted_L1" and (cd.get("rungs") or {}).get("L2") == "fail":
            cd["stage"] = "parked"                 # admitted_L1 (advise) with a failing L2 case: no further lift
            cd["failure"] = {"code": "L2_FAILED", "message": note[:1200]}
            rep["parked"].append({"key": cd["key"], "code": "L2_FAILED", "record_id": rec.record_id,
                                  "status": rec.status, "message": note[:300]})
        rep["admitted"].append({"record_id": rec.record_id, "status": rec.status, "route": rec.route_default,
                                "via": "repair" if "repair" in note else "admit"})
        self._write()
        self._point("candidate_settled")
        self._event("auto_admitted", key=cd["key"], record_id=rec.record_id, status=rec.status,
                    route=rec.route_default, instances=cd.get("n_instances"), note=note[:300])

    def _park(self, cd: dict[str, Any], code: str, message: str, rep: dict[str, Any], *, rung: str) -> None:
        cd.update(stage="parked", failure={"code": code, "message": message[:1500]}, failed_rung=rung,
                  parked_at=int(cd.get("n_instances") or 0))
        cd.setdefault("rungs", {}).setdefault(rung, "fail")
        rep["parked"].append({"key": cd["key"], "code": code, "rung": rung, "record_id": cd.get("record_id"),
                              "message": message[:300]})
        self._write()
        self._point("candidate_settled")
        self._event("auto_parked", key=cd["key"], code=code, rung=rung, record_id=cd.get("record_id"),
                    message=message[:1500])

    # ------------------------------------------------------------------------------------------ reporting
    def library_counts(self) -> dict[str, int]:
        from .record import STATUSES
        recs = self.c.library.records()
        out = {s: sum(1 for r in recs if r.status == s) for s in STATUSES}
        out["executable"] = sum(1 for r in recs if r.status in ADMITTED and r.route_default == "execute")
        return out

    def status(self) -> dict[str, Any]:
        """Counts for reports: candidates by stage, parked by reason code, outcomes per rung, spend."""
        cands = list(self.state["candidates"].values())
        by_stage: dict[str, int] = {}
        by_code: dict[str, int] = {}
        rungs = {r: {"pass": 0, "fail": 0, "short": 0} for r in RUNGS}
        for c in cands:
            by_stage[c.get("stage", "?")] = by_stage.get(c.get("stage", "?"), 0) + 1
            if c.get("stage") == "parked":
                code = (c.get("failure") or {}).get("code", "?")
                by_code[code] = by_code.get(code, 0) + 1
            for r, v in (c.get("rungs") or {}).items():
                if r in rungs and v in rungs[r]:
                    rungs[r][v] += 1
        return {"candidates": len(cands), "by_stage": by_stage, "parked_by_code": by_code, "rungs": rungs,
                "compiled": {k: {"candidates": sum(1 for c in cands if c.get("compiled") == k),
                                 "admitted": sum(1 for c in cands if c.get("compiled") == k
                                                 and c.get("stage") == "admitted")} for k in ("gather", "act")},
                "synthesized": sum(1 for c in cands if (c.get("rungs") or {}).get("synthesis") == "pass"),
                "admitted": {s: sum(1 for c in cands if c.get("status") == s)
                             for s in ("admitted_L1", "admitted_L2", "trusted")},
                "parked": [{"key": c["key"], "code": (c.get("failure") or {}).get("code"),
                            "rung": c.get("failed_rung"), "message": (c.get("failure") or {}).get("message", "")[:400],
                            "record_id": c.get("record_id")} for c in cands if c.get("stage") == "parked"],
                "jobs": {"done": sum(1 for j in self.state["jobs"].values() if j.get("status") == "done"),
                         "pending": sum(1 for j in self.state["jobs"].values() if j.get("status") != "done")},
                "spent_usd": self.state["spent_usd"], "budget_usd": self.budget_usd,
                "synth_calls": self.state["synth_calls"], "repair_calls": self.state["repair_calls"],
                "reused_calls": self.state["reused_calls"], "budget_exhausted": self.state["budget_exhausted"],
                "library": self.library_counts()}


__all__ = ["SkillAcquisition", "classify", "POINTS", "REASON_CODES", "RUNGS", "FORMAT"]
