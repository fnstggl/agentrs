"""The skills component for the SWMv2 slot (swm2/core/skills_slot.py): ``make_component(root)``.

The slot calls ``make_component(<sysroot>/ckpt/skills)`` inside ``SWMv2.__init__``. At that point there is no LLM,
no knowledge repository handle and no environment the component could use. So the component starts DORMANT and
behaves exactly like ``NullSkills``: name "null", no plugin, no tools, ``regress()`` reports component "null", and
the null digest. It comes alive with

    swm = SWMv2(root, ...)
    swm.skills.bind(swm, llm=<synthesis model>, dev=<dev env>, run_id="p2dev_...")

``bind`` adds the following:

* **Library.** It lives in the system's ONE knowledge repository (``swm.repo``). Skills are entries of kind "skill".
  Commits are authored "learner/L2" (synthesis, admission) or "learner/L3" (regression, use evidence).
* **Append-only logs** in ``<sysroot>/skills/``:
  - ``llm_calls.jsonl``: the hash-chained call log of synthesis and repair calls;
  - ``audit.jsonl``: the harness audit channel, never read by a gate;
  - ``traces.jsonl``: one captured episode trace per line;
  - ``events.jsonl``: capture, use, settle, regress and bind events, in order.
* **Hooks.**
  - ``on_episode``: captures the episode's trace (instance ref = the dev task ref; AB: development tasks only), then
    settles the episode's skill uses as L3 evidence (``SkillsPlugin.settle``).
  - ``plugin(task)``: a ``SkillsPlugin`` with admitted skills only. It prints their evidence and routes them: advise
    at admitted_L1 or with request-equivalence posts, execute at admitted_L2+ with a read-back post.
  - ``learner_tools(lc)``: the L2 tools ``skill_candidates``, ``skill_synthesize``, ``skill_admit``,
    ``skill_repair`` and ``skill_status``. Synthesis uses the bound model; every call is logged and its id goes
    into the record's provenance.
  - ``regress()``: the L3 hook. It re-runs every admitted skill's regression cases on fresh instances at the
    current stream time (drift shows up here), marks failing skills suspect, and retests skills that were already
    suspect.
* **Persistence.** ``save(dir)`` / ``load(dir)`` write and read a manifest: how many traces the checkpoint covers,
  plus the digest. The library is restored with the repository. Trace lines appended after a checkpoint (a task
  killed mid-way) are ignored on resume, and nothing is deleted.
* ``digest()`` covers the admitted skill set: record id, status, route and code digest (criterion I).
* ``evidence_report()``: a skill counts as LEARNED only if its LLM call is ledger-verified "live". Fake-model skills
  (mechanics runs, ``allow_fake``) are listed and never counted.
* **SWM3 revalidation.** ``bind`` compares every admitted record with the environment it is bound to: the skill
  backend family it was validated under (nsbox vs the interpreter), the interface hash of its contract (the
  operation schemas it relies on) and its dependencies. A record that no longer matches is QUEUED
  (``library.queue_revalidation``; it keeps its status but the plugin does not execute it) and -- unless
  ``revalidate_on_bind=False`` -- its L1 / L2 regression cases are re-run at once (``admission.revalidate``): pass
  -> back in service under the new backend / interface; fail -> quarantined, and the version it superseded is
  rolled back. ``regress()`` processes whatever is still queued (e.g. queued by the plugin during an episode)
  before its regular regression. So a library validated elsewhere is revalidated, not silently non-executable.
* **SWM3 flags** (``bind``): ``planner_tool`` (default False: the ``skill_plan`` composition tool is offered to the
  executor), ``enforce_contract`` (default True), ``smap`` (the task-local structural-map overlay, or a callable
  returning it).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
from typing import Any

from .admission import AuditLog, Validator
from .capture import Trace, TraceStore, from_episode
from .learner_tools import SkillsKit
from .library import SkillLibrary
from .llmlog import LLMCallLog, origin_of
from .maintain import recover, rerun
from .plugin import SkillsPlugin
from .record import ADMITTED, STATUSES

NULL_DIGEST = hashlib.sha256(b"null-skills").hexdigest()[:16]     # = swm2.core.skills_slot.NullSkills().digest()


class SkillsComponent:
    def __init__(self, root: str | Path) -> None:
        self.ckpt_root = Path(root)
        self.name = "null"                      # dormant: identical to NullSkills until bind()
        self.bound = False
        self.system: Any = None
        self._manifest: dict[str, Any] = {}
        self._plugin: SkillsPlugin | None = None

    # ================================================================================================= binding
    def bind(self, system: Any, *, llm: Any = None, dev: Any = None, adapter: Any = None, run_id: str = "",
             allow_fake: bool | None = None, ledger: Any = None, max_l2: int = 3, plugin_k: int = 8,
             data_dir: str | Path | None = None, planner_tool: bool = False, enforce_contract: bool = True,
             revalidate_on_bind: bool = True, smap: Any = None) -> "SkillsComponent":
        """Attach to a running system. ``llm``: the synthesis/repair model (default: the system's learner model).
        ``allow_fake``: default True exactly when that model is a fake (mechanics runs)."""
        from .adapters import adapter_for
        self.system = system
        self.data = Path(data_dir) if data_dir else Path(system.root) / "skills"
        self.data.mkdir(parents=True, exist_ok=True)
        self.dev = dev
        self.adapter = adapter if adapter is not None else adapter_for(dev)
        self.llm = llm if llm is not None else getattr(system, "learner_llm", None)
        self.origin = origin_of(self.llm) if self.llm is not None else "fake"
        self.allow_fake = (self.origin == "fake") if allow_fake is None else bool(allow_fake)
        self.run_id = run_id or f"swm2skills_{Path(system.root).name}"
        self.log = LLMCallLog(self.data / "llm_calls.jsonl")
        self.library = SkillLibrary(system.repo, self.log, author="learner/L2", ledger=ledger,
                                    allow_fake=self.allow_fake)
        self.validator = Validator(self.adapter, run_id=self.run_id, audit=AuditLog(self.data / "audit.jsonl"))
        self.traces = TraceStore()
        n_keep = self._manifest.get("n_traces")
        p = self.data / "traces.jsonl"
        lines = p.read_text().splitlines() if p.exists() else []
        if n_keep is not None and len(lines) > int(n_keep):
            # lines appended after the checkpoint (a task killed mid-way): moved aside, never deleted
            k = 0
            while (self.data / f"traces.after_checkpoint.{k}.jsonl").exists():
                k += 1
            p.rename(self.data / f"traces.after_checkpoint.{k}.jsonl")
            lines = lines[: int(n_keep)]
            p.write_text("".join(x + "\n" for x in lines))
        for line in lines:
            if line.strip():
                self.traces.add(Trace.from_dict(json.loads(line)))
        self._n_lines = len(lines)
        self.kit = SkillsKit(self.library, self.adapter, self.llm, self.log, self.validator, traces=self.traces,
                             learner_run=self.run_id, max_l2=max_l2)
        self.plugin_k = plugin_k
        self.planner_tool, self.enforce_contract, self.smap = bool(planner_tool), bool(enforce_contract), smap
        self.bound = True
        self.name = "swm2.skills"
        self._event("bind", run_id=self.run_id, origin=self.origin, allow_fake=self.allow_fake,
                    adapter=getattr(self.adapter, "name", "?"), n_traces=len(self.traces.all()))
        queued = self.queue_stale()
        if queued and revalidate_on_bind:
            self.revalidate_pending()
        return self

    # ================================================================================================= SWM3
    def queue_stale(self) -> list[dict[str, Any]]:
        """Queue every admitted record whose validation no longer matches this binding (backend family, interface
        hash, dependencies) for revalidation. Nothing is run here. -> what was queued."""
        from .sandbox_exec import backend_family, select_backend
        from .skill_contract import staleness
        out = []
        try:
            active = select_backend(self.validator.backend)
        except ValueError:
            active = ""
        with self._author("learner/L3"):
            for rec in self.library.records(ADMITTED):
                if rec.meta.get("revalidate"):
                    continue
                validated = str(rec.meta.get("validated_backend") or "nsbox")
                code, why = "", ""
                if active and (backend_family(validated) != backend_family(active) or validated.startswith("mixed:")):
                    code, why = "BACKEND_CHANGED", (f"validated under skill backend {validated!r}; the active "
                                                    f"backend is {active!r}")
                else:
                    try:
                        code, why = staleness(rec, self.library, self.adapter, self._smap())
                    except Exception as e:  # noqa: BLE001 -- an adapter that cannot say: nothing is concluded
                        code, why = "", str(e)
                if code:
                    self.library.queue_revalidation(rec, code, why)
                    out.append({"record_id": rec.record_id, "code": code, "reason": why})
        if out:
            self._event("revalidation_queued", queued=out)
        return out

    def _smap(self) -> Any:
        m = self.smap() if callable(self.smap) else self.smap
        return getattr(m, "view", m)

    def revalidate_pending(self) -> dict[str, Any]:
        """Re-run the regression cases of every queued record (admission.revalidate)."""
        from .admission import revalidate
        out: dict[str, Any] = {"revalidated": [], "failed": {}, "still_queued": {}}
        with self._author("learner/L3"):
            for rec in self.library.pending_revalidation():
                q = rec.meta.get("revalidate") or {}
                try:
                    ok, fails = revalidate(self.library, rec, self.validator, reason=str(q.get("reason", "")),
                                           code=str(q.get("code", "")))
                except Exception as e:  # noqa: BLE001 -- e.g. no instance can be made here: stays queued
                    out["still_queued"][rec.record_id] = [f"{type(e).__name__}: {e}"[:200]]
                    continue
                cur = self.library.get(rec.name, rec.version)
                if ok:
                    out["revalidated"].append(rec.record_id)
                elif cur is not None and cur.status in ADMITTED:
                    out["still_queued"][rec.record_id] = fails[:3]
                else:
                    out["failed"][rec.record_id] = fails[:3]
        self._event("revalidation", **out)
        return out

    def _event(self, kind: str, **data: Any) -> None:
        if not self.bound and kind != "bind":
            return
        with open(self.data / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "t": self._t(), **data}, default=str, sort_keys=True) + "\n")

    def _t(self) -> int:
        try:
            return int(self.system.state["t"])
        except Exception:  # noqa: BLE001
            return 0

    @contextlib.contextmanager
    def _author(self, author: str):
        old = self.library.author
        self.library.author = author
        try:
            yield
        finally:
            self.library.author = old

    def _set_time(self, t: Any) -> None:
        if hasattr(self.adapter, "t"):
            try:
                self.adapter.t = int(t)
            except (TypeError, ValueError):
                pass

    # ================================================================================================= slot hooks
    def plugin(self, task: Any) -> Any:
        if not self.bound:
            return None
        meta = getattr(task, "meta", None) or {}
        self._set_time(meta.get("t", self._t()))
        self._plugin = SkillsPlugin(self.library, self.adapter, run_id=self.run_id, k=self.plugin_k,
                                    context={"episode": getattr(task, "id", ""), "instance": meta.get("ref", "")},
                                    planner=self.planner_tool, enforce_contract=self.enforce_contract,
                                    smap=self.smap)
        return self._plugin

    def learner_tools(self, lc: Any) -> list[Any]:
        if not self.bound:
            return []
        self.library.author = getattr(lc, "author", "learner/L2")
        self.kit._units = None                  # new traces since the last session
        return self.kit.tools()

    def on_episode(self, episode: Any, feedback: Any, *, episode_id: str = "", env_name: str = "",
                   dev: Any = None, **kw: Any) -> None:
        if not self.bound:
            return
        task = episode.task
        meta = getattr(task, "meta", None) or {}
        ref = str(meta.get("ref") or task.id)
        self._set_time(meta.get("t", self._t()))
        fb = {"success": bool(getattr(feedback, "success", False)), "score": float(getattr(feedback, "score", 0.0))}
        captured = self._capture_allowed(ref)
        if captured:
            tr = from_episode(episode, env_name=env_name, feedback=fb, trace_id=f"{env_name}:{episode_id}")
            tr.instance_ref = ref
            self.traces.add(tr)
            with open(self.data / "traces.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(tr.to_dict(), default=str) + "\n")
            self._n_lines += 1
            self.kit._units = None
        self._event("capture", episode=episode_id, instance=ref, captured=captured,
                    n_steps=len(getattr(episode, "transitions", []) or []), feedback=fb)
        # L3 use evidence: this episode's skill uses, now that the scalar feedback is known
        settled = []
        if self._plugin is not None and self._plugin.uses:
            uses = list(self._plugin.uses)
            with self._author("learner/L3"):
                recs = self._plugin.settle(episode_ok=fb["success"])
            settled = [{"use": {k: u.get(k) for k in ("skill", "version", "ok", "readbacks_hold", "instance",
                                                       "episode", "args")},
                        "record_id": r.record_id, "status_after": r.status, "uses_ok": r.uses_ok}
                       for u, r in zip([u for u in uses if u.get("pre", True) and not u.get("unverified")], recs)]
            self._event("settle", episode=episode_id, instance=ref, episode_ok=fb["success"], settled=settled,
                        not_applicable=[u for u in uses if not u.get("pre", True)],
                        unverified=[u for u in uses if u.get("unverified")])
        self._plugin = None

    def _capture_allowed(self, ref: str) -> bool:
        if getattr(self.adapter, "name", "") in ("automationbench", "ab"):
            from .ab import is_dev
            return is_dev(ref)                  # reserved (held-out) AB tasks are never captured
        return True

    def regress(self) -> dict[str, Any]:
        if not self.bound:
            return {"component": "null", "regressed": 0,
                    "note": "swm2.skills present but not bound (SkillsComponent.bind not called): behaves as "
                            "NullSkills"}
        self._set_time(self._t())
        self.queue_stale()                      # SWM3: interface / dependency / backend changes since the binding
        reval = self.revalidate_pending() if self.library.pending_revalidation() else None
        was_suspect = [r for r in self.library.records(["suspect"])]
        with self._author("learner/L3"):
            rep = rerun(self.library, self.validator, reason="L3 regression")
            recovered, still = [], {}
            for r in was_suspect:
                cur = self.library.get(r.name, r.version)
                if cur is None or cur.status != "suspect":
                    continue
                new, fails = recover(self.library, cur, self.validator)
                if new.status in ADMITTED:
                    recovered.append(new.record_id)
                else:
                    still[new.record_id] = fails[:3]
        out = {"component": self.name, "regressed": len(rep.checked), "checked": rep.checked,
               "suspect": rep.suspect, "details": rep.details, "recovered": recovered, "still_suspect": still,
               "t": self._t()}
        if reval is not None:
            out["revalidation"] = reval
        self._event("regress", **out)
        return out

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        if not self.bound:
            (d / "NULL").write_text("swm2.skills component not bound (behaves as NullSkills)\n")
            if self._manifest:                  # keep what an earlier bound run recorded
                (d / "skills.json").write_text(json.dumps(self._manifest, indent=1, sort_keys=True))
            return
        man = {"format": "swm2.skills.component/1", "run_id": self.run_id, "n_traces": self._n_lines,
               "digest": self.digest(), "status": self.status(), "data_dir": str(self.data)}
        self._manifest = man
        (d / "skills.json").write_text(json.dumps(man, indent=1, sort_keys=True, default=str))

    def load(self, directory: str | Path) -> None:
        p = Path(directory) / "skills.json"
        self._manifest = json.loads(p.read_text()) if p.exists() else {}

    def digest(self) -> str:
        if not self.bound:
            return NULL_DIGEST
        rows = sorted((r.record_id, r.status, r.route_default, r.digest) + ((r.contract_digest,) if r.contract
                                                                            else ())
                      for r in self.library.admitted())
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]

    def status(self) -> dict[str, Any]:
        if not self.bound:
            return {"component": "null", "admitted": 0, "candidates": 0}
        recs = self.library.records()
        by = {s: sum(1 for r in recs if r.status == s) for s in STATUSES}
        adm = self.library.admitted()
        return {"component": self.name, "by_status": by, "admitted": len(adm),
                "candidates": by.get("candidate", 0), "n_traces": len(self.traces.all()),
                "admitted_skills": [{"record_id": r.record_id, "status": r.status, "route": r.route_default,
                                     "composite": bool(r.uses), "uses": list(r.uses), "uses_ok": r.uses_ok,
                                     "uses_failed": r.uses_failed, "origin": r.provenance.origin,
                                     "lifecycle": self.library.lifecycle(r),
                                     "contract_version": int((r.contract or {}).get("version") or 0)}
                                    for r in adm],
                "lifecycle": {r.record_id: self.library.lifecycle(r) for r in recs},
                "revalidation_queue": [r.record_id for r in recs if r.meta.get("revalidate")]}

    def evidence_report(self) -> dict[str, Any]:
        """Which admitted skills count as LEARNED: only those whose LLM call is ledger-verified "live"."""
        if not self.bound:
            return {"component": "null", "learned": [], "not_counted": []}
        learned, not_counted = [], []
        for r in self.library.admitted():
            verdicts = [self.library.call_verdict(c) for c in r.provenance.llm_call_ids]
            row = {"record_id": r.record_id, "status": r.status, "calls": r.provenance.llm_call_ids,
                   "verdicts": [v for v, _ in verdicts], "origin": r.provenance.origin}
            if verdicts and all(v == "live" for v, _ in verdicts) and r.provenance.origin != "fake":
                learned.append(row)
            else:
                not_counted.append({**row, "why": "fake-model call (mechanics only)" if any(
                    v == "fake" for v, _ in verdicts) else "not ledger-verified"})
        return {"component": self.name, "learned": learned, "not_counted": not_counted,
                "counted": len(learned)}


def make_component(root: str | Path) -> SkillsComponent:
    """Factory for ``swm2.core.skills_slot.load_skills("auto", root)``: a dormant component (see module docstring)."""
    return SkillsComponent(root)


__all__ = ["SkillsComponent", "make_component", "NULL_DIGEST"]
