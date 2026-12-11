"""SkillWeaver's explore -> practice -> refine loop on our skills path (``SWLoop``).

Upstream (SkillWeaver ``skillweaver/explore.py``, MIT, commit f2a63d6) runs, per iteration: choose a task (with
probability ``test_probability`` TEST an untested function -- chosen by a softmax over its practice utility, with
builder-proposed arguments -- else EXPLORE a builder-proposed new task), ATTEMPT it with the agent, then either
count an exception-free test, or JUDGE the attempt with a model and, on success, UPDATE the procedural knowledge base.

Here, per learning-stream task (``step``), with every executor episode on a FRESH development instance:

1. stream episode (``run_stream_task`` or the harness's own via ``observe``): a natural trace with the protocol's
   outcome bit;
2. discover + synthesize: units of gated natural material (``inputgate``) whose unit key no skill covers yet are
   synthesized (``synthesizer="swm2"``: ``synthesis.py`` through ``SkillsKit``; ``"skillweaver"``: the ported
   procedural update, ``sw_synth.sw_synthesize``);
3. NATURAL pool (counts toward L2): for each candidate / ``admitted_L1`` skill whose unit has too few natural
   instances, the executor runs, WITHOUT any skill, practice-pool tasks whose agent-visible task text plausibly
   needs that unit (``pool_candidates``); the traces go through ``discovery`` like any other;
4. ladder (``lift.ladder``): ``admission.admit`` unchanged, L2 cases from natural traces only; after any library
   update the admitted skills' regression cases are replayed (``regress``, CUAWright);
5. re-attempts (``reattempt_outcome``, diagnostic): a fresh copy of the stream task with the candidate skill
   available, and the protocol's outcome bit for that stream task (``stream_outcome``, injected by the harness;
   refused for any non-stream instance); failures feed refine;
6. SkillWeaver practice (``practice_judged``, NEVER L2): TEST (practice arguments, sandboxed run; exception-free =
   pass, else a refine trial) or EXPLORE (a proposed task, the executor's attempt, the builder judge; on a judged
   success, units nobody covers yet become HELD candidates: coverage, never admission -- a practice-sourced skill
   stays a held candidate with no L1 case until a natural instance of its unit exists, then its L1 case is bound
   LLM-free to that natural instance);
7. repair / refine: L1 / L2 case failures go to ``repair.py`` (``SkillsKit.repair``); practice and re-attempt
   failures go to SkillWeaver's refine prompt (``sw_synth.sw_refine``); new versions climb the same ladder.

Leakage: nothing here imports or calls a grader, reads hidden state or sees answers. The executor sees the task
text; the builder sees what the agent saw (actions, observations, task text) plus, on stream tasks only, the
outcome bit the protocol gives. Every instance passes the development guard (``is_dev``) BEFORE it is made or its
text is read; the practice pool must be disjoint from the test partition.
"""
from __future__ import annotations

import dataclasses
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Callable, Iterable

from swm.llm import BudgetExceeded, extract_json

from swm2.runtime.loop import run_task

from ..admission import Validator, l1_case
from ..capture import Trace, from_episode
from ..discovery import EffectUnit, discover, families, rank_units
from ..envs import release_env
from ..generalize import ground_args
from ..learner_tools import SkillsKit
from ..record import L2_MIN_INSTANCES, SkillRecord
from ..synthesis import DEFAULT_BUDGET, RETRY_BUDGET, _catalogue_text, call_logged, synthesize
from . import prompts as P
from .clients import Clients, SWBudget, TaskBudgetExceeded
from .evidence import (NATURAL, PRACTICE, REATTEMPT, ClassedStore, SWEvidenceLog, class_of, tag)
from .inputgate import material_gate
from .lift import ladder, propose_synthesized
from .proposer import FillArgProposer
from .reattempt import CandidateSkillPlugin
from .regress import changed_since, library_state, replay_after_update
from .sw_synth import sw_refine, sw_synthesize

PRACTICE_HOLD = ("practice_judged only: this skill was discovered in SkillWeaver synthetic practice; it needs a "
                 "NATURAL instance of its unit before any admission (sw_port)")

_STOP = frozenset("a an the to of and or in on for with from by at is are be it this that as into your you their "
                  "then than all any each".split())


def _words(text: str) -> set[str]:
    parts = re.findall(r"[A-Za-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text or ""))
    return {p.lower() for p in parts if len(p) >= 3 and p.lower() not in _STOP}


def _json(text: str) -> dict[str, Any] | None:
    try:
        d = extract_json(text)
    except ValueError:
        return None
    return d if isinstance(d, dict) else None


def trajectory_text(trace: Trace, max_chars: int = 6000) -> str:
    """Upstream ``codegen_trajectory_to_string`` analogue: the actions and their responses, agent-visible only."""
    out = []
    for s in trace.steps:
        out.append(f"[{s.i}] {s.action} {json.dumps(s.args, ensure_ascii=False)[:600]} -> ok={s.ok} "
                   f"{str(s.obs)[:600]}")
    if (trace.meta or {}).get("final"):
        out.append(f"[final answer] {str(trace.meta['final'])[:600]}")
    txt = "\n".join(out)
    return txt if len(txt) <= max_chars else txt[:max_chars] + "...[truncated]"


@dataclasses.dataclass
class SWConfig:
    synthesizer: str = "swm2"              # "swm2" (synthesis.py) | "skillweaver" (ported procedural update)
    input_gate: str = "auto"               # inputgate.material_gate method
    test_probability: float = 0.5          # SkillWeaver's default explore schedule "test_probability:0.5"
    seed: int = 0
    max_turns: int = 50                    # AB_PROTOCOL
    max_actions: int | None = 0
    execute_final_turn: bool = False       # AB_PROTOCOL
    show_budget: bool = True
    obs_limit: int = 3000                  # runtime.run_task default; a harness passes its stream's value
    exec_max_tokens: int = 4096            # runtime.run_task default; a harness passes its stream's value
    regression_scope: str = "all"          # regress.replay_after_update
    use_fill_proposer: bool = False        # CUAWright fill / gap ArgProposer for L2 cases on pool instances
    refine: bool = True
    repair: bool = True
    mode: str = "swm2"
    pool_min_score: int = 1
    synth_budget: int = DEFAULT_BUDGET
    synth_retry_budget: int = RETRY_BUDGET
    small_budget: int = 3000               # max_tokens of judge / propose / practice-arg calls


class SWLoop:
    def __init__(self, *, adapter: Any, library: Any, validator: Validator, clients: Clients, root: str | Path,
                 learner_run: str, stream: Iterable[str], pool: Iterable[str], is_dev: Callable[[str], bool],
                 test_partition: Iterable[str] = (), stream_outcome: Callable[[str, Any, Any], Any] | None = None,
                 practice_instances: Iterable[str] | None = None, config: SWConfig | None = None):
        self.adapter, self.library, self.validator, self.clients = adapter, library, validator, clients
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.learner_run = learner_run
        self.cfg = config or SWConfig()
        self.budget: SWBudget = clients.guard.budget
        self.is_dev = is_dev
        self.stream = list(dict.fromkeys(stream))
        pool = list(pool)                                       # materialise: the arguments may be one-shot iterables
        practice_instances = list(practice_instances) if practice_instances is not None else None
        test = set(test_partition)
        # development guard BEFORE anything is made or read
        for ref in list(self.stream) + list(pool) + list(practice_instances or []):
            self._check_ref(ref)
        if test & set(self.stream):
            raise ValueError(f"learning-stream tasks overlap the test partition: {sorted(test & set(self.stream))[:5]}")
        if test & set(pool):
            raise ValueError(f"practice pool overlaps the test partition: {sorted(test & set(pool))[:5]}")
        if test & set(practice_instances or []):
            raise ValueError("practice instances overlap the test partition")
        self.pool = [r for r in dict.fromkeys(pool) if r not in set(self.stream)]
        self.practice_instances = list(practice_instances) if practice_instances is not None else \
            list(self.stream) + list(self.pool)
        self.stream_outcome = stream_outcome
        self.natural = ClassedStore(NATURAL)
        self.practice = ClassedStore(PRACTICE)
        self.reattempt_store = ClassedStore(REATTEMPT)
        self.evlog = SWEvidenceLog(self.root / "sw_evidence.jsonl")
        self._tseq = len(self.evlog.rows())      # trace ids stay unique when a run resumes on the same root
        self.rng = random.Random(self.cfg.seed)
        self.pool_done: list[str] = []
        self.episodes_task = 0
        self.n_episodes = 0
        self.events: list[dict[str, Any]] = []
        self.tests: dict[str, list[dict[str, Any]]] = {}        # record id -> practice tests (practice_judged)
        self.refine_queue: dict[str, list[dict[str, Any]]] = {}  # record id -> failed trials
        self.repair_queue: list[str] = []
        self.laddered: dict[str, frozenset[str]] = {}            # record id -> natural instances at last ladder
        self.stopped: str | None = None
        self._instr: dict[str, str] = {}
        self.proposer = FillArgProposer(clients.builder, clients.builder_log, learner_run=learner_run) \
            if self.cfg.use_fill_proposer else None
        self._reload_pool()

    # -------------------------------------------------------------------------------------------- persistence
    @property
    def pool_path(self) -> Path:
        return self.root / "natural_pool.jsonl"

    def _reload_pool(self) -> None:
        """A resumed run (same ``root``) gets back its natural pool traces: the episodes were paid for and are
        natural evidence; ``pool_done`` keeps them from being run again. Each passes the development guard again."""
        if not self.pool_path.exists():
            return
        for line in self.pool_path.read_text().splitlines():
            if not line.strip():
                continue
            tr = Trace.from_dict(json.loads(line))
            self._check_ref(tr.instance_ref)
            if tr.instance_ref not in self.pool or class_of(tr) != NATURAL or tr.trace_id in self.natural.traces:
                continue
            self.natural.add(tr)
            if tr.instance_ref not in self.pool_done:
                self.pool_done.append(tr.instance_ref)

    # -------------------------------------------------------------------------------------------- guards
    def _check_ref(self, ref: str) -> None:
        if not self.is_dev(ref):
            from ..ab import ReservedTaskError
            raise ReservedTaskError(f"{ref} is not a development task: refused before it was opened")

    def _instruction(self, ref: str) -> str:
        self._check_ref(ref)
        if ref not in self._instr:
            self._instr[ref] = self.adapter.instruction(ref)
        return self._instr[ref]

    def _event(self, kind: str, **data: Any) -> None:
        self.events.append({"kind": kind, "task": self.clients.guard.task, **data})

    def _budget_ok(self, builder: bool = False) -> bool:
        g = self.clients.guard
        if g.tripped:
            self.stopped = self.stopped or g.tripped
            return False
        return not (builder and g.task_tripped)

    def natural_instances(self) -> set[str]:
        return {t.instance_ref for t in self.natural.all()} | set(self.pool) | set(self.stream)

    def kit(self) -> SkillsKit:
        return SkillsKit(self.library, self.adapter, self.clients.builder, self.clients.builder_log, self.validator,
                         traces=self.natural, learner_run=self.learner_run, proposer=self.proposer,
                         practice_instances=self.pool, mode=self.cfg.mode, budget=self.cfg.synth_budget,
                         retry_budget=self.cfg.synth_retry_budget)

    # -------------------------------------------------------------------------------------------- episodes
    def _episode(self, ref: str, *, instruction: str | None = None, plugins: Iterable[Any] = (),
                 counted: bool = True) -> tuple[Any, Any]:
        """One executor episode on a fresh copy of ``ref``; returns (env, episode); the caller releases ``env``."""
        self._check_ref(ref)
        if counted and self.episodes_task >= self.budget.practice_episodes:
            raise TaskBudgetExceeded(f"practice episodes of task {self.clients.guard.task} used "
                                     f"({self.episodes_task} >= {self.budget.practice_episodes})")
        env, task = self.adapter.make(ref)
        if instruction is not None:
            task = dataclasses.replace(task, instruction=instruction, context="")
        if counted:
            self.episodes_task += 1
        self.n_episodes += 1
        ep, _ctx = run_task(self.clients.executor, env, task, list(plugins), env_name=self.adapter.name,
                            max_turns=self.cfg.max_turns, max_actions=self.cfg.max_actions,
                            execute_final_turn=self.cfg.execute_final_turn, show_budget=self.cfg.show_budget,
                            obs_limit=self.cfg.obs_limit, max_tokens=self.cfg.exec_max_tokens)
        return env, ep

    def _trace(self, ep: Any, kind: str, ref: str, feedback: dict[str, Any] | None = None) -> Trace:
        self._tseq += 1
        tid = f"{self.learner_run}:{kind}:{ref}:{self._tseq}"
        tr = from_episode(ep, env_name=self.adapter.name, feedback=feedback, trace_id=tid)
        tr.meta = {**(tr.meta or {}), "final": str(ep.final or "")[:2000], "sw_kind": kind}
        return tr

    def run_stream_task(self, ref: str) -> Trace:
        """The learning-stream episode itself (no skill), with the protocol's outcome bit. A harness that runs
        its own stream episodes passes their traces to ``observe`` instead."""
        if ref not in self.stream:
            raise ValueError(f"{ref} is not a learning-stream task")
        env, ep = self._episode(ref, counted=False)
        try:
            bit = self.stream_outcome(ref, env, ep) if self.stream_outcome is not None else None
        finally:
            release_env(self.adapter, env)
        tr = self._trace(ep, "stream", ref, {"success": bool(bit)} if bit is not None else None)
        return self.observe(tr)

    def observe(self, trace: Trace) -> Trace:
        """Add a learning-stream trace (natural evidence; its outcome bit, if any, came from the protocol)."""
        self._check_ref(trace.instance_ref)
        if trace.instance_ref not in self.stream:
            raise ValueError(f"{trace.instance_ref} is not a learning-stream task")
        tag(trace, NATURAL, sw_origin="stream")
        self.natural.add(trace)
        self.evlog.record(NATURAL, "stream_episode", trace_id=trace.trace_id, instance=trace.instance_ref,
                          outcome=(trace.outcome or {}).get("success"), n_steps=len(trace.steps),
                          units=[u.key for u in discover([trace], self.adapter)])
        return trace

    # -------------------------------------------------------------------------------------------- 2 synthesize
    def _covered_keys(self) -> set[str]:
        return {r.unit_key for r in self.library.records() if r.status != "retired" and r.unit_key}

    def _evaluation(self, trace: Trace) -> str:
        if "success" in (trace.outcome or {}):
            return f"protocol outcome of this episode: {'success' if trace.outcome['success'] else 'failure'}"
        j = (trace.meta or {}).get("judge")
        if j:
            return f"success judge: {'success' if j.get('success') else 'failure'} ({str(j.get('reasoning', ''))[:300]})"
        return "no outcome is available for this episode (a practice-pool task: the protocol gives none)"

    def _synth(self, kit: SkillsKit, unit: EffectUnit, trace: Trace) -> dict[str, Any]:
        if self.cfg.synthesizer == "skillweaver":
            others = [x for x in kit.same_key(unit.key) if x.trace_id != unit.trace_id] if \
                class_of(trace) == NATURAL else []
            res, tried = sw_synthesize(self.clients.builder, self.clients.builder_log, unit, trace, self.adapter,
                                       learner_run=self.learner_run, library=self.library,
                                       evaluation=self._evaluation(trace), other_units=others,
                                       attempts=self.budget.sw_attempts, budget=self.cfg.synth_budget,
                                       retry_budget=self.cfg.synth_retry_budget, mode=self.cfg.mode)
            self._event("sw_synthesize", unit=unit.unit_id, status=res.status,
                        attempts=[(a.n, a.status, a.violations[:3]) for a in tried])
            return {"res": res}
        if class_of(trace) == NATURAL:
            return {"out": kit.synthesize(unit.unit_id)}
        res = synthesize(self.clients.builder, self.clients.builder_log, unit, trace, self.adapter,
                         learner_run=self.learner_run, budget=self.cfg.synth_budget,
                         retry_budget=self.cfg.synth_retry_budget)
        return {"res": res}

    def synthesize_new(self) -> list[dict[str, Any]]:
        """Synthesize a skill for every unit key of gated natural material that no record covers yet."""
        out: list[dict[str, Any]] = []
        kit = self.kit()
        covered = self._covered_keys()
        for u in rank_units(kit.units()):
            if u.key in covered or not self._budget_ok(builder=True):
                continue
            tr = self.natural.get(u.trace_id)
            g = material_gate(tr, self.adapter, self.cfg.input_gate)
            if not g.admit:
                self._event("material_refused", unit=u.unit_id, reason=g.reason)
                continue
            try:
                got = self._synth(kit, u, tr)
                r = got.get("out") or propose_synthesized(kit, got["res"], u, tr)
            except BudgetExceeded:
                raise
            except Exception as e:  # noqa: BLE001 -- e.g. a proposal refused by the library: reported, not fatal
                r = {"ok": False, "unit": u.unit_id, "error": f"{type(e).__name__}: {e}"[:300]}
            covered.add(u.key)
            out.append(r)
            self._event("synthesize", unit=u.unit_id, gate=g.reason, ok=r.get("ok"), record=r.get("record_id"),
                        error=r.get("error"))
        return out

    # -------------------------------------------------------------------------------------------- 3 natural pool
    def _open_records(self) -> list[SkillRecord]:
        """Candidate / admitted_L1 records still in play: the current version of a skill, or a newer candidate
        version above it (a repair / refine draw that has not climbed the ladder yet)."""
        out = []
        for r in self.library.records(["candidate", "admitted_L1"]):
            cur = self.library.current(r.name)
            if cur is not None and r.unit_key and (cur.record_id == r.record_id or r.version > cur.version):
                out.append(r)
        return out

    def _key_instances(self, key: str) -> set[str]:
        return {u.instance_ref for u in discover(self.natural.all(), self.adapter) if u.key == key}

    def _needs(self, rec: SkillRecord) -> int:
        """How many more natural instances of ``rec``'s unit the ladder needs (source + L2_MIN_INSTANCES others;
        a practice-only candidate needs one more: its natural L1 instance)."""
        have = self._key_instances(rec.unit_key)
        want = 1 + L2_MIN_INSTANCES
        return max(0, want - len(have))

    def _vocab(self, key: str) -> set[str]:
        cid = key.split("|", 1)[0]
        words = _words(cid.replace(".", " ").replace("_", " "))
        fields = key.split("|", 1)[1] if "|" in key else ""
        words |= _words(fields.replace(",", " "))
        e = self.adapter.catalogue().by_id.get(cid)
        if e is not None:
            words |= _words(e.service) | _words(e.description[:300])
        for t in self.natural.all():
            if any(u.key == key for u in discover([t], self.adapter)):
                words |= _words(t.instruction[:1500])
        return words

    def pool_candidates(self, key: str) -> list[tuple[int, str]]:
        """Pool tasks, not yet run, ranked by how plausibly their (agent-visible) task text needs unit ``key``:
        word overlap with the unit's endpoint vocabulary and with the task texts where the unit occurred."""
        vocab = self._vocab(key)
        out = []
        for ref in self.pool:
            if ref in self.pool_done:
                continue
            s = len(_words(self._instruction(ref)[:3000]) & vocab)
            if s >= self.cfg.pool_min_score:
                out.append((s, ref))
        return sorted(out, key=lambda x: (-x[0], x[1]))

    def run_pool(self) -> list[str]:
        """Natural evidence: executor episodes (no skill) on pool tasks for the skills that need instances."""
        ran: list[str] = []
        n = 0
        for rec in self._open_records():
            need = self._needs(rec)
            if need <= 0:
                continue
            for score, ref in self.pool_candidates(rec.unit_key):
                if need <= 0 or n >= self.budget.pool_episodes or not self._budget_ok():
                    break
                try:
                    env, ep = self._episode(ref)
                except TaskBudgetExceeded as e:
                    self._event("budget", phase="pool", reason=str(e))
                    return ran
                release_env(self.adapter, env)          # no outcome: pool tasks are not stream tasks
                n += 1
                self.pool_done.append(ref)
                tr = tag(self._trace(ep, "pool", ref), NATURAL, sw_origin="pool", sw_target=rec.unit_key,
                         sw_score=score)
                self.natural.add(tr)
                with self.pool_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(tr.to_dict(), default=str) + "\n")
                keys = [u.key for u in discover([tr], self.adapter)]
                self.evlog.record(NATURAL, "pool_episode", trace_id=tr.trace_id, instance=ref, target=rec.unit_key,
                                  score=score, units=keys)
                ran.append(ref)
                if rec.unit_key in keys:
                    need -= 1
        return ran

    # -------------------------------------------------------------------------------------------- 4 ladder
    def _rebase_practice(self, kit: SkillsKit, rec: SkillRecord) -> bool:
        """A practice-only candidate gets its L1 case on the first NATURAL instance of its unit whose request binds
        the practice replay arguments LLM-free (the L2 binding rule); the practice hold is lifted only then."""
        if not rec.meta.get("sw_practice_only"):
            return True
        p_args = dict(rec.meta.get("sw_practice_args") or {})
        p_req = rec.meta.get("sw_practice_unit_request") or {}
        for u in kit.same_key(rec.unit_key):
            got = kit.bind_args(rec, p_args, p_req, u.request)
            if got is None:
                continue
            args, how = got
            tr = self.natural.get(u.trace_id)
            prov, ungrounded = ground_args(args, tr, skill_doc=rec.doc)
            rec.regression_cases = [l1_case(rec, tr, self.adapter, args, source=f"sw_port:natural:{u.unit_id}",
                                            unit_steps=[u.write_step], require_all=True,
                                            arg_provenance={k: f"{prov.get(k, '')} ({how.get(k, '')})" for k in args})]
            holds = [h for h in (rec.meta.get("case_holds") or []) if h != PRACTICE_HOLD]
            if ungrounded:
                holds.append(f"replay args not found in the source trace: {ungrounded}")
            rec.meta = {**rec.meta, "sw_practice_only": False, "unit": u.unit_id, "instance": u.instance_ref,
                        "case_holds": holds, "sw_rebased_from": rec.meta.get("sw_practice_unit")}
            rec.holds = list(holds)
            self.library.save(rec, f"skill {rec.record_id}: L1 case rebased on natural unit {u.unit_id} [sw_port]")
            kit.unit_of[rec.name] = u.unit_id
            self._event("rebase_practice", record=rec.record_id, unit=u.unit_id)
            return True
        return False

    def ladder_due(self) -> list[dict[str, Any]]:
        """Admit / lift every open record with natural evidence it has not been judged on yet; then replay the
        regression cases after any library update."""
        before = library_state(self.library)
        kit = self.kit()
        results = []
        for rec in self._open_records():
            if not self._rebase_practice(kit, rec):
                continue
            have = frozenset(self._key_instances(rec.unit_key))
            if self.laddered.get(rec.record_id) == have:
                continue
            self.laddered[rec.record_id] = have
            try:
                r = ladder(self.library, kit, rec, self.validator, natural=self.natural,
                           natural_instances=self.natural_instances(), mode=self.cfg.mode)
            except BudgetExceeded as e:
                self.laddered.pop(rec.record_id, None)
                self._event("budget", phase="ladder", reason=str(e))
                break
            except Exception as e:  # noqa: BLE001 -- round 3 fix: one bad record must not end the build
                r = {"ok": False, "record_id": rec.record_id, "status": rec.status,
                     "error": f"ladder error: {type(e).__name__}: {str(e)[:300]}"}
                self._event("ladder_error", record=rec.record_id, error=r["error"])
                results.append(r)
                continue
            results.append(r)
            self._event("ladder", record=rec.record_id, status=r.get("status"), lift=r.get("lift"),
                        l2=r.get("l2"), reasons=(r.get("reasons") or [])[:2])
            l1_failed = any(v != "pass" for _c, v, _r in r.get("l1") or [])
            if self.cfg.repair and r.get("ok") and r.get("status") == "candidate" and \
                    (l1_failed or r.get("rejections") or r.get("holds")):
                self.repair_queue.append(rec.record_id)
            if r.get("lift") and l1_failed:
                # an admitted skill whose own L1 case no longer passes: replay it now (maintain.rerun -> suspect)
                rep = replay_after_update(self.library, self.validator, [rec.record_id], scope="dependents",
                                          reason="L1 failed during a lift")
                self._event("regression_replay", changed=[rec.record_id], checked=rep.checked, suspect=rep.suspect)
        self.replay(before)
        return results

    def replay(self, before: dict[str, tuple[str, str]]) -> None:
        changed = changed_since(before, self.library)
        rep = replay_after_update(self.library, self.validator, changed, scope=self.cfg.regression_scope)
        if rep is not None:
            self._event("regression_replay", changed=changed, checked=rep.checked, suspect=rep.suspect)

    # -------------------------------------------------------------------------------------------- 5 re-attempts
    def reattempt(self, ref: str) -> list[dict[str, Any]]:
        if ref not in self.stream:
            raise ValueError(f"re-attempts are for learning-stream tasks only, not {ref}")
        out = []
        n = 0
        for rec in self._open_records():
            if n >= self.budget.reattempts or not self._budget_ok():
                break
            if rec.meta.get("instance") != ref or rec.meta.get("sw_practice_only"):
                continue
            if not rec.effects:
                self.validator.gate(rec, mode=self.cfg.mode)            # in memory only: the broker needs effects
            plug = CandidateSkillPlugin(self.library, self.adapter, rec, limits=self.validator.limits)
            try:
                env, ep = self._episode(ref, plugins=[plug])
            except TaskBudgetExceeded as e:
                self._event("budget", phase="reattempt", reason=str(e))
                break
            n += 1
            try:
                bit = self.stream_outcome(ref, env, ep) if self.stream_outcome is not None else None
            finally:
                release_env(self.adapter, env)
            tr = tag(self._trace(ep, "reattempt", ref, {"success": bool(bit)} if bit is not None else None),
                     REATTEMPT, sw_skill=rec.record_id)
            self.reattempt_store.add(tr)
            used = [u for u in plug.uses]
            row = {"record_id": rec.record_id, "instance": ref, "outcome": bit, "skill_used": bool(used),
                   "skill_ok": all(u["ok"] for u in used) if used else None, "trace_id": tr.trace_id}
            self.evlog.record(REATTEMPT, "reattempt", **row)
            out.append(row)
            if bit is False and used:
                self.refine_queue.setdefault(rec.record_id, []).append(
                    {"kind": "stream re-attempt", "task": tr.instruction[:1500], "outcome": "failure (protocol bit)",
                     "skill_calls": [{k: u.get(k) for k in ("args", "ok", "error", "violations", "actions")}
                                     for u in used], "trajectory": trajectory_text(tr, 3000)})
        return out

    # -------------------------------------------------------------------------------------------- 6 practice
    def _small_call(self, system: str | None, user: str, purpose: str, meta: dict[str, Any]
                    ) -> dict[str, Any] | None:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        status, d, _ids, _c, _err = call_logged(self.clients.builder, self.clients.builder_log, msgs,
                                                purpose=purpose, learner_run=self.learner_run,
                                                budget=self.cfg.small_budget, retry_budget=2 * self.cfg.small_budget,
                                                meta=meta, parse=_json)
        return d if status == "ok" else None

    def _endpoints_text(self, limit: int = 40) -> str:
        cat = self.adapter.catalogue()
        services = set()
        for u in discover(self.natural.all(), self.adapter):
            e = cat.by_id.get(u.catalogue_id)
            if e is not None:
                services.add(e.service)
        ents = [e for e in cat.entries if e.service in services] or list(cat.entries)
        return _catalogue_text(ents[:limit])

    def _testable(self) -> list[SkillRecord]:
        """Skills without a passing practice test yet (upstream: test_count == 0). A record that was never gated
        (a held practice candidate) is gated in memory first: the broker needs its declared effects."""
        out: dict[str, SkillRecord] = {}
        for r in self._open_records() + self.library.admitted():
            if r.record_id in out or any(t.get("pass") for t in self.tests.get(r.record_id, [])):
                continue
            if not r.effects and not self.validator.gate(r, mode=self.cfg.mode).passed:
                continue
            if r.effects:
                out[r.record_id] = r
        return list(out.values())

    def _utility(self, rec: SkillRecord) -> float:
        # upstream rate_practice_utility: count_interactions(fn) - version
        return float(len(rec.effects) - rec.version)

    def practice_step(self, ref: str) -> dict[str, Any] | None:
        """One SkillWeaver iteration: TEST an untested skill or EXPLORE a proposed task (``practice_judged``)."""
        if not self._budget_ok(builder=True):
            return None
        untested = self._testable()
        if untested and self.rng.random() < self.cfg.test_probability:
            w = [math.exp(self._utility(r)) for r in untested]
            rec = self.rng.choices(untested, weights=w, k=1)[0]
            return self._practice_test(rec)
        return self._practice_explore(ref)

    def _practice_test(self, rec: SkillRecord) -> dict[str, Any] | None:
        inst = self.rng.choice(self.practice_instances)
        self._check_ref(inst)
        sig = rec.code.split("\n", 1)[0]
        ctx = f"Task text of this instance:\n{self._instruction(inst)[:2000]}\n\nEndpoints:\n{self._endpoints_text()}"
        d = self._small_call(P.PRACTICE_ARGS_SYSTEM,
                             P.practice_args(name=rec.name, signature=sig, context=ctx,
                                             tested=[t["args"] for t in self.tests.get(rec.record_id, [])]),
                             "sw_practice_args", {"skill": rec.record_id, "instance": inst})
        if d is None or not isinstance(d.get("args"), dict):
            return None
        args = dict(d["args"])
        run, log = self.validator.run_raw(rec, inst, args, self.library.sources_for(rec, admitted_only=False),
                                          namespace="swm2")
        ok = bool(run.ok)
        row = {"record_id": rec.record_id, "instance": inst, "args": args, "pass": ok, "error": run.error[:300],
               "actions": [x.get("key") for x in log][:20], "branch": "test"}
        self.tests.setdefault(rec.record_id, []).append(row)
        self.evlog.record(PRACTICE, "practice_test", **row)
        if not ok:
            self.refine_queue.setdefault(rec.record_id, []).append(
                {"kind": "practice test (SkillWeaver)", "args": args, "exception": run.error[:500],
                 "violations": run.violations[:5], "actions": row["actions"]})
        return row

    def _practice_explore(self, ref: str) -> dict[str, Any] | None:
        known = "\n".join(f" - {r.name}" for r in self.library.records() if r.status != "retired")
        d = self._small_call(P.PROPOSE_SYSTEM, P.propose_skill(procedural_knowledge=known, semantic_knowledge="",
                                                               endpoints=self._endpoints_text()),
                             "sw_propose", {"task": ref})
        if d is None or not str(d.get("proposed_skill") or "").strip():
            return None
        task_text = str(d["proposed_skill"]).strip()[:2000]
        inst = self.rng.choice(self.practice_instances)
        try:
            env, ep = self._episode(inst, instruction=task_text)
        except TaskBudgetExceeded as e:
            self._event("budget", phase="practice", reason=str(e))
            return None
        release_env(self.adapter, env)
        tr = tag(self._trace(ep, "practice", inst), PRACTICE, sw_task=task_text)
        j = self._small_call(None, P.check_success(task=task_text, trajectory=trajectory_text(tr)),
                             "sw_judge", {"task": ref, "instance": inst})
        verdict = {"success": bool(j.get("success")) if j else False,
                   "reasoning": str((j or {}).get("step_by_step_reasoning", ""))[:500], "judged": j is not None}
        tr.meta["judge"] = verdict
        self.practice.add(tr)
        units = discover([tr], self.adapter)
        row = {"instance": inst, "task": task_text, "judge": verdict, "trace_id": tr.trace_id,
               "units": [u.key for u in units], "branch": "explore", "new_candidates": []}
        if verdict["success"] and material_gate(tr, self.adapter, "judge").admit:
            covered = self._covered_keys()
            for u in rank_units(units):
                if u.key in covered or not self._budget_ok(builder=True):
                    continue
                try:
                    r = self._propose_practice_candidate(u, tr)
                except BudgetExceeded:
                    raise
                except Exception as e:  # noqa: BLE001
                    r = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
                covered.add(u.key)
                if r.get("ok"):
                    row["new_candidates"].append(r["record_id"])
        self.evlog.record(PRACTICE, "practice_explore", **row)
        return row

    def _propose_practice_candidate(self, unit: EffectUnit, trace: Trace) -> dict[str, Any]:
        """Coverage from practice: a HELD candidate whose replay arguments are kept aside (no L1 case)."""
        got = self._synth(self.kit(), unit, trace)
        res = got.get("res")
        if res is None or res.status != "ok" or res.record is None:
            return {"ok": False, "error": getattr(res, "error", "synthesis failed")}
        rec = res.record
        if self.library.versions(rec.name):
            rec.version = self.library.next_version(rec.name)
        rec.meta = {**rec.meta, "sw_practice_only": True, "sw_practice_unit": unit.unit_id,
                    "sw_practice_trace": trace.trace_id, "sw_practice_args": dict(res.replay_args),
                    "sw_practice_unit_request": unit.request, "case_holds": [PRACTICE_HOLD],
                    "evidence_class_of_source": PRACTICE}
        rec.holds = [PRACTICE_HOLD]
        self.library.propose(rec)
        self._event("practice_candidate", record=rec.record_id, unit=unit.unit_id)
        return {"ok": True, "record_id": rec.record_id}

    # -------------------------------------------------------------------------------------------- 7 repair / refine
    def refine_failures(self) -> list[dict[str, Any]]:
        out = []
        if not self.cfg.refine:
            return out
        for rid, trials in list(self.refine_queue.items()):
            if not self._budget_ok(builder=True):
                break
            rec = next((r for r in self.library.records() if r.record_id == rid), None)
            self.refine_queue.pop(rid, None)
            cur = self.library.current(rec.name) if rec is not None else None
            if rec is None or cur is None or rec.status == "retired" or rec.version < cur.version:
                continue
            new, tried, err = sw_refine(self.clients.builder, self.clients.builder_log, self.library, rec, trials,
                                        adapter=self.adapter, learner_run=self.learner_run,
                                        attempts=self.budget.sw_attempts, budget=self.cfg.synth_budget,
                                        retry_budget=self.cfg.synth_retry_budget, mode=self.cfg.mode)
            if new is not None:
                try:
                    self.library.propose(new)
                except Exception as e:  # noqa: BLE001 -- refused (e.g. provenance): reported, not fatal
                    err, new = f"refused: {type(e).__name__}: {e}"[:300], None
            out.append({"record_id": rid, "new": new.record_id if new else None, "error": err,
                        "attempts": [(a.n, a.status) for a in tried]})
            self._event("sw_refine", **out[-1])
        return out

    def repair_failures(self) -> list[dict[str, Any]]:
        out = []
        if not self.cfg.repair:
            return out
        kit = self.kit()
        for rid in list(dict.fromkeys(self.repair_queue)):
            if not self._budget_ok(builder=True):
                break
            self.repair_queue.remove(rid)
            rec = next((r for r in self.library.records() if r.record_id == rid), None)
            if rec is None or rec.status == "retired":
                continue
            before = library_state(self.library)
            r = kit.repair(rec.name)
            out.append({"record_id": rid, **{k: r.get(k) for k in ("ok", "fixed", "retired", "error")}})
            self._event("repair", **out[-1])
            self.replay(before)
        return out

    # -------------------------------------------------------------------------------------------- one stream task
    def step(self, ref: str) -> dict[str, Any]:
        """Everything the loop does after the stream episode of ``ref`` (within the per-task budgets)."""
        if self.stopped:
            return {"task": ref, "stopped": self.stopped}
        self.clients.guard.begin_task(ref)
        self.episodes_task = 0
        out: dict[str, Any] = {"task": ref}
        try:
            out["synthesized"] = self.synthesize_new()
            out["ladder"] = self.ladder_due()
            out["pool"] = self.run_pool()
            out["ladder"] += self.ladder_due()
            out["reattempts"] = self.reattempt(ref) if self.stream_outcome is not None else []
            out["practice"] = []
            for _ in range(self.budget.synthetic):
                if self.episodes_task >= self.budget.practice_episodes or not self._budget_ok(builder=True):
                    break
                r = self.practice_step(ref)
                if r is not None:
                    out["practice"].append(r)
            out["ladder"] += self.ladder_due()
            out["refine"] = self.refine_failures()
            out["repair"] = self.repair_failures()
            out["ladder"] += self.ladder_due()
        except TaskBudgetExceeded as e:                 # this task's budget: stop building for it, not the run
            self._event("budget", phase="step", reason=str(e))
        except BudgetExceeded as e:
            self.stopped = self.stopped or str(e)
        if self.clients.guard.tripped:
            self.stopped = self.stopped or self.clients.guard.tripped
        out["episodes"] = self.episodes_task
        out["builder_tokens"] = self.clients.guard.task_tokens
        out["task_budget"] = self.clients.guard.task_tripped
        out["stopped"] = self.stopped
        return out

    def run(self, refs: Iterable[str] | None = None) -> dict[str, Any]:
        """The online stream: for each learning task, its episode, then ``step``."""
        steps = []
        for ref in (list(refs) if refs is not None else self.stream):
            if self.stopped:
                break
            try:
                self.run_stream_task(ref)
            except BudgetExceeded as e:
                self.stopped = str(e)
                break
            steps.append(self.step(ref))
        return {"steps": steps, **self.report()}

    # -------------------------------------------------------------------------------------------- report
    def report(self) -> dict[str, Any]:
        recs = [r for r in self.library.records()]
        by_class = {c: len(self.evlog.rows(c)) for c in (NATURAL, REATTEMPT, PRACTICE)}
        fam = {f.key: f.instances for f in families(discover(self.natural.all(), self.adapter), min_traces=1)}
        return {"learner_run": self.learner_run, "synthesizer": self.cfg.synthesizer,
                "skills": [{"record_id": r.record_id, "status": r.status, "route": r.route_default,
                            "unit_key": r.unit_key, "l2_instances": sorted(r.l2_instances_passed()),
                            "practice_only": bool(r.meta.get("sw_practice_only"))} for r in recs],
                "natural_traces": len(self.natural.all()), "practice_traces": len(self.practice.all()),
                "reattempt_traces": len(self.reattempt_store.all()), "pool_run": list(self.pool_done),
                "families": fam, "evidence_rows": by_class, "evidence_log_ok": not self.evlog.verify(),
                "builder_log_ok": not [v for v in self.clients.builder_log.chain().values() if v.startswith("broken")],
                "executor_log_ok": not [v for v in self.clients.executor_log.chain().values()
                                        if v.startswith("broken")],
                "guard": self.clients.guard.summary(), "episodes": self.n_episodes, "stopped": self.stopped,
                "budget": self.budget.as_dict(), "config": dataclasses.asdict(self.cfg)}


__all__ = ["SWLoop", "SWConfig", "PRACTICE_HOLD", "trajectory_text"]
