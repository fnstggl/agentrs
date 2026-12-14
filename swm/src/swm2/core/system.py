"""``SWMv2``: the integrated system (ARCHITECTURE_V2 §2-§4, §7-§9).

One object owns, on disk under one directory::

    <root>/knowledge/        git-versioned knowledge repository (swm2.knowledge)
    <root>/ckpt/             the last checkpoint, swapped atomically: wm/ (swm2.wm save), skills/, state.json
    <root>/journal.jsonl     run journal (append-only; one line per task start/end, L1/L2/L3 event, save, resume)
    <root>/episodes/<ep>.json  per-episode trace: predictions, outcomes, surprises, notes, L1 chains, L2 tool calls,
                               commits, feedback, usage by role
    <root>/l3/<n>.json       L3 consolidation reports

API::

    swm = SWMv2(root, SWMConfig(engine="E4"), executor_llm=..., learner_llm=..., l1_llm=..., skills="auto")
    rec = swm.step(dev, ref)                       # make, run (L0/L1 in-task), grade, L0 docket, L2, maybe L3, save
    rec = swm.run_task(env, task, dev=dev)         # the same for an env/task made elsewhere
    swm.plugins(task, dev=dev, env=env)            # the runtime plugins (knowledge, world model, skills)
    swm.learn(record) / swm.consolidate()          # L2 on demand / L3 on demand
    swm.ingest_episodes([ExternalEpisode(...)], label=...)  # L0 for episodes run outside the loop (e.g. SLB blocks)
    swm.log(kind, **data)                          # append a line to the run journal (e.g. an external L2 session)
    swm.save(); SWMv2.load(root, ...)              # checkpoint / restart from disk
    swm.digests(probes)                            # briefing, predictions, repo head/tree, skills (criterion I)

The executor and the learner are separate LLM parameters; usage is booked per role (``UsageBook``).
"""
from __future__ import annotations

import atexit
import dataclasses
import datetime as _dt
import hashlib
import json
import os
import shutil
import weakref
from pathlib import Path
from typing import Any, Callable

from swm.agent import Task
from swm2.envs.protocol import Feedback
from swm2.knowledge import Entry, Repository, Scope, policy_of
from swm2.learner.engine import LearnBudget
from swm2.learner.levels import (Consolidator, EpisodeView, InTaskLearner, PostTaskLearner, cluster_surprises,
                                 write_docket)
from swm2.learner.procedure_tools import procedure_tools
from swm2.learner.tools import LearnContext
from swm2.runtime.loop import run_task as runtime_run_task
from swm2.runtime.procedures import DSLError, Procedure, ProcedurePlugin
from swm2.wm import EnumerativeProposer, WMPlugin, WorldModel

from .metering import Metered, UsageBook
from .plugins import KnowledgePlugin, WorldModelRuntime, sha
from .skills_slot import NullSkills, call, load_skills

FORMAT = "swm2.core/1"


@dataclasses.dataclass
class SWMConfig:
    engine: str = "E4"  # E1 (single-call L2) | E2 (agent L2) | E4 (cheap-model L1 + agent L2)
    l1: bool | None = None  # None: on for E4 only
    in_task_learning: bool = True  # False: L0 replayed after the task, no notes (ablation for criterion E)
    l2: bool = True
    l3_every: int = 10  # K tasks between consolidations (0: never)
    briefing_tokens: int = 1500
    use_knowledge_plugin: bool = True
    knowledge_push_only: bool = False  # True: briefing without the pull channel (no wm tool, no pull lines)
    use_wm_plugin: bool = True
    wm_predict_tool: bool = True
    note_bits: float = 2.0  # WMPlugin L0 note threshold
    l1_threshold_bits: float = 3.0
    l1_max_calls: int = 2
    l1_max_tokens: int = 1200
    l2_max_turns: int = 8
    l2_max_tool_calls: int = 20
    l2_max_tokens: int = 3000
    l2_max_writes: int = 8
    # Executor budget (R2.0). None: the environment's protocol (``dev.protocol``; AutomationBench: 50 turns, no
    # action cap, last turn's tool calls not executed), else the generic 30 turns / 200 actions. 0 actions = no cap.
    max_turns: int | None = None
    max_actions: int | None = None
    execute_final_turn: bool | None = None
    show_budget: bool = True  # remaining turns/actions after every tool result, in every condition
    procedures: bool = True  # L0 checks the triggers of retrieved learned procedures (R2.1); never writes one
    procedure_k: int = 5  # procedures retrieved per task
    # Software map (round 3, swm2.map), all off by default. map_learn: L0 (LLM-free) folds every learning episode's
    # own actions and observations into the per-service map, kept in its own knowledge repository <root>/map and
    # checkpointed with the system. map_plugin: the bounded map card (map_tokens) joins the briefing. map_l3: L3
    # also writes the optional per-service summary with the learner LLM (swm2.map.semantic; a live model is refused
    # unless map_l3_live).
    map_learn: bool = False
    map_plugin: bool = False
    map_tokens: int = 600
    map_l3: bool = False
    map_l3_live: bool = False
    # Structural environment map (swm3, swm2.smap), off by default. smap_learn: every observed transition is folded
    # (LLM-free) into a task-local overlay during the task and merged into <root>/smap at task end. smap_plugin:
    # the executor also gets the bounded brief (smap_tokens), the ``map`` query tool and state-conditioned hints
    # (smap_hint_tokens); suggestions and whether they were followed go to <root>/smap_utilization.jsonl.
    # smap_online=False freezes the overlay during the task (ablation).
    smap_learn: bool = False
    smap_plugin: bool = False
    smap_tokens: int = 300
    smap_hint_tokens: int = 60
    smap_online: bool = True
    # >>> SWM3 skills wiring (audit round 2; read by swm2.skills.component.SkillsComponent.bind / .plugin) >>>
    # skills_planner: offer the ``skill_plan`` composition tool (swm2.skills.planner) to the executor.
    # skills_enforce_contract: check every skill's first-class contract before and after each execution
    # (swm2.skills.enforce.guarded_run); False is an explicit opt-out and is never a default anywhere.
    # When a persistent structural map exists (<root>/smap/map.json), ``bind`` passes it as ``smap`` so that the
    # interface hashes of skill contracts use the learned map.
    skills_planner: bool = False
    skills_enforce_contract: bool = True
    # skills_auto: automatic skill acquisition (swm2.skills.auto) -- after every learning episode a durable job
    # discovers candidates in the captured traces, synthesises at most skills_auto_max_synth_per_task per task with
    # the learner model (own budget skills_auto_budget_usd per run), validates through the admission ladder and
    # admits; it does not depend on the L2 learner calling a skill tool. With it on, ``run_task`` also binds the
    # component by itself (swm2.skills.component.bind_system) when the caller has not.
    skills_auto: bool = False
    skills_auto_max_synth_per_task: int = 1
    skills_auto_budget_usd: float = 0.5
    skills_auto_min_instances: int | None = None  # None: record.L2_MIN_INSTANCES
    # skills_thick (SWM3 thick skills): whole-procedure skills -- deterministic gather / act compilation and
    # sub-family units in the acquisition job, and the bounded skill surface of the plugin (one tool per unit, at
    # most 4 tools, the gather skill named first in the task-start text, compact results).
    skills_thick: bool = False
    # <<< SWM3 skills wiring <<<
    # Knowledge write policy (R2.2-R2.4, knowledge/hygiene.py), fixed when the repository is created: "enforce"
    # makes every transaction (L0, L2, L3) pass the promotion and identifier checks; "off" leaves them to the
    # learner tools only (they always apply them); None: the repository default ("off").
    knowledge_write_policy: str | None = None
    # P3A recommendation 2: enforce write policy at transaction level (requires knowledge_write_policy="enforce"
    # on a fresh repo; this flag is a convenience alias that sets write_policy="enforce" at repository-init time
    # when knowledge_write_policy is None).  Default False keeps existing behaviour.
    enforce_write_policy: bool = False
    # P3A recommendation 5: suppress L1 on shape/count surprises of *successful* reads (R2.5 extension).
    # True (default for new configs) means no L1 call when ok=True and target in {"shape", "count"}.
    l1_suppress_success_shape: bool = True
    # P3A recommendation 6: prepend a numbered checklist of the top procedural rules to the briefing.
    # False by default (additive; existing behaviour unchanged).
    checklist_mode: bool = False
    # P3B: knowledge-to-action utilization tracking. False (default) keeps existing behaviour;
    # True adds UtilizationPlugin to the runtime plugin list and writes
    # ``<root>/utilization_log.jsonl`` with per-entry-task records.
    utilization_tracking: bool = False
    # P3D: prequential scoring via swm2.wm.scoring.PrequentialScorer. False (default) keeps
    # existing behaviour; True wires a PrequentialScorer into WMPlugin so every prediction is
    # sealed before its action and scored after, enabling criterion-B diagnostics and calibration.
    prequential_scoring: bool = False
    obs_limit: int = 3000
    exec_max_tokens: int = 4096
    l3_margin: float = 0.02
    l3_held_back: int = 200
    # SWM3 experience pipeline (swm2.experience). experience_pipeline: every episode's raw record is written to
    # <root>/experience/ before L0/L2/L3 and a durable job extracts a structured experience from it without an LLM
    # (kind "example", payload swm3.experience/1, author learner/XP). The entries are not served by the ordinary
    # briefing or the pull channel (situation field "experience"). experience_serving: ExperiencePlugin adds the
    # top experience_k rendered experiences (<= experience_tokens) to the briefing. experience_enrich: a second job
    # asks the learner LLM for a better goal / conditions / exceptions and validates every claim against the trace.
    # experience_recover_orphans: learn from the raw record of a task killed before its checkpoint (off: the record
    # is parked and the task's re-run is learned from, which keeps a restart byte-identical to its checkpoint).
    experience_pipeline: bool = True
    experience_serving: bool = False
    experience_enrich: bool = False
    experience_recover_orphans: bool = False
    experience_k: int = 2
    experience_tokens: int = 400
    experience_enrich_max_tokens: int = 700
    # SWM3 consolidation (swm2.consolidation). consolidation_v2: the knowledge pass of L3 is the evidence-driven
    # consolidation (layers E/H/A, confidence, abstraction validated on held-out episodes, contradiction decisions,
    # quarantine, regression gate, one transaction per run with a report under <root>/consolidation/ and
    # swm2.consolidation.rollback(repo, run_id)). Off (default): the lexical L3 pass, unchanged.
    consolidation_v2: bool = False
    # SWM3 learner variant: "default" (the L2 instructions as they were) or "swm3" (business rules, where the
    # governing instructions live, traps; no examples / mechanism cards -- those are acquired deterministically --
    # and the learner is shown longer excerpts of the text sources read before the first write).
    l2_variant: str = "default"
    # SWM3 utilization controller and online context (swm2.control), all off by default.
    # controller: ``swm2.control.Controller`` REPLACES the static knowledge package (KnowledgePlugin and its ``wm``
    # tool), the experience briefing, the map card / brief and the ``map`` tool: it selects a few typed items per
    # decision point under a token budget, injects nothing when nothing clears the floor, offers at most one lookup
    # tool (``recall``) and writes <root>/control/utilization.jsonl plus per-item utility statistics. The structural
    # map still LEARNS with smap_learn. ``control``: overrides of ``swm2.control.ControlConfig`` (weights, budgets,
    # floors, what is served). online_context: the executor loop calls the plugins' ``before_turn`` at every decision
    # boundary, so the controller can inject a short update resolved from the persistent snapshot plus the
    # task-local overlay (off: the controller acts at task start only; the overlay is still built and logged).
    # notes_memory: the conventional-notes baseline (``swm2.control.notes``): one learner call per task appends
    # free text to <root>/notes.md, and the file (cut to notes_tokens) is put in the next task's prompt.
    controller: bool = False
    online_context: bool = False
    control: dict[str, Any] = dataclasses.field(default_factory=dict)
    notes_memory: bool = False
    notes_tokens: int = 800
    # >>> SWM3 policy learning (swm2.policy), off by default >>>
    # policy_learning: after every learning episode its (looked-up field values, decision, score) row joins
    # <root>/policy and the decision tables per request kind are re-induced without an LLM (rules, default,
    # situations in which a decision is known to score 0, versions, policy-change cuts); ``PolicyPlugin`` shows the
    # table of the request's kind and the line about the request itself before the executor decides. ``policy``:
    # overrides of ``swm2.policy.store.DEFAULTS`` (serve, explore, llm_every, token budgets, ...).
    policy_learning: bool = False
    policy: dict[str, Any] = dataclasses.field(default_factory=dict)
    # <<< SWM3 policy learning <<<
    # >>> SWM3 block-level reasoning learner (swm2.learner.block), off by default >>>
    # l2_block = N > 0: the per-task L2 session is REPLACED by one session every N learning episodes over exactly
    # those N episodes (plus one line per earlier graded episode); it maintains the decision rulebook in
    # ``state["l2_block"]`` (rule_set / rule_retire; evidence class computed by learner.rulecheck, all graded episodes).
    # ``SWMv2.flush_block()`` closes a partial block at the end of a stream. The session uses the L2 model
    # (``SWMv2(l2_llm=...)``, default the learner model) with ``l2_max_tokens`` per call, and its own turn / tool /
    # write limits below. rules_briefing: ``RulebookPlugin`` puts the rulebook (<= l2_block_tokens tokens) into the
    # executor's system prompt at turn 0 whenever one exists (also in a frozen system).
    l2_block: int = 0
    l2_block_tokens: int = 900
    l2_block_max_turns: int = 5
    l2_block_max_tool_calls: int = 24
    l2_block_max_writes: int = 12
    rules_briefing: bool = True
    # rules_guard: a SETTLED rule as a checked precondition of compiled act skills (learner.block.make_guard): a
    # decision write through a skill that a settled rule covering the looked-up facts speaks against is refused
    # once, with the rule; off by default.
    rules_guard: bool = False
    # l2_block_mode "notes": the fair free-text baseline (swm2.learner.notes_block; arms R1B / R1BS). Same model,
    # settings, block size, flush and material as the rule learner, but ONE tool (notes_write) replacing a free-text
    # document of at most l2_block_tokens tokens, shown at turn 0 under the same header; no machine conditions, no
    # computed status, no recheck, no guard (rules_guard has nothing to act on).
    l2_block_mode: str = "rules"
    # l2_block_focus: the block session is split into one bounded sub-session per request type that is due, each
    # with the mechanical pre-analysis of that type (swm2.learner.analysis); in rules mode also: a contradicted
    # rule is repaired or retired in the session that follows it and is withheld from the executor meanwhile, and
    # in LEARNING runs the briefing names one untried decision for situations in which everything scored 0.
    l2_block_focus: bool = False
    # rules_explore: systematic exploration (swm2.learner.explore / explore_run): the system owns the decision
    # table, derives unsolved regions, tries one candidate decision per request in serving, writes the rules of
    # the wins, carries rule-determined decisions out itself and delivers the rules per request type.
    rules_explore: bool = False
    # synth (arm R3P, swm2.synth.live): experience as a test suite, knowledge as an ensemble of synth_k executable
    # policy programs re-synthesised every synth_every graded cases; the decision is made in code when the ensemble
    # is unanimous and the gate (synth_n_min cases, a supporting full score) is met; splits are the exploration.
    synth: bool = False
    synth_k: int = 5
    synth_every: int = 10
    synth_n_min: int = 40
    synth_explore_min: int = 20
    synth_close: bool = False    # the system also makes the closing call after a decision it carried out
    synth_support_min: int = 1   # full scores a unanimous decision's signature needs (0: unanimity alone decides)
    synth_serve_min: int = 0     # cases before a unanimous ensemble decides in SERVING (0: synth_n_min)
    synth_first: int = 10        # cases before the first synthesis (1: the documents are compiled after request 1)
    synth_folds: int = 0         # held-out selection before a window's test (0: off; swm2.synth.live.select)
    synth_budget_case: float = 0.0   # proposer budget per graded case, USD (0: none; swm2.synth.live.over_budget)
    synth_budget_window: float = 0.0   # HARD proposer budget per window, USD (0: none; swm2.synth.live.window_left)
    synth_show_max: int = 0      # cases a proposer prompt lists (0: the whole suite; swm2.synth.loop.sample)
    synth_show_chars: int = 0    # ... as characters of listing (0: no bound; swm2.synth.loop.show_bound)
    # <<< SWM3 block-level reasoning learner <<<

    def protocol(self, dev: Any = None) -> dict[str, Any]:
        """The executor budget this config gives on ``dev``: explicit fields win over ``dev.protocol``."""
        env = dict(getattr(dev, "protocol", None) or {})
        mt = self.max_turns if self.max_turns is not None else env.get("max_turns", 30)
        ma = self.max_actions if self.max_actions is not None else env.get("max_actions", 200)
        fx = self.execute_final_turn if self.execute_final_turn is not None else env.get("execute_final_turn", True)
        return {"max_turns": int(mt), "max_actions": int(ma or 0), "execute_final_turn": bool(fx),
                "show_budget": bool(self.show_budget),
                "source": "config" if self.max_turns is not None else env.get("source", "generic default")}

    def l1_enabled(self) -> bool:
        return self.l1 if self.l1 is not None else self.engine == "E4"

    def l2_engine(self) -> str:
        return "E1" if self.engine == "E1" else "E2"


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


_OPEN: "weakref.WeakSet[SWMv2]" = weakref.WeakSet()  # systems of this process, closed at exit (sandbox workers)
atexit.register(lambda: SWMv2.close_all())


@dataclasses.dataclass
class ExternalEpisode:
    """An episode run outside ``SWMv2.run_task`` (another runner, a benchmark harness), for ``ingest_episodes``.

    ``evidence_id`` becomes resolvable evidence (``SWMv2.resolve``). Transitions either were observed into
    ``swm.wm`` by the caller (``transition_ids``, with the surprise events passed to ``ingest_episodes``) or are
    given as ``swm2.wm.Transition`` objects (``transitions``) and observed here. Only agent-visible material belongs
    here: instruction, actions/observations, scalar reward."""

    evidence_id: str
    t: int
    instruction: str
    reward: float
    transition_ids: list[str] = dataclasses.field(default_factory=list)
    transitions: list[Any] = dataclasses.field(default_factory=list)
    entry_id: str = ""  # episode entry id (default: e-<evidence id, slugged>)
    brief: str = ""  # default: "Episode <evidence id>: <instruction> -> reward <r>"
    scope: str = ""
    payload: dict[str, Any] | None = None
    payload_type: str = "swm2.episode.external/1"
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)


def _text_sources(transitions: list[Any], *, max_sources: int = 6, min_chars: int = 400) -> list[dict[str, Any]]:
    """The text-bearing successful reads before the episode's first write, as {action, args, obs} (SWM3 learner
    variant). A write is an action whose arguments carry method POST/PUT/PATCH/DELETE; documentation lookups
    (api_search) are skipped. Longest first, at most ``max_sources``; observations are the agent's own."""
    out: list[dict[str, Any]] = []
    for x in transitions:
        d = x.as_dict() if hasattr(x, "as_dict") else dict(x)
        args = d.get("args") or {}
        method = str(args.get("method", "")).upper() if isinstance(args, dict) else ""
        if method in ("POST", "PUT", "PATCH", "DELETE"):
            break
        obs = d.get("observation")
        obs = obs if isinstance(obs, str) else json.dumps(obs, default=str)
        if not d.get("ok") or d.get("action") in ("api_search", "base64_encode") or len(obs) < min_chars:
            continue
        out.append({"action": d.get("action"), "args": args, "obs": obs})
    out.sort(key=lambda r: -len(r["obs"]))
    return out[:max_sources]


class SWMv2:
    def __init__(self, root: str | Path, config: SWMConfig | None = None, *, executor_llm: Any = None,
                 learner_llm: Any = None, l1_llm: Any = None, skills: Any = "auto",
                 is_read: Callable[[str], bool] | None = None, l2_llm: Any = None) -> None:
        """``is_read``: the environment's read-vs-write classifier for world-model action keys (the dev adapter's
        ``is_read``, e.g. ``swm2.envs.ab.ab_is_read``, ``AppWorldDev.is_read``); default: the WM's name-prefix rule.
        It is code, not state: pass the same one when loading (``SWMv2.load(root, is_read=...)``).
        ``l2_llm``: the model of the L2 learner (per-task or block-level, e.g. a reasoning client); default
        ``learner_llm``. Every other learner job (skills synthesis, notes, experience enrichment) uses
        ``learner_llm``."""
        self.root = Path(root)
        self.is_read = is_read
        _OPEN.add(self)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "episodes").mkdir(exist_ok=True)
        self.usage = UsageBook()
        self.state: dict[str, Any] = {"format": FORMAT, "n_episodes": 0, "t": 0, "since_l3": 0, "l3_runs": 0,
                                      "feedback_ids": [], "episode_ids": [], "scopes": [], "stream": {}}
        kdir = self.root / "knowledge"
        wp = config.knowledge_write_policy if config is not None else None
        # P3A: enforce_write_policy=True acts as a shorthand for knowledge_write_policy="enforce" when the
        # repository has not been created yet (additive; never overrides an explicit knowledge_write_policy).
        if wp is None and config is not None and config.enforce_write_policy:
            wp = "enforce"
        if wp not in (None, "off", "enforce"):
            raise ValueError(f"knowledge_write_policy must be None, 'off' or 'enforce', not {wp!r}")
        self.repo = Repository.open(kdir) if (kdir / "repo.json").exists() else \
            Repository.init(kdir, config={"write_policy": wp} if wp else None)
        self.skills = load_skills(skills, self.root / "ckpt" / "skills")
        ck = self._find_ckpt()
        self.resumed = ck is not None
        if ck is not None:
            st = json.loads((ck / "state.json").read_text())
            if st.get("format") != FORMAT:
                raise ValueError(f"unsupported checkpoint format {st.get('format')!r}")
            stored_cfg = st.get("config") or {}
            self.config = config or SWMConfig(**{k: v for k, v in stored_cfg.items()
                                                 if k in {f.name for f in dataclasses.fields(SWMConfig)}})
            self.wm = WorldModel.load(ck / "wm", proposers=[EnumerativeProposer()], is_read=is_read)
            call(self.skills, "load", ck / "skills")
            self.usage = UsageBook.from_dict(st.get("usage", {}))
            self.state = {k: v for k, v in st.items() if k not in ("config", "usage", "digests")}
            restored = None
            if st.get("repo_head") and self.repo.head != st["repo_head"]:
                # commits made after the checkpoint (a task killed mid-way): move the branch back to the
                # checkpoint's commit (mode="reset": same head sha as the checkpoint; the abandoned commits stay
                # reachable under refs/swm2/discarded/, nothing is deleted; falls back to a restore commit if the
                # checkpoint is not an ancestor of HEAD)
                self.repo.restore(st["repo_head"], message=f"resume: restore checkpoint {st['repo_head'][:12]}",
                                  mode="reset")
                restored = dict(getattr(self.repo, "last_restore", {}) or {})
            self._journal("resume", checkpoint=str(ck.name), n_episodes=self.state["n_episodes"],
                          repo_head=self.repo.head, repo_restored=restored)
        else:
            self.config = config or SWMConfig()
            self.wm = WorldModel(proposers=[EnumerativeProposer()], is_read=is_read)
        want = self.config.knowledge_write_policy
        have = str(self.repo.config.get("write_policy", "off"))
        if want is not None and want != have:
            raise ValueError(f"{kdir} was created with write_policy {have!r}; this config asks for {want!r} "
                             "(the policy is fixed when the repository is created)")
        self.map_store = self._open_map(self.state.get("map_head"))
        _scorer = None
        if self.config.prequential_scoring:
            from swm2.wm.scoring import PrequentialScorer
            _scorer = PrequentialScorer()
        self.inner_wm = WMPlugin(self.wm, note_bits=self.config.note_bits, prequential_scorer=_scorer)
        self._feedback = set(self.state["feedback_ids"])
        self._episodes = set(self.state["episode_ids"])
        self.set_llms(executor_llm=executor_llm, learner_llm=learner_llm, l1_llm=l1_llm, l2_llm=l2_llm)
        self.consolidator = Consolidator(margin=self.config.l3_margin, held_back=self.config.l3_held_back)
        self.experience: Any = None
        if self.config.experience_pipeline:  # SWM3: durable episode records + deterministic experience extraction
            from swm2.experience import ExperiencePipeline  # noqa: PLC0415
            cfg = self.config
            self.experience = ExperiencePipeline(
                self.root, self.repo, known=lambda ev: ev in self._episodes, journal=self._journal,
                recover_orphans=cfg.experience_recover_orphans, enrich=cfg.experience_enrich,
                enrich_max_tokens=cfg.experience_enrich_max_tokens)
            self._xp_llm()
            self._xp("recover", lambda xp: xp.recover())  # pending jobs and records of killed tasks
        # >>> SWM3 policy learning >>>
        self.policy: Any = None
        if self.config.policy_learning:
            from swm2.policy import PolicyStore  # noqa: PLC0415
            self.policy = PolicyStore(self.root, self.config.policy)
            self.policy.has_llm = learner_llm is not None or bool((self.policy.state.get("plausible") or {}))
            if self.resumed:  # rows of a task killed after the checkpoint are dropped with it
                self.policy.truncate(self._episodes)
        # <<< SWM3 policy learning <<<

    def _xp_llm(self) -> None:
        xp = getattr(self, "experience", None)
        if xp is not None:
            xp.learner_llm = (Metered(self.learner_llm.llm, self.usage, "learner_XP")
                              if (self.learner_llm is not None and self.config.experience_enrich) else None)

    def _xp(self, op: str, fn: Callable[[Any], Any]) -> Any:
        """One experience-pipeline call. It never breaks a task: an error is journaled, and what was not done stays
        in the durable queue for the next drain (step start, load)."""
        if self.experience is None:
            return None
        try:
            return fn(self.experience)
        except Exception as ex:  # noqa: BLE001
            self._journal("experience_error", op=op, error=f"{type(ex).__name__}: {ex}"[:500])
            return None

    def close(self) -> None:
        """Release processes the system holds: the world model's program sandbox worker (``WorldModel.close``).
        Idempotent; the system stays usable (a worker is started again on the next program evaluation)."""
        self.wm.close()

    @staticmethod
    def close_all() -> int:
        """Close every SWMv2 of this process that is still alive (also run at interpreter exit). -> how many."""
        n = 0
        for sw in list(_OPEN):
            try:
                sw.close()
                n += 1
            except Exception:  # noqa: BLE001 -- shutdown path: one failure must not keep other workers alive
                pass
        return n

    def __enter__(self) -> "SWMv2":
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False

    # ================================================================================== construction helpers
    @classmethod
    def load(cls, root: str | Path, **kw: Any) -> "SWMv2":
        root = Path(root)
        if not (root / "ckpt" / "state.json").exists() and not (root / "ckpt.new" / "state.json").exists() \
                and not (root / "ckpt.old" / "state.json").exists():
            raise FileNotFoundError(f"no checkpoint under {root}")
        return cls(root, kw.pop("config", None), **kw)

    def set_llms(self, *, executor_llm: Any = None, learner_llm: Any = None, l1_llm: Any = None,
                 l2_llm: Any = None) -> None:
        cfg = self.config
        self.executor_llm = Metered(executor_llm, self.usage, "executor") if executor_llm is not None else None
        self.learner_llm = Metered(learner_llm, self.usage, "learner_L2") if learner_llm is not None else None
        l2src = l2_llm if l2_llm is not None else learner_llm
        l2m = Metered(l2src, self.usage, "learner_L2") if l2src is not None else None
        self.block_llm = Metered(l2src, self.usage, "learner_L2B") if l2src is not None else None
        l1src = l1_llm if l1_llm is not None else learner_llm
        self.l1 = (InTaskLearner(Metered(l1src, self.usage, "learner_L1"), threshold_bits=cfg.l1_threshold_bits,
                                 max_calls=cfg.l1_max_calls, max_tokens=cfg.l1_max_tokens,
                                 suppress_success_shape=cfg.l1_suppress_success_shape)
                   if (cfg.l1_enabled() and l1src is not None) else None)
        self.l2 = (PostTaskLearner(l2m, engine=cfg.l2_engine(),
                                   budget=LearnBudget(max_turns=cfg.l2_max_turns, max_tool_calls=cfg.l2_max_tool_calls,
                                                      max_tokens=cfg.l2_max_tokens),
                                   max_writes=cfg.l2_max_writes, variant=cfg.l2_variant,
                                   extra_tools=lambda lc: (call(self.skills, "learner_tools", lc, default=[]) or [])
                                   + procedure_tools(lc))
                   if l2m is not None else None)
        self._xp_llm()

    def _open_map(self, head: str | None) -> Any:
        """The software map's own knowledge repository (``<root>/map``, ``swm2.map.store.MapStore``) when the config
        uses the map or one exists; on resume it is moved back to the checkpointed head like the knowledge
        repository. None otherwise."""
        mdir = self.root / "map"
        cfg = self.config
        if not (cfg.map_learn or cfg.map_plugin or cfg.map_l3 or (mdir / "repo.json").exists()):
            return None
        from swm2.map.store import MapStore  # noqa: PLC0415
        store = MapStore.open(mdir, create=True)
        if head and store.repo.head != head:
            store.repo.restore(head, message=f"resume: restore map checkpoint {head[:12]}", mode="reset")
        return store

    def _find_ckpt(self) -> Path | None:
        for name in ("ckpt", "ckpt.new", "ckpt.old"):  # a crash between the two renames of save() leaves one of these
            p = self.root / name
            if (p / "state.json").exists():
                return p
        return None

    # ================================================================================== evidence + journal
    def resolve(self, eid: str) -> bool:
        """Does an evidence id name something the system logged? (transition, feedback, episode record)"""
        if eid in self.wm.store.by_id or eid in self._feedback or eid in self._episodes:
            return True
        if self.experience is not None and self.experience.resolves(eid):  # adopted records of killed tasks
            return True
        e = self.repo.view.peek(eid)
        return e is not None and e.kind == "episode"

    def _journal(self, kind: str, **data: Any) -> None:
        line = {"ts": _now(), "kind": kind, **data}
        with open(self.root / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line, default=str, sort_keys=True) + "\n")

    def log(self, kind: str, **data: Any) -> None:
        """Append one line ``{"ts", "kind", **data}`` to the run journal (public form of what the loop writes; use it
        for steps a caller runs itself, e.g. an L2 session over externally built material)."""
        if not kind or not isinstance(kind, str):
            raise ValueError("journal kind must be a non-empty string")
        self._journal(kind, **data)

    def journal(self) -> list[dict[str, Any]]:
        p = self.root / "journal.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []

    # ================================================================================== runtime
    def situation(self, episode: str | None) -> dict[str, str]:
        """Retrieval context of an episode (R2.2): the episode's evidence id under the repository's episode-scope
        field, so an episode-scoped entry is served only in its own episode. Agent-visible only."""
        return {policy_of(self.repo).episode_scope_field: episode} if episode else {}

    def _xp_hidden(self) -> dict[str, str] | None:
        """Extra retrieval situation that keeps experience entries out of the ordinary briefing and pull channel
        (they are served by ``ExperiencePlugin`` only); None when the experience pipeline is off."""
        # >>> SWM3 thick skills (clean no-skills control): with the skills component off, admitted-skill entries
        # (Scope.where = {"skills": ["on"]}, swm2.skills.library) are not served as knowledge text either >>>
        off = {"skills": "off"} if getattr(self.skills, "name", "null") == "null" else {}
        # <<< SWM3 thick skills <<<
        if self.experience is None:
            return off or None
        from swm2.experience import HIDDEN_CONTEXT  # noqa: PLC0415
        return {**dict(HIDDEN_CONTEXT), **off}

    def plugins(self, task: Task, *, dev: Any = None, env: Any = None, trace: dict[str, Any] | None = None,
                episode: str | None = None) -> list[Any]:
        """``episode``: the evidence id of the running episode (default: ``trace["evidence_id"]``), passed to
        every retrieval as context."""
        trace = trace if trace is not None else {}
        scope = dev.scope(task) if dev is not None else ""
        ctx = self.situation(episode or trace.get("evidence_id"))
        keyer = dev.action_key if dev is not None else (lambda n, a: (n, dict(a or {})))
        cfg = self.config
        out: list[Any] = []
        # >>> SWM3 block learner: the rulebook, first in the briefing (turn 0), whenever one exists >>>
        if cfg.rules_explore and cfg.l2_block_focus and env is not None and (trace.get("learn")
                                                                             or self.state.get("l2_block")):
            from swm2.learner import block as l2b_, explore_run as xr_  # noqa: PLC0415
            st_ = l2b_.state_of(self.state, create=True)
            st_["focus"] = True
            xr_.note_tools(st_, env.tool_schemas(), lambda n, a: bool(self.wm.is_read(keyer(n, a)[0])))
        lb = self.state.get("l2_block") or {}
        exploring = bool(cfg.l2_block_focus and trace.get("learn") and lb.get("explore"))
        if cfg.rules_briefing and cfg.l2_block_mode != "notes" and (lb.get("rules") or exploring or lb.get("free")
                                                                   or lb.get("combos") or lb.get("xp") is not None):
            from swm2.learner.block import RulebookPlugin  # noqa: PLC0415
            out.append(RulebookPlugin(self.state["l2_block"], cfg.l2_block_tokens, trace.setdefault("rules", {}),
                                      explore=exploring))
        elif cfg.rules_briefing and (((self.state.get("l2_block") or {}).get("notes") or {}).get("text")
                                     or (exploring and cfg.l2_block_mode == "notes")):
            from swm2.learner.notes_block import NotesDocPlugin  # noqa: PLC0415  (fair notes baseline R1B)
            out.append(NotesDocPlugin(self.state["l2_block"], cfg.l2_block_tokens, trace.setdefault("rules", {}),
                                      explore=exploring))
        # <<< SWM3 block learner <<<
        if cfg.notes_memory:  # baseline R1: the whole notes file in the prompt (swm2.control.notes)
            from swm2.control.notes import NotesMemory  # noqa: PLC0415
            out.append(NotesMemory(self.root, cfg.notes_tokens).plugin(trace.setdefault("notes_memory", {})))
        # >>> SWM3 policy learning: the induced decision policy, matched on request kind and looked-up fields >>>
        if getattr(self, "policy", None) is not None:
            from swm2.policy import PolicyPlugin  # noqa: PLC0415
            if env is not None and not self.policy.state.get("actions"):
                self.policy.state["actions"] = {
                    f["name"]: {a: (sorted(map(str, p["enum"])) if isinstance(p, dict) and p.get("enum") else
                                    str((p or {}).get("type", "")))
                                for a, p in ((f.get("parameters") or {}).get("properties") or {}).items()}
                    for f in (s_.get("function", {}) for s_ in env.tool_schemas())
                    if f.get("name") and not self.wm.is_read(keyer(f["name"], {})[0])}
            out.append(PolicyPlugin(self.policy, scope, instruction=task.instruction,
                                    episode=episode or trace.get("evidence_id") or str(task.id), keyer=keyer,
                                    is_read=lambda k: bool(self.wm.is_read(k)), learn=bool(trace.get("learn")),
                                    trace=trace.setdefault("policy", {})))
        # <<< SWM3 policy learning <<<
        if cfg.controller:  # SWM3: the controller replaces every static serving plugin below
            return out + self._controlled_plugins(task, dev=dev, env=env, trace=trace, scope=scope, ctx=ctx,
                                                  keyer=keyer)
        if cfg.use_knowledge_plugin:
            out.append(KnowledgePlugin(self.repo, scope, budget_tokens=cfg.briefing_tokens,
                                       now_t=int(self.state["t"]) or None, trace=trace.setdefault("knowledge", {}),
                                       push_only=cfg.knowledge_push_only, context=ctx,
                                       checklist_mode=cfg.checklist_mode, hidden=self._xp_hidden()))
        if cfg.map_plugin and self.map_store is not None:
            from swm2.map.plugin import MapPlugin  # noqa: PLC0415
            out.append(MapPlugin(self.map_store, scope, env=dev.name if dev is not None else None,
                                 budget_tokens=cfg.map_tokens, trace=trace.setdefault("map", {})))
        if cfg.experience_serving and self.experience is not None:
            from swm2.experience import ExperiencePlugin  # noqa: PLC0415
            out.append(ExperiencePlugin(self.repo, scope, k=cfg.experience_k, budget_tokens=cfg.experience_tokens,
                                        trace=trace.setdefault("experience_served", {})))
        if cfg.use_wm_plugin:
            tools = [s["function"]["name"] for s in env.tool_schemas()] if env is not None else []
            out.append(WorldModelRuntime(self.inner_wm, keyer, in_task=cfg.in_task_learning,
                                         l1=self.l1 if cfg.in_task_learning else None,
                                         trace=trace.setdefault("wm", {}), predict_tool=cfg.wm_predict_tool,
                                         env_tools=tools))
        if cfg.procedures:
            procs = self.procedures_for(scope, trace=trace.setdefault("procedures", {}), context=ctx)
            if procs:
                out.append(ProcedurePlugin(procs, is_write=lambda n, a: not self.wm.is_read(keyer(n, a)[0]),
                                           instruction=task.instruction, trace=trace["procedures"]))
        sp = call(self.skills, "plugin", task)
        if sp is not None:
            out.append(sp)
        if sp is not None or cfg.synth:
            own_guard = self._rules_guard(sp, task, trace, keyer)
            if own_guard is not None:
                out.append(own_guard)
        if cfg.smap_learn or cfg.smap_plugin:  # structural map (swm2.smap): learns in after_action, flag-guarded
            from swm2.smap.plugin import smap_plugin_for  # noqa: PLC0415
            out.append(smap_plugin_for(self.root, learn=cfg.smap_learn, serve=cfg.smap_plugin,
                                       online=cfg.smap_online, brief_tokens=cfg.smap_tokens,
                                       hint_tokens=cfg.smap_hint_tokens, trace=trace.setdefault("smap", {}),
                                       env_name=str(getattr(dev, "name", "") or "env")))
        if cfg.utilization_tracking:
            from swm2.runtime.utilization import UtilizationPlugin  # noqa: PLC0415
            kp = next((p for p in out if getattr(p, "name", None) == "knowledge"), None)
            out.append(UtilizationPlugin(system_root=self.root, knowledge_plugin=kp))
        return out

    def _rules_guard(self, sp: Any, task: Task, trace: dict[str, Any], keyer: Any) -> Any:
        """SWM3 ``rules_guard``: give the skills plugin the settled-rule precondition of compiled act skills."""
        lb = self.state.get("l2_block") or {}
        if self.config.synth:   # R3P: the program ensemble owns the decision (also of compiled act skills)
            from swm2.synth import live as sl  # noqa: PLC0415
            cfg = self.config
            st = self._synth_state()
            is_read = lambda n, a: bool(self.wm.is_read(keyer(n, a)[0]))  # noqa: E731
            env = getattr(self, "_synth_env", None)
            guard = sl.make_guard(st, is_read=is_read, instruction=task.instruction,
                                  schemas=env.tool_schemas() if env is not None else [],
                                  runner=self._synth_runner(), serving=bool(trace.get("learn")),
                                  trace=trace.setdefault("synth", {}))
            if sp is not None:
                sp.decision_guard = guard
            return sl.SynthGuard(guard, is_read)
        if self.config.rules_guard and self.config.rules_explore and lb.get("xp") is not None:
            from swm2.learner.block import make_parts_note  # noqa: PLC0415
            from swm2.learner.explore_run import XGuard, make_xguard  # noqa: PLC0415
            is_read = lambda n, a: bool(self.wm.is_read(keyer(n, a)[0]))  # noqa: E731
            tr = trace.setdefault("rules_guard", {})
            tr["xp"] = True
            sp.decision_guard = make_xguard(lb, is_read=is_read, instruction=task.instruction, trace=tr,
                                            serving=bool(trace.get("learn")))
            return XGuard(sp.decision_guard, is_read, lb, instruction=task.instruction,
                          budget_tokens=self.config.l2_block_tokens, serving=bool(trace.get("learn")), trace=tr,
                          parts=make_parts_note(lb, is_read=is_read, instruction=task.instruction, trace=tr))
        if self.config.rules_guard and (lb.get("rules") or lb.get("combos")):   # (part lookups need rules too)
            from swm2.learner.block import GuardPlugin, make_guard  # noqa: PLC0415
            is_read = lambda n, a: bool(self.wm.is_read(keyer(n, a)[0]))  # noqa: E731
            sp.decision_guard = make_guard(
                self.state["l2_block"], is_read=is_read, instruction=task.instruction,
                trace=trace.setdefault("rules_guard", {}),
                explore=bool(self.config.l2_block_focus and trace.get("learn")))   # explore: not binding
            if self.config.l2_block_focus:   # the same guard on the agent's own decision calls (one "asked" set)
                from swm2.learner.block import make_parts_note  # noqa: PLC0415
                return GuardPlugin(sp.decision_guard, is_read, parts=make_parts_note(
                    self.state["l2_block"], is_read=is_read, instruction=task.instruction,
                    trace=trace["rules_guard"]))
        return None

    def _synth_state(self) -> dict[str, Any]:
        """The R3P state with the options of THIS configuration (a snapshot may be tested under other options)."""
        from swm2.synth import live as sl  # noqa: PLC0415
        cfg = self.config
        st = sl.state_of(self.state, k=cfg.synth_k, every=cfg.synth_every, n_min=cfg.synth_n_min,
                         explore_min=cfg.synth_explore_min)
        st["opts"].update(support_min=int(cfg.synth_support_min), close=bool(cfg.synth_close),
                          serve_min=int(cfg.synth_serve_min) or None, first=int(cfg.synth_first),
                          folds=int(cfg.synth_folds), budget_case=float(cfg.synth_budget_case) or None,
                          budget_window=float(cfg.synth_budget_window) or None,
                          show_max=int(cfg.synth_show_max) or None,
                          show_chars=int(cfg.synth_show_chars) or None)
        return st

    def _synth_runner(self) -> Any:
        r = getattr(self, "synth_runner", None)   # tests inject one; otherwise the sandbox, and only the sandbox
        if r is None:
            from swm2.synth import execbox  # noqa: PLC0415
            r = execbox.run_program
        return r

    def _controlled_plugins(self, task: Task, *, dev: Any, env: Any, trace: dict[str, Any], scope: str,
                            ctx: dict[str, Any], keyer: Any) -> list[Any]:
        """Runtime plugins with ``controller=True``: the world model runtime (learning, optional ``wm_predict``),
        learned-procedure trigger checks, skills, the structural map in learn-only mode, and the ``Controller`` --
        the only plugin that serves stored knowledge."""
        from swm2.control import ControlConfig, Controller  # noqa: PLC0415
        cfg = self.config
        ccfg = ControlConfig.from_dict(cfg.control)
        out: list[Any] = []
        tools = [s["function"]["name"] for s in env.tool_schemas()] if env is not None else []
        wm_rt = None
        if cfg.use_wm_plugin:
            wm_rt = WorldModelRuntime(self.inner_wm, keyer, in_task=cfg.in_task_learning,
                                      l1=self.l1 if cfg.in_task_learning else None, trace=trace.setdefault("wm", {}),
                                      predict_tool=cfg.wm_predict_tool, env_tools=tools)
            out.append(wm_rt)
        if cfg.procedures:
            procs = self.procedures_for(scope, trace=trace.setdefault("procedures", {}), context=ctx)
            if procs:
                out.append(ProcedurePlugin(procs, is_write=lambda n, a: not self.wm.is_read(keyer(n, a)[0]),
                                           instruction=task.instruction, trace=trace["procedures"]))
        sp = call(self.skills, "plugin", task)
        skill_tools: list[Any] = []
        if sp is not None:
            out.append(sp)
        if sp is not None or cfg.synth:
            own_guard = self._rules_guard(sp, task, trace, keyer)
            if own_guard is not None:
                out.append(own_guard)
            if ccfg.skill_hints:
                try:
                    skill_tools = list(sp.tools(task))
                except Exception:  # noqa: BLE001 -- hints are optional; the skills plugin itself is unaffected
                    skill_tools = []
        smap = None
        if cfg.smap_learn:
            from swm2.smap.plugin import smap_plugin_for  # noqa: PLC0415
            smap = smap_plugin_for(self.root, learn=True, serve=False, online=cfg.smap_online,
                                   trace=trace.setdefault("smap", {}),
                                   env_name=str(getattr(dev, "name", "") or "env"))
            smap.brief(task)  # loads the persistent map now, so the controller snapshots it (the loop calls it again)
            out.append(smap)
        predictor = (lambda a, kw: wm_rt._predict(*keyer(a, kw))) if (wm_rt is not None and ccfg.predictions) else None
        out.append(Controller(self.root, self.repo, scope, cfg=ccfg, keyer=keyer,
                              is_read=lambda k: bool(self.wm.is_read(k)), context=ctx,
                              now_t=int(self.state["t"]) or None, smap_plugin=smap,
                              episode=trace.get("evidence_id") or str(task.id),
                              env_name=str(getattr(dev, "name", "") or "env"), env_tools=tools,
                              trace=trace.setdefault("controller", {}), predictor=predictor,
                              skill_tools=skill_tools, online=cfg.online_context,
                              learn=trace.get("learn")))  # C13: a frozen probe excludes same-task sources
        return out

    def procedures_for(self, scope: str, *, trace: dict[str, Any] | None = None,
                       context: dict[str, Any] | None = None) -> list[Procedure]:
        """Learned procedures that apply at ``scope`` (R2.1) in the situation ``context``, most specific and best
        evidenced first, at most ``procedure_k``. Read-only: a malformed one is skipped and recorded, never
        repaired."""
        trace = trace if trace is not None else {}
        hits = self.repo.view.recall(scope, kinds=("procedure",), k=self.config.procedure_k,
                                     statuses=("hypothesis", "confirmed"), context=context or None)
        out, bad = [], []
        for h in hits:
            e = self.repo.view.peek(h.id)
            try:
                out.append(Procedure.from_entry(e.id, e.brief, e.payload))
            except DSLError as ex:
                bad.append({"id": h.id, "error": str(ex)[:200]})
        trace["retrieved"] = [p.id for p in out]
        if bad:
            trace["malformed"] = bad
        return out

    def step(self, dev: Any, ref: str, *, learn: bool = True) -> dict[str, Any]:
        t = int(self.state["t"])
        env, task = dev.make(ref, t)
        return self.run_task(env, task, dev=dev, ref=ref, learn=learn)

    def run_stream(self, dev: Any, refs: list[str], *, learn: bool = True, stream: str = "") -> list[dict[str, Any]]:
        """Run ``refs`` in order, resuming after the last checkpointed position of ``stream`` (criterion I)."""
        key = stream or f"{dev.name}"
        start = int(self.state.get("stream", {}).get(key, 0))
        out = []
        for pos in range(start, len(refs)):
            rec = self.step(dev, refs[pos], learn=learn)
            self.state.setdefault("stream", {})[key] = pos + 1
            self.save(note=f"stream {key} pos {pos + 1}")
            out.append(rec)
        return out

    def run_task(self, env: Any, task: Task, *, dev: Any, ref: str | None = None, learn: bool = True,
                 save: bool = True) -> dict[str, Any]:
        if self.executor_llm is None:
            raise RuntimeError("no executor LLM configured")
        cfg = self.config
        self._xp("drain", lambda xp: xp.drain())  # step start: jobs left pending or failed-retryable earlier
        n = int(self.state["n_episodes"]) + 1
        epid = f"ep{n:04d}"
        t = int(task.meta.get("t", self.state["t"])) if isinstance(task.meta, dict) else int(self.state["t"])
        ref = ref or (task.meta or {}).get("ref") or task.id
        task2 = Task(id=epid, instruction=task.instruction, domain=task.domain, context=task.context,
                     meta={**(task.meta or {}), "ref": ref, "t": t})
        scope = dev.scope(task2)
        ep_ev = f"{dev.name}:{epid}"
        fb_id = f"{dev.name}:{epid}:feedback"
        self.inner_wm.env = dev.name
        trace: dict[str, Any] = {"episode": epid, "evidence_id": ep_ev, "ref": ref, "t": t, "scope": scope,
                                 "config": dataclasses.asdict(cfg), "instruction": task.instruction[:3000],
                                 "learn": bool(learn)}  # XP2-F1: a frozen probe run stays marked in the saved trace
        u0 = self.usage.as_dict()
        self._journal("task_start", episode=epid, ref=ref, t=t, repo_head=self.repo.head)
        call(self.skills, "ensure_bound", self, dev)  # SWM3 skills: bind by itself when a dev is available
        self._synth_env = env
        plugins = self.plugins(task2, dev=dev, env=env, trace=trace, episode=ep_ev)
        wm_rt = next((p for p in plugins if isinstance(p, WorldModelRuntime)), None)
        proto = cfg.protocol(dev)
        trace["protocol"] = proto
        ep, ctx = runtime_run_task(self.executor_llm, env, task2, plugins, env_name=dev.name,
                                   max_turns=proto["max_turns"], max_actions=proto["max_actions"] or None,
                                   execute_final_turn=proto["execute_final_turn"], show_budget=proto["show_budget"],
                                   obs_limit=int(getattr(dev, "obs_limit", cfg.obs_limit) or cfg.obs_limit),
                                   max_tokens=cfg.exec_max_tokens, online_context=cfg.online_context)
        ctl = next((p for p in plugins if getattr(p, "name", None) == "controller"), None) if cfg.controller else None
        # ---------------------------------------------------------------- evaluator side -> scalar feedback
        fb: Feedback = dev.evaluate(ref, env, ep)
        self._feedback.add(fb_id)
        self._episodes.add(ep_ev)
        self.state["feedback_ids"].append(fb_id)
        self.state["episode_ids"].append(ep_ev)
        if scope not in self.state["scopes"]:
            self.state["scopes"].append(scope)
        # audit-3 F7: in a frozen run (learn=False) the score goes to NO component -- not to the world model, the
        # controller, the skills component, the experience record or the repository. It is returned to the caller
        # (``rec["feedback"]``) and kept in the episode's trace file, which nothing in the system reads. (The
        # runner still tests on a private copy of the snapshot and deletes it; this is the second lock.)
        seen_fb = fb.as_dict() if learn else {"success": None, "score": None, "reward": None, "text": "",
                                              "withheld": "frozen run: feedback is not shown to the system"}
        fb_events = wm_rt.feedback(task2, fb.reward) if (wm_rt is not None and learn) else []
        for ch in trace.get("wm", {}).get("l1", []):  # R2.5: chains scored by outcome
            ch.setdefault("outcome", {})["episode_score"] = fb.score if learn else None
        wtrace = trace.get("wm", {})
        surprises = {e["id"]: e for s in wtrace.get("steps", []) for e in s.get("events", [])}
        for e in wtrace.get("replayed_events", []) + fb_events:
            surprises.setdefault(e["id"], e)
        surprises_l = list(surprises.values())
        tr_ids = [s["id"] for s in wtrace.get("steps", [])]
        if self.experience is not None:  # SWM3: raw record + jobs on disk before any learning (L0, L2, L3)
            from swm2.experience import build_raw  # noqa: PLC0415
            self._xp("record", lambda xp: xp.record(build_raw(
                episode_id=ep_ev, env=dev.name, ref=ref, t=t, scope=scope, instruction=task.instruction,
                transitions=[x.as_dict() for x in ep.transitions], feedback={**seen_fb, "id": fb_id},
                final=ep.final, stopped=ep.stopped, usage=ep.usage.as_dict(),
                provenance={"source": "run_task", "repo_head": self.repo.head, "protocol": proto},
                keyer=dev.action_key, is_read=self.wm.is_read,
                ids={s["step"]: s["id"] for s in wtrace.get("steps", []) if "id" in s},
                learn=learn)))  # learn=False (a frozen probe run): recorded, no experience extracted
        # ---------------------------------------------------------------- L0: episode record + docket clustering
        with self.repo.transaction(f"L0 episode {epid} ({ref})", t=t, author="learner/L0") as tx:
            tx.add(Entry(id=f"e-{epid}", kind="episode", status="confirmed", scope=Scope(paths=[scope] if scope else []),
                         brief=f"Episode {epid}: {' '.join(task.instruction.split())[:200]} -> "
                               + (f"success={fb.success} score={fb.score:.2f}" if learn else "not graded (frozen run)"),
                         derived_from=[fb_id, ep_ev] + tr_ids[:60], payload_type="swm2.episode/1",
                         payload={"evidence_id": ep_ev, "feedback_id": fb_id, "feedback": seen_fb,
                                  "transitions": tr_ids, "surprises": sorted(surprises)[:100],
                                  "actions_by_source": ep.actions_by_source()},
                         meta={"reward": fb.reward, "score": fb.score, "t": t} if learn else {"t": t}))
            docket_ops = write_docket(tx, self.wm, cluster_surprises(surprises_l), scope=scope, episode_ev=ep_ev)
            tx.note(provenance={"episode": ep_ev, "level": "L0"})
        l0_commit = tx.result.snapshot_id if tx.result else None
        if ctl is not None:  # SWM3 controller: gated promotion of observed overlay facts, then the utilization log
            try:
                if learn:
                    ids = {s["step"]: s["id"] for s in wtrace.get("steps", []) if "id" in s}
                    ctl.promote(self.repo, t=t, episode_ev=ep_ev, evidence_id=lambda i: ids.get(i, ""))
                ctl.finish(fb.score if learn else None, fb.success if learn else None, learn=learn)
            except Exception as ex:  # noqa: BLE001 -- bookkeeping must not lose the episode
                self._journal("controller_error", episode=epid, error=f"{type(ex).__name__}: {ex}"[:500])
        # >>> SWM3 policy learning: the graded episode joins the evidence table; tables are re-induced >>>
        if learn and getattr(self, "policy", None) is not None:
            try:
                from swm2.policy import episode_case  # noqa: PLC0415
                pp = next((p for p in plugins if getattr(p, "name", None) == "policy"), None)
                case = episode_case(task.instruction, [x.as_dict() for x in ep.transitions], keyer=dev.action_key,
                                    is_read=lambda k: bool(self.wm.is_read(k)))
                if case is not None:
                    pol = self.policy.observe(case, episode=ep_ev, ref=ref, t=t, scope=scope, score=fb.score,
                                              full=bool(fb.success), instruction=task.instruction,
                                              advised=dict(pp.advised) if pp is not None else None)
                    every = int(self.policy.opts["llm_every"])
                    from swm2.policy.llm import needed, propose  # noqa: PLC0415
                    due = bool(every) and len(self.policy.rows) % every == 0
                    if not due and every and self.policy.opts["llm_on_demand"] and int(self.policy.state["llm"].get(
                            "calls", 0)) < 2 + len(self.policy.rows) // 3:   # bounded: at most one call per 3 tasks
                        due = needed(self.policy, scope)
                    if due and self.learner_llm is not None:
                        pol["llm"] = propose(self.policy, scope, Metered(self.learner_llm.llm, self.usage,
                                                                         "learner_policy"), t=t)
                    trace.setdefault("policy", {})["learned"] = pol
                    self._journal("policy", episode=epid, request_kind=pol.get("kind"),
                                  **{k: v for k, v in pol.items() if k not in ("episode", "kind")})
            except Exception as ex:  # noqa: BLE001 -- bookkeeping must not lose the episode
                self._journal("policy_error", episode=epid, error=f"{type(ex).__name__}: {ex}"[:500])
        # <<< SWM3 policy learning <<<
        xp_out = None
        if self.experience is not None:  # deterministic extraction: needs no LLM and does not wait for L2
            self._xp("extract", lambda xp: xp.drain(("extract",)))
            xp_out = self._xp("outcome", lambda xp: xp.files.outcome(ep_ev))
        self.inner_wm.reports.clear()
        call(self.skills, "on_episode", ep, fb if learn else None, episode_id=epid, env_name=dev.name, dev=dev,
             learn=learn)
        rec: dict[str, Any] = {"episode": epid, "ref": ref, "t": t, "scope": scope, "feedback": fb.as_dict(),
                               "feedback_id": fb_id, "summary": ep.summary(), "l0": {"commit": l0_commit,
                                                                                    "docket": docket_ops}}
        if learn and cfg.map_learn and self.map_store is not None:  # the episode's own observations, no outcome
            rec["map_l0"] = trace["map_l0"] = self.map_update(ep, dev=dev, ref=ref, scope=scope, evidence=ep_ev, t=t)
        trace.update(transitions=[x.as_dict() for x in ep.transitions], final=ep.final, stopped=ep.stopped,
                     notes=[dataclasses.asdict(x) for x in ep.notes], tool_calls=ep.tool_calls,
                     feedback={**fb.as_dict(), "id": fb_id}, feedback_events=fb_events,
                     l0={"commit": l0_commit, "docket": docket_ops, "n_surprises": len(surprises_l)})
        # ---------------------------------------------------------------- L2 post-task learning
        if learn and cfg.l2 and self.l2 is not None and not cfg.l2_block:
            view = EpisodeView(episode=ep_ev, task_id=epid, instruction=task.instruction,
                               transitions=[{"id": s["id"], "action": s["key"], "args": s["args"], "ok": s["ok"],
                                             "status": s.get("status"), "obs": s["obs"]}
                                            for s in wtrace.get("steps", [])],
                               notes=[dataclasses.asdict(x) for x in ep.notes], final=ep.final,
                               feedback={**fb.as_dict(), "id": fb_id}, surprises=surprises_l, scope=scope,
                               actions=list(dict.fromkeys(s["key"] for s in wtrace.get("steps", []))),
                               sources=_text_sources(ep.transitions) if cfg.l2_variant == "swm3" else [])
            trace["l2"] = self.learn(view, t=t)
            rec["l2"] = {k: trace["l2"][k] for k in ("engine", "stopped", "tool_calls", "ok_calls", "commits")}
        # >>> SWM3 block learner: queue the graded episode; one session when the block is full >>>
        if learn and cfg.l2 and cfg.l2_block > 0:
            from swm2.learner import block as l2b  # noqa: PLC0415
            n_pending = l2b.add_episode(self.root, self.state, l2b.episode_record(
                evidence_id=ep_ev, t=t, instruction=task.instruction,
                transitions=[x.as_dict() for x in ep.transitions], score=fb.score,
                is_read=lambda name, a: bool(self.wm.is_read(dev.action_key(name, a)[0]))),
                focus=cfg.l2_block_focus)
            self.state["l2_block"]["domain"] = str(task.domain or dev.name)
            rec["l2_block"] = trace["l2_block"] = (self._run_block(self.state["l2_block"]["domain"])
                                                   if n_pending >= cfg.l2_block else
                                                   {"block": None, "stopped": "pending", "pending": n_pending})
        # <<< SWM3 block learner <<<
        if learn and cfg.synth:   # R3P: the graded case joins the suite; programs are re-checked / re-synthesised
            from swm2.synth import live as sl  # noqa: PLC0415
            rec["synth"] = sl.after_episode(
                sl.state_of(self.state), instruction=task.instruction,
                transitions=[x.as_dict() for x in ep.transitions], score=fb.score,
                is_read=lambda name, a: bool(self.wm.is_read(dev.action_key(name, a)[0])),
                chat=getattr(self, "synth_llm", None), runner=self._synth_runner(),
                rejected=(trace.get("synth") or {}).get("rejected"),
                log=lambda s_: self._journal("synth", episode=epid, note=s_))
            trace.setdefault("synth", {})["learn"] = rec["synth"]
        # >>> SWM3 skills: per-episode measurement, then the automatic acquisition job (swm2.skills.auto) >>>
        from swm2.skills.metrics import episode_metrics  # noqa: PLC0415
        rec["skills"] = trace["skills"] = episode_metrics(ep)
        sk_auto = call(self.skills, "after_learning", episode_id=epid, learn=learn)
        if sk_auto is not None:
            rec["skills_auto"] = trace["skills_auto"] = sk_auto
        # <<< SWM3 skills <<<
        if self.experience is not None:
            if cfg.experience_enrich:
                self._xp("enrich", lambda xp: xp.drain(("enrich",)))
            rec["experience"] = trace["experience"] = (
                {"skip_reason": xp_out.get("skip_reason"), "results": xp_out.get("results", [])}
                if xp_out is not None else {"pending": True})
        if learn and cfg.notes_memory and self.learner_llm is not None:  # baseline R1: one free-text notes call
            from swm2.control.notes import NotesMemory  # noqa: PLC0415
            rec["notes_memory"] = trace.setdefault("notes_memory", {})["update"] = NotesMemory(
                self.root, cfg.notes_tokens).update(
                    Metered(self.learner_llm.llm, self.usage, "learner_notes"), episode=epid,
                    instruction=task.instruction, transitions=[x.as_dict() for x in ep.transitions], final=ep.final,
                    feedback_text=fb.text)
        # ---------------------------------------------------------------- L3 every K tasks
        self.state["n_episodes"] = n
        self.state["t"] = t + 1
        self.state["since_l3"] = int(self.state["since_l3"]) + 1
        if learn and cfg.l3_every and self.state["since_l3"] >= cfg.l3_every:
            rec["l3"] = self.consolidate()
            trace["l3"] = {"report": rec["l3"]["path"], "commit": rec["l3"]["commit"]}
        u1 = self.usage.as_dict()
        trace["usage_delta"] = {r: {k: round(u1[r][k] - u0.get(r, {}).get(k, 0), 6) for k in ("cost_usd", "calls",
                                                                                         "prompt_tokens", "completion_tokens")}
                                for r in u1}
        rec["usage_delta"] = trace["usage_delta"]
        rec["l1_chains"] = len(wtrace.get("l1", []))
        rec["trace_path"] = str(self.root / "episodes" / f"{epid}.json")
        _atomic_write(self.root / "episodes" / f"{epid}.json", json.dumps(trace, default=str, indent=1))
        self._journal("task_end", episode=epid, ref=ref, success=fb.success if learn else None,
                      score=fb.score if learn else None,  # F7: the journal of a frozen run holds no score
                      actions=len(ep.transitions), l1_chains=rec["l1_chains"], repo_head=self.repo.head,
                      usage_delta=trace["usage_delta"])
        if save:
            self.save(note=f"after {epid}")
        return rec

    # ================================================================================== external episodes
    def ingest_episodes(self, episodes: list[ExternalEpisode], *, label: str, surprises: list[dict[str, Any]] = (),
                        scope: str | None = None, save: bool = False, note: str = "") -> dict[str, Any]:
        """L0 for episodes run outside the loop, as one unit (e.g. one SLB block). LLM-free.

        1. ``transitions`` of each episode, if given, are observed into the world model here (their surprise
           events join ``surprises``); ``transition_ids`` name transitions the caller already observed.
        2. The episode evidence ids become resolvable; ``state`` advances: ``n_episodes`` and ``since_l3`` by
           ``len(episodes)``, ``t`` to ``max(t, max episode t)``; scopes are recorded.
        3. One repository transaction authored ``learner/L0``: one ``episode`` entry per episode, then the docket
           (``write_docket`` over ``cluster_surprises(surprises)``), as ``run_task`` does after each task.
        4. A journal line ``ingest`` with the label, episode ids, the L0 commit and the repo head.

        ``scope``: scope of the docket questions (default: the last episode's scope). L2 and L3 stay with the caller
        (``learn``/``LearnSession`` with ``log`` for the record, ``consolidate``). ``save=True`` checkpoints after.
        Returns ``{"label", "episodes", "transitions", "l0": {"commit", "docket"}, "n_surprises", "repo_head"}``."""
        if not episodes:
            raise ValueError("no episodes to ingest")
        if not label:
            raise ValueError("label is required (it names the unit in the journal and the commit message)")
        ids = [e.evidence_id for e in episodes]
        if len(set(ids)) != len(ids) or any(i in self._episodes for i in ids):
            raise ValueError("episode evidence ids must be new and distinct")
        events = [dict(x) for x in surprises]
        tr_ids: dict[str, list[str]] = {}
        for e in episodes:
            got = list(e.transition_ids)
            for tr in e.transitions:
                rep = self.wm.observe(tr)
                got.append(rep.transition_id)
                events += [dataclasses.asdict(x) for x in rep.events]
            unknown = [i for i in got if i not in self.wm.store.by_id]
            if unknown:
                raise ValueError(f"{e.evidence_id}: transitions not in the world model: {unknown[:5]}")
            tr_ids[e.evidence_id] = got
        for e in episodes:
            self._episodes.add(e.evidence_id)
            self.state["episode_ids"].append(e.evidence_id)
            if e.scope and e.scope not in self.state["scopes"]:
                self.state["scopes"].append(e.scope)
        t_max = max(int(e.t) for e in episodes)
        dscope = scope if scope is not None else episodes[-1].scope
        with self.repo.transaction(f"L0 ingest {label} ({len(episodes)} episodes)", t=t_max,
                                   author="learner/L0") as tx:
            entry_ids = []
            for e in episodes:
                eid = e.entry_id or tx.new_id("episode", e.evidence_id)
                req = " ".join(e.instruction.split())[:200]
                tx.add(Entry(id=eid, kind="episode", status="confirmed",
                             scope=Scope(paths=[e.scope] if e.scope else []),
                             brief=e.brief or f"Episode {e.evidence_id}: {req} -> reward {e.reward:g}",
                             derived_from=[e.evidence_id] + tr_ids[e.evidence_id][:60], payload_type=e.payload_type,
                             payload=e.payload if e.payload is not None else
                             {"evidence_id": e.evidence_id, "t": e.t, "reward": e.reward,
                              "transitions": tr_ids[e.evidence_id]},
                             meta={"reward": e.reward, "t": e.t, **e.meta}, first_seen_t=int(e.t)))
                entry_ids.append(eid)
            docket_ops = write_docket(tx, self.wm, cluster_surprises(events), scope=dscope,
                                      episode_ev=episodes[-1].evidence_id)
            tx.note(provenance={"level": "L0", "ingest": label, "episodes": ids})
        commit = tx.result.snapshot_id if tx.result else None
        self.state["n_episodes"] = int(self.state["n_episodes"]) + len(episodes)
        self.state["since_l3"] = int(self.state["since_l3"]) + len(episodes)
        self.state["t"] = max(int(self.state["t"]), t_max)
        self._journal("ingest", label=label, episodes=ids, entries=entry_ids, l0_commit=commit,
                      n_surprises=len(events), repo_head=self.repo.head)
        if save:
            self.save(note=note or f"ingest {label}")
        return {"label": label, "episodes": ids, "entries": entry_ids, "transitions": tr_ids,
                "l0": {"commit": commit, "docket": docket_ops}, "n_surprises": len(events), "repo_head": self.repo.head}

    # ================================================================================== learning
    def learn(self, view: EpisodeView, *, t: int | None = None) -> dict[str, Any]:
        """L2 on one episode view; returns the inspectable record (tool log, commits, usage)."""
        if self.l2 is None:
            return {"engine": None, "stopped": "no learner", "tool_calls": 0, "ok_calls": 0, "commits": []}
        lc = LearnContext(repo=self.repo, wm=self.wm, resolve=self.resolve, level="L2", t=t, episode=view.episode,
                          scope=view.scope, session_id=f"{view.task_id}-L2", max_writes=self.config.l2_max_writes)
        rep, material = self.l2.learn(view, lc)
        out = {"engine": rep.engine, "stopped": rep.stopped, "turns": rep.turns, "tool_calls": rep.tool_calls,
               "ok_calls": rep.ok_calls, "final": rep.final[:2000], "usage": rep.usage.as_dict(),
               "log": rep.log, "commits": lc.commits, "material_sha": sha(material)[:16],
               "material_chars": len(material), "material": material[:30000]}
        self._journal("L2", episode=view.task_id, engine=rep.engine, stopped=rep.stopped, tool_calls=rep.tool_calls,
                      ok_calls=rep.ok_calls, commits=[c["sha"] for c in lc.commits], usage=rep.usage.as_dict())
        return out

    def _run_block(self, domain: str, *, flush: bool = False) -> dict[str, Any]:
        from swm2.learner import block as l2b  # noqa: PLC0415
        cfg = self.config
        if cfg.l2_block_mode == "notes":  # the fair notes baseline: same session limits, one free-text document
            from swm2.learner import notes_block as l2b  # noqa: PLC0415,F811
        elif cfg.l2_block_mode != "rules":
            raise ValueError(f"l2_block_mode must be 'rules' or 'notes', not {cfg.l2_block_mode!r}")
        out = l2b.run_block(self.root, self.state, self.block_llm, domain=domain, budget_tokens=cfg.l2_block_tokens,
                            max_turns=cfg.l2_block_max_turns, max_tool_calls=cfg.l2_block_max_tool_calls,
                            max_tokens=cfg.l2_max_tokens, max_writes=cfg.l2_block_max_writes, flush=flush,
                            focus=cfg.l2_block_focus)
        self._journal("L2B", block=out.get("block"), stopped=out.get("stopped"), episodes=out.get("episodes"),
                      ops=out.get("ops"), rules=out.get("rules"), settled=out.get("settled"), flush=flush,
                      briefing_tokens=out.get("briefing_tokens"))
        return out

    def flush_synth(self, key: str | None = None) -> dict[str, Any] | None:
        """R3P: repair refuted programs at the end of a window's stream, before the snapshot (swm2.synth.live.flush).
        ``key`` names the window: a window already flushed (a resumed stream) is left untouched."""
        if not self.config.synth or self.state.get("synth") is None:
            return None
        from swm2.synth import live as sl  # noqa: PLC0415
        return sl.flush(self._synth_state(), getattr(self, "synth_llm", None), self._synth_runner(),
                        log=lambda s_: self._journal("synth", note=s_), key=key)

    def flush_block(self) -> dict[str, Any] | None:
        """Close a partial block (end of a learning stream): one session over the pending episodes, if any. The
        caller checkpoints afterwards (``save``). None when nothing is pending or block learning is off."""
        st = self.state.get("l2_block") or {}
        if not (self.config.l2 and self.config.l2_block > 0 and st.get("pending")):
            return None
        u0 = self.usage.as_dict()
        out = self._run_block(str(st.get("domain") or ""), flush=True)
        u1 = self.usage.as_dict()
        out["usage_delta"] = {r: {k: round(u1[r][k] - u0.get(r, {}).get(k, 0), 6)
                                  for k in ("cost_usd", "calls", "prompt_tokens", "completion_tokens")} for r in u1}
        return out

    def map_update(self, ep: Any, *, dev: Any, ref: str, scope: str, evidence: str,
                   t: int | None = None) -> dict[str, Any]:
        """L0 of the software map for one episode (``swm2.map``, LLM-free): its actions, arguments and observations
        only (no outcome), one commit in the map repository. AutomationBench: AB keys, development tasks only."""
        from swm2.map.l0 import MapBuilder, generic_service_of  # noqa: PLC0415
        from swm2.map.store import update_from_traces  # noqa: PLC0415
        from swm2.map.traces import trace_from_episode2  # noqa: PLC0415
        env = str(dev.name)
        tr = trace_from_episode2(ep, env_name=env, trace_id=evidence)
        builder = self.map_store.builder(env) if env == "automationbench" else \
            MapBuilder(env, keyer=dev.action_key, is_read=self.wm.is_read, service_of=generic_service_of(env),
                       skip_services=(), maps=self.map_store.payloads(env))
        rep = update_from_traces(self.map_store, env, [(tr, ref, scope)], message=f"L0 map {evidence} ({ref})", t=t,
                                 builder=builder)
        self._journal("map_l0", episode=evidence, commit=rep["commit"], services=rep["services"])
        return rep

    def map_consolidate(self) -> dict[str, Any]:
        """L3 of the software map: one logged learner-LLM call per service whose map changed (``swm2.map.semantic``;
        calls in ``<root>/map_llm_calls.jsonl``, usage booked as ``learner_L3``)."""
        from swm2.map.semantic import MapConsolidator  # noqa: PLC0415
        from swm2.skills.llmlog import LLMCallLog  # noqa: PLC0415
        if self.map_store is None or self.learner_llm is None:
            return {"status": "no map or no learner"}
        llm = Metered(self.learner_llm.llm, self.usage, "learner_L3")
        cons = MapConsolidator(llm, LLMCallLog(self.root / "map_llm_calls.jsonl"),
                               learner_run=f"map-L3-{int(self.state['l3_runs']) + 1}",
                               allow_live=self.config.map_l3_live)
        rep = cons.run(self.map_store, t=int(self.state["t"]))
        self._journal("map_l3", commit=rep["commit"], calls=rep["calls"],
                      services={k: v.get("status") for k, v in rep["services"].items()})
        return rep

    def consolidate(self, probe: Any = None) -> dict[str, Any]:
        """L3: knowledge consolidation, world-model revision, skills regression, regenerated briefings (and, with
        ``map_l3``, the software map's summaries)."""
        kpass = None
        if self.config.consolidation_v2:
            from swm2.consolidation import system_knowledge_pass  # noqa: PLC0415
            kpass = system_knowledge_pass(self)
        rep = self.consolidator.run(self.repo, self.wm, t=int(self.state["t"]), skills=self.skills, probe=probe,
                                    **({"knowledge_pass": kpass} if kpass is not None else {}))
        if self.config.map_l3:
            rep["map_l3"] = self.map_consolidate()
        self.state["l3_runs"] = int(self.state["l3_runs"]) + 1
        self.state["since_l3"] = 0
        d = self.root / "l3"
        d.mkdir(exist_ok=True)
        path = d / f"l3_{self.state['l3_runs']:03d}.json"
        rep["path"] = str(path)
        _atomic_write(path, json.dumps(rep, default=str, indent=1))
        self._journal("L3", run=self.state["l3_runs"], commit=rep["commit"], compression=rep["compression"]["summary"],
                      wm_revision=rep["wm_revision"])
        return rep

    # ================================================================================== persistence
    def save(self, note: str = "") -> dict[str, Any]:
        """Checkpoint: wm/, skills/, state.json into ckpt.new, then swap it in (rename is atomic)."""
        new, cur, old = self.root / "ckpt.new", self.root / "ckpt", self.root / "ckpt.old"
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir()
        self.wm.save(new / "wm")
        call(self.skills, "save", new / "skills")
        st = dict(self.state)
        st.update(format=FORMAT, config=dataclasses.asdict(self.config), usage=self.usage.as_dict(),
                  repo_head=self.repo.head, repo_tree=self.repo.tree_id(), saved=_now())
        if self.map_store is not None:
            st["map_head"] = self.map_store.head
        (new / "state.json").write_text(json.dumps(st, default=str, indent=1, sort_keys=True))
        shutil.rmtree(old, ignore_errors=True)
        if cur.exists():
            os.replace(cur, old)
        os.replace(new, cur)
        shutil.rmtree(old, ignore_errors=True)
        self._journal("save", note=note, n_episodes=self.state["n_episodes"], repo_head=st["repo_head"])
        return st

    def export_repo_history(self, dest: str | Path | None = None) -> dict[str, Any]:
        """Committable copy of the knowledge repository's history (see ``export_repo_history``)."""
        return export_repo_history(self.root / "knowledge", dest if dest is not None else self.root)

    def default_probes(self) -> list[Task]:
        return [Task(id=f"probe-{i}", instruction=f"probe task in scope {s}", domain=s.split("/")[0],
                     meta={"scope": s}) for i, s in enumerate(sorted(self.state["scopes"]) or [""])]

    def digests(self, probes: list[tuple[Task, str]] | None = None, n_queries: int = 40) -> dict[str, Any]:
        """Byte-level digests of what the agent would be served and predicted (criterion I)."""
        probes = probes or [(p, p.meta.get("scope", "")) for p in self.default_probes()]
        now = int(self.state["t"]) or None
        texts = [KnowledgePlugin(self.repo, sc, budget_tokens=self.config.briefing_tokens, now_t=now,
                                 hidden=self._xp_hidden()).package(task).text
                 for task, sc in probes]
        qs = self.wm.store.queries[-n_queries:]
        preds = [self.wm.predict(q).to_dict() for q in qs]
        hyps = sorted((h, x.status, self.wm.stats[h].n, self.wm.stats[h].c) for h, x in self.wm.hyps.items())
        return {"briefing": hashlib.sha256("\n\x00\n".join(texts).encode()).hexdigest(),
                "predictions": hashlib.sha256(json.dumps(preds, sort_keys=True, default=str).encode()).hexdigest(),
                "wm_hypotheses": hashlib.sha256(json.dumps(hyps).encode()).hexdigest(),
                "repo_content": self.repo.content_digest(),  # tracked content except the wall-clock journal
                "repo_head": self.repo.head, "repo_tree": self.repo.tree_id(),
                "skills": call(self.skills, "digest", default=NullSkills().digest()),
                "n_episodes": int(self.state["n_episodes"]), "n_transitions": len(self.wm.store),
                "n_queries": len(qs)}


def export_repo_history(kdir: str | Path, dest: str | Path) -> dict[str, Any]:
    """Write ``knowledge.git.bundle`` (``git bundle create --all``) and ``knowledge_head.txt`` (head sha, tree,
    ``git log --oneline``) for the knowledge repository at ``kdir`` into ``dest``. The live repository is left in
    place: it is a nested git repo that the outer repository ignores and cannot commit."""
    import subprocess
    kdir, dest = Path(kdir), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    bundle = (dest / "knowledge.git.bundle").resolve()
    r = subprocess.run(["git", "-C", str(kdir), "bundle", "create", str(bundle), "--all"], capture_output=True,
                       text=True)
    head = subprocess.run(["git", "-C", str(kdir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    tree = subprocess.run(["git", "-C", str(kdir), "rev-parse", "HEAD^{tree}"], capture_output=True,
                          text=True).stdout.strip()
    log = subprocess.run(["git", "-C", str(kdir), "log", "--oneline"], capture_output=True, text=True).stdout
    (dest / "knowledge_head.txt").write_text(f"head {head}\ntree {tree}\n\n{log}")
    return {"bundle": str(bundle), "ok": r.returncode == 0, "stderr": r.stderr[-500:], "head": head,
            "commits": len(log.splitlines())}
