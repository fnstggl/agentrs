"""Glue between the NEO harness and SWM v2: switchable test-time components, extra stores, budget presets, fakes.

* ``NeoSystem`` -- ``swm2.core.SWMv2`` plus *extra components* (the optional notes arm) without editing the core:
  their plugins join the executor's plugin list and an ``after_episode`` hook runs
  after the scalar feedback is known. Extra components persist under ``<root>/extras/<name>/`` and their digest is
  written into the checkpoint state, so a resumed run picks the version of its checkpoint.
* ``NotesComponent`` -- the Phase I Markdown-notes condition (``swm.baselines.NotesMemory``; option only): after
  every learning episode one call appends lessons (the Phase I prompt, imported unchanged); the whole file is in the
  executor's briefing. It sees what the SWM learner sees: the agent's actions and observations, the instruction and
  the scalar outcome.
* **Map** (Team MAP, ``swm2.map``, round 3): every SWM learning run builds the software map (``map_learn``: L0,
  LLM-free, its own repository ``<root>/map``, head in the checkpoint); the optional L3 summary (``map_l3``) uses the
  builder. At test time the ``map`` component is the bounded map card in the briefing (``map_plugin``,
  ``map_tokens`` 600), so one snapshot serves variants with and without it.
* ``PracticeStub`` -- the practice slot of every build without practice (``practice_episodes`` 0): never run.
* ``SWPractice`` -- Team SW's practice loop in the slot (``swm2.skills.sw_port.SWLoop``, round 3): after each
  learning-stream task, natural practice-pool episodes, stream re-attempts and SkillWeaver practice for that task,
  on the build's skills component (one library, one call log). Only the ``*_practice`` builds run it.
* ``BUDGETS`` -- learning-budget presets per task (1x, 2x, 4x of the round-2 learner settings; ``1x_practice``).
* ``COMPONENTS`` / ``VARIANTS`` -- the test-time switches of one learned snapshot.
* ``PricedFake`` -- a fake LLM wrapper that books a synthetic cost (fake tokens x the alias's off-peak list price),
  so a dry run exercises the cost columns. Mechanics only: the numbers are not estimates.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

from swm.llm import MODEL_ALIASES, ChatResult, Usage, price_for
from swm2.core import SWMConfig, SWMv2
from swm2.core.metering import Metered
from swm2.runtime.loop import BasePlugin

from neo_ab.common import atomic_write

# ============================================================================================== budgets
# Round-2 learner settings (acceptance.config for AB: l2_max_tool_calls 12, l2_max_writes 6; SWMConfig defaults
# l2_max_turns 6, l2_max_tokens 3000, l1_max_calls 2, l1_max_tokens 1200) are the 1x budget. ``builder_tokens``
# is a hard per-task ceiling on builder prompt + completion tokens (live A used about 38k per task at 20 turns).
BASE_BUDGET = {"l2_max_turns": 6, "l2_max_tool_calls": 12, "l2_max_writes": 6, "l2_max_tokens": 3000,
               "l1_max_calls": 2, "l1_max_tokens": 1200, "builder_tokens": 120_000, "practice_episodes": 0}
SCALED = ("l2_max_turns", "l2_max_tool_calls", "l2_max_writes", "l1_max_calls", "builder_tokens",
          "practice_episodes")


def budget(x: int) -> dict[str, Any]:
    """The learning budget per task at ``x`` times the 1x settings (per-call token limits unchanged)."""
    b = dict(BASE_BUDGET)
    for k in SCALED:
        b[k] = int(b[k] * x)
    b["x"] = int(x)
    return b


BUDGETS = {f"{x}x": budget(x) for x in (1, 2, 4)}

# Team SW's practice loop per learning-stream task (the loop's defaults: 4 natural pool episodes, 1 stream re-attempt,
# 2 SkillWeaver practice episodes). Builder tokens: the learner keeps its own ``builder_tokens`` ceiling (unchanged,
# so the practice build's learner is the 1x learner); the practice loop gets ``practice_builder_tokens`` on top, so
# the builder-token cap per task is raised to builder_tokens + practice_builder_tokens (240k at 1x).
PRACTICE_BUDGET = {"practice_episodes": 7, "practice_pool_episodes": 4, "practice_reattempts": 1,
                   "practice_synthetic": 2, "practice_builder_tokens": 120_000}


def practice_budget(x: int) -> dict[str, Any]:
    """The ``x`` budget plus Team SW's practice loop (``PRACTICE_BUDGET``, not scaled)."""
    return {**budget(x), **PRACTICE_BUDGET, "practice": True}


BUDGETS["1x_practice"] = practice_budget(1)


# ============================================================================================== builds
@dataclasses.dataclass(frozen=True)
class Build:
    """One learning run: its stream over ``learn`` produces one frozen snapshot."""
    name: str
    kind: str                 # "swm" | "notes"
    builder: str              # learner model (L1, L2, L3, skills synthesis; notes writer)
    stream_executor: str      # executor model of the learning stream
    budget: str = "1x"

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def make_build(name: str, *, stream_executor: str = "builder") -> Build:
    """``swm_<builder>_<budget>`` (e.g. swm_pro_1x, swm_flash_4x), ``swm_<builder>_1x_practice`` (with Team SW's
    practice loop) or ``notes_flash``. The learning stream's executor is the builder (an apprentice that acts and
    learns) unless ``stream_executor`` names a model."""
    parts = name.split("_")
    model = {"pro": "ds-pro", "flash": "ds-flash"}
    if parts[0] == "notes" and len(parts) == 2 and parts[1] in model:
        b = model[parts[1]]
        return Build(name, "notes", b, b if stream_executor == "builder" else stream_executor, "1x")
    bud = "_".join(parts[2:])
    if parts[0] != "swm" or len(parts) not in (3, 4) or parts[1] not in model or bud not in BUDGETS:
        raise ValueError(f"unknown build {name!r} (swm_<pro|flash>_<1x|2x|4x>, swm_<pro|flash>_1x_practice or "
                         f"notes_<pro|flash>)")
    b = model[parts[1]]
    return Build(name, "swm", b, b if stream_executor == "builder" else stream_executor, bud)


def learn_config(build: Build, *, map_l3: bool = False, live: bool = False) -> SWMConfig:
    """The learning-stream config: round 2's learned-arm config (E4, L3 every 10, enforced write policy, AB
    protocol) with the build's budget, plus the software map: always built (``map_learn``, L0, no LLM) and served to
    the stream executor like every other component of the build (``map_plugin``); its L3 summary only on request
    (``map_l3``; a live builder also needs ``map_l3_live``). The notes build runs the plain executor config with
    learning off."""
    b = BUDGETS[build.budget]
    if build.kind == "notes":
        return plain_config()
    return SWMConfig(engine="E4", l3_every=10, knowledge_write_policy="enforce",
                     l2_max_turns=b["l2_max_turns"], l2_max_tool_calls=b["l2_max_tool_calls"],
                     l2_max_writes=b["l2_max_writes"], l2_max_tokens=b["l2_max_tokens"],
                     l1_max_calls=b["l1_max_calls"], l1_max_tokens=b["l1_max_tokens"],
                     map_learn=True, map_plugin=True, map_l3=bool(map_l3), map_l3_live=bool(map_l3 and live))


def plain_config() -> SWMConfig:
    """``round2.plain_config`` without its module-global argument object: the executor alone under R2.0 (no
    briefing, no wm tool, no world-model notes, no procedures, no learning), budget line on. Field for field the
    same SWMConfig, so no-memory episodes of round 2's plain arm and of this harness share one protocol hash."""
    return SWMConfig(engine="E4", l3_every=0, l2_max_tool_calls=12, l2_max_writes=6,
                     knowledge_write_policy="enforce", use_knowledge_plugin=False, use_wm_plugin=False,
                     wm_predict_tool=False, procedures=False, in_task_learning=False, l2=False)


# ============================================================================================== variants
COMPONENTS = ("knowledge", "procedures", "wm", "map", "skills", "notes")
VARIANTS: dict[str, tuple[str, ...]] = {
    "kn": ("knowledge", "procedures", "wm"),          # the knowledge path of round 2's learned arm
    "kn+map": ("knowledge", "procedures", "wm", "map"),
    "kn+skills": ("knowledge", "procedures", "wm", "skills"),
    "all": ("knowledge", "procedures", "wm", "map", "skills"),
    "notes": ("notes",),
}


def parse_variant(spec: str) -> tuple[str, str, tuple[str, ...]]:
    """``<build>:<preset>`` or ``<build>:<comp>,<comp>`` -> (build, label, components)."""
    if ":" not in spec:
        raise ValueError(f"variant {spec!r}: expected <build>:<preset or components>")
    build, rest = spec.split(":", 1)
    comps = VARIANTS.get(rest) or tuple(x for x in rest.split(",") if x)
    bad = [c for c in comps if c not in COMPONENTS]
    if bad or not comps:
        raise ValueError(f"variant {spec!r}: unknown components {bad or rest}")
    return build, rest, tuple(sorted(set(comps), key=COMPONENTS.index))


def test_config(stored: SWMConfig, comps: tuple[str, ...]) -> SWMConfig:
    """The frozen test config of one variant: the snapshot's stored config, learning off (L1, L2, L3, the map's L0
    and L3, and no learner model, as the A task ablation), and only the chosen components switched on."""
    kn = "knowledge" in comps
    wm = "wm" in comps
    return dataclasses.replace(stored, l1=False, l2=False, l3_every=0, use_knowledge_plugin=kn,
                               procedures="procedures" in comps, use_wm_plugin=wm, wm_predict_tool=wm,
                               in_task_learning=wm and stored.in_task_learning, map_learn=False, map_l3=False,
                               map_l3_live=False, map_plugin="map" in comps)


# ============================================================================================== extras
class NeoSystem(SWMv2):
    """SWMv2 with extra components (see module docstring). ``extras``: {name: component}."""

    def __init__(self, root: str | Path, config: SWMConfig | None = None, *, extras: dict[str, Any] | None = None,
                 **kw: Any) -> None:
        self.extras: dict[str, Any] = dict(extras or {})
        super().__init__(root, config, **kw)
        for name, c in self.extras.items():
            c.attach(self, self.root / "extras" / name, (self.state.get("extras") or {}).get(name))

    @classmethod
    def load(cls, root: str | Path, **kw: Any) -> "NeoSystem":
        return super().load(root, **kw)  # type: ignore[return-value]

    def plugins(self, task: Any, **kw: Any) -> list[Any]:
        out = super().plugins(task, **kw)
        for c in self.extras.values():
            p = c.plugin(task)
            if p is not None:
                out.append(p)
        return out

    def run_task(self, env: Any, task: Any, *, dev: Any, ref: str | None = None, learn: bool = True,
                 save: bool = True) -> dict[str, Any]:
        rec = super().run_task(env, task, dev=dev, ref=ref, learn=learn, save=False)
        for name, c in self.extras.items():
            out = c.after_episode(self, rec, learn=learn)
            if out:
                rec.setdefault("extras", {})[name] = out
        if self.extras:
            self.state["extras"] = {n: c.state() for n, c in self.extras.items()}
        if save:
            self.save(note=f"after {rec['episode']}")
        return rec

    def extras_digest(self) -> dict[str, str]:
        return {n: c.digest() for n, c in self.extras.items()}


def episode_text(ep: Any, max_obs: int = 300) -> str:
    """``swm.agent.Episode.summary_text`` for a v2 episode: instruction, every action with its observation, the
    final reply. Agent-visible material only."""
    lines = [f"TASK {ep.task.id}: {ep.task.instruction}"]
    for t in ep.transitions:
        tag = "SKILL" if str(t.source).startswith("skill:") else "ACTION"
        lines.append(f"[{t.step}] {tag} {t.action}({json.dumps(t.args, default=str)[:300]}) -> "
                     f"{'ok' if t.ok else 'ERROR'}: {str(t.observation)[:max_obs]}")
    lines.append(f"FINAL ANSWER/RESPONSE: {str(ep.final)[:1500]}")
    return "\n".join(lines)


class NotesPlugin(BasePlugin):
    name = "notes"

    def __init__(self, comp: "NotesComponent") -> None:
        self.comp = comp

    def brief(self, task: Any) -> str:
        return ("## Your notes from past episodes\n" + self.comp.notes) if self.comp.notes.strip() else ""

    def on_task_end(self, ctx: Any, episode: Any) -> None:
        self.comp.last_episode = episode


class NotesComponent:
    """Phase I Markdown notes on SWM v2 (``swm.baselines.NotesMemory`` prompts, imported)."""

    name = "notes"

    def __init__(self, writer: Any = None, *, frozen: bool = False, consolidate_every: int = 0,
                 word_limit: int = 1200) -> None:
        self.writer_raw, self.frozen = writer, frozen
        self.consolidate_every, self.word_limit = int(consolidate_every), int(word_limit)
        self.notes, self.episodes, self.last_episode = "", 0, None
        self.dir: Path | None = None
        self.writer: Any = None

    def attach(self, system: SWMv2, directory: Path, state: dict[str, Any] | None) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        if self.writer_raw is not None:
            self.writer = Metered(self.writer_raw, system.usage, "learner_notes")
        if state:  # the version of the checkpoint (lines written after it are ignored)
            p = self.dir / "history" / f"after_{int(state['episodes']):04d}.md"
            self.notes = p.read_text() if p.exists() else ""
            self.episodes = int(state["episodes"])
            if self.digest() != state.get("digest"):
                raise ValueError(f"notes at {p} do not match the checkpoint digest")

    def plugin(self, task: Any) -> Any:
        return NotesPlugin(self)

    def after_episode(self, system: SWMv2, rec: dict[str, Any], *, learn: bool) -> dict[str, Any] | None:
        ep, self.last_episode = self.last_episode, None
        if not learn or self.frozen or self.writer is None or ep is None:
            return None
        from swm.baselines import NOTES_PROMPT, NOTES_REWRITE_PROMPT
        fb = rec["feedback"]
        oc = "PASSED" if fb.get("success") else "FAILED"
        prompt = NOTES_PROMPT.format(notes=self.notes or "(empty)", episode=episode_text(ep)[:16000],
                                     outcome=f"{oc} (score {float(fb.get('score', 0.0)):.2f})", feedback="none")
        added, err = "", None
        try:
            res = self.writer.chat([{"role": "user", "content": prompt}], purpose="learn_notes", max_tokens=3000,
                                   meta={"episode": rec["episode"]})
            added = (res.text or "").strip()
        except Exception as e:  # noqa: BLE001 -- recorded, the notes stay as they were
            err = f"{type(e).__name__}: {str(e)[:300]}"
        if added and added.upper() != "NONE":
            self.notes = (self.notes + f"\n<!-- after {rec['episode']} -->\n" + added).strip()
        self.episodes += 1
        rewritten = False
        if self.consolidate_every and self.episodes % self.consolidate_every == 0 and self.notes and err is None:
            try:
                res = self.writer.chat([{"role": "user", "content": NOTES_REWRITE_PROMPT.format(
                    notes=self.notes, limit=self.word_limit)}], purpose="consolidate_notes", max_tokens=4000)
                if (res.text or "").strip():
                    self.notes, rewritten = res.text.strip(), True
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:300]}"
        assert self.dir is not None
        atomic_write(self.dir / "history" / f"after_{self.episodes:04d}.md", self.notes)
        atomic_write(self.dir / "notes.md", self.notes)
        return {"added_chars": len(added), "rewritten": rewritten, "error": err, "notes_chars": len(self.notes)}

    def state(self) -> dict[str, Any]:
        return {"episodes": self.episodes, "digest": self.digest()}

    def digest(self) -> str:
        return hashlib.sha256(self.notes.encode()).hexdigest()[:16]


class PracticeStub:
    """Team SW's practice loop slot: ``run(system, after_ref=..., pool=..., episodes=...)``. Records that no
    practice ran until the loop exists (the budget knob ``practice_episodes`` is already in the presets)."""

    name = "practice-stub"

    def run(self, system: Any, *, after_ref: str, pool: list[str], episodes: int, **kw: Any) -> dict[str, Any]:
        return {"loop": self.name, "requested": int(episodes), "ran": 0,
                "note": "Team SW's practice loop is not integrated yet: no practice episode was run"}


class SWPractice:
    """Team SW's practice loop in the slot (``swm2.skills.sw_port.SWLoop``). Same ``run`` signature as the stub.

    It works on the build's bound skills component: the same library (skills live in the knowledge repository), the
    same call log (``llm_calls.jsonl``: every practice builder call is a logged call, so a record's provenance
    verifies as any other), the same validator and adapter, and the component's learner run id. Its own files (the
    executor call log, the hash-chained evidence log, the natural pool traces) live in ``root``, outside the
    snapshot's system directory.

    * builder (``builder``): proposer, synthesis, judge, refine and repair; its usage is booked as
      ``learner_practice``; per-task ceiling ``practice_builder_tokens`` (a refused call ends practice for that task,
      not the run); the run cap is ``cap_usd`` (live: the loop's guard also reads the run id's ledger spend);
    * executor (``executor``): the build's stream executor, booked as ``practice_executor``, under the stream's
      protocol (turns, actions, final turn, budget line, observation limit, completion tokens);
    * evidence: after each stream task the loop OBSERVES that task's captured trace with the protocol's outcome bit
      only (score dropped), then STEPS: natural pool episodes (count toward L2), re-attempts with ``outcome``
      (diagnostic; ``outcome`` answers for stream refs only), SkillWeaver practice (``practice_judged``: never L2);
    * guards: every ref passes ``dev_guard`` before it is made or read; the pool must not overlap ``test_dev``
      (refused), and the pool never includes a stream task.
    """

    name = "sw_port"

    def __init__(self, system: Any, *, dev: Any, part: dict[str, Any], budget: dict[str, Any], builder: Any,
                 executor: Any, root: Path, dev_guard: Any, outcome: Any = None, cap_usd: float = 0.05) -> None:
        from swm2.skills.sw_port import SWBudget, SWConfig, SWLoop, make_clients
        sk = system.skills
        if not getattr(sk, "bound", False):
            raise ValueError("the practice loop needs the build's bound skills component")
        self.outcome = outcome
        sb = SWBudget(practice_episodes=int(budget["practice_episodes"]),
                      pool_episodes=int(budget["practice_pool_episodes"]),
                      reattempts=int(budget["practice_reattempts"]) if outcome is not None else 0,
                      synthetic=int(budget["practice_synthetic"]),
                      builder_tokens_per_task=int(budget["practice_builder_tokens"]), run_cap_usd=float(cap_usd),
                      refuse_peak=True)
        clients = make_clients(Metered(builder, system.usage, "learner_practice"),
                               Metered(executor, system.usage, "practice_executor"), root, learner_run=sk.run_id,
                               budget=sb, builder_log=sk.log)
        cfg = system.config
        proto = cfg.protocol(dev)
        conf = SWConfig(max_turns=proto["max_turns"], max_actions=proto["max_actions"],
                        execute_final_turn=proto["execute_final_turn"], show_budget=proto["show_budget"],
                        obs_limit=int(getattr(dev, "obs_limit", cfg.obs_limit) or cfg.obs_limit),
                        exec_max_tokens=int(cfg.exec_max_tokens))
        self.loop = SWLoop(adapter=sk.adapter, library=sk.library, validator=sk.validator, clients=clients,
                           root=root, learner_run=sk.run_id, stream=list(part["learn"]),
                           pool=list(part["practice_pool"]), is_dev=dev_guard, test_partition=list(part["test_dev"]),
                           stream_outcome=outcome, config=conf)
        self.observed: set[str] = set()

    def _sync(self, system: Any) -> int:
        """Observe every captured stream trace not yet observed (after a resume: all of them), outcome bit only."""
        from swm2.skills.capture import Trace
        n = 0
        for tr in system.skills.traces.all():
            if tr.trace_id in self.observed or tr.instance_ref not in self.loop.stream:
                continue
            d = tr.to_dict()
            bit = (tr.outcome or {}).get("success")
            d["outcome"] = {"success": bool(bit)} if bit is not None else {}
            self.loop.observe(Trace.from_dict(d))
            self.observed.add(tr.trace_id)
            n += 1
        return n

    def run(self, system: Any, *, after_ref: str, pool: list[str], episodes: int, **kw: Any) -> dict[str, Any]:
        if set(pool) - set(self.loop.stream) != set(self.loop.pool):
            raise ValueError("the practice pool passed to the slot is not the loop's pool")
        observed = self._sync(system)
        with system.skills._author("learner/L2"):
            out = self.loop.step(after_ref)
        lib = system.skills.library
        recs = lib.records()
        return {"loop": self.name, "task": after_ref, "requested": int(episodes), "ran": int(out.get("episodes", 0)),
                "observed": observed, "synthesized": len(out.get("synthesized") or []),
                "pool": list(out.get("pool") or []),
                "ladder": [{k: x.get(k) for k in ("record_id", "status", "lift")} for x in out.get("ladder") or []],
                "reattempts": len(out.get("reattempts") or []), "practice": len(out.get("practice") or []),
                "refine": len(out.get("refine") or []), "repair": len(out.get("repair") or []),
                "builder_tokens": out.get("builder_tokens"), "task_budget": out.get("task_budget"),
                "stopped": out.get("stopped"), "outcome_calls": getattr(self.outcome, "calls", 0),
                "skills": {s: sum(1 for r in recs if r.status == s)
                           for s in ("candidate", "admitted_L1", "admitted_L2", "suspect", "retired")}}

    def report(self) -> dict[str, Any]:
        return {**self.loop.report(), "outcome_calls": getattr(self.outcome, "calls", 0),
                "outcome_refused": list(getattr(self.outcome, "refused", []))}


def practice_guard(env: str, dev: Any, part: dict[str, Any]) -> Any:
    """The development guard of the practice loop: AB -- ``swm2.envs.ab.is_dev`` (reserved and unknown names
    refused); toy -- the toy's own task refs; both minus the partition's ``exclude``."""
    excluded = frozenset(part.get("exclude") or [])
    if env == "ab":
        from swm2.envs.ab import is_dev as base
    else:
        base = frozenset(dev.task_refs()).__contains__
    return lambda ref: bool(base(ref)) and ref not in excluded


# ============================================================================================== fakes


def off_peak_price(alias: str) -> Any:
    import datetime as dt
    prov, model = MODEL_ALIASES[alias]
    return price_for(prov, model, dt.datetime(2026, 12, 12, 12, tzinfo=dt.timezone.utc))  # a Saturday noon


class PricedFake:
    """Fake LLM wrapper: books synthetic cost = fake tokens x the alias's off-peak list price (mechanics only)."""

    def __init__(self, llm: Any, alias: str) -> None:
        self.llm, self.alias = llm, alias
        self.price = off_peak_price(alias)

    @property
    def wants_structured(self) -> bool:
        return bool(getattr(self.llm, "wants_structured", False))

    def chat(self, messages: Any, **kw: Any) -> ChatResult:
        res = self.llm.chat(messages, **kw)
        u = res.usage or Usage()
        cost = (u.prompt_tokens * self.price.in_miss + u.completion_tokens * self.price.out) / 1e6
        res.usage = Usage(u.prompt_tokens, u.cached_tokens, u.completion_tokens, u.reasoning_tokens, cost,
                          u.calls or 1, u.latency_s)
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self.llm, name)


class ScriptedNotesWriter:
    """Fake notes writer: one generic bullet from the episode material (its actions and the outcome line)."""

    def chat(self, messages: Any, **kw: Any) -> ChatResult:
        text = str(messages[-1].get("content", ""))
        if "Rewrite this Markdown notes file" in text:
            body = text.split("NOTES FILE:", 1)[-1].split("Reply with only", 1)[0].strip()
            out = "\n".join(dict.fromkeys(x for x in body.splitlines() if x.startswith("- ")))
        else:
            ep = text.split("EPISODE:", 1)[-1]
            acts = list(dict.fromkeys(ln.split("] ", 1)[1].split("(", 1)[0].split(" ", 1)[-1]
                                      for ln in ep.splitlines() if ln.startswith("[") and "] " in ln))[:4]
            oc = "PASSED" if "OUTCOME: PASSED" in text else "FAILED"
            out = f"- {oc} after {' then '.join(acts) or 'no action'}."
        return ChatResult(out, "", Usage(prompt_tokens=len(text) // 4, completion_tokens=max(1, len(out) // 4),
                                         calls=1), {"choices": [{"message": {"content": out}}]})
