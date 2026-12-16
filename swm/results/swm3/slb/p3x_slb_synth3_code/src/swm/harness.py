"""Benchmark-agnostic experiment harness: learning stream + frozen checkpoint evaluations.

Protocol (matches the brief's learning-efficiency measurements):
  for each task in the learning stream (in order):
      run the agent with the current memory -> official evaluator -> protocol feedback -> memory.learn()
      after N_learned in ``checkpoints``: evaluate on the held-out test set with a FROZEN copy of the memory
      (no learning, no feedback; the test set never reaches the learner)
Everything is written under ``results/<run_id>/``:
  manifest.json, episodes.jsonl (one row per episode, learn and test), learning_log.jsonl (what was learned,
  why, cost), trajectories/<phase>_<ckpt>_<task>.json, memory/ckpt_<n>/ (SWM / notes snapshots).
Costs are split by purpose: act (inference) vs learn_* / consolidate* (learning).
"""
from __future__ import annotations

import concurrent.futures as cf
import copy
import dataclasses
import datetime as _dt
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Protocol

from .agent import Episode, Task, ToolEnvironment, run_episode
from .baselines import Memory, NotesMemory
from .learner import Learner, Outcome
from .llm import LLMClient, SWM_ROOT
from .store import SWM


class Adapter(Protocol):
    name: str

    def make(self, task_ref: Any) -> tuple[ToolEnvironment, Task]: ...
    def evaluate(self, task_ref: Any, env: ToolEnvironment, ep: Episode) -> Outcome: ...  # official evaluator
    def feedback(self, task_ref: Any, outcome: Outcome) -> Outcome: ...  # what the protocol lets the learner see
    def action_descriptions(self) -> dict[str, str]: ...


@dataclasses.dataclass
class Condition:
    """One experimental condition. ``memory`` is 'none' | 'notes' | 'notes_consolidated' | 'rag' | 'swm'."""

    name: str
    memory: str
    use_map: bool = True
    use_rules: bool = True
    use_skills: bool = True
    skills_as_markdown: bool = False  # ablation R5
    learner_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)


class SWMMemory(Memory):
    """Adapter that makes the SWM learner look like the other memories to the harness."""

    name = "swm"

    def __init__(self, learner: Learner, cond: Condition) -> None:
        super().__init__()
        self.learner = learner
        self.swm = learner.swm
        self.cond = cond

    def learn(self, ep: Episode, outcome: Outcome) -> dict[str, Any]:
        self.episodes += 1
        rec = self.learner.learn(ep, outcome)
        rec["size_tokens"] = self.size_tokens()
        return rec

    def size_tokens(self) -> int:
        st = self.swm.size_stats()
        m = st["map_tokens"] if self.cond.use_map else 0
        r = st["rule_tokens"] if self.cond.use_rules else 0
        s = st["skill_tokens"] if self.cond.use_skills else 0
        return m + r + s

    @property
    def usage(self):  # type: ignore[override]
        return self.learner.usage

    @usage.setter
    def usage(self, v):  # base __init__ assigns; ignore
        pass


class NotesSkillsMemory(SWMMemory):
    """R4(c): Markdown notes + executable skills (SkillWeaver/ASI-style), without map or rule schema."""

    name = "notes_skills"

    def __init__(self, learner: Learner, cond: Condition, notes: Memory) -> None:
        super().__init__(learner, cond)
        self.notes = notes

    def context(self, task: Task) -> str:
        return self.notes.context(task)

    def learn(self, ep: Episode, outcome: Outcome) -> dict[str, Any]:
        rec = super().learn(ep, outcome)
        nrec = self.notes.learn(ep, outcome)
        rec["cost_usd"] = rec.get("cost_usd", 0.0) + nrec.get("cost_usd", 0.0)
        rec["notes_added"] = nrec.get("added", "")
        rec["size_tokens"] = self.size_tokens()
        return rec

    def size_tokens(self) -> int:
        return super().size_tokens() + self.notes.size_tokens()

    def save(self, directory: Path) -> None:
        self.swm.save(directory, snapshot=False)
        self.notes.save(directory)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SWM_ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


class Run:
    def __init__(self, run_id: str, adapter: Adapter, cond: Condition, exec_llm: LLMClient,
                 learn_llm: LLMClient | None, *, max_steps: int = 30, extra_manifest: dict[str, Any] | None = None,
                 out_root: Path | None = None, workers: int = 4, swm_init: SWM | None = None,
                 memory_init: Memory | None = None) -> None:
        self.run_id = run_id
        self.adapter = adapter
        self.cond = cond
        self.exec_llm = exec_llm
        self.learn_llm = learn_llm
        self.max_steps = max_steps
        self.workers = workers
        self.out = (out_root or SWM_ROOT / "results") / run_id
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "trajectories").mkdir(exist_ok=True)
        self._lock = threading.Lock()
        self.memory = memory_init or self._make_memory(swm_init)
        self.n_learned = 0
        manifest = {"run_id": run_id, "benchmark": adapter.name, "condition": dataclasses.asdict(cond),
                    "exec_model": exec_llm.alias, "learn_model": learn_llm.alias if learn_llm else None,
                    "max_steps": max_steps, "git_commit": git_commit(),
                    "started": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                    **(extra_manifest or {})}
        (self.out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    # ------------------------------------------------------------------ memory
    def _make_memory(self, swm_init: SWM | None) -> Memory:
        from .baselines import EpisodicRAG, NoMemory, NotesMemory

        m = self.cond.memory
        if m == "none":
            return NoMemory()
        if m == "notes":
            return NotesMemory(self.learn_llm)  # type: ignore[arg-type]
        if m == "notes_consolidated":
            return NotesMemory(self.learn_llm, consolidate_every=self.cond.learner_kwargs.get("every", 10))  # type: ignore[arg-type]
        if m == "rag":
            return EpisodicRAG()
        if m in ("swm", "notes_skills"):
            from .learner import LearnerConfig

            cfg = LearnerConfig(**{k: v for k, v in self.cond.learner_kwargs.items()
                                   if k in LearnerConfig.__dataclass_fields__})
            cfg.learn_map = cfg.learn_map and self.cond.use_map
            cfg.learn_rules = cfg.learn_rules and self.cond.use_rules
            cfg.learn_skills = cfg.learn_skills and self.cond.use_skills
            learner = Learner(self.learn_llm, swm_init.copy() if swm_init else SWM(), cfg,  # type: ignore[arg-type]
                              self.adapter.action_descriptions(), getattr(self.adapter, "action_key", None))
            if hasattr(self.adapter, "is_write"):
                learner.is_write = self.adapter.is_write
            if m == "notes_skills":
                cfg.learn_map = cfg.learn_rules = False
                return NotesSkillsMemory(learner, self.cond, NotesMemory(self.learn_llm))  # type: ignore[arg-type]
            return SWMMemory(learner, self.cond)
        raise ValueError(m)

    # ------------------------------------------------------------------ episodes
    def _episode(self, ref: Any, memory: Memory, phase: str) -> tuple[Episode, Outcome, Any]:
        env, task = self.adapter.make(ref)
        obs_limit = getattr(self.adapter, "obs_limit", 3000)
        if isinstance(memory, SWMMemory):
            ep = run_episode(self.exec_llm, env, task, swm=memory.swm, max_steps=self.max_steps,
                             use_map=self.cond.use_map, use_rules=self.cond.use_rules,
                             use_skills=self.cond.use_skills, skills_as_markdown=self.cond.skills_as_markdown,
                             extra_system=memory.context(task), obs_limit=obs_limit,
                             action_key=getattr(self.adapter, "action_key", None))
        else:
            ep = run_episode(self.exec_llm, env, task, extra_system=memory.context(task), max_steps=self.max_steps,
                             obs_limit=obs_limit)
        outcome = self.adapter.evaluate(ref, env, ep)
        return ep, outcome, env

    def _row(self, phase: str, ckpt: int, ep: Episode, outcome: Outcome, memory: Memory,
             learn_rec: dict[str, Any] | None) -> dict[str, Any]:
        u = ep.usage
        row = {"run_id": self.run_id, "phase": phase, "ckpt": ckpt, "task_id": ep.task.id, "domain": ep.task.domain,
               "success": outcome.success, "score": outcome.score, "act_cost": u.cost_usd,
               "prompt_tokens": u.prompt_tokens, "cached_tokens": u.cached_tokens,
               "completion_tokens": u.completion_tokens, "reasoning_tokens": u.reasoning_tokens, "llm_calls": u.calls,
               "n_actions": ep.n_reasoned_actions, "n_skill_calls": ep.n_skill_calls,
               "n_skill_actions": ep.n_skill_actions, "n_surprises": len(ep.surprises), "stopped": ep.stopped,
               "wall_s": ep.wall_s, "memory_tokens": memory.size_tokens(), "swm_prompt_tokens": ep.prompt_swm_tokens,
               "learn_cost": (learn_rec or {}).get("cost_usd", 0.0)}
        if isinstance(memory, SWMMemory):
            row["swm"] = memory.swm.size_stats()
        return row

    def _write(self, name: str, obj: Any) -> None:
        with self._lock, (self.out / name).open("a") as f:
            f.write(json.dumps(obj, default=str) + "\n")

    def _save_traj(self, phase: str, ckpt: int, ep: Episode, outcome: Outcome) -> None:
        d = {"task": dataclasses.asdict(ep.task), "outcome": dataclasses.asdict(outcome), "final": ep.final,
             "steps": [dataclasses.asdict(s) for s in ep.steps], "surprises": ep.surprises, "stopped": ep.stopped}
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in ep.task.id)
        (self.out / "trajectories" / f"{phase}_{ckpt:04d}_{safe}.json").write_text(json.dumps(d, default=str))

    # ------------------------------------------------------------------ protocol
    def evaluate(self, test_refs: list[Any], ckpt: int, repeats: int = 1) -> dict[str, Any]:
        frozen = copy.deepcopy(self.memory) if not isinstance(self.memory, SWMMemory) else None
        if isinstance(self.memory, SWMMemory):
            frozen = self._clone_swm_memory(self.memory)
        jobs = [(r, k) for r in test_refs for k in range(repeats)]
        rows: list[dict[str, Any]] = []

        def job(rk: tuple[Any, int]) -> dict[str, Any]:
            ref, k = rk
            mem = frozen
            if isinstance(frozen, SWMMemory):  # skill stats mutate during runs; isolate per episode
                mem = self._clone_swm_memory(frozen)
            ep, outcome, _ = self._episode(ref, mem, "test")  # type: ignore[arg-type]
            row = self._row("test", ckpt, ep, outcome, mem, None)  # type: ignore[arg-type]
            row["repeat"] = k
            self._write("episodes.jsonl", row)
            if k == 0:
                self._save_traj("test", ckpt, ep, outcome)
            return row

        with cf.ThreadPoolExecutor(self.workers) as ex:
            for row in ex.map(job, jobs):
                rows.append(row)
        n = len(rows)
        summ = {"ckpt": ckpt, "n": n, "success": sum(bool(r["success"]) for r in rows) / max(1, n),
                "act_cost_per_task": sum(r["act_cost"] for r in rows) / max(1, n),
                "actions_per_task": sum(r["n_actions"] for r in rows) / max(1, n),
                "skill_calls_per_task": sum(r["n_skill_calls"] for r in rows) / max(1, n)}
        self._write("checkpoints.jsonl", summ)
        return summ

    def _clone_swm_memory(self, m: SWMMemory) -> SWMMemory:
        learner = Learner(m.learner.llm, m.swm.copy(), m.learner.cfg, m.learner.actions, m.learner.action_key)
        if isinstance(m, NotesSkillsMemory):
            return NotesSkillsMemory(learner, self.cond, copy.deepcopy(m.notes))
        return SWMMemory(learner, self.cond)

    def _replay(self, ref: Any, sources: dict[str, str], name: str, args: dict[str, Any]):
        """Run one skill in a FRESH copy of a learning task's start state (no LLM, no grader)."""
        from .skills import SkillRuntime

        env, _task = self.adapter.make(ref)
        return SkillRuntime(lambda n, a: env.execute(n, a), sources).run(name, args)

    def learn_one(self, ref: Any) -> dict[str, Any]:
        if isinstance(self.memory, SWMMemory):
            self.memory.learner.replay_fn = lambda src, nm, a, _ref=ref: self._replay(_ref, src, nm, a)
        ep, outcome, _ = self._episode(ref, self.memory, "learn")
        fb = self.adapter.feedback(ref, outcome)
        rec = self.memory.learn(ep, fb)
        self.n_learned += 1
        row = self._row("learn", self.n_learned, ep, outcome, self.memory, rec)
        self._write("episodes.jsonl", row)
        self._write("learning_log.jsonl", {"n": self.n_learned, **{k: v for k, v in rec.items()}})
        self._save_traj("learn", self.n_learned, ep, outcome)
        return row

    def save_memory(self, tag: str) -> None:
        d = self.out / "memory" / tag
        if isinstance(self.memory, NotesSkillsMemory):
            self.memory.save(d)
        elif isinstance(self.memory, SWMMemory):
            self.memory.swm.save(d, snapshot=False)
        else:
            self.memory.save(d)

    def run(self, learn_refs: list[Any], test_refs: list[Any], checkpoints: list[int], repeats: int = 1,
            progress: Callable[[str], None] = print) -> list[dict[str, Any]]:
        out = []
        cps = sorted(set(checkpoints))
        if 0 in cps:
            out.append(self.evaluate(test_refs, 0, repeats))
            progress(f"[{self.run_id}] ckpt 0: {out[-1]}")
        for ref in learn_refs:
            t0 = time.time()
            row = self.learn_one(ref)
            progress(f"[{self.run_id}] learn {self.n_learned}: success={row['success']} act=${row['act_cost']:.4f} "
                     f"learn=${row['learn_cost']:.4f} mem={row['memory_tokens']}tok ({time.time() - t0:.0f}s)")
            if self.n_learned in cps:
                self.save_memory(f"ckpt_{self.n_learned:04d}")
                out.append(self.evaluate(test_refs, self.n_learned, repeats))
                progress(f"[{self.run_id}] ckpt {self.n_learned}: {out[-1]}")
        self.save_memory("final")
        return out
