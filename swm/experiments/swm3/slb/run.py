"""SWM3 presets on ServeLearnBench (development scenarios only): online learning stream -> frozen per-window tests.

    plan     --scenario S --arms R0 R1 R2 --reps N [...]     print the plan and its sha256 (nothing is run)
    learn    --arm R2 --rep 1 --work DIR --out DIR --run-id p3x_slb_<name> --cap USD [--fake]
             Serves the official stream window by window with learning on (one task at a time, update after every
             task). After the last serving task of window w the system is checkpointed and copied to
             <work>/snaps/<arm>_r<rep>/w<w> (the frozen state the official protocol tests). Resumable.
    test     --arms R0 R1 R2 --reps N --shard i --nshards n --work DIR --out DIR --run-id ... --cap USD [--fake]
             Every test task of window w runs on its own pristine copy of that window's snapshot, loaded frozen
             (L1/L2/L3 off, learn=False); arms that do not learn (R0) start from empty stores. Resumable; a unit
             whose snapshot does not exist yet is left for a later invocation (exit 4).
    analyze  --out DIR      setting scores (Hidden / Fully Specified, x100, test tasks only), per window, cost, and
             pairwise differences paired on (rep, test task) with task-cluster bootstrap CIs.
    archive  --work DIR --out DIR     tar.gz of each final snapshot (knowledge repo as files) into <out>/systems/.

``--out`` (rows, logs, plan, summary; small appends) may live on the shared mount; ``--work`` (system roots with
their git repositories, snapshots, per-test copies) should be on the VM's local disk (``~/swm/runs/...``).
Run ids are ``<--run-id>_<arm>_r<rep>_learn`` and ``<--run-id>_test_s<shard>``; each has its own ledger cap.

Arms: ``name=PRESET`` or just ``PRESET`` (``swm2.control.presets``), with experiments/swm3/dev.py's
``LEARN_OVERRIDES`` for presets that learn into the SWM stores, plus the SLB protocol settings below for all arms.

Official protocol (servelearnbench/runner.py, protocol.py @ 57aa919) and how this runner maps to it
---------------------------------------------------------------------------------------------------
same: the scenario bundle, world, tools, ``finish`` contract, 50-tool-call budget, 100 turns, stamped instructions,
      serving order, window test sets, verifier, feedback = the score only, test tasks give no feedback and run
      against the state frozen at the end of their window, setting score = 100 x mean test reward per category.
DEVIATIONS (all arms alike unless noted):
 1. acting loop: ``swm2.runtime.loop`` instead of ``servelearnbench.agent.run_turns`` (needed for online context,
    the recall tool, skills). One-call-per-turn, the no-call corrective message (at most 3 per episode instead of
    "until 100 turns") and the end at ``finish`` are reproduced by ``swm2.envs.slb``; a schema-invalid JSON argument
    string is answered with the loop's own message.
 2. block size 1: the system is updated after every served task (official default: blocks of 12 served in parallel
    against a frozen state; ``Method.block_size`` is a method attribute, so 1 is inside the interface).
 3. model settings: ``ds-flash`` with thinking off and ``max_tokens`` 4096 per call (official runs: reasoning effort
    high, 65,536); ``--thinking`` turns reasoning on (effort high, 16,000 per call).
 4. R2 only: tools beyond the official ``context()`` channel -- ``recall`` and ``skill__*`` tools, context notes
    appended to tool results -- as the paper's Prime harness has its own runtime (report separately from
    prompt-only methods). The skills component validates candidate skills by re-running SERVED tasks without any
    score (agent-visible read-backs only); ``--no-skills`` removes the component.
 5. test tasks run sequentially, each on a private copy of the window snapshot (official: in parallel threads
    against the same frozen object) -- equivalent by construction.
 6. infrastructure failures: an episode whose model call fails ends with status ``error`` and is re-run on resume
    (official: up to 4 attempts in place).
 7. one learning run per arm and repetition; scenarios are run separately (no 9-scenario average).

Block-level reasoning learner (``+l2_block=N``, swm2.learner.block): tasks are still served one at a time (the
rulebook in force for a task is the one written after the last full block before it), but the L2 session runs once
per N served tasks over exactly those N, and a partial block is flushed at the end of each window before the
snapshot. Every rule is machine-checked against all graded episodes after EVERY served task
(swm2.learner.rulecheck; the status changes of a task are in its serving row, ``rules_recheck``); ``+rules_guard=true``
makes a settled rule a checked precondition of compiled act skills (``rules_guard_fired`` in the rows). ``--learner-thinking [--learner-effort high] --learner-max-tokens 32000`` give the L2 learner the model
settings of the official runs' learner (reasoning on); they do not touch the executor or the other learner jobs.
Session records are exported to ``<out>/rules_<arm>_r<rep>/``.

Fair notes baseline (``+l2_block_mode=notes``, swm2.learner.notes_block; arms R1B / R1BS of experiments/swm3/full/
run.sh): the block learner's model, settings, block size, flush and material, but one tool ``notes_write(text)``
replacing a free-text document of at most ``l2_block_tokens`` tokens, shown at turn 0 under the same header; no
machine check, no recheck, no guard. Its document is exported as ``rules_<arm>_r<rep>/notes.json``.

Effort columns of every row (audit-3 F3): ``own_actions`` (environment actions the executor called itself),
``exec_tool_calls`` (all its tool calls; a skill call counts once), ``env_actions`` (every environment action, also
those inside skills and enforcement probes) and ``env_steps`` (upstream ``Env.step`` calls counted at the
environment).
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import gzip
import hashlib
import itertools
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
TRACK = HERE.parents[3]
sys.path.insert(0, str(TRACK / "src"))
sys.path.insert(0, str(HERE.parents[1]))
import dev as swm3dev  # noqa: E402  experiments/swm3/dev.py: LEARN_OVERRIDES, Guard, logger, boot_cluster

RUN_PREFIX = "p3x_slb_"
SLB_COMMON = {"show_budget": False}  # the official loop shows no budget line
NO_LEARN = ("R0", "skills_only")     # presets with nothing to learn: tested from empty stores, no stream


# ------------------------------------------------------------------------------------------------ arms and config
def parse_arm(spec: str) -> dict[str, Any]:
    """``name=PRESET[+key=value...]`` or ``PRESET``. Overrides: ``SWMConfig`` fields or ``control.<option>``; a value
    is JSON when it parses as JSON (``control.kinds=["constraint","fact"]``), else a string."""
    name, _, rest = spec.partition("=")
    preset, *ovs = (rest or name).split("+")
    changes: dict[str, Any] = {}
    for ov in ovs:
        k, _, v = ov.partition("=")
        try:
            changes[k] = json.loads(v)
        except ValueError:
            changes[k] = v
    # two keys are the runner's own, not SWMConfig fields: ``snapshot=<arm>`` tests this arm on ANOTHER arm's
    # window snapshots (it has no learning run of its own); ``skills=none`` loads the system without the skills
    # component. Together: the same learned system with skills disabled, paired on the same test tasks.
    arm = {"name": name, "preset": preset, "overrides": changes}
    if "snapshot" in changes:
        arm["snapshot"] = str(changes.pop("snapshot"))
    if "skills" in changes:
        arm["skills"] = str(changes.pop("skills"))
    return arm


def arm_config(arm: dict[str, Any], a: argparse.Namespace, *, learning: bool) -> tuple[Any, Any]:
    from swm2.control import presets
    p = presets.get(arm["preset"])
    cfg = p.config
    if arm["preset"] not in ("R0", "R1"):
        cfg = dataclasses.replace(cfg, **swm3dev.LEARN_OVERRIDES)
    cfg = dataclasses.replace(cfg, **SLB_COMMON)
    if arm.get("overrides"):
        cfg = presets._apply(cfg, arm["overrides"])  # noqa: SLF001 -- the presets' own override rule
    if a.thinking:
        cfg = dataclasses.replace(cfg, exec_max_tokens=16000)
    if a.max_turns:
        cfg = dataclasses.replace(cfg, max_turns=a.max_turns)
    if getattr(a, "learner_max_tokens", 0) and arm["preset"] not in ("R0", "R1"):
        cfg = dataclasses.replace(cfg, l2_max_tokens=int(a.learner_max_tokens))
    if not learning:
        cfg = dataclasses.replace(cfg, l1=False, l2=False, l3_every=0)
    system = dict(p.system)
    if a.no_skills or arm.get("skills") == "none":
        system["skills"] = None
    return system, cfg


def learns(arm: dict[str, Any]) -> bool:
    return arm["preset"] not in NO_LEARN


def make_dev(a: argparse.Namespace) -> Any:
    from swm2.envs.slb import SLBDev
    return SLBDev(a.scenario)


def windows_of(a: argparse.Namespace, dev: Any) -> list[int]:
    return [int(x) for x in a.windows.split(",")] if a.windows else list(range(dev.n_windows))


def serving_refs(a: argparse.Namespace, dev: Any, w: int) -> list[str]:
    refs = list(dev.serving_refs(w))
    if getattr(a, "shuffle", 0):
        import random
        random.Random(int(a.shuffle)).shuffle(refs)
    return refs[: a.serving_per_window] if a.serving_per_window else refs


def test_refs(a: argparse.Namespace, dev: Any, w: int) -> list[str]:
    refs = dev.test_refs(w)
    return refs[: a.test_per_window] if a.test_per_window else refs


def build_plan(a: argparse.Namespace, dev: Any, arms: list[dict[str, Any]]) -> dict[str, Any]:
    from swm2.control import presets
    from swm2.envs.slb import SLB_PROTOCOL, UPSTREAM
    ws = windows_of(a, dev)
    serving = {str(w): serving_refs(a, dev, w) for w in ws}
    tests = {str(w): test_refs(a, dev, w) for w in ws}
    h = hashlib.sha256()  # pins the task texts without showing them
    for w in ws:
        for r in serving[str(w)] + tests[str(w)]:
            h.update(dev.fresh(r)[1].instruction.encode() + b"\x00")
    cfgs = {}
    for arm in arms:
        system, cfg = arm_config(arm, a, learning=True)
        cfgs[arm["name"]] = {"preset": arm["preset"], "overrides": arm.get("overrides") or {}, "system": system,
                             **({"snapshot": arm["snapshot"]} if arm.get("snapshot") else {}),
                             "config": _plan_config(cfg),
                             "learns": learns(arm)}
    body = {"scenario": a.scenario, "upstream": UPSTREAM, "protocol": SLB_PROTOCOL, "windows": ws,
            "serving": serving, "tests": tests, "instructions_sha256": h.hexdigest(), "arms": cfgs,
            "reps": a.reps, "model": a.model, "thinking": bool(a.thinking), "block_size": 1,
            "learn_overrides": swm3dev.LEARN_OVERRIDES, "slb_common": SLB_COMMON, "no_skills": bool(a.no_skills),
            "fake": bool(a.fake)}
    if learner_settings(a):  # only when set, so that plans pinned before these flags existed keep their hash
        body["l2_learner"] = learner_settings(a)
    sha = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
    return {**body, "sha256": sha}


def _plan_config(cfg: Any) -> dict[str, Any]:
    """The flat config of an arm for the plan. Fields added after plans were first pinned are left out at their
    default, so that a plan pinned before they existed keeps its hash."""
    from swm2.control import presets
    d = presets.flat(cfg)
    if d.get("l2_block_mode") == "rules":
        d.pop("l2_block_mode")
    if not d.get("synth"):
        for k in [k for k in d if k == "synth" or k.startswith("synth_")]:
            d.pop(k)
    if d.get("synth_support_min") == 1:
        d.pop("synth_support_min")
    if not d.get("synth_close"):
        d.pop("synth_close", None)
    for k, dflt in (("synth_serve_min", 0), ("synth_first", 10), ("synth_folds", 0), ("synth_budget_case", 0.0),
                    ("synth_budget_window", 0.0), ("synth_show_max", 0), ("synth_show_chars", 0)):
        if d.get(k) == dflt:
            d.pop(k, None)
    return d


def pin_plan(a: argparse.Namespace, plan: dict[str, Any]) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "plan.json"
    if p.exists():
        old = json.loads(p.read_text()).get("sha256")
        if old != plan["sha256"]:
            raise SystemExit(f"refused: {p} holds plan {old[:16]}, this invocation is plan {plan['sha256'][:16]} "
                             "(different scenario, arms, reps, slices or settings); use another --out")
    else:
        p.write_text(json.dumps(plan, indent=1, default=str))


# ------------------------------------------------------------------------------------------------ models
def learner_settings(a: argparse.Namespace) -> dict[str, Any]:
    """The L2 learner's own model settings (``--learner-thinking`` / ``--learner-effort`` / ``--learner-max-tokens``);
    empty when none is given (then L2 uses the learner client: thinking off, ``l2_max_tokens`` of the config)."""
    out: dict[str, Any] = {}
    if getattr(a, "learner_thinking", False):
        out["thinking"] = True
        out["effort"] = getattr(a, "learner_effort", "") or "high"
    if getattr(a, "learner_max_tokens", 0):
        out["max_tokens"] = int(a.learner_max_tokens)
    return out


def live_llms(a: argparse.Namespace, run_id: str, log: Any) -> dict[str, Any]:
    from swm.llm import DEFAULT_LEDGER, LLMClient
    ledger = Path(os.environ.get("SWM_COST_LEDGER", ""))
    if not ledger.is_file() or DEFAULT_LEDGER != ledger:
        raise SystemExit("refused: SWM_COST_LEDGER must name the track ledger file")
    if not run_id.startswith(RUN_PREFIX):
        raise SystemExit(f"refused: run id must start with {RUN_PREFIX}")
    if getattr(a, "provider", "deepseek") == "anthropic":
        # --provider anthropic: the official SDK adapter (swm2.llm_anthropic), one client per role with the run's
        # cap (ledger provider "anthropic"). Executor and plain learner jobs: thinking disabled unless --thinking
        # (Haiku 5.5 accepts it at the default effort); block learner: the model's adaptive thinking, effort high.
        from swm2.llm_anthropic import AnthropicChat
        model = a.model if a.model.startswith("claude-") else "claude-haiku-5-5"

        def mka(thinking: bool, effort: str | None = None) -> Any:
            return AnthropicChat(model, run_id=run_id, run_cap_usd=a.cap, ledger=ledger, effort=effort,
                                 thinking=None if thinking else False)
        ls = learner_settings(a)

        class StreamingChat(AnthropicChat):   # the program proposer: thinking + a whole program needs streaming
            def _create(self, kw: Any, extra: Any) -> Any:
                with self.client.messages.stream(**kw, extra_body=extra or None) as st_:
                    return st_.get_final_message()
        synth = StreamingChat(model, run_id=run_id, run_cap_usd=a.cap, ledger=ledger)
        if getattr(a, "fake_executor", False):   # zero-cost loop: scripted executor, real proposer only
            from swm2.slb.fakes import ObedientSLBExecutor
            return {"executor_llm": ObedientSLBExecutor(), "learner_llm": None, "l2_llm": None, "synth_llm": synth}
        return {"executor_llm": mka(bool(a.thinking)), "learner_llm": mka(False),
                "l2_llm": mka(True, ls["effort"]) if ls.get("thinking") else None, "synth_llm": synth}

    def mk(thinking: bool, effort: str = "high") -> Any:
        llm = LLMClient(a.model, run_id=run_id, run_cap_usd=a.cap, thinking=thinking,
                        effort=effort if thinking else None, timeout_s=600.0 if thinking else 300.0)
        return swm3dev.Guard(llm, run_id, a.cap, ledger, log)
    ls = learner_settings(a)
    # the L2 learner (per-task or block-level) may reason; every other learner job keeps the plain client
    return {"executor_llm": mk(bool(a.thinking)), "learner_llm": mk(False),
            "l2_llm": mk(True, ls["effort"]) if ls.get("thinking") else None,
            "synth_llm": mk(True)}   # the program proposer of arm R3P (reasoning on)


def fake_llms(arm: dict[str, Any], learning: bool) -> dict[str, Any]:
    from swm2.control.notes import ScriptedNotesLearner
    from swm2.core.fakes import ScriptedL2
    from swm2.slb.fakes import ScriptedSLBExecutor
    learner = None
    if learning:
        learner = ScriptedNotesLearner() if arm["preset"] == "R1" else ScriptedL2()
    l2 = None
    if learning and (arm.get("overrides") or {}).get("l2_block"):
        from swm2.core.fakes import ScriptedBlockLearner
        l2 = ScriptedBlockLearner()
    if (arm.get("overrides") or {}).get("skills_auto"):  # mechanics of skill use: an executor that calls skills
        from swm2.slb.fakes import SkillAwareSLBExecutor
        return {"executor_llm": SkillAwareSLBExecutor(), "learner_llm": learner, "l2_llm": l2}
    return {"executor_llm": ScriptedSLBExecutor(probe_every=3 if learning else 0), "learner_llm": learner,
            "l2_llm": l2}


def bind_skills(swm: Any, dev: Any, run_id: str, fake: bool) -> None:
    """One call for every arm with the skills component (swm2.skills.component.bind_system: SLB adapter, the fake
    template writer in mechanics runs, the learner model otherwise, automatic acquisition per the config)."""
    from swm2.skills.component import bind_system
    bind_system(swm, dev, run_id=run_id, fake=fake)


def open_system(root: Path, arm: dict[str, Any], a: argparse.Namespace, dev: Any, llms: dict[str, Any], *,
                learning: bool, run_id: str) -> Any:
    from swm2.core.system import SWMv2
    from swm2.envs.slb import slb_is_read
    system, cfg = arm_config(arm, a, learning=learning)
    kw = {**system, "executor_llm": dev.executor(llms["executor_llm"]), "is_read": slb_is_read}
    if learning:
        kw["learner_llm"] = llms.get("learner_llm")
        kw["l2_llm"] = llms.get("l2_llm")
    if (root / "ckpt" / "state.json").exists():
        swm = SWMv2.load(root, config=cfg, **kw)
    else:
        swm = SWMv2(root, cfg, **kw)
    swm.synth_llm = llms.get("synth_llm") if learning else None
    if not learning and (swm.l1 is not None or swm.l2 is not None):
        raise RuntimeError("learner must be off in the frozen test phase")
    if system.get("skills") == "auto" and (learning or (root / "ckpt" / "state.json").exists()):
        bind_skills(swm, dev, run_id, a.fake)
    return swm


# ------------------------------------------------------------------------------------------------ snapshots
def tree_digest(root: Path) -> str:
    """sha256 over (relative path, size, content hash) of every file under ``root`` (symlinks by target)."""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            h.update(f"L {rel} {os.readlink(p)}\n".encode())
        elif p.is_file():
            h.update(f"F {rel} {p.stat().st_size} {hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


def snap_dir(a: argparse.Namespace, arm: str, rep: int, w: int) -> Path:
    return Path(a.work) / "snaps" / f"{arm}_r{rep}" / f"w{w}"


def take_snapshot(root: Path, dest: Path, meta: dict[str, Any]) -> dict[str, Any]:
    if (dest.parent / f"{dest.name}.json").exists() and dest.exists():
        return json.loads((dest.parent / f"{dest.name}.json").read_text())
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(dest, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(root, tmp, symlinks=True, ignore=shutil.ignore_patterns("*.log", "*.lock", ".lock"))
    os.replace(tmp, dest)
    info = {**meta, "digest": tree_digest(dest), "taken": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (dest.parent / f"{dest.name}.json").write_text(json.dumps(info, indent=1))
    return info


# ------------------------------------------------------------------------------------------------ learn
def episode_row(rec: dict[str, Any], env: Any, root: Path) -> dict[str, Any]:
    tr = json.loads(Path(rec["trace_path"]).read_text())
    trs = tr.get("transitions", [])
    ctl_log = root / "control" / "utilization.jsonl"
    ctl = []
    if ctl_log.exists():
        ctl = [x for x in (json.loads(s) for s in ctl_log.read_text().splitlines() if s.strip())
               if x.get("episode") in (tr.get("evidence_id"), tr.get("episode"))]
    dec = [d for d in ctl if d.get("type") == "decision"]
    shown = [it for d in dec for it in (d.get("selected") or [])]
    outcomes = [d for d in ctl if d.get("type") == "outcome"]
    calls = tr.get("tool_calls") or []
    usage = rec.get("usage_delta") or {}
    row = {"score": float(rec["feedback"]["score"]), "success": bool(rec["feedback"]["success"]),
           "stopped": tr.get("stopped"), "finished": bool(env.finished), "actions": len(trs),
           "errors": sum(1 for t in trs if not t.get("ok")), "nudges": env.nudges,
           "skill_calls": sum(1 for c in calls if str(c.get("name", "")).startswith("skill")),
           "recall_calls": sum(1 for c in calls if c.get("name") == "recall"),
           "ctl_decisions": len(dec), "ctl_items": len(shown),
           "ctl_kinds": sorted({str(it.get("kind")) for it in shown}),
           "ctl_followed": sum(1 for o in outcomes if o.get("followed") is True),
           "context_notes": sum(1 for n in tr.get("notes") or [] if n.get("plugin") == "controller"),
           "notes_by_plugin": {p: sum(1 for n in tr.get("notes") or [] if n.get("plugin") == p)
                               for p in sorted({str(n.get("plugin")) for n in tr.get("notes") or []})},
           "rules_tokens": (tr.get("rules") or {}).get("tokens", 0), "rules_n": (tr.get("rules") or {}).get("rules", 0),
           "rules_settled": (tr.get("rules") or {}).get("settled", 0),
           "rules_contradicted": (tr.get("rules") or {}).get("contradicted", 0),
           "rules_xp": ({"agreed": [{k: x.get(k) for k in ("mode", "cand", "source", "rule")}
                                    for x in (tr.get("rules_guard") or {}).get("agreed") or []][:2],
                         "fired": [{k: x.get(k) for k in ("mode", "cand", "source", "rule", "executed", "want")}
                                   for x in (tr.get("rules_guard") or {}).get("fired") or []][:3],
                         "lookup_holds": len((tr.get("rules_guard") or {}).get("lookup_holds") or []),
                         "system_lookups": len((tr.get("rules_guard") or {}).get("system_lookups") or []),
                         "stated": bool((tr.get("rules_guard") or {}).get("stated")),
                         "brief": (tr.get("rules_guard") or {}).get("kind_brief")}
                        if (tr.get("rules_guard") or {}).get("xp") else None),
           "rules_guard_fired": len((tr.get("rules_guard") or {}).get("fired") or []),
           "rules_guard_overridden": len((tr.get("rules_guard") or {}).get("overridden") or []),
           "rules_guard_parts_fired": sum(1 for x in (tr.get("rules_guard") or {}).get("fired") or [] if x.get("parts")),
           "rules_guard_detail": [{k: x.get(k) for k in ("rule", "want", "parts")}
                                  for x in (tr.get("rules_guard") or {}).get("fired") or []][:3],
           "rules_parts_notes": (tr.get("rules_guard") or {}).get("parts_notes") or [],
           "usage": {r: usage[r] for r in usage if usage[r].get("calls")}}
    if tr.get("synth"):   # R3P: who decided, ensemble agreement, suite size, synthesis cost
        sy = tr["synth"]
        row["synth"] = {**{k: sy.get(k) for k in ("source", "why", "final", "agreement", "n_alive", "candidates",
                                                  "suite_n", "segment_n", "support", "low_conf", "sys_lookups",
                                                  "model_agrees", "exec_error", "closed", "close_held", "stale")},
                        "provisional": (sy.get("learn") or {}).get("provisional"),
                        "cost_usd": (sy.get("learn") or {}).get("cost_usd"),
                        "refuted": (sy.get("learn") or {}).get("refuted"),
                        "round": (sy.get("learn") or {}).get("round")}
    from swm2.skills.metrics import flat  # own vs skill-run actions, invocations by outcome, executor turns/tokens
    row.update(flat(rec.get("skills") or tr.get("skills")))
    # audit-3 F3: the executor's effort in calls and the load on the environment, next to own actions. exec_tool_calls
    # = every tool call the executor made (a skill call counts once); env_actions = every recorded environment
    # action (own + inside skills + enforcement probes); env_steps = upstream Env.step calls counted AT the
    # environment (the same thing measured independently; refusals answered without a step are not in it)
    row["exec_tool_calls"] = len(calls)
    row["env_actions"] = len(trs)
    row["env_steps"] = getattr(env, "env_steps", None)
    auto = rec.get("skills_auto") or {}
    if auto:
        jobs = auto.get("jobs") or []
        row["skills_auto"] = {"synthesized": sum(len(j.get("synthesized") or []) for j in jobs),
                              "admitted": [a for j in jobs for a in j.get("admitted") or []],
                              "parked": [a for j in jobs for a in j.get("parked") or []],
                              "lifted": [a for j in jobs for a in j.get("lifted") or []],
                              "retested": [a for j in jobs for a in j.get("retested") or []],
                              "library": (auto.get("status") or {}).get("library"),
                              "error": auto.get("error") or next((j["error"] for j in jobs if j.get("error")), None)}
    return {"row": row, "trace": tr, "control": ctl}


def _xp_label(xp: dict[str, Any] | None) -> str | None:
    """What the experience pipeline did with the episode: a skip reason, or the outcomes of what it extracted."""
    if not xp:
        return None
    if xp.get("skip_reason"):
        return str(xp["skip_reason"])
    return ",".join(f"{r.get('polarity')}:{r.get('outcome')}" for r in xp.get("results") or []) or "pending"


def cmd_learn(a: argparse.Namespace, arms: list[dict[str, Any]]) -> int:
    from swm.llm import BudgetExceeded
    arm = next((x for x in arms if x["name"] == a.arm), None)
    if arm is None:
        raise SystemExit(f"--arm {a.arm!r} is not one of --arms")
    if not learns(arm):
        print(f"{arm['name']} ({arm['preset']}) does not learn: nothing to do (it is tested from empty stores)")
        return 0
    if arm.get("snapshot"):
        print(f"{arm['name']} is tested on the snapshots of arm {arm['snapshot']}: it has no learning run")
        return 0
    dev = make_dev(a)
    pin_plan(a, build_plan(a, dev, arms))
    tag = f"{arm['name']}_r{a.rep}"
    run_id = f"{a.run_id}_{tag}_learn"
    out, root = Path(a.out), Path(a.work) / "systems" / tag
    log = swm3dev.logger(out / f"learn_{tag}.log")
    llms = fake_llms(arm, True) if a.fake else live_llms(a, run_id, log)
    swm = open_system(root, arm, a, dev, llms, learning=True, run_id=run_id)
    rows_p = out / f"serving_{tag}.jsonl"
    log(f"learn {tag} preset={arm['preset']} scenario={a.scenario} run_id={run_id} cap={a.cap} fake={a.fake} "
        f"resumed={swm.resumed}")
    try:
        for w in windows_of(a, dev):
            refs = serving_refs(a, dev, w)
            key = f"slb:{a.scenario}:w{w}"
            start = int(swm.state.get("stream", {}).get(key, 0))
            for pos in range(start, len(refs)):
                t0 = time.time()
                env, task = dev.make(refs[pos])
                rec = swm.run_task(env, task, dev=dev, ref=refs[pos], learn=True, save=False)
                er = episode_row(rec, env, root)
                if er["row"]["stopped"] == "error":  # model call failed: not counted as served, re-run on resume
                    log(f"w{w} pos {pos + 1} {refs[pos]}: executor error, stopping (resume re-runs it)")
                    return 5
                swm.state.setdefault("stream", {})[key] = pos + 1
                swm.save(note=f"stream {key} pos {pos + 1}")
                row = {"arm": arm["name"], "rep": a.rep, "phase": "serving", "window": w, "pos": pos, "ref": refs[pos],
                       "timestamp": dev.eval_meta(refs[pos])["timestamp"],
                       "category": dev.eval_meta(refs[pos])["category"], **er["row"],
                       "l2": (rec.get("l2") or rec.get("l2_block") or {}).get("stopped"),
                       **({"l2_block": {k: v for k, v in rec["l2_block"].items() if k not in ("final", "episodes")}}
                          if rec.get("l2_block") else {}),
                       "xp": _xp_label(rec.get("experience")),
                       "rules_recheck": (swm.state.get("l2_block") or {}).get("last_recheck") or [],
                       "rules_explore": (swm.state.get("l2_block") or {}).get("last_explore"),
                       "seconds": round(time.time() - t0, 1)}
                with open(rows_p, "a") as f:
                    f.write(json.dumps(row, default=str) + "\n")
                lib = (row.get("skills_auto") or {}).get("library") or {}
                log(f"w{w} pos {pos + 1}/{len(refs)} {refs[pos]} score={row['score']:.2f} actions={row['actions']} "
                    f"own={row.get('own_actions')} skill={row.get('skill_actions')} "
                    f"skill_calls={row.get('skill_attempted')}/{row.get('skill_succeeded')} "
                    f"lib={lib.get('admitted_L1', 0)}/{lib.get('admitted_L2', 0)}/{lib.get('suspect', 0)} "
                    f"items={row['ctl_items']} l2={row['l2']} xp={row['xp']} ({row['seconds']}s)")
            fl = swm.flush_block()  # a partial block at the end of the window's stream (block learner only)
            if fl is not None:
                swm.save(note=f"stream {key} block flush")
                with open(out / f"blocks_flush_{tag}.jsonl", "a") as f:
                    f.write(json.dumps({"window": w, **{k: v for k, v in fl.items() if k != "final"}},
                                       default=str) + "\n")
                log(f"w{w} flush: block {fl.get('block')} over {fl.get('n')} episodes -> {fl.get('stopped')} "
                    f"rules={fl.get('rules')}")
            # R3P: refuted programs repaired, selection, anchors. Once per window: the flush is recorded in the synth
            # state under the window's key and saved with it, so a resumed stream does not flush a window again
            fs = swm.flush_synth(key=key) if hasattr(swm, "flush_synth") else None
            if fs is not None:
                swm.save(note=f"stream {key} synth flush")
                with open(out / f"synth_flush_{tag}.jsonl", "a") as f:
                    f.write(json.dumps({"window": w, **fs}, default=str) + "\n")
                log(f"w{w} synth flush: alive {fs.get('alive')} cost {fs.get('cost_usd')}")
            info = take_snapshot(root, snap_dir(a, arm["name"], a.rep, w),
                                 {"arm": arm["name"], "rep": a.rep, "window": w, "scenario": a.scenario,
                                  "n_episodes": int(swm.state["n_episodes"]), "repo_head": swm.repo.head})
            log(f"w{w} done: snapshot {info['digest'][:16]} ({info['n_episodes']} episodes)")
            export_skills(root, out, tag)
    except BudgetExceeded as e:
        log(f"cap reached: stop ({e})")
        return 3
    finally:
        export_skills(root, out, tag)
        swm.close()
    log("learn done")
    return 0


def export_rules(root: Path, out: Path, tag: str) -> None:
    """Copy the block learner's evidence next to the rows: every session's instructions, material and tool log
    (``blocks/bNNN.json``), the rule history, and the checkpointed rulebook with the briefing it renders to."""
    src = root / "rules"
    ck = root / "ckpt" / "state.json"
    if not src.exists() or not ck.exists():
        return
    from swm2.learner import block as l2b
    dst = out / f"rules_{tag}"
    (dst / "blocks").mkdir(parents=True, exist_ok=True)
    for p in sorted((src / "blocks").glob("b*.json")):
        shutil.copy(p, dst / "blocks" / p.name)
    if (src / "history.jsonl").exists():
        shutil.copy(src / "history.jsonl", dst / "history.jsonl")
    st = json.loads(ck.read_text())
    lb = st.get(l2b.STATE_KEY) or {}
    budget = int((st.get("config") or {}).get("l2_block_tokens", 900))
    (dst / "rulebook.json").write_text(json.dumps({k: lb.get(k) for k in (
        "n_blocks", "version", "rules", "retired", "pending", "focus", "kind_spec", "part_kinds", "combos", "free",
        "explore")}, indent=1))
    if lb.get("xp") is not None:   # systematic exploration: trials with their sources, rankings, regions
        xp = lb["xp"]
        (dst / "explore.json").write_text(json.dumps({
            "trials": xp.get("trials"), "acted": xp.get("acted"), "rank": xp.get("rank"), "skip": xp.get("skip"),
            "space_n": xp.get("space_n"), "codes": xp.get("codes"), "dissent": xp.get("dissent"),
            "regions": {k: [{x: lf.get(x) for x in ("when", "label", "support", "tried", "n", "clean", "since",
                                                    "set_aside")} for lf in m.get("leaves") or []]
                        for k, m in (xp.get("models") or {}).items()}}, indent=1, default=str))
    if "notes" in lb or (st.get("config") or {}).get("l2_block_mode") == "notes":  # the fair notes baseline
        from swm2.learner import notes_block
        (dst / "notes.json").write_text(json.dumps(notes_block.notes_of(lb), indent=1))
        (dst / "briefing.txt").write_text(notes_block.render(lb))
        return
    (dst / "briefing.txt").write_text(l2b.render(lb.get("rules") or {}, budget, lb))


def export_skills(root: Path, out: Path, tag: str) -> None:
    """Copy the skills component's evidence of a learning system next to the rows (the system root lives on the
    VM's disk): the event log, the acquisition state, the validation run log and the library's records."""
    export_rules(root, out, tag)
    sk = root / "skills"
    if not sk.exists():
        return
    for src, dst in ((sk / "events.jsonl", out / f"skills_events_{tag}.jsonl"),
                     (sk / "auto" / "state.json", out / f"skills_auto_{tag}.json"),
                     (sk / "skill_runs.jsonl", out / f"skills_runs_{tag}.jsonl"),
                     (sk / "llm_calls.jsonl", out / f"skills_llm_calls_{tag}.jsonl")):
        if src.exists():
            shutil.copy(src, dst)
    for p in sk.glob("*.jsonl"):
        if p.name not in ("events.jsonl", "llm_calls.jsonl", "traces.jsonl", "audit.jsonl") and \
                not (out / f"skills_{p.stem}_{tag}.jsonl").exists():
            shutil.copy(p, out / f"skills_{p.stem}_{tag}.jsonl")


# ------------------------------------------------------------------------------------------------ test
def test_units(a: argparse.Namespace, dev: Any) -> list[dict[str, Any]]:
    out = []
    for rep in range(1, a.reps + 1):
        for w in windows_of(a, dev):
            for ref in test_refs(a, dev, w):
                out.append({"unit": len(out), "rep": rep, "window": w, "ref": ref})
    return out


def run_test(item: dict[str, Any], arm: dict[str, Any], a: argparse.Namespace, dev: Any, llms: dict[str, Any],
             run_id: str) -> dict[str, Any]:
    root = Path(a.work) / "tmp" / f"s{a.shard}_{arm['name']}_r{item['rep']}_{item['ref']}"
    shutil.rmtree(root, ignore_errors=True)
    if learns(arm):
        base = snap_dir(a, arm.get("snapshot") or arm["name"], item["rep"], item["window"])
        shutil.copytree(base, root, symlinks=True, ignore=shutil.ignore_patterns("episodes"))
        (root / "episodes").mkdir(exist_ok=True)
    t0 = time.time()
    swm = open_system(root, arm, a, dev, llms, learning=False, run_id=run_id)
    try:
        env, task = dev.make(item["ref"])
        rec = swm.run_task(env, task, dev=dev, ref=item["ref"], learn=False, save=False)
        er = episode_row(rec, env, root)
    finally:
        swm.close()
    row = {**item, "arm": arm["name"], "shard": a.shard, "phase": "test",
           "status": "error" if er["row"]["stopped"] == "error" else "ok",
           "category": dev.eval_meta(item["ref"])["category"], **er["row"], "seconds": round(time.time() - t0, 1)}
    if a.traces:
        tdir = Path(a.out) / "traces" / arm["name"]
        tdir.mkdir(parents=True, exist_ok=True)
        with gzip.open(tdir / f"r{item['rep']}_{item['ref']}.json.gz", "wt") as f:
            json.dump({"trace": er["trace"], "control": er["control"]}, f, default=str)
    shutil.rmtree(root, ignore_errors=True)
    return row


def cmd_test(a: argparse.Namespace, arms: list[dict[str, Any]]) -> int:
    from swm.llm import BudgetExceeded
    dev = make_dev(a)
    pin_plan(a, build_plan(a, dev, arms))
    out = Path(a.out)
    run_id = f"{a.run_id}_test_s{a.shard}"
    rows_p = out / f"rows_shard{a.shard}.jsonl"
    log = swm3dev.logger(out / f"test_shard{a.shard}.log")
    done = set()
    if rows_p.exists():
        for line in rows_p.read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "ok":
                done.add((r["unit"], r["arm"]))
    live = None if a.fake else live_llms(a, run_id, log)
    items = [u for u in test_units(a, dev) if u["unit"] % a.nshards == a.shard]
    if a.limit:
        items = items[: a.limit]
    snaps: dict[tuple[str, int, int], str | None] = {}
    missing = 0
    log(f"test shard {a.shard}/{a.nshards}: {len(items)} units x {len(arms)} arms run_id={run_id} cap={a.cap} "
        f"fake={a.fake}")
    for it in items:
        for arm in arms:
            if (it["unit"], arm["name"]) in done:
                continue
            if learns(arm):
                k = (arm.get("snapshot") or arm["name"], it["rep"], it["window"])
                if k not in snaps:
                    sd = snap_dir(a, *k)
                    meta = sd.parent / f"{sd.name}.json"
                    snaps[k] = json.loads(meta.read_text())["digest"] if (sd.exists() and meta.exists()) else None
                    if snaps[k] is not None and tree_digest(sd) != snaps[k]:
                        raise SystemExit(f"refused: snapshot {sd} no longer matches its recorded digest")
                if snaps[k] is None:
                    missing += 1
                    continue
            base = {**it, "arm": arm["name"], "shard": a.shard, "phase": "test"}
            try:
                row = run_test(it, arm, a, dev, live if live is not None else fake_llms(arm, False), run_id)
            except BudgetExceeded as e:
                with open(rows_p, "a") as f:
                    f.write(json.dumps({**base, "status": "aborted_cap", "error": str(e)[:300]}) + "\n")
                log(f"cap reached: stop ({e})")
                return 3
            except Exception as e:  # noqa: BLE001 -- recorded; the unit stays incomplete for this arm
                import traceback
                row = {**base, "status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}",
                       "tb": traceback.format_exc()[-1500:]}
            with open(rows_p, "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            log(f"unit {it['unit']} rep {it['rep']} w{it['window']} {it['ref']} {arm['name']}: {row.get('status')} "
                f"score={row.get('score')} items={row.get('ctl_items')} ({row.get('seconds')}s) {row.get('error', '')}")
    for (name, rep, w), dg in snaps.items():  # the frozen systems must be exactly what they were
        if dg is not None and tree_digest(snap_dir(a, name, rep, w)) != dg:
            raise SystemExit(f"snapshot {name} r{rep} w{w} changed during the test phase")
    if missing:
        log(f"shard incomplete: {missing} (unit, arm) pairs wait for a window snapshot")
        return 4
    log("shard done")
    return 0


# ------------------------------------------------------------------------------------------------ analyze
def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def cmd_analyze(a: argparse.Namespace) -> int:
    out = Path(a.out)
    rows: dict[tuple[str, int, str], dict[str, Any]] = {}
    n_bad = 0
    for p in sorted(glob.glob(str(out / "rows_shard*.jsonl"))):
        for line in open(p):
            r = json.loads(line)
            if r.get("status") == "ok":
                rows[(r["arm"], r["rep"], r["ref"])] = r
            else:
                n_bad += 1
    serving: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(glob.glob(str(out / "serving_*.jsonl"))):
        for line in open(p):
            r = json.loads(line)
            serving.setdefault(r["arm"], []).append(r)
    names = sorted({k[0] for k in rows})
    cats = ("hidden", "fully_specified")

    def cost(rs: list[dict[str, Any]], role: str | None = None) -> float:
        return round(sum(float(u.get("cost_usd", 0.0)) for r in rs for k, u in (r.get("usage") or {}).items()
                         if k != "learner_total" and (role is None or k == role)), 4)

    def toks(rs: list[dict[str, Any]], field: str) -> int:
        return int(sum(float(u.get(field, 0)) for r in rs for k, u in (r.get("usage") or {}).items()
                       if k != "learner_total"))

    per_arm: dict[str, Any] = {}
    for n in names:
        rs = [r for k, r in rows.items() if k[0] == n]
        sv = serving.get(n, [])
        per_arm[n] = {
            "n_test": len(rs), "reps": sorted({r["rep"] for r in rs}),
            **{f"score_{c}": (round(100 * m, 2) if (m := _mean([r["score"] for r in rs if r["category"] == c]))
                              is not None else None) for c in cats},
            **{f"n_{c}": sum(1 for r in rs if r["category"] == c) for c in cats},
            "score_all": round(100 * (_mean([r["score"] for r in rs]) or 0.0), 2),
            "per_window": {str(w): {c: (round(100 * m, 1) if (m := _mean(
                [r["score"] for r in rs if r["window"] == w and r["category"] == c])) is not None else None)
                for c in cats} for w in sorted({r["window"] for r in rs})},
            "finished": _mean([float(r["finished"]) for r in rs]), "actions": _mean([r["actions"] for r in rs]),
            "exec_tool_calls": _mean([r["exec_tool_calls"] for r in rs if r.get("exec_tool_calls") is not None]),
            "env_actions": _mean([r["env_actions"] for r in rs if r.get("env_actions") is not None]),
            "env_steps": _mean([r["env_steps"] for r in rs if r.get("env_steps") is not None]),
            "ctl_items": _mean([r["ctl_items"] for r in rs]), "ctl_followed": _mean([r["ctl_followed"] for r in rs]),
            "skill_calls": _mean([r["skill_calls"] for r in rs]),
            "own_actions": _mean([r["own_actions"] for r in rs if r.get("own_actions") is not None]),
            "skill_actions": _mean([r.get("skill_actions") or 0 for r in rs]),
            "skill_share": (round(sum(r.get("skill_actions") or 0 for r in rs)
                                  / max(1, sum((r.get("own_actions") or 0) + (r.get("skill_actions") or 0)
                                               for r in rs)), 4)),
            "skill_invocations": {k: sum(int(r.get(f"skill_{k}") or 0) for r in rs) for k in (
                "attempted", "succeeded", "refused_precondition", "refused_other", "postcondition_failed",
                "failed_other", "unverified")},
            "tasks_using_skills": sum(1 for r in rs if (r.get("skill_actions") or 0) > 0),
            "skill_surface_tokens": _mean([r.get("skill_surface_tokens") or 0 for r in rs]),
            "probe_actions": _mean([r.get("probe_actions") or 0 for r in rs]),
            "exec_turns": _mean([r.get("exec_turns") or 0 for r in rs]),
            "exec_prompt_tokens": _mean([r.get("exec_prompt_tokens") or 0 for r in rs]),
            "cost_per_task_usd": round(cost(rs) / max(1, len(rs)), 5),
            "test_cost_usd": cost(rs), "test_prompt_tokens": toks(rs, "prompt_tokens"),
            "test_completion_tokens": toks(rs, "completion_tokens"),
            "serving": {"n": len(sv), "mean_score": _mean([r["score"] for r in sv]),
                        "per_window": {str(w): _mean([r["score"] for r in sv if r["window"] == w])
                                       for w in sorted({r["window"] for r in sv})},
                        "executor_cost_usd": cost(sv, "executor"),
                        "learner_cost_usd": round(cost(sv) - cost(sv, "executor"), 4),
                        "prompt_tokens": toks(sv, "prompt_tokens"),
                        "completion_tokens": toks(sv, "completion_tokens")}}
    pairs: dict[str, Any] = {}
    def rcost(r: dict[str, Any]) -> float:
        return sum(float(u.get("cost_usd", 0.0)) for k, u in (r.get("usage") or {}).items() if k != "learner_total")

    def share(r: dict[str, Any]) -> float:
        tot = float((r.get("own_actions") or 0) + (r.get("skill_actions") or 0))
        return float(r.get("skill_actions") or 0) / tot if tot else 0.0

    paired_metrics = {"own_actions": lambda r: float(r.get("own_actions") or 0),
                      "skill_share": share,
                      "exec_completion_tokens": lambda r: float(r.get("exec_completion_tokens") or 0),
                      "skill_actions": lambda r: float(r.get("skill_actions") or 0),
                      "actions": lambda r: float(r.get("actions") or 0),
                      "exec_tool_calls": lambda r: float(r.get("exec_tool_calls") or 0),
                      "env_actions": lambda r: float(r.get("env_actions") or r.get("actions") or 0),
                      "env_steps": lambda r: float(r.get("env_steps") or 0),
                      "exec_turns": lambda r: float(r.get("exec_turns") or 0),
                      "exec_prompt_tokens": lambda r: float(r.get("exec_prompt_tokens") or 0),
                      "cost_usd": rcost}
    pairs_use: dict[str, Any] = {}
    for x, y in itertools.combinations(names, 2):
        for c in (*cats, "all"):
            bt: dict[str, list[float]] = {}
            for (arm, rep, ref), r in rows.items():
                if arm == x and (y, rep, ref) in rows and (c == "all" or r["category"] == c):
                    bt.setdefault(ref, []).append(100 * (float(r["score"]) - float(rows[(y, rep, ref)]["score"])))
            pairs[f"{x}-{y}:{c}"] = swm3dev.boot_cluster(bt)
        for mname, fn in paired_metrics.items():  # same tasks, x minus y, bootstrap over tasks
            bt = {}
            for (arm, rep, ref), r in rows.items():
                if arm == x and (y, rep, ref) in rows and r.get("own_actions") is not None:
                    bt.setdefault(ref, []).append(fn(r) - fn(rows[(y, rep, ref)]))
            pairs_use[f"{x}-{y}:{mname}"] = swm3dev.boot_cluster(bt)
    # relative change of own actions per test task (x vs y on the same tasks), bootstrap over tasks: the mean of
    # x's own actions divided by the mean of y's, minus 1 (SWM3 thick skills: the pre-registered primary metric)
    rel: dict[str, Any] = {}
    import random as _random
    for x, y in itertools.permutations(names, 2):
        both = [(float(rows[(x, rep, ref)].get("own_actions") or 0), float(rows[(y, rep, ref)].get("own_actions") or 0))
                for (arm, rep, ref) in rows if arm == x and (y, rep, ref) in rows
                and rows[(x, rep, ref)].get("own_actions") is not None]
        if not both or not sum(b for _, b in both):
            continue
        rng = _random.Random(20261212)
        pt = sum(a_ for a_, _ in both) / sum(b for _, b in both) - 1.0
        bs = []
        for _ in range(5000):
            smp = [both[rng.randrange(len(both))] for _ in both]
            den = sum(b for _, b in smp)
            if den:
                bs.append(sum(a_ for a_, _ in smp) / den - 1.0)
        bs.sort()
        rel[f"{x}-{y}:own_actions_rel"] = [round(pt, 4), round(bs[int(0.025 * len(bs))], 4),
                                           round(bs[int(0.975 * len(bs)) - 1], 4), len(both)]
    plan = json.loads((out / "plan.json").read_text()) if (out / "plan.json").exists() else {}
    summary = {"out": str(out), "plan_sha256": plan.get("sha256"), "scenario": plan.get("scenario"),
               "paired_rel_own_actions_ci95": rel,
               "non_ok_rows": n_bad, "per_arm": per_arm,
               "paired_diff_points_task_cluster_ci95": pairs,
               "paired_diff_use_task_cluster_ci95": pairs_use,
               "note": "scores x100 over test tasks; pairs: [mean, lo, hi, n tasks], paired on (rep, test task), "
                       "bootstrap over tasks"}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


def cmd_skills(a: argparse.Namespace) -> int:
    """The skill-use curve of each serving stream (own vs skill-run actions per block of --block tasks), the skill
    library size by state over time, cost per task, and what the automatic acquisition job did (candidates,
    synthesised, admitted by level, parked with reasons, per-rung counts)."""
    from swm2.skills import metrics
    out = Path(a.out)
    report: dict[str, Any] = {"out": str(out), "block": a.block, "streams": {}}
    for p in sorted(glob.glob(str(out / "serving_*.jsonl"))):
        tag = Path(p).stem[len("serving_"):]
        rows = [json.loads(x) for x in open(p) if x.strip()]
        ev_p = next((q for q in (out / f"skills_events_{tag}.jsonl", Path(a.work) / "systems" / tag / "skills"
                                 / "events.jsonl") if q.exists()), None)
        events = [json.loads(x) for x in ev_p.read_text().splitlines() if x.strip()] if ev_p else None
        st_p = next((q for q in (out / f"skills_auto_{tag}.json", Path(a.work) / "systems" / tag / "skills" / "auto"
                                 / "state.json") if q.exists()), None)
        print(f"== {tag}: {len(rows)} serving tasks ==")
        print(metrics.render(rows, block=a.block, events=events))
        entry: dict[str, Any] = {"n": len(rows), "curve": metrics.curve(rows, block=a.block),
                                 "library": metrics.library_series(events) if events is not None else None}
        if st_p is not None:
            st = json.loads(st_p.read_text())
            cands = list((st.get("candidates") or {}).values())
            acq = {"candidates": len(cands),
                   "by_stage": {s: sum(1 for c in cands if c.get("stage") == s)
                                for s in sorted({c.get("stage") for c in cands})},
                   "synthesized": sum(1 for c in cands if (c.get("rungs") or {}).get("synthesis") == "pass"),
                   "by_status": {s: sum(1 for c in cands if c.get("status") == s)
                                 for s in sorted({str(c.get("status")) for c in cands if c.get("status")})},
                   "rungs": {r: {v: sum(1 for c in cands if (c.get("rungs") or {}).get(r) == v)
                                 for v in ("pass", "fail", "short")} for r in metrics_rungs()},
                   "parked": [{"key": c["key"], "code": (c.get("failure") or {}).get("code"),
                               "rung": c.get("failed_rung"), "record_id": c.get("record_id"),
                               "message": (c.get("failure") or {}).get("message", "")[:500]}
                              for c in cands if c.get("stage") == "parked"],
                   "spent_usd": st.get("spent_usd"), "synth_calls": st.get("synth_calls"),
                   "repair_calls": st.get("repair_calls"), "reused_calls": st.get("reused_calls"),
                   "retests": st.get("retests")}
            entry["acquisition"] = acq
            print("\nACQUISITION", json.dumps(acq, indent=1))
        report["streams"][tag] = entry
    (out / "skills_report.json").write_text(json.dumps(report, indent=1, default=str))
    return 0


def metrics_rungs() -> tuple[str, ...]:
    from swm2.skills.auto import RUNGS
    return RUNGS


def cmd_archive(a: argparse.Namespace) -> int:
    dest = Path(a.out) / "systems"
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for meta in sorted(glob.glob(str(Path(a.work) / "snaps" / "*" / "w*.json"))):
        sd = Path(meta[:-5])
        tag = sd.parent.name
        last = sorted(glob.glob(str(sd.parent / "w*.json")))[-1]
        shutil.copy(meta, dest / f"{tag}_{sd.name}.json")
        if meta != last or not sd.exists():
            continue
        with tarfile.open(dest / f"{tag}_{sd.name}.tar.gz", "w:gz") as tf:
            tf.add(sd, arcname=f"{tag}_{sd.name}")
        n += 1
    print(f"archived {n} final snapshots to {dest}")
    return 0


def cmd_plan(a: argparse.Namespace, arms: list[dict[str, Any]]) -> int:
    dev = make_dev(a)
    plan = build_plan(a, dev, arms)
    ws = plan["windows"]
    print(f"scenario {a.scenario}  upstream {plan['upstream']}")
    print(f"windows {ws}  serving/window {[len(plan['serving'][str(w)]) for w in ws]}  "
          f"test/window {[len(plan['tests'][str(w)]) for w in ws]}")
    n_s = sum(len(plan["serving"][str(w)]) for w in ws)
    n_t = sum(len(plan["tests"][str(w)]) for w in ws)
    for name, c in plan["arms"].items():
        eps = (n_s if c["learns"] else 0) + n_t
        print(f"arm {name} = {c['preset']}{' + ' + json.dumps(c['overrides']) if c['overrides'] else ''}  learns={c['learns']}  skills={c['system'].get('skills')}  "
              f"episodes/rep: serving {n_s if c['learns'] else 0} + test {n_t} = {eps}")
    print(f"reps {a.reps}  model {a.model}  thinking {bool(a.thinking)}  block_size 1  fake {bool(a.fake)}")
    print(f"instructions sha256 {plan['instructions_sha256']}")
    print(f"plan sha256 {plan['sha256']}")
    if a.out:
        pin_plan(a, plan)
        print(f"pinned in {Path(a.out) / 'plan.json'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "learn", "test", "analyze", "archive", "skills"])
    ap.add_argument("--block", type=int, default=10, help="skills: tasks per block of the use curve")
    ap.add_argument("--scenario", default="banking_l1")
    ap.add_argument("--arms", nargs="*", default=["R0", "R1", "R2"])
    ap.add_argument("--arm", default="")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--windows", default="")
    ap.add_argument("--serving-per-window", type=int, default=0)
    ap.add_argument("--test-per-window", type=int, default=0)
    ap.add_argument("--model", default="ds-flash")
    ap.add_argument("--provider", default="deepseek", choices=["deepseek", "anthropic"])
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--learner-thinking", action="store_true",
                    help="the L2 learner (per-task or block-level) reasons; other learner jobs stay as they are")
    ap.add_argument("--learner-effort", default="", choices=["", "low", "medium", "high"],
                    help="reasoning effort of the L2 learner with --learner-thinking (default high)")
    ap.add_argument("--learner-max-tokens", type=int, default=0,
                    help="output tokens per L2 learner call (reasoning included); 0: the config's l2_max_tokens")
    ap.add_argument("--max-turns", type=int, default=0)
    ap.add_argument("--no-skills", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--run-id", default=RUN_PREFIX + "fake")
    ap.add_argument("--cap", type=float, default=0.10)
    ap.add_argument("--out", default="")
    ap.add_argument("--work", default="")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--fake-executor", action="store_true",
                    help="scripted ObedientSLBExecutor with the REAL program proposer (zero executor cost; arm R3P)")
    ap.add_argument("--shuffle", type=int, default=0,
                    help="serve each window's stream in a seeded shuffled order (zero-cost loop only)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-traces", dest="traces", action="store_false")
    a = ap.parse_args(argv)
    if not a.run_id.startswith(RUN_PREFIX):
        raise SystemExit(f"refused: --run-id must start with {RUN_PREFIX}")
    if a.cmd != "plan" and not a.out:
        raise SystemExit("--out is required")
    a.work = a.work or (str(Path(a.out) / "work") if a.out else "")
    arms = [parse_arm(x) for x in a.arms]
    if a.cmd == "plan":
        return cmd_plan(a, arms)
    if a.cmd == "learn":
        return cmd_learn(a, arms)
    if a.cmd == "test":
        return cmd_test(a, arms)
    if a.cmd == "archive":
        return cmd_archive(a)
    if a.cmd == "skills":
        return cmd_skills(a)
    return cmd_analyze(a)


if __name__ == "__main__":
    raise SystemExit(main())
