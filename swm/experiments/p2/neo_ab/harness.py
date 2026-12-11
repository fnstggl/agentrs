"""NEO: a NeoCognition-style AutomationBench protocol harness (dev replication first; round 3, Team NEO).

NeoCognition's stated AB protocol: learn online on 100 tasks, freeze the SWM, test on 100 other tasks, compare
executors with and without it. Here, on the DEVELOPMENT tasks only (``partition.json``: learn / test_dev /
practice_pool / exclude), with the lead's round-3 design:

* **One shared no-memory baseline** per (task set, protocol, executor), 1 repetition by default, cached
  (``baseline.py``); a rerun is refused unless forced with a logged reason. Round 2's plain-arm episodes on the 19
  test_dev tasks that overlap its probe set are imported instead of rerun (``import-round2``).
* **SWM variants are the main axis.** A *build* is one learning run (``swm_<builder>_<budget>``: builder ds-pro or
  ds-flash, budget 1x / 2x / 4x) whose frozen snapshot serves several *test variants* that switch components off at
  test time (``kn``, ``kn+map``, ``kn+skills``, ``all``; ``components.VARIANTS``). The notes arm
  (``notes_flash:notes``) is an option only.
* **Protocol** ``AB_PROTOCOL`` (50 turns, parallel calls = one turn, ``[budget]`` line). Metrics: success rate,
  executor cost per task (as NeoCognition reports it), turns, skill executions; paired by task; cluster bootstrap
  CI95 (repetitions averaged within a task, tasks resampled).

Commands (``--llm fake`` costs $0; ``--llm live`` refuses unless the ledger is pinned, it is off-peak, and a
committed PREREG with the given sha256 names the partition hash):

    python harness.py plan                                          # the default plan and its sha256
    python harness.py learn  --build swm_pro_1x  --llm live --cap 3 --prereg PREREG --prereg-sha256 H
    python harness.py import-round2 --bundle results/p2_dev/acceptance/round2/A/ab_live --snapshot SNAP
    python harness.py variance-check --bundle results/p2_dev/acceptance/round2/A/ab_live   # $0: 1 or 2 reps
    python harness.py baseline --executor ds-flash --reps 1 --llm live --cap 1.5 ...
    python harness.py test --variant swm_pro_1x:all --variant swm_pro_1x:kn --reps 1 --llm live ...
    python harness.py report
    python harness.py dryrun --env ab|toy                           # every phase with fakes on a tiny partition
    python harness.py heldout --prereg F --prereg-sha256 H          # guard only (refuses; see guards.py)

Run with the AutomationBench venv and ``PYTHONPATH=src`` for ``--env ab`` (``SWM_SRC=<snapshot>/src`` for live).
Learning code sees only agent-visible material plus the outcome bit the online protocol gives on a learning task;
the grader runs evaluator-side in ``dev.evaluate`` exactly as in every other harness; reserved tasks are refused by
``ABDev``.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from neo_ab import partition as P  # noqa: E402
from neo_ab.baseline import (BaselineCache, executor_id, import_round2,  # noqa: E402
                             protocol_record, row_from_trace)
from neo_ab.common import (DEFAULT_OUT, FAKE_PREFIX, LIVE_PREFIX, PARTITION, SEED, TRACK, acc,  # noqa: E402
                           append_jsonl, atomic_write, r2, read_jsonl, sha256_file, sha256_obj)
from neo_ab.components import (BUDGETS, Build, NeoSystem, NotesComponent, PracticeStub,  # noqa: E402
                               PricedFake, ScriptedNotesWriter, SWPractice, learn_config, make_build, parse_variant,
                               plain_config, practice_guard, test_config)
from neo_ab import guards as G  # noqa: E402

DEFAULT_BUILDS = ("swm_pro_1x", "swm_flash_1x")
OPTIONAL_BUILDS = ("swm_pro_4x", "notes_flash")
DEFAULT_VARIANTS = ("swm_pro_1x:kn", "swm_pro_1x:kn+map", "swm_pro_1x:kn+skills", "swm_pro_1x:all",
                    "swm_flash_1x:all")
OPTIONAL_VARIANTS = ("swm_pro_4x:all", "notes_flash:notes", "ds-pro@swm_pro_1x:all")
PRIMARY = ("swm_pro_1x:all", "none")
DRY_OUT = Path("/home/user/swm_ext/neo_ab_dry")  # fake runs: outside the repository


# ============================================================================================== context
@dataclasses.dataclass
class Ctx:
    env: str
    llm: str
    out: Path
    part: dict[str, Any]
    date: str
    cap: float = 0.05
    total_cap: float = 25.0
    builder_thinking: bool = False
    map_l3: bool = False  # the map's optional L3 summary with the builder LLM (off by default)
    shard: tuple[int, int] = (0, 1)  # (k, n): this process runs units k, k+n, ... (parallel test/baseline processes)
    prereg: dict[str, Any] | None = None
    stream_executor: str = "builder"
    allow_incomplete: str = ""  # reason to test a build whose learning stream stopped early (recorded in runs.jsonl)
    allow_code_diff: str = ""  # reason to reuse cached baseline rows run with other executor-path code (logged)
    baseline_root: Path | None = None  # shared baseline cache (pilot and main run); default <out>/baseline_cache
    primary: str = PRIMARY[0]  # the PREREG's primary variant

    @property
    def fake(self) -> bool:
        return self.llm == "fake"

    def run_id(self, kind: str, name: str) -> str:
        slug = "".join(ch if ch.isalnum() else "-" for ch in name).strip("-")
        return f"{LIVE_PREFIX if not self.fake else FAKE_PREFIX}{kind}_{slug}_{self.date}"

    # ------------------------------------------------------------------------------------------ envs
    def all_refs(self) -> list[str]:
        p = self.part
        return list(p["learn"]) + list(p["test_dev"]) + list(p["practice_pool"])

    def dev(self) -> Any:
        if self.env == "toy":
            return toy_dev(len(self.all_refs()))
        from swm2.envs.ab import ABDev
        return ABDev(self.all_refs())

    def is_read(self) -> Any:
        if self.env == "ab":
            from swm2.envs.ab import ab_is_read
            return ab_is_read
        return None

    def env_record(self) -> tuple[str, int]:
        if self.env == "ab":
            from swm2.envs.ab import ABDev
            return ABDev.name, int(ABDev.obs_limit)
        return "toyshop", int(plain_config().obs_limit)

    def protocol(self, cfg: Any) -> dict[str, Any]:
        if self.env == "ab":
            from swm2.envs.ab import ABDev
            return cfg.protocol(ABDev)
        return cfg.protocol(None)

    # ------------------------------------------------------------------------------------------ models
    def llm_for(self, alias: str, role: str, run_id: str, state: dict[str, Any]) -> Any:
        """A fake (synthetic cost) or a guarded live client. ``role``: executor | learner | l1 | notes | skills."""
        if self.fake:
            return PricedFake(fake_model(role, self.env), alias)
        from swm.llm import LLMClient
        thinking = self.builder_thinking if role != "executor" else False
        return G.Guard(LLMClient(alias, run_id=run_id, run_cap_usd=self.cap, thinking=thinking), run_id, self.cap,
                       self.total_cap, state=state)


def toy_dev(n: int) -> Any:
    """The skills mechanics toy env (acceptance.SKILLS_PREREG toy_env): 2 orders per task, nothing pending."""
    from swm2.envs.toy import ToyShopDev
    e = acc.SKILLS_PREREG["toy_env"]
    return ToyShopDev(n_tasks=n, seed=e["seed"], orders_per_task=tuple(e["orders_per_task"]),
                      p_pending=e["p_pending"])


def fake_model(role: str, env: str) -> Any:
    from swm2.core.fakes import ScriptedABExecutor, ScriptedL1, ScriptedL2
    if role == "executor":
        if env == "toy":
            from swm2.skills.fakes import SkillAwareToyExecutor
            return SkillAwareToyExecutor()
        return ScriptedABExecutor()
    if role == "learner":
        if env == "toy":
            from swm2.skills.fakes import ScriptedSkillLearner
            return ScriptedSkillLearner()
        return ScriptedL2()
    if role == "l1":
        return ScriptedL1()
    if role == "notes":
        return ScriptedNotesWriter()
    if role == "skills":
        from swm2.skills.fakes import TemplateSkillWriter
        return TemplateSkillWriter()
    if role == "practice":
        from swm2.skills.sw_port.fakes import ScriptedPracticeBuilder
        return ScriptedPracticeBuilder()
    raise ValueError(role)


def live_preconditions(ctx: Ctx, prereg: str | None, prereg_sha: str | None) -> None:
    """Every live command: pinned ledger, off-peak, committed PREREG naming the partition (or its parent)."""
    if ctx.fake:
        return
    G.require_pinned_ledger()
    G.require_off_peak()
    psha = ctx.part.get("parent_sha256") or ctx.part["sha256"]
    ctx.prereg = G.require_prereg(prereg, prereg_sha, partition_sha256=psha)


# ============================================================================================== snapshots
def tree_digest(root: Path) -> str:
    """Digest of a system directory: every file except the nested knowledge git store (its head and tree stand
    for it), sorted by path."""
    root = Path(root)
    files = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_dir() or rel.startswith(("knowledge/.git/", "map/.git/")) or "__pycache__" in rel:
            continue
        files.append((rel, sha256_file(p)))
    from swm2.knowledge import Repository
    repo = Repository.open(root / "knowledge")
    rec = {"files": files, "head": repo.head, "tree": repo.tree_id()}
    if (root / "map" / "repo.json").exists():
        mrepo = Repository.open(root / "map")
        rec["map"] = {"head": mrepo.head, "tree": mrepo.tree_id()}
    return sha256_obj(rec)


def map_record(sw: Any) -> dict[str, Any]:
    """The software map of a frozen build: head, content digest, services and size (``swm2.map``)."""
    ms = getattr(sw, "map_store", None)
    if ms is None:
        return {"head": None}
    pl = ms.payloads()
    return {"head": ms.head, "content_digest": ms.repo.content_digest(), "services": sorted(pl),
            "routes": sum(len((v or {}).get("routes") or {}) for v in pl.values()),
            "l3": bool(sw.config.map_l3), "map_tokens": int(sw.config.map_tokens)}


def build_dir(ctx: Ctx, name: str) -> Path:
    return ctx.out / "builds" / name


def freeze(ctx: Ctx, build: Build, sw: NeoSystem, refs: list[str], log: list[dict[str, Any]]) -> dict[str, Any]:
    from collections import Counter
    view = sw.repo.view_at(sw.repo.head)
    kinds = Counter(view.peek(i).kind for i in view.ids())
    status = sw.skills.status() if hasattr(sw.skills, "status") else {"component": "null"}
    ev = sw.skills.evidence_report() if hasattr(sw.skills, "evidence_report") else {}
    usage = sw.usage.as_dict()
    man = {"format": "neo_ab.snapshot/1", "build": build.as_dict(), "budget": BUDGETS[build.budget],
           "partition_sha256": ctx.part["sha256"], "learn_refs": refs, "tasks_done": int(sw.state["stream"]
                                                                                       .get("learn", 0)),
           "complete": int(sw.state["stream"].get("learn", 0)) == len(refs),
           "knowledge": {"head": sw.repo.head, "tree": sw.repo.tree_id(), "content_digest": sw.repo.content_digest(),
                         "kinds": dict(kinds)},
           "skills": {"digest": sw.skills.digest() if hasattr(sw.skills, "digest") else None, "status": status,
                      "counted_as_learned": ev.get("counted")},
           "map": map_record(sw),
           "extras": sw.extras_digest(), "extras_state": sw.state.get("extras") or {},
           "config": dataclasses.asdict(sw.config), "usage": usage,
           "learning_cost_usd": round(sum(v.get("cost_usd", 0.0) for k, v in usage.items()
                                          if k != "learner_total"), 6),
           "llm": ctx.llm, "practice": [x.get("practice") for x in log if x.get("practice")][-1:]}
    sw.close()
    man["snapshot_sha256"] = tree_digest(sw.root)
    man["frozen_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    atomic_write(build_dir(ctx, build.name) / "snapshot.json", json.dumps(man, indent=1, default=str))
    return man


# ============================================================================================== learn
def run_learn(ctx: Ctx, build: Build) -> dict[str, Any]:
    """The online stream over ``learn`` with the builder as the L1/L2/L3 learner (and skills synthesizer), the
    per-task learning budget, the practice slot (Team SW's loop in ``*_practice`` builds, else the stub), a final
    consolidation, then the frozen snapshot."""
    bdir = build_dir(ctx, build.name)
    root = bdir / "system"
    refs = list(ctx.part["learn"])
    b = BUDGETS[build.budget]
    run_id = ctx.run_id("learn", build.name)
    st: dict[str, Any] = {"tripped": None, "calls": 0}
    from neo_ab.guards import TaskTokenBudget
    ex = ctx.llm_for(build.stream_executor, "executor", run_id, st)
    shared = TaskTokenBudget(ctx.llm_for(build.builder, "learner", run_id, st), b["builder_tokens"])
    l1 = shared if not ctx.fake else _SharedBudget(ctx.llm_for(build.builder, "l1", run_id, st), shared)
    extras: dict[str, Any] = {}
    if build.kind == "notes":
        extras["notes"] = NotesComponent(ctx.llm_for(build.builder, "notes", run_id, st))
    dev = ctx.dev()
    kw = dict(extras=extras, executor_llm=ex, learner_llm=shared if build.kind == "swm" else None,
              l1_llm=l1 if build.kind == "swm" else None, is_read=ctx.is_read())
    if (root / "ckpt" / "state.json").exists():
        sw = NeoSystem.load(root, **kw)
    else:
        sw = NeoSystem(root, learn_config(build, map_l3=ctx.map_l3, live=not ctx.fake),
                       skills="auto" if build.kind == "swm" else None, **kw)
    if build.kind == "swm":
        writer = shared if not ctx.fake else ctx.llm_for(build.builder, "skills", run_id, st)
        sw.skills.bind(sw, llm=writer, dev=dev, run_id=f"{run_id}_skills")
    practice: Any = PracticeStub()
    if b["practice_episodes"] and build.kind == "swm":
        from neo_ab.protocol_outcome import StreamOutcomeBit
        practice = SWPractice(sw, dev=dev, part=ctx.part, budget=b, executor=ex,
                              builder=ctx.llm_for(build.builder, "practice", run_id, st), root=bdir / "practice",
                              dev_guard=practice_guard(ctx.env, dev, ctx.part),
                              outcome=StreamOutcomeBit(dev, refs) if b["practice_reattempts"] else None,
                              cap_usd=ctx.cap if not ctx.fake else 1e9)
    log_p = bdir / "learn_log.jsonl"
    start = int(sw.state["stream"].get("learn", 0))
    for pos in range(start, len(refs)):
        shared.reset()
        t0 = time.time()
        rec = sw.run_stream(dev, refs[: pos + 1], stream="learn")
        prac = practice.run(sw, after_ref=refs[pos], pool=list(ctx.part["practice_pool"]),
                            episodes=b["practice_episodes"]) if b["practice_episodes"] else None
        if prac is not None:
            sw.save(note=f"NEO: practice after {refs[pos]}")  # the loop's library updates join the checkpoint
        r = rec[-1] if rec else {}
        row = {"pos": pos, "ref": refs[pos], "episode": r.get("episode"), "success": (r.get("feedback") or {})
               .get("success"), "score": (r.get("feedback") or {}).get("score"), "usage": r.get("usage_delta"),
               "builder_tokens": shared.used, "builder_refused": shared.refused, "practice": prac,
               "tripped": st.get("tripped"), "seconds": round(time.time() - t0, 1)}
        append_jsonl(log_p, row)
        if st.get("tripped"):
            break
    done = int(sw.state["stream"].get("learn", 0)) == len(refs)
    if done and int(sw.state.get("since_l3", 0)) > 0 and build.kind == "swm" and not st.get("tripped"):
        sw.consolidate()  # consolidation at the end of the stream
        sw.save(note="NEO: final consolidation")
    if isinstance(practice, SWPractice):
        atomic_write(bdir / "practice" / "report.json", json.dumps(practice.report(), indent=1, default=str))
    sw.export_repo_history(bdir)
    man = freeze(ctx, build, sw, refs, read_jsonl(log_p))
    man.update(run_id=run_id, stopped_by_guard=st.get("tripped"), paid_calls=st.get("calls"))
    atomic_write(bdir / "snapshot.json", json.dumps(man, indent=1, default=str))
    return man


class _SharedBudget:
    """A second builder model (the fake L1) counted against the same per-task token budget."""

    def __init__(self, llm: Any, budget: Any) -> None:
        self.llm, self.budget = llm, budget

    def chat(self, messages: Any, **kw: Any) -> Any:
        from swm.llm import BudgetExceeded
        if self.budget.max_tokens and self.budget.used >= self.budget.max_tokens:
            self.budget.refused += 1
            raise BudgetExceeded("builder token budget per task used")
        res = self.llm.chat(messages, **kw)
        u = res.usage
        self.budget.used += int(u.prompt_tokens or 0) + int(u.completion_tokens or 0)
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self.llm, name)


# ============================================================================================== test units
def variant_id(build: str, label: str) -> str:
    return f"{build}:{label}"


def parse_test_spec(spec: str) -> dict[str, Any]:
    """``[<executor>@]<build>:<preset|components>``; ``none`` or ``<executor>@none`` is the baseline arm."""
    ex = "ds-flash"
    if "@" in spec:
        ex, spec = spec.split("@", 1)
    if spec == "none":
        return {"id": "none", "build": None, "label": "none", "comps": (), "executor": ex}
    build, label, comps = parse_variant(spec)
    return {"id": variant_id(build, label), "build": build, "label": label, "comps": comps, "executor": ex}


def none_prec(ctx: Ctx) -> dict[str, Any]:
    cfg = plain_config()
    env, obs = ctx.env_record()
    return protocol_record(dataclasses.asdict(cfg), ctx.protocol(cfg), env=env, obs_limit=obs, skills=False)


def baseline_cache(ctx: Ctx, executor: str, mode: str | None = None) -> BaselineCache:
    """The cache of no-memory rows for this protocol and executor; fake and live rows never share a cache."""
    mode = mode or ctx.llm
    return BaselineCache(ctx.baseline_root or (ctx.out / "baseline_cache"), none_prec(ctx), executor_id(executor),
                         mode, allow_code_diff=ctx.allow_code_diff)


def hide_skill_entries(sw: NeoSystem) -> int:
    """Skills OFF in a test copy: skill entries are retired in the throwaway copy so the knowledge briefing and pull
    channel do not serve them (CATALOG_KINDS includes "skill"). The snapshot is not touched."""
    from swm2.core.fixtures import fixture_transaction
    view = sw.repo.view
    ids = [i for i in view.ids(kinds=("skill",)) if view.peek(i).status != "retired"]
    if not ids:
        return 0
    with fixture_transaction(sw.repo, "NEO test variant: skills off (skill entries retired in this copy)",
                             author="fixture:NEO-variant") as tx:
        for i in ids:
            e = tx.get(i)
            e.status = "retired"
            tx.put(e)
    return len(ids)


def run_unit(ctx: Ctx, u: dict[str, Any], dev: Any, work: Path, state: dict[str, Any], run_id: str
             ) -> dict[str, Any]:
    """One frozen test episode on a fresh copy of the variant's snapshot (or an empty system for ``none``)."""
    root = work / f"{u['id'].replace(':', '__').replace('+', 'p').replace(',', '_')}__{u['executor']}__r{u['rep']}__" \
                  f"{u['ref']}"
    shutil.rmtree(root, ignore_errors=True)
    ex = ctx.llm_for(u["executor"], "executor", run_id, state)
    t0 = time.time()
    meta: dict[str, Any] = {}
    if u["build"] is None:
        sw = NeoSystem(root, plain_config(), skills=None, executor_llm=ex, is_read=ctx.is_read())
    else:
        bdir = build_dir(ctx, u["build"])
        man = json.loads((bdir / "snapshot.json").read_text())
        r2.copy_system(bdir / "system", root)
        st = json.loads((root / "ckpt" / "state.json").read_text())
        from swm2.core import SWMConfig
        names = {f.name for f in dataclasses.fields(SWMConfig)}
        stored = SWMConfig(**{k: v for k, v in st["config"].items() if k in names})
        comps = u["comps"]
        extras: dict[str, Any] = {}
        if "notes" in comps:
            if man["build"]["kind"] != "notes":
                raise SystemExit(f"variant {u['id']}: notes need a notes build")
            extras["notes"] = NotesComponent(frozen=True)
        if "map" in comps and not (man.get("map") or {}).get("head"):
            raise SystemExit(f"variant {u['id']}: the snapshot of {u['build']} has no software map")
        if "skills" in comps and (man["skills"]["status"] or {}).get("component") != "swm2.skills":
            raise SystemExit(f"variant {u['id']}: the snapshot was built without the skills component")
        sw = NeoSystem.load(root, config=test_config(stored, comps), extras=extras, executor_llm=ex,
                            learner_llm=None, l1_llm=None, skills="auto" if "skills" in comps else None,
                            is_read=ctx.is_read())
        if sw.repo.head != man["knowledge"]["head"]:
            raise RuntimeError(f"copy of {u['build']} does not start at the snapshot head")
        if sw.l1 is not None or sw.l2 is not None:
            raise RuntimeError("learner must be frozen at test time")
        meta["head_start"] = sw.repo.head
        if "skills" in comps:
            sw.skills.bind(sw, llm=None, dev=dev, run_id=f"{run_id}_skills_use", allow_fake=ctx.fake)
        else:
            meta["skill_entries_hidden"] = hide_skill_entries(sw)
    try:
        rec = sw.step(dev, u["ref"], learn=False)
        tr = json.loads(Path(rec["trace_path"]).read_text())
        kn = tr.get("knowledge") or {}
        row = row_from_trace(tr, variant=u["id"], build=u["build"], label=u["label"], executor=u["executor"],
                             comps=list(u["comps"]), rep=u["rep"], run_id=run_id, llm=ctx.llm,
                             briefing_tokens=(kn.get("package") or {}).get("tokens"),
                             map_card_tokens=(tr.get("map") or {}).get("tokens"),
                             map_services=len((tr.get("map") or {}).get("services") or []),
                             knowledge_pulls=len(kn.get("pulls", []) or []), seconds=round(time.time() - t0, 1),
                             turns_exact=int((rec.get("summary") or {}).get("turns", 0)), **meta)
        row["turns"] = row.pop("turns_exact") or row["turns"]
        return row
    finally:
        sw.close()
        shutil.rmtree(root, ignore_errors=True)


def test_plan(specs: list[dict[str, Any]], refs: list[str], reps: int) -> list[dict[str, Any]]:
    """Repetition-major; within a repetition the task order and the variant order per task are seeded."""
    out = []
    for rep in range(reps):
        rng = random.Random(SEED + rep)
        order = list(refs)
        rng.shuffle(order)
        for ref in order:
            vs = list(specs)
            rng.shuffle(vs)
            for v in vs:
                out.append({**v, "rep": rep, "ref": ref})
    return out


def unit_key(u: dict[str, Any]) -> tuple[Any, ...]:
    return (u.get("variant", u.get("id")), u["executor"], int(u["rep"]), u["ref"])


MIN_TASK_SHARE = 0.95  # PREREG §7: an arm with fewer tasks than this share of test_dev is flagged "incomplete"
MAX_ERROR_SHARE = 0.10  # PREREG §11: a test command stops when more than 10% of its units error (after 10 units)


def run_units(ctx: Ctx, units: list[dict[str, Any]], *, sink: Any, kind: str, name: str) -> dict[str, Any]:
    """Run units in order. A unit whose episode errored (an API failure ends the episode with ``stopped="error"``;
    a guard trip mid-episode does the same) or raised is logged to ``errors.jsonl`` and is then missing: it is never
    written as a result row and never imputed. A guard trip stops the command; so does an error share above
    ``MAX_ERROR_SHARE`` once 10 units have been attempted."""
    from swm.llm import BudgetExceeded
    run_id = ctx.run_id(kind, name)
    st: dict[str, Any] = {"tripped": None, "calls": 0}
    dev = ctx.dev()
    work = ctx.out / "work"
    errs = ctx.out / "test" / "errors.jsonl"
    n_ok = n_err = 0
    stopped_for_errors = False
    for u in units:
        if st.get("tripped"):
            break
        try:
            row = run_unit(ctx, u, dev, work, st, run_id)
            if row.get("stopped") == "error" or st.get("tripped"):
                n_err += 1
                append_jsonl(errs, {**_brief(u), "run_id": run_id, "error": "episode ended in error"
                                    + (f" (guard: {st['tripped']})" if st.get("tripped") else ""), "row": row})
            else:
                sink(row)
                n_ok += 1
        except BudgetExceeded as e:
            append_jsonl(ctx.out / "test" / "aborted.jsonl", {**_brief(u), "error": str(e)[:300]})
            break
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001 -- recorded; the unit is then missing (never imputed)
            n_err += 1
            append_jsonl(errs, {**_brief(u), "run_id": run_id, "error": f"{type(e).__name__}: {str(e)[:300]}"})
        if n_ok + n_err >= 10 and n_err > MAX_ERROR_SHARE * (n_ok + n_err):
            stopped_for_errors = True
            break
    return {"run_id": run_id, "ok": n_ok, "errors": n_err, "stopped_by_guard": st.get("tripped"),
            "stopped_for_errors": stopped_for_errors, "paid_calls": st.get("calls")}


def _brief(u: dict[str, Any]) -> dict[str, Any]:
    return {k: u.get(k) for k in ("id", "executor", "rep", "ref")}


def run_baseline(ctx: Ctx, executor: str, reps: int, *, force: bool = False, reason: str = "") -> dict[str, Any]:
    cache = baseline_cache(ctx, executor)
    refs = list(ctx.part["test_dev"])
    todo = cache.plan(refs, reps=reps, force=force, reason=reason)
    have = cache.reps()
    units = []
    spec = parse_test_spec(f"{executor}@none")
    for ref in todo:
        k0 = have.get(ref, 0)
        for rep in range(k0, max(reps, k0 + 1) if force else reps):
            units.append({**spec, "rep": rep, "ref": ref})
    k, n = ctx.shard  # fixed by the task's position in test_dev and the repetition, whatever is already cached
    units = [u for u in units if (refs.index(u["ref"]) + u["rep"] * len(refs)) % n == k]

    def sink(row: dict[str, Any]) -> None:
        cache.add({**row, "source": "neo_ab", "protocol_hash": cache.phash, "executor": cache.executor})
    out = run_units(ctx, units, sink=sink, kind="base", name=executor)
    cache.log("run", **out, tasks=len(todo), forced=force, reason=reason or None)
    out["result"] = cache.result(ctx.part["sha256"], "test_dev", refs)
    return out


def run_test(ctx: Ctx, specs: list[str], reps: int) -> dict[str, Any]:
    parsed = [parse_test_spec(s) for s in specs]
    if any(p["build"] is None for p in parsed):
        raise SystemExit("the no-memory arm runs once through `baseline` (cached), not through `test`")
    for p in parsed:
        sj = build_dir(ctx, p["build"]) / "snapshot.json"
        if not sj.exists():
            raise SystemExit(f"no frozen snapshot for build {p['build']} (run `learn --build {p['build']}` first)")
        man = json.loads(sj.read_text())
        if man.get("partition_sha256") != ctx.part["sha256"]:
            raise SystemExit(f"refused: build {p['build']} was learned on partition "
                             f"{str(man.get('partition_sha256'))[:16]}, not this one ({ctx.part['sha256'][:16]})")
        if not man.get("complete") and not ctx.allow_incomplete.strip():
            raise SystemExit(f"refused: build {p['build']} stopped after {man.get('tasks_done')} learning tasks "
                             f"({man.get('stopped_by_guard')}); test it only with --allow-incomplete '<reason>'")
    units = test_plan(parsed, list(ctx.part["test_dev"]), reps)
    rows_p = ctx.out / "test" / "rows.jsonl"
    done = {unit_key(r) for r in read_jsonl(rows_p)}
    k, n = ctx.shard  # a unit's shard is fixed by its position in the full plan, whatever is already done
    mine = [u for i, u in enumerate(units) if i % n == k]
    todo = [u for u in mine if unit_key(u) not in done]
    digests0 = {p["build"]: tree_digest(build_dir(ctx, p["build"]) / "system") for p in parsed}
    out = run_units(ctx, todo, sink=lambda row: append_jsonl(rows_p, row), kind="test",
                    name="+".join(sorted({p["id"] for p in parsed})) if len(parsed) < 3 else f"{len(parsed)}variants")
    ro = {}
    for b, d0 in digests0.items():
        man = json.loads((build_dir(ctx, b) / "snapshot.json").read_text())
        d1 = tree_digest(build_dir(ctx, b) / "system")
        ro[b] = {"before": d0 == man["snapshot_sha256"], "after": d1 == man["snapshot_sha256"]}
    out.update(planned=len(units), shard=f"{k}/{n}", shard_units=len(mine), already_done=len(mine) - len(todo),
               allow_incomplete=ctx.allow_incomplete or None,
               plan_sha256=sha256_obj(
        [_brief(u) for u in units]), snapshot_read_only=ro)
    append_jsonl(ctx.out / "test" / "runs.jsonl", out)
    return out


# ============================================================================================== variance check
def variance_check(ctx: Ctx, bundle: Path, threshold: float = 0.30) -> dict[str, Any]:
    """PREREG §8 ($0): run-to-run variance of the no-memory arm from round 2's plain arm (3 repetitions per task,
    same protocol and executor). A task is discordant when its repetitions disagree on success; if the discordant
    share reaches ``threshold`` the baseline and the primary variant get a second repetition. Writes
    ``<out>/variance_check.json`` (counts only)."""
    by: dict[str, list[int]] = {}
    n_err = 0
    for p in sorted(Path(bundle).glob("probe_plain_r*/episodes/ep*.json")):
        tr = json.loads(p.read_text())
        if tr.get("stopped") == "error":
            n_err += 1
            continue
        by.setdefault(str(tr.get("ref")), []).append(int(bool((tr.get("feedback") or {}).get("success"))))
    multi = {k: v for k, v in by.items() if len(v) >= 2}
    disc = sum(1 for v in multi.values() if len(set(v)) > 1)
    share = disc / len(multi) if multi else None
    out = {"bundle": str(bundle), "tasks_with_2plus_reps": len(multi), "reps_per_task": sorted({len(v) for v in
                                                                                                multi.values()}),
           "discordant_tasks": disc, "discordant_share": None if share is None else round(share, 4),
           "episode_errors_skipped": n_err, "threshold": threshold,
           "decision_reps": (2 if share is not None and share >= threshold else 1),
           "decided_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "note": "no data: 1 repetition, record the deviation" if share is None else ""}
    atomic_write(ctx.out / "variance_check.json", json.dumps(out, indent=1))
    return out


def check_reps(ctx: Ctx, reps: int, *, primary_involved: bool = True) -> dict[str, Any] | None:
    """Live runs: the baseline and the primary variant run the repetitions of the recorded variance-check decision;
    every other variant runs 1 (PREREG §8; run the primary in its own ``test`` command)."""
    p = ctx.out / "variance_check.json"
    if not p.exists():
        return None
    vc = json.loads(p.read_text())
    want = int(vc["decision_reps"]) if primary_involved else 1
    if not ctx.fake and want != int(reps):
        raise SystemExit(f"refused: --reps {reps}, but the variance check ({p}) gives {want} for "
                         f"{'the baseline and the primary' if primary_involved else 'non-primary variants'}")
    return vc


# ============================================================================================== analysis
def by_task(rows: list[dict[str, Any]], key: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for r in rows:
        v = r.get(key)
        out.setdefault(r["ref"], []).append(float(v) if v is not None else float("nan"))
    return out


def paired_diff(a: list[dict[str, Any]], b: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Task-level paired difference of means (each arm's repetitions averaged within a task first; the arms may
    have different repetition counts), cluster bootstrap over tasks."""
    ma = {k: sum(v) / len(v) for k, v in by_task(a, key).items()}
    mb = {k: sum(v) / len(v) for k, v in by_task(b, key).items()}
    common = sorted(set(ma) & set(mb))
    d = {k: [ma[k] - mb[k]] for k in common}
    ci = acc.cluster_boot_ci(d)
    return {**ci, "reading": r2.reading(ci)}


def arm_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    n = len(rows)
    per: dict[str, int] = {}
    for r in rows:
        per[r["ref"]] = per.get(r["ref"], 0) + 1

    def m(k: str) -> float:
        return round(sum(float(r.get(k) or 0.0) for r in rows) / n, 6)
    return {"n": n, "tasks": len(per), "reps_per_task": sorted(set(per.values())),
            "success": m("success"), "score": m("score"), "cost_per_task": m("cost_usd"), "turns": m("turns"),
            "actions": m("actions"), "skill_calls": m("skill_calls"), "skill_actions": m("skill_actions"),
            "map_card_tokens": m("map_card_tokens"),
            "stopped": {s: sum(1 for r in rows if str(r.get("stopped")) == s)
                        for s in sorted({str(r.get("stopped")) for r in rows})}}


def factors(vid: str) -> dict[str, str] | None:
    """(builder, budget, preset, practice) of a variant id ``swm_<builder>_<budget>[_practice]:<preset>``."""
    b, _, label = vid.partition(":")
    parts = b.split("_")
    if parts[0] != "swm" or len(parts) not in (3, 4) or (len(parts) == 4 and parts[3] != "practice"):
        return None
    return {"builder": parts[1], "budget": parts[2], "preset": label,
            "practice": "on" if len(parts) == 4 else "off"}


def analyze(ctx: Ctx) -> dict[str, Any]:
    refs = set(ctx.part["test_dev"])
    rows = [r for r in read_jsonl(ctx.out / "test" / "rows.jsonl") if r["ref"] in refs]
    arms: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        arms.setdefault((r["variant"], r["executor"]), []).append(r)
    execs = sorted({e for _, e in arms} | {"ds-flash"})
    base = {}
    for e in execs:
        c = baseline_cache(ctx, e)
        brs = c.rows(sorted(refs))
        if brs:
            base[e] = {"rows": brs, "cache": c.dir.name, "result": c.result(ctx.part["sha256"], "test_dev",
                                                                            sorted(refs))}
    out: dict[str, Any] = {"partition_sha256": ctx.part["sha256"], "llm": ctx.llm, "env": ctx.env,
                           "label": "mechanics only, not evidence (fake LLMs, synthetic costs)" if ctx.fake
                           else "live dev replication", "baseline": {}, "variants": {}, "contrasts": {}}
    n_refs = len(refs)
    for e, b in base.items():
        st = arm_stats(b["rows"])
        out["baseline"][e] = {**st, "cache": b["cache"], "coverage": b["result"],
                              "incomplete": st.get("tasks", 0) < MIN_TASK_SHARE * n_refs}
    for (vid, e), rs in sorted(arms.items()):
        v = {**arm_stats(rs), "executor": e}
        v["incomplete"] = v.get("tasks", 0) < MIN_TASK_SHARE * n_refs or (
            e in base and out["baseline"][e]["incomplete"])
        if e in base:
            v["vs_none"] = {k: paired_diff(rs, base[e]["rows"], k) for k in ("success", "score", "cost_usd",
                                                                           "turns")}
        out["variants"][f"{e}@{vid}"] = v
    # contrasts: same executor, variants differing in exactly one factor (builder, budget or preset)
    keys = sorted(arms)
    for i, (va, ea) in enumerate(keys):
        for vb, eb in keys[i + 1:]:
            fa, fb = factors(va), factors(vb)
            if ea != eb or fa is None or fb is None:
                continue
            diff = [k for k in fa if fa[k] != fb[k]]
            if len(diff) == 1:
                inc = bool(out["variants"][f"{ea}@{va}"]["incomplete"] or out["variants"][f"{eb}@{vb}"]["incomplete"])
                out["contrasts"][f"{ea}@{va} - {eb}@{vb}"] = {"factor": diff[0], "incomplete": inc, **{
                    k: paired_diff(arms[(va, ea)], arms[(vb, eb)], k) for k in ("success", "cost_usd")}}
    # executor contrast (optional e): ds-pro with SWM vs ds-pro without
    learn_cost = {}
    for d in sorted((ctx.out / "builds").glob("*/snapshot.json")):
        m = json.loads(d.read_text())
        learn_cost[m["build"]["name"]] = {"learning_cost_usd": m.get("learning_cost_usd"),
                                          "tasks": m.get("tasks_done"), "complete": m.get("complete"),
                                          "skills_admitted": (m["skills"]["status"] or {}).get("admitted"),
                                          "kinds": m["knowledge"]["kinds"], "stopped_by_guard":
                                              m.get("stopped_by_guard")}
    out["builds"] = learn_cost
    out["primary"] = {"contrast": f"ds-flash@{ctx.primary} - none (success, paired by task)",
                      "result": (out["variants"].get(f"ds-flash@{ctx.primary}") or {}).get("vs_none", {})
                      .get("success")}
    return out


def fmt_ci(d: dict[str, Any] | None, pct: bool = False) -> str:
    if not d or d.get("ci95") is None:
        return "-"
    m, lo, hi = d["ci95"]
    if m != m:
        return "no pairs"
    f = (lambda x: f"{x * 100:+.1f}") if pct else (lambda x: f"{x:+.4f}")
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


def report_md(a: dict[str, Any]) -> str:
    L = [f"# NEO AB dev replication: {a['label']}", "",
         f"partition `{a['partition_sha256'][:16]}`, env {a['env']}, llm {a['llm']}", "",
         f"Primary: {a['primary']['contrast']}: {fmt_ci(a['primary']['result'], True)} pp "
         f"({(a['primary']['result'] or {}).get('reading', 'no result')})", "",
         "| arm | executor | tasks | rows | success | score | $/task | turns | skill calls/task | map card tok | "
         "d success vs none (pp, CI95) | reading | d $/task vs none (CI95) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e, b in a["baseline"].items():
        L.append(f"| none (cached) | {e} | {b.get('tasks', 0)} | {b.get('n', 0)} | {b.get('success', 0):.3f} | "
                 f"{b.get('score', 0):.3f} | {b.get('cost_per_task', 0):.4f} | {b.get('turns', 0):.1f} | "
                 f"{b.get('skill_calls', 0):.2f} | {b.get('map_card_tokens', 0):.0f} | - | - | - |")
    for k, v in a["variants"].items():
        vs = v.get("vs_none") or {}
        name = k.split("@", 1)[1] + (" (incomplete)" if v.get("incomplete") else "")
        L.append(f"| {name} | {v['executor']} | {v.get('tasks', 0)} | {v.get('n', 0)} | "
                 f"{v.get('success', 0):.3f} | {v.get('score', 0):.3f} | {v.get('cost_per_task', 0):.4f} | "
                 f"{v.get('turns', 0):.1f} | {v.get('skill_calls', 0):.2f} | {v.get('map_card_tokens', 0):.0f} | "
                 f"{fmt_ci(vs.get('success'), True)} | "
                 f"{(vs.get('success') or {}).get('reading', '-')} | {fmt_ci(vs.get('cost_usd'))} |")
    if a["contrasts"]:
        L += ["", "| contrast | factor | d success (pp, CI95) | reading | d $/task (CI95) |", "|---|---|---|---|---|"]
        for k, c in a["contrasts"].items():
            name = k + (" (incomplete)" if c.get("incomplete") else "")
            L.append(f"| {name} | {c['factor']} | {fmt_ci(c['success'], True)} | {c['success'].get('reading')} | "
                     f"{fmt_ci(c['cost_usd'])} |")
    if a.get("builds"):
        L += ["", "| build | learning tasks | complete | learning $ | skills admitted | entries by kind |",
              "|---|---|---|---|---|---|"]
        for k, b in a["builds"].items():
            L.append(f"| {k} | {b['tasks']} | {b['complete']} | {b['learning_cost_usd']} | {b['skills_admitted']} | "
                     f"{json.dumps(b['kinds'], sort_keys=True)} |")
    return "\n".join(L) + "\n"


def run_report(ctx: Ctx) -> dict[str, Any]:
    a = analyze(ctx)
    atomic_write(ctx.out / "summary.json", json.dumps(a, indent=1, default=str))
    atomic_write(ctx.out / "report.md", report_md(a))
    return a


# ============================================================================================== plan
def default_plan(part: dict[str, Any]) -> dict[str, Any]:
    p = {"partition_sha256": part["sha256"], "protocol": "AB_PROTOCOL (50 turns, parallel calls = 1 turn, no action "
                                                        "cap, last turn not executed, [budget] line)",
         "baseline": {"arm": "none", "executor": "ds-flash", "reps": 1, "task_set": "test_dev",
                      "reuse": "round-2 plain episodes on the overlap (import-round2)"},
         "builds": list(DEFAULT_BUILDS), "optional_builds": list(OPTIONAL_BUILDS),
         "variants": list(DEFAULT_VARIANTS), "optional_variants": list(OPTIONAL_VARIANTS),
         "reps_variants": 1, "primary": f"{PRIMARY[0]} - none, success, paired by task"}
    p["sha256"] = sha256_obj(p)
    return p


# ============================================================================================== dry run
def dryrun(ctx: Ctx, n_learn: int, n_test: int, *, reps: int = 1, optional: bool = True) -> dict[str, Any]:
    """Every phase with fakes ($0): builds, the cached baseline (and its refusal), test variants, the report."""
    if not ctx.fake:
        raise SystemExit("dryrun is fake only")
    builds = list(DEFAULT_BUILDS) + (list(OPTIONAL_BUILDS) if optional else [])
    for b in builds:
        run_learn(ctx, make_build(b))
    base = {"ds-flash": run_baseline(ctx, "ds-flash", 1)}
    try:
        run_baseline(ctx, "ds-flash", 1)
        refused = False
    except SystemExit as e:
        refused = "refused" in str(e)
    variants = list(DEFAULT_VARIANTS) + (list(OPTIONAL_VARIANTS) if optional else [])
    if optional:
        base["ds-pro"] = run_baseline(ctx, "ds-pro", 1)
    flash = [v for v in variants if "@" not in v]
    pro = [v.split("@", 1)[1] for v in variants if v.startswith("ds-pro@")]
    t = run_test(ctx, flash, reps)
    tp = run_test(ctx, [f"ds-pro@{v}" for v in pro], reps) if pro else None
    a = run_report(ctx)
    return {"baseline": base, "baseline_rerun_refused": refused, "test": t, "test_pro": tp,
            "report": str(ctx.out / "report.md"), "analysis": a}


def toy_partition(n_learn: int, n_test: int) -> dict[str, Any]:
    n = n_learn + n_test + max(2, n_learn)
    names = toy_dev(n).task_refs()
    p = P.build(names, {}, seed=SEED, n_learn=n_learn, n_test=n_test, domain=lambda r: "toy")
    return P.finish(p, {}, domain=lambda r: "toy")


# ============================================================================================== CLI
def parse_shard(s: str) -> tuple[int, int]:
    k, _, n = (s or "0/1").partition("/")
    k_, n_ = int(k), int(n or 1)
    if n_ < 1 or not 0 <= k_ < n_:
        raise SystemExit(f"bad --shard {s!r} (K/N with 0 <= K < N)")
    return k_, n_


def make_ctx(a: argparse.Namespace) -> Ctx:
    if a.env == "toy":
        part = toy_partition(a.n_learn or 4, a.n_test or 4)
    else:
        part = P.load(Path(a.partition))
        if a.pilot:
            full = part
            part = P.pilot(part, a.n_learn or 10, a.n_test or 10)
            if a.pilot_pool:  # a practice pilot: the full partition's practice pool (P.pilot empties it)
                part = {**part, "practice_pool": list(full["practice_pool"]),
                        "method": part["method"] + " | practice pool of the full partition"}
                part["sha256"] = P.content_hash(part)
        elif a.n_learn or a.n_test:
            part = P.tiny(part, a.n_learn or len(part["learn"]), a.n_test or len(part["test_dev"]))
    date = a.date or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    if a.llm == "live" and not a.out and not (TRACK / "results").is_dir():
        raise SystemExit("refused: --out is required when running from a frozen snapshot (it has no results/)")
    out = Path(a.out or (DEFAULT_OUT if a.llm == "live" else DRY_OUT))
    return Ctx(env=a.env, llm=a.llm, out=out, part=part, date=date, cap=a.cap, total_cap=a.total_cap,
               builder_thinking=a.builder_thinking == "on", map_l3=a.map_l3, shard=parse_shard(a.shard),
               primary=a.primary or PRIMARY[0], allow_code_diff=a.allow_code_diff, allow_incomplete=a.allow_incomplete,
               baseline_root=Path(a.baseline_root) if a.baseline_root else None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("cmd", choices=["plan", "learn", "baseline", "import-round2", "variance-check", "test", "report",
                                    "dryrun", "heldout"])
    ap.add_argument("--env", default="ab", choices=["ab", "toy"])
    ap.add_argument("--llm", default="fake", choices=["fake", "live"])
    ap.add_argument("--out", default="", help=f"default: {DEFAULT_OUT} (live) or {DRY_OUT} (fake)")
    ap.add_argument("--partition", default=str(PARTITION))
    ap.add_argument("--n-learn", type=int, default=0, help="dry runs / pilot: first N learn tasks")
    ap.add_argument("--n-test", type=int, default=0, help="dry runs / pilot: N test_dev tasks over domains")
    ap.add_argument("--pilot", action="store_true", help="pilot partition: first --n-learn (10) learn tasks, "
                    "--n-test (10) test tasks from the round-2 overlap (baseline imported from round 2)")
    ap.add_argument("--pilot-pool", action="store_true", help="with --pilot: keep the full partition's practice "
                    "pool (for a *_practice build)")
    ap.add_argument("--build", action="append", default=[])
    ap.add_argument("--stream-executor", default="builder", help="learning-stream executor: builder or a model")
    ap.add_argument("--variant", action="append", default=[])
    ap.add_argument("--executor", default="ds-flash")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--force-baseline", action="store_true")
    ap.add_argument("--reason", default="")
    ap.add_argument("--bundle", default="")
    ap.add_argument("--snapshot", default="")
    ap.add_argument("--allow-code-diff", default="", help="reason to import or reuse baseline rows despite "
                    "executor-path code differences (logged)")
    ap.add_argument("--cap", type=float, default=0.05, help="USD cap of this command's run id (live)")
    ap.add_argument("--total-cap", type=float, default=25.0, help="USD cap over all p2neo_live_* run ids")
    ap.add_argument("--builder-thinking", default="off", choices=["off", "on"])
    ap.add_argument("--map-l3", action="store_true", help="learn: also write the map's L3 summaries (builder LLM)")
    ap.add_argument("--shard", default="0/1", help="K/N: run every N-th pending unit from K (test, baseline); "
                    "start N processes for parallel runs")
    ap.add_argument("--threshold", type=float, default=0.30, help="variance-check: discordant-task share for 2 reps")
    ap.add_argument("--allow-incomplete", default="", help="reason to test a build stopped early (recorded)")
    ap.add_argument("--baseline-root", default="", help="baseline cache directory (default <out>/baseline_cache); "
                    "the pilot and the main run share one")
    ap.add_argument("--primary", default="", help=f"primary variant for the report (default {PRIMARY[0]})")
    ap.add_argument("--prereg", default="")
    ap.add_argument("--prereg-sha256", default="")
    ap.add_argument("--date", default="")
    ap.add_argument("--no-optional", action="store_true", help="dryrun: default plan only")
    a = ap.parse_args(argv)
    if a.cmd == "heldout":
        part = P.load(Path(a.partition))
        G.heldout_guard(a.prereg or None, a.prereg_sha256 or None, part["sha256"])
        return 2  # unreachable: the guard always stops
    ctx = make_ctx(a)
    if a.cmd == "plan":
        print(json.dumps(default_plan(ctx.part), indent=1))
        return 0
    if a.cmd in ("learn", "baseline", "test"):
        live_preconditions(ctx, a.prereg or None, a.prereg_sha256 or None)
    if a.cmd in ("baseline", "test") and not ctx.fake:
        specs = [s if "@" in s else f"{a.executor}@{s}" for s in (a.variant or list(DEFAULT_VARIANTS))]
        check_reps(ctx, a.reps, primary_involved=a.cmd == "baseline" or f"ds-flash@{ctx.primary}" in specs)
    try:
        if a.cmd == "learn":
            for b in a.build or list(DEFAULT_BUILDS):
                out = run_learn(ctx, make_build(b, stream_executor=a.stream_executor))
                print(json.dumps({k: out.get(k) for k in ("build", "tasks_done", "complete", "learning_cost_usd",
                                                         "snapshot_sha256", "stopped_by_guard")}, default=str))
        elif a.cmd == "baseline":
            print(json.dumps(run_baseline(ctx, a.executor, a.reps, force=a.force_baseline, reason=a.reason),
                             default=str))
        elif a.cmd == "import-round2":
            c = baseline_cache(ctx, "ds-flash", json.loads((Path(a.bundle) / "summary.json").read_text())["llm"])
            print(json.dumps(import_round2(c, Path(a.bundle), snapshot=Path(a.snapshot) if a.snapshot else None,
                                           allow_code_diff=a.allow_code_diff), default=str))
            print(json.dumps(c.result(ctx.part["sha256"], "test_dev", list(ctx.part["test_dev"]))))
        elif a.cmd == "variance-check":
            print(json.dumps(variance_check(ctx, Path(a.bundle), a.threshold), indent=1))
        elif a.cmd == "test":
            ex = [s if "@" in s else f"{a.executor}@{s}" for s in (a.variant or list(DEFAULT_VARIANTS))]
            print(json.dumps(run_test(ctx, ex, a.reps), default=str))
        elif a.cmd == "report":
            print(report_md(run_report(ctx)))
        elif a.cmd == "dryrun":
            r = dryrun(ctx, len(ctx.part["learn"]), len(ctx.part["test_dev"]), reps=a.reps,
                       optional=not a.no_optional)
            print(Path(r["report"]).read_text())
            print(json.dumps({"baseline_rerun_refused": r["baseline_rerun_refused"],
                              "snapshot_read_only": r["test"]["snapshot_read_only"]}))
    finally:
        from swm2.core import SWMv2
        SWMv2.close_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
