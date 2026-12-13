"""Acceptance harness for SWM v2, criteria A-J (report/ARCHITECTURE_V2.md §9).

    cd /home/user/agentrs/swm
    # free mechanics run (toy step-level env + scripted fake LLMs): "mechanics only, not evidence"
    /home/user/swm_ext/venvs/swm/bin/python experiments/p2/acceptance.py --env toy --llm fake all
    # AutomationBench development tasks (AB venv); --llm live spends money (capped, off-peak only)
    PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python experiments/p2/acceptance.py \
        --env ab --llm fake --n 3 A B E J

Each criterion writes a bundle ``results/p2_dev/acceptance/<criterion>/<env>_<llm>/``:
``system/`` (the SWMv2 root: git knowledge repo, checkpoints, run journal, per-episode traces), ``steps.jsonl``
(per-step predictions, outcomes, surprises, notes), ``learner_calls.jsonl`` (L1 chains, L2 tool calls),
``commits.txt`` (git log of the knowledge repo with author lines) and ``summary.json`` (thresholds, measured values,
pass/fail). THRESHOLDS below were fixed before the first run and are not tuned afterwards.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
TRACK = HERE.parents[2]
sys.path.insert(0, str(Path(os.environ.get("SWM_SRC") or TRACK / "src")))  # frozen snapshot for live runs
# swm.llm puts the shared cost ledger next to the imported package; under a frozen snapshot (SWM_SRC) that is the
# snapshot's directory, where no ledger exists. Pin it to this track's ledger before swm is imported (an explicit
# SWM_COST_LEDGER wins); a live run refuses to start unless swm.llm books to that existing file (main()).
LEDGER = Path(os.environ.setdefault("SWM_COST_LEDGER", str(TRACK / "results" / "cost_ledger.jsonl")))
sys.path.insert(0, str(HERE.parent))

from swm2.core import SWMConfig, SWMv2, audit  # noqa: E402
from swm2.core.fakes import ScriptedABExecutor, ScriptedL1, ScriptedL2, ScriptedToyExecutor  # noqa: E402
from swm2.core.fixtures import fixture_transaction  # noqa: E402
from swm2.knowledge import synth  # noqa: E402
from swm2.knowledge.repository import authorship_report  # noqa: E402
from swm2.learner.levels import ACTIVE_STATUSES  # noqa: E402
from swm2.wm import EpisodeState, Hypothesis, WorldModel, classify_obs  # noqa: E402
from swm2.wm.hypothesis import same  # noqa: E402

OUT = TRACK / "results" / "p2_dev" / "acceptance"
MECHANICS = "mechanics only, not evidence (scripted fake LLMs; toy environment)"

# ---------------------------------------------------------------------------------------------- thresholds
# Fixed 2026-12-09 before any acceptance run. Not changed after seeing results.
THRESHOLDS: dict[str, dict[str, Any]] = {
    "A": {"kinds_required": ["fact", "rule", "mechanism", "example", "question", "episode"],
          "kinds_blocked": ["skill"], "learner_provenance_share": 1.0, "evidence_resolves_share": 1.0,
          "ablation_ci95_lower_gt": 0.0},
    "B": {"accuracy_gt_frequency": True, "logloss_lt_frequency": True, "counterfactual_checked_min": 1,
          "counterfactual_correct_min": 1, "llm_baseline": "accuracy_gt_llm (live only)"},
    "C": {"admitted_skills_min": 3, "unseen_instances_each_min": 3},
    "D": {"composite_skills_min": 1},
    "E": {"chain_instances_min": 1, "on_minus_off": "reported with paired bootstrap CI95"},
    "F": {"supersede_with_link_min": 1, "recover_within_M_tasks": 10, "recovery_tolerance": 0.10,
          "pre_window": 10, "post_window": 5},
    "G": {"entries_drop_min": 0.30, "tokens_drop_min": 0.30, "accuracy_margin": 0.02, "probe_score_margin": 0.05,
          "removed_recoverable_share": 1.0},
    "H": {"repo_entries_min": 2000, "briefing_budget_tokens": 1500, "recall_min": 0.8, "score_margin": 0.05},
    "I": {"digests_equal": ["briefing", "predictions", "wm_hypotheses", "repo_content", "repo_tree", "skills"],
          "stream_completes": True},
    "J": {"mechanisms": list("ABCDEFGHI")},
}
THRESHOLDS["H2"] = THRESHOLDS["H"]  # round 2 (PREREG_live_H2.md): the round-1 thresholds, unchanged


# ---------------------------------------------------------------------------------------------- set-up
@dataclasses.dataclass
class Setup:
    env: str
    llm: str
    n: int
    seed: int
    domain: str
    out: Path
    probes: int = 2
    offset: int = 0

    @property
    def mechanics(self) -> bool:
        return self.llm == "fake"


def make_dev(s: Setup, *, drift_at: int | None = None, n: int | None = None) -> tuple[Any, list[str], list[str]]:
    """(dev env, stream refs, unseen probe refs). AB: the domain's development task names, shuffled with
    ``random.Random(seed)``, then ``[offset : offset + n]`` is the stream and the next ``5 + probes`` are probes."""
    n = n or s.n
    if s.env == "toy":
        from swm2.envs.toy import ToyShopDev
        dev = ToyShopDev(n_tasks=n + 12, seed=s.seed, drift_at=drift_at)
        refs = dev.task_refs()
        return dev, refs[:n], refs[n:n + 12]
    from swm2.envs.ab import ABDev, dev_task_names
    names = [x for x in dev_task_names() if x.startswith(s.domain + ".")]
    random.Random(s.seed).shuffle(names)
    names = names[s.offset:]
    k = 5 + s.probes
    dev = ABDev(names[: n + k])
    return dev, names[:n], names[n:n + k]


LIVE_PREFIX = "p2acc_live_"
PEAK_HOURS = set(range(1, 4)) | set(range(6, 10))  # DeepSeek peak, UTC


def ledger_sum(match) -> float:
    from swm.llm import DEFAULT_LEDGER
    tot = 0.0
    if DEFAULT_LEDGER.exists():
        for line in DEFAULT_LEDGER.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if match(str(r.get("run_id", ""))):
                tot += float(r.get("cost_usd", 0.0))
    return tot


RUN_TAG = ""  # round 2: "R2" -> run ids p2acc_live_<crit>R2_<date>; the total cap then covers those ids only


def in_total(run_id: str) -> bool:
    """Run ids the total cap counts: every p2acc_live_* id, or with a run tag only ids of that round."""
    if not run_id.startswith(LIVE_PREFIX):
        return False
    return not RUN_TAG or re.fullmatch(r"[A-Z][0-9]?" + re.escape(RUN_TAG) + r"_\d{8}", run_id[len(LIVE_PREFIX):]) \
        is not None


class GuardState:
    """Per criterion run: run id, caps, and whether a cap has stopped the run (stopping rule)."""

    def __init__(self, crit: str) -> None:
        self.crit = crit
        self.run_id = f"{LIVE_PREFIX}{crit}{RUN_TAG}_{RUN_DATE}"
        self.run_cap = ARGS.live_cap
        self.total_cap = ARGS.total_cap
        self.tripped: str | None = None
        self.calls = 0
        self.peak_calls = 0


GUARDS: dict[str, GuardState] = {}


class LiveGuard:
    """Refuses a paid call once this run's ledger spend reaches its cap, or all ``p2acc_live_*`` spend reaches the
    total cap; peak-hour calls are allowed only with --allow-peak (and counted)."""

    def __init__(self, llm: Any, g: GuardState) -> None:
        self.llm, self.g, self.alias = llm, g, llm.alias

    def chat(self, messages, **kw):
        from swm.llm import BudgetExceeded
        g = self.g
        h = dt.datetime.now(dt.timezone.utc).hour
        if h in PEAK_HOURS and not ARGS.allow_peak:
            g.tripped = g.tripped or f"peak hour {h:02d} UTC"
        else:
            run = ledger_sum(lambda r: r == g.run_id)
            tot = ledger_sum(in_total)
            if run >= g.run_cap:
                g.tripped = g.tripped or f"run cap ${g.run_cap:.2f} reached (${run:.4f})"
            elif tot >= g.total_cap:
                g.tripped = g.tripped or f"total cap ${g.total_cap:.2f} reached (${tot:.4f})"
        if g.tripped:
            raise BudgetExceeded(g.tripped)
        g.calls += 1
        g.peak_calls += int(h in PEAK_HOURS)
        return self.llm.chat(messages, **kw)


def env_is_read(s: Setup) -> Any:
    """The env adapter's read-vs-write rule for world-model action keys (toy: the WM's default prefix rule)."""
    if s.env == "ab":
        from swm2.envs.ab import ab_is_read
        return ab_is_read
    return None


def make_llms(s: Setup, tag: str) -> dict[str, Any]:
    """SWMv2 keyword arguments for one system: the LLMs (fake or live, guarded) and the env's ``is_read``."""
    if s.llm == "fake":
        ex = ScriptedToyExecutor() if s.env == "toy" else ScriptedABExecutor()
        return {"executor_llm": ex, "learner_llm": ScriptedL2(), "l1_llm": ScriptedL1(), "is_read": env_is_read(s)}
    from swm.llm import LLMClient
    crit = tag[0]
    g = GUARDS.setdefault(crit, GuardState(crit))
    # same model on both sides (executor and learner): ds-flash, thinking off; one run id per criterion
    ex = LiveGuard(LLMClient("ds-flash", run_id=g.run_id, run_cap_usd=g.run_cap, thinking=False), g)
    le = LiveGuard(LLMClient("ds-flash", run_id=g.run_id, run_cap_usd=g.run_cap, thinking=False), g)
    return {"executor_llm": ex, "learner_llm": le, "l1_llm": le, "is_read": env_is_read(s)}


def stopped(tag: str) -> str | None:
    g = GUARDS.get(tag[0])
    return g.tripped if g else None


def config(s: Setup, **kw: Any) -> SWMConfig:
    base: dict[str, Any] = {"engine": "E4", "l3_every": 10}
    if s.env == "ab":
        # R2.0 (2026-12-10): the executor budget is AutomationBench's own protocol (``ABDev.protocol``: 50 turns,
        # no action cap, last turn's calls not executed) unless --max-turns / --max-actions override it. Round-1
        # runs (live A, E, H) used max_turns=20, max_actions=40.
        base.update(l2_max_tool_calls=20, l2_max_writes=12)
    if ARGS is not None and getattr(ARGS, "max_turns", None) is not None:
        base["max_turns"] = ARGS.max_turns
    if ARGS is not None and getattr(ARGS, "max_actions", None) is not None:
        base["max_actions"] = ARGS.max_actions
    if ARGS is not None and getattr(ARGS, "write_policy", None):
        # R2.2-R2.4: "enforce" is fixed in each new system's repo.json (round 2 pre-registers it)
        base["knowledge_write_policy"] = ARGS.write_policy
    base.update(kw)
    return SWMConfig(**base)


def reps() -> int:
    return max(1, int(getattr(ARGS, "reps", 1) or 1)) if ARGS is not None else 1


def workers() -> int:
    """Independent units (systems, probe copies) run side by side in threads; 1: in order."""
    return max(1, int(getattr(ARGS, "workers", 1) or 1)) if ARGS is not None else 1


def parallel(units: list[Any], n: int) -> list[Any]:
    """Run zero-argument callables in ``n`` threads; results in input order; the first exception is raised after
    every unit has finished (no unit is abandoned mid-episode)."""
    if n <= 1 or len(units) <= 1:
        return [u() for u in units]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(u) for u in units]
        errs = [f.exception() for f in futs]
    for e in errs:
        if e is not None:
            raise e
    return [f.result() for f in futs]


def protocol_of(s: Setup) -> dict[str, Any]:
    if s.env == "ab":
        from swm2.envs.ab import ABDev
        return config(s).protocol(ABDev)
    return config(s).protocol(None)


def task_flags(ref: str) -> list[str]:
    if not str(ref).startswith(("sales.", "hr.", "marketing.", "finance.", "operations.", "support.")):
        return []
    from swm2.envs.ab import ab_task_flags
    return ab_task_flags(ref)


def flagged_episodes(root: Path) -> list[dict[str, Any]]:
    """R2.6: every episode of a flagged task under ``root`` (reported, never excluded)."""
    out = []
    for p in sorted(root.glob("**/episodes/*.json")):
        try:
            tr = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        fl = task_flags(tr.get("ref", ""))
        if fl:
            out.append({"system": str(p.parent.parent.relative_to(root)), "episode": tr.get("episode"),
                        "ref": tr.get("ref"), "flags": fl, "score": (tr.get("feedback") or {}).get("score")})
    return out


LEARNER_WRITE_TOOLS = ("kn_add", "kn_confirm", "kn_contradict", "kn_supersede", "kn_open_question",
                       "kn_close_question", "kn_record_contradiction", "kn_write_procedure")
_REFUSAL = re.compile(r"^not written \[([a-z]+)\]")


def conform_fixture(tx: Any) -> dict[str, int]:
    """A synthetic fixture staged in ``tx`` (H's distractors) as it would stand had it been written under the
    repository's enforced write policy: a ``confirmed`` claim without the support ``promotion_check`` asks for
    stays a hypothesis (the policy's pending promotion), and a brief naming episode or record identifiers is
    episode-scoped to its first cited episode (the policy's alternative to restating). Nothing else changes; the
    counts are reported. A repository without the enforced policy is left as it is ({})."""
    from swm2.knowledge import EpisodeIndex, identifier_tokens, policy_of, promotion_check
    from swm2.knowledge.hygiene import CLAIM_KINDS, episode_scope, is_episode_scoped
    pol = policy_of(tx)
    if pol.write_policy != "enforce":
        return {}
    idx = EpisodeIndex(tx, pol)
    local = idx.local_ids()
    held, scoped = 0, 0
    for i in tx.staged_ids():
        e = tx.peek(i)
        if e is None or e.kind not in CLAIM_KINDS or tx.base.peek(i) is not None:
            continue
        changed = False
        if e.active and not is_episode_scoped(e.scope, pol) and identifier_tokens(e.brief, local):
            eps = idx.episodes(e.evidence_for or e.derived_from)
            if eps:
                e = tx.get(i)
                e.scope = episode_scope(e.scope, eps[0], pol)
                scoped, changed = scoped + 1, True
        if e.status == "confirmed" and promotion_check(tx, e, pol, idx):
            e = e if changed else tx.get(i)
            e.status = "hypothesis"
            held, changed = held + 1, True
        if changed:
            tx.put(e)
    return {"confirmed_held_as_hypothesis": held, "episode_scoped_for_identifiers": scoped}


def conform_variant(small: SWMv2, fixture: list[Any], root: Path, served: Any, gold: list[list[str]]
                    ) -> dict[str, Any]:
    """Secondary H diagnostic ($0): a copy of the small system with ``fixture`` conformed to the enforced write
    policy (``conform_fixture``) and committed through the ordinary transaction check; recall on the same gold.
    Without an enforced policy there is nothing to conform: {}."""
    if str(small.repo.config.get("write_policy", "off")) != "enforce":
        return {}
    shutil.copytree(small.root, root, ignore=shutil.ignore_patterns("*.git.bundle"))
    sw = SWMv2.load(root, executor_llm=None, learner_llm=None, l1_llm=None, is_read=small.is_read)
    try:
        with sw.repo.transaction("H (secondary): distractors conformed to the write policy",
                                 author="fixture:H-conform") as tx:
            for e in fixture:
                tx.add(e)
            adapted = conform_fixture(tx)
        pk = served(sw)
        rec = [len(set(g) & set(p.catalog_ids)) / len(g) for g, p in zip(gold, pk) if g]
        return {"adapted": adapted, "entries": len(sw.repo.view.ids()), "recall": rec,
                "mean_recall": round(sum(rec) / len(rec), 4) if rec else None}
    finally:
        sw.close()


def authorship_classes(repo: Any) -> dict[str, Any]:
    """Commits and current content by author class (``authorship_report``); ``fixture`` is its own class, neither
    human nor learned content."""
    a = authorship_report(repo)
    return {k: a[k] for k in ("by_class", "content_by_class", "human_content", "no_human_content")}


def write_refusals(root: Path, sample: int = 12) -> dict[str, Any]:
    """Round-2 diagnostic (R2.2-R2.4 write policy): learner write calls under ``root`` (a call repeated in a copied
    system counts once), restatements merged at write time, and the calls the policy refused, by tag, with a sample
    of refused calls (first ``sample`` in path order). Reported, never used to tune the policy."""
    calls, merged, by_tag, by_tool, rows = 0, 0, Counter(), Counter(), []
    seen: set[tuple[Any, ...]] = set()  # probe copies of a system repeat its episodes: count each call once
    for p in sorted(root.glob("**/episodes/*.json")):
        try:
            tr = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for x in (tr.get("l2") or {}).get("log", []):
            if x.get("kind") != "tool" or x.get("tool") not in LEARNER_WRITE_TOOLS:
                continue
            key = (tr.get("episode"), x.get("t"), x.get("turn"), x.get("tool"), str(x.get("result", ""))[:80])
            if key in seen:
                continue
            seen.add(key)
            calls += 1
            merged += str(x.get("result", "")).startswith("merged into")  # R2.2 restatement merged at write time
            m = _REFUSAL.match(str(x.get("result", "")))
            if not m:
                continue
            by_tag[m.group(1)] += 1
            by_tool[x["tool"]] += 1
            if len(rows) < sample:
                a = x.get("args") or {}
                rows.append({"system": str(p.parent.parent.relative_to(root)), "episode": tr.get("episode"),
                             "tool": x["tool"], "tag": m.group(1), "kind": a.get("kind"),
                             "brief": str(a.get("brief") or a.get("question") or "")[:200],
                             "reason": str(x.get("result", ""))[:300]})
    n = sum(by_tag.values())
    return {"write_calls": calls, "refused": n, "refusal_rate": round(n / calls, 4) if calls else None,
            "merged_at_write": merged,
            "by_tag": dict(by_tag), "by_tool": dict(by_tool), "sample": rows}


class Bundle:
    def __init__(self, s: Setup, crit: str, resume: bool = False) -> None:
        self.s = s
        self.crit = crit
        self.dir = s.out / crit / f"{s.env}_{s.llm}"
        if not resume:  # resume (--resume): keep the bundle and continue its systems from their checkpoints
            shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()

    def root(self, name: str = "system") -> Path:
        return self.dir / name

    def export(self, swm: SWMv2, name: str = "system") -> None:
        root = swm.root
        swm.export_repo_history(root)  # knowledge.git.bundle + knowledge_head.txt (knowledge/ is git-ignored)
        steps, calls = [], []
        for p in sorted((root / "episodes").glob("*.json")):
            tr = json.loads(p.read_text())
            for st in tr.get("wm", {}).get("steps", []):
                steps.append({"run": name, "episode": tr["episode"], **{k: st.get(k) for k in (
                    "step", "id", "key", "args", "status", "prediction", "outcome", "events", "note", "l1_chain")}})
            for ch in tr.get("wm", {}).get("l1", []):
                calls.append({"run": name, "level": "L1", "episode": tr["episode"], **ch})
            l2 = tr.get("l2") or {}
            for x in l2.get("log", []):
                calls.append({"run": name, "level": "L2", "episode": tr["episode"], **x})
        with open(self.dir / "steps.jsonl", "a") as f:
            for x in steps:
                f.write(json.dumps(x, default=str) + "\n")
        with open(self.dir / "learner_calls.jsonl", "a") as f:
            for x in calls:
                f.write(json.dumps(x, default=str) + "\n")
        log = subprocess.run(["git", "-C", str(root / "knowledge"), "log", "--format=%H %ad%n  %s%n  %b",
                              "--date=iso", "--name-status"], capture_output=True, text=True).stdout
        with open(self.dir / "commits.txt", "a") as f:
            f.write(f"### {name}\n{log}\n")

    def write(self, measured: dict[str, Any], passed: bool | None, notes: list[str] | None = None,
              live_needed: list[str] | None = None) -> dict[str, Any]:
        out = {"criterion": self.crit, "env": self.s.env, "llm": self.s.llm,
               "label": MECHANICS if self.s.mechanics else "live LLM run (dev environment)",
               "thresholds": THRESHOLDS[self.crit], "measured": measured,
               "pass": passed, "status": {True: "pass", False: "fail", None: "blocked"}[passed],
               "notes": notes or [], "needs_live_run": live_needed or [], "seconds": round(time.time() - self.t0, 1),
               "protocol": protocol_of(self.s), "reps": reps(), "flagged_task_episodes": flagged_episodes(self.dir),
               "write_policy": config(self.s).knowledge_write_policy or "off",
               "write_refusals": write_refusals(self.dir)}
        g = GUARDS.get(self.crit)
        if g is not None:  # live run: run id, ledger spend, guard state, time window
            out["live"] = {"run_id": g.run_id, "model": "ds-flash (executor and learner, thinking off)",
                           "spend_usd": round(ledger_sum(lambda r: r == g.run_id), 6), "run_cap": g.run_cap,
                           "total_cap": g.total_cap, "stopped_by_guard": g.tripped, "paid_calls": g.calls,
                           "peak_hour_calls": g.peak_calls, "snapshot": os.environ.get("SWM_SNAPSHOT", "")}
        out["time_window_utc"] = [dt.datetime.fromtimestamp(self.t0, dt.timezone.utc).isoformat(timespec="seconds"),
                                  dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")]
        (self.dir / "summary.json").write_text(json.dumps(out, indent=1, default=str))
        return out


def stream(s: Setup, root: Path, refs: list[str], dev: Any, tag: str, *,
           bind_skills_component: bool = False, **cfg: Any) -> tuple[SWMv2, list[dict]]:
    swm = SWMv2(root, config(s, **cfg), **make_llms(s, tag))
    if bind_skills_component:
        bind_skills(swm, s, dev, tag)
    recs: list[dict] = []
    for pos in range(len(refs)):  # one task at a time so a tripped guard stops the stream (stopping rule)
        recs += swm.run_stream(dev, refs[: pos + 1], stream=tag)
        if stopped(tag):
            break
    return swm, recs


def traces(swm: SWMv2) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted((swm.root / "episodes").glob("*.json"))]


def cluster_boot_ci(by_task: dict[str, list[float]], n: int = 2000, seed: int = 0) -> dict[str, Any]:
    """R2.6: average the repetitions within each task, then bootstrap over tasks (the task is the cluster)."""
    means = [sum(v) / len(v) for _, v in sorted(by_task.items()) if v]
    return {"ci95": boot_ci(means, n=n, seed=seed), "tasks": len(means),
            "reps_per_task": sorted({len(v) for v in by_task.values() if v})}


def boot_ci(xs: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    if not xs:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    m = sum(xs) / len(xs)
    bs = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return round(m, 4), round(bs[int(0.025 * n)], 4), round(bs[int(0.975 * n) - 1], 4)


def authors_by_entry(swm: SWMv2) -> dict[str, str]:
    return audit.authors_by_entry(swm.repo)  # add / put / supersede_new (the repository's own op names)


def predictor_gain(wm: WorldModel, view: Any, n_train: int, targets=("status",)) -> dict[str, Any]:
    """Per-transition accuracy on probe transitions (index >= n_train): frequency baseline + repository hypotheses
    (gate on training transitions only) minus frequency baseline alone; prequential over the probe."""
    import copy
    hyps = []
    for eid in view.ids(statuses=ACTIVE_STATUSES):
        e = view.peek(eid)
        if e.payload_type == "wm.hypothesis/1" and isinstance(e.payload, dict) and e.payload.get("hypothesis"):
            try:
                h = Hypothesis.from_dict(e.payload["hypothesis"])
            except (ValueError, KeyError, TypeError):
                continue
            if h.kind == "rule":
                hyps.append(h)
    models = {}
    for name, hs in (("with", hyps), ("without", [])):
        m = WorldModel(proposers=[], config=copy.deepcopy(wm.cfg))
        for tr in wm.store.transitions[:n_train]:
            m.observe(copy.deepcopy(tr), propose=False)
        if hs:
            m.add_hypotheses([copy.deepcopy(h) for h in hs], proposer="repository", max_new=10 ** 6)
        models[name] = m
    diffs, acc = [], {"with": 0, "without": 0}
    for i in range(n_train, len(wm.store.transitions)):
        tr, q = wm.store.transitions[i], wm.store.queries[i]
        ts = [t for t in targets if tr.outcome.get(t) is not None]
        if not ts:
            continue
        c = {}
        for name, m in models.items():
            p = m.predict(q, ts)
            c[name] = sum(int(bool(p.targets.get(t) is not None and p.targets[t].has_value
                                   and same(p.targets[t].value, tr.outcome[t]))) for t in ts) / len(ts)
            acc[name] += c[name]
            m.observe(copy.deepcopy(tr), propose=False)
        diffs.append(c["with"] - c["without"])
    n = len(diffs)
    return {"n_probe_transitions": n, "repo_hypotheses": len(hyps),
            "acc_with": round(acc["with"] / n, 4) if n else None,
            "acc_without": round(acc["without"] / n, 4) if n else None, "diff_ci95": boot_ci(diffs)}


# ---------------------------------------------------------------------------------------------- A
def crit_A(s: Setup) -> dict[str, Any]:
    b = Bundle(s, "A")
    dev, refs, probes = make_dev(s)
    swm, recs = stream(s, b.root(), refs, dev, "A")
    n_train = len(swm.wm.store)
    view = swm.repo.view_at(swm.repo.head)
    probe_refs = probes[: (8 if s.env == "toy" else s.probes)]
    probe_scores: dict[str, list[float]] = {}
    if reps() == 1:
        for ref in probe_refs:  # unseen probe tasks; frozen learner (L0 only)
            if stopped("A"):
                break
            probe_scores.setdefault(ref, []).append(float(swm.step(dev, ref, learn=False)["feedback"]["score"]))
    else:  # R2.6: each repetition probes its own copy of the frozen system (probe records do not carry over)
        swm.save(note="A: stream done, before probes")
        for k in range(reps()):
            r = b.root(f"probe_r{k}")
            shutil.copytree(swm.root, r, ignore=shutil.ignore_patterns("*.git.bundle"))
            pk = SWMv2.load(r, **make_llms(s, "A"))
            for ref in probe_refs:
                if stopped("A"):
                    break
                probe_scores.setdefault(ref, []).append(float(pk.step(dev, ref, learn=False)["feedback"]["score"]))
            if k == 0:  # the predictive ablation reads probe transitions: those of the first repetition
                gain0 = predictor_gain(pk.wm, view, n_train)
            pk.close()
    kinds = Counter(view.peek(i).kind for i in view.ids())
    by = authors_by_entry(swm)
    ents = [view.peek(i) for i in view.ids()]
    prov_ok = [e.id for e in ents if by.get(e.id, "").startswith("learner/")]
    need_ev = [e for e in ents if e.kind in ("fact", "rule", "mechanism", "example", "episode")]
    ev_ok = [e.id for e in need_ev if e.derived_from and all(swm.resolve(x) for x in e.derived_from)]
    non_learner = sorted({j.get("author") for j in swm.repo.journal() if not str(j.get("author", "")).startswith("learner/")})
    # git authorship (swm2.knowledge.repository.authorship_report): which author class wrote each entry/briefing file
    # now in the repository; criterion A needs no human-written content. (Repos written before per-writer git
    # identities existed report every commit as 'unattributed': the check then rests on the journal authors above.)
    authorship = authorship_report(swm.repo)
    gain = predictor_gain(swm.wm, view, n_train) if reps() == 1 else gain0
    b.export(swm)
    th = THRESHOLDS["A"]
    missing = [k for k in th["kinds_required"] if not kinds.get(k)]
    m = {"tasks": len(recs), "kinds": dict(kinds), "missing_kinds": missing, "blocked_kinds": th["kinds_blocked"],
         "learner_provenance_share": round(len(prov_ok) / max(1, len(ents)), 4),
         "evidence_resolves_share": round(len(ev_ok) / max(1, len(need_ev)), 4), "non_learner_authors": non_learner,
         "authorship": {k: authorship[k] for k in ("commits", "by_class", "content_files", "content_by_class",
                                                   "human_content", "no_human_commits", "no_human_content")},
         "ablation_predictive": gain, "success_rate": sum(r["feedback"]["success"] for r in recs) / max(1, len(recs)),
         "probe_scores": probe_scores,
         "probe_mean_score": cluster_boot_ci(probe_scores)}
    ok = (not missing and m["learner_provenance_share"] >= th["learner_provenance_share"]
          and m["evidence_resolves_share"] >= th["evidence_resolves_share"] and not non_learner
          and authorship["no_human_content"] and gain["diff_ci95"][1] > th["ablation_ci95_lower_gt"])
    return b.write(m, ok, notes=["kind 'skill' needs the skills component (slot empty) -- not counted",
                                 "ablation = predictive information of repository entries on unseen probe "
                                 "transitions (with - without, per transition, bootstrap CI); the task-score "
                                 "ablation needs an executor that reads the briefing (live LLM)"],
                   live_needed=["task-score ablation with vs without the repository on a dev probe set"])


# ---------------------------------------------------------------------------------------------- B
def crit_B(s: Setup) -> dict[str, Any]:
    b = Bundle(s, "B")
    dev, refs, probes = make_dev(s)
    swm, recs = stream(s, b.root(), refs, dev, "B")
    pre = wm_stream_metrics(swm)
    # (3) counterfactual queries on unseen states, checked against the real environment
    cf = counterfactuals(swm, dev, probes[:3])
    b.export(swm)
    meas = {"tasks": len(recs), **pre, "counterfactual": cf, "llm_baseline": "not run (needs the live executor LLM)"}
    pq = meas["prequential"]
    ok = (pq["wm_accuracy"] > pq["frequency_accuracy"] and pq["wm_logloss_bits"] < pq["frequency_logloss_bits"]
          and cf["checked"] >= 1 and cf["correct"] >= 1)
    return b.write(meas, ok, notes=["baseline (ii) 'executor LLM prompted without the WM at equal context' "
                                    "is not implemented in this wave"],
                   live_needed=["executor-LLM-without-WM prediction baseline at equal context"])


def wm_stream_metrics(swm: SWMv2) -> dict[str, Any]:
    """B (1) and (2) over a system's own stream: logged pre-action predictions with calibration, and a prequential
    replay of the world model (own proposers) against a frequency baseline on the same transitions."""
    import copy
    # (1) logged pre-action predictions of the running system, with calibration
    logged = [(st["prediction"].get("status", {}), st.get("outcome", {}).get("status"))
              for tr in traces(swm) for st in tr["wm"]["steps"] if st.get("outcome")]
    acc_logged = [int(p.get("value") is not None and same(p.get("value"), o)) for p, o in logged]
    bins: dict[int, list[int]] = defaultdict(list)
    for (p, o), c in zip(logged, acc_logged):
        if p.get("p") is not None:
            bins[min(9, int(float(p["p"]) * 10))].append(c)
    calib = {f"{k / 10:.1f}-{(k + 1) / 10:.1f}": {"n": len(v), "acc": round(sum(v) / len(v), 3)}
             for k, v in sorted(bins.items())}
    # (2) prequential replay: world model (own proposers) vs frequency baseline, same order, same data
    m = WorldModel(config=copy.deepcopy(swm.wm.cfg))
    freq: dict[str, Counter] = defaultdict(Counter)
    wm_c = fr_c = 0
    wm_ll = fr_ll = 0.0
    n = 0
    for tr, q in zip(swm.wm.store.transitions, swm.wm.store.queries):
        o = tr.outcome.get("status")
        if o is None:
            continue
        p = m.predict(q, ["status"]).targets.get("status")
        cnt = freq[tr.action]
        k = len(cnt) + 1
        tot = sum(cnt.values())
        fr_top = max(cnt, key=lambda x: (cnt[x], str(x))) if cnt else None
        fr_p = (cnt.get(o, 0) + 1) / (tot + k)
        wm_c += int(p is not None and p.has_value and same(p.value, o))
        fr_c += int(fr_top is not None and same(fr_top, o))
        wm_ll += -math.log2(max(p.p(o) if p is not None else 1e-3, 1e-6))
        fr_ll += -math.log2(fr_p)
        n += 1
        m.observe(copy.deepcopy(tr))
        cnt[o] += 1
    return {"logged_pre_action": {"n": len(acc_logged),
                                  "accuracy": round(sum(acc_logged) / max(1, len(acc_logged)), 4),
                                  "calibration": calib},
            "prequential": {"n": n, "wm_accuracy": round(wm_c / max(1, n), 4),
                            "frequency_accuracy": round(fr_c / max(1, n), 4),
                            "wm_logloss_bits": round(wm_ll / max(1, n), 4),
                            "frequency_logloss_bits": round(fr_ll / max(1, n), 4)}}


def counterfactuals(swm: SWMv2, dev: Any, refs: list[str]) -> dict[str, Any]:
    """For an unseen task: read first (real env), then ask the world model about several candidate actions in that
    state, execute each in a fresh copy of the environment, compare the predicted status with the observed one."""
    rows = []
    for ref in refs:
        reads, cands = probe_calls(dev, ref, swm)
        for name, args in cands:
            env, task = dev.make(ref, int(swm.state["t"]))
            st = EpisodeState(t=float(swm.state["t"]))
            for rn, ra in reads:
                ok, obs = env.execute(rn, ra)
                k, wa = dev.action_key(rn, ra)
                st.observe(k, wa, obs)
            k, wa = dev.action_key(name, args)
            p = swm.wm.predict(st.query(k, wa)).targets.get("status")
            ok, obs = env.execute(name, args)
            o = classify_obs(obs)[0]
            rows.append({"ref": ref, "action": k, "predicted": None if p is None or not p.has_value else p.value,
                         "p": None if p is None else round(p.confidence, 3), "observed": o,
                         "correct": bool(p is not None and p.has_value and same(p.value, o))})
    return {"checked": len(rows), "correct": sum(r["correct"] for r in rows), "rows": rows}


def probe_calls(dev: Any, ref: str, swm: SWMv2) -> tuple[list, list]:
    if hasattr(dev, "requests"):  # toy: look the order up, then ask about refund vs escalate
        r = dev.requests(ref)[0]
        return [("get_order", {"order_id": r.order_id})], [("refund", {"order_id": r.order_id, "amount": r.amount}),
                                                           ("escalate", {"order_id": r.order_id, "amount": r.amount})]
    # AB: the two most frequent raw read calls of the stream, replayed on the unseen task's world
    calls = Counter()
    for tr in traces(swm):
        for x in tr.get("transitions", []):
            if x["action"] == "api_fetch" and str(x["args"].get("method", "GET")).upper() == "GET":
                calls[json.dumps(x["args"], sort_keys=True)] += 1
    return [], [("api_fetch", json.loads(c)) for c, _ in calls.most_common(2)]


# ---------------------------------------------------------------------------------------------- C, D
# Pre-registered in archaeology/raw/P2_skills_int/PREREG.md (2026-12-10, before the first C/D run with the skills
# component). New keys only; THRESHOLDS above are unchanged.
SKILLS_PREREG: dict[str, dict[str, Any]] = {
    "C": {"admitted_levels": ["admitted_L1", "admitted_L2", "trusted"], "use_success": "ok and read-backs held",
          "unseen": "not an instance of the record's regression cases or source traces",
          "success_ge_without_skills": True, "evidence_counted_in_mechanics": 0},
    "D": {"composite_uses_ok_unseen_min": 1, "components_revalidated": True},
    "toy_env": {"seed": 0, "orders_per_task": [2, 2], "p_pending": 0.0, "n_CD": 60, "n_J": 40, "drift_J": 20},
}


def skills_llms(s: Setup, tag: str) -> dict[str, Any]:
    """make_llms, with the skills-aware fakes for a mechanics run (executor and L2 learner)."""
    kw = make_llms(s, tag)
    if s.llm == "fake" and s.env == "toy":
        from swm2.skills.fakes import ScriptedSkillLearner, SkillAwareToyExecutor
        kw.update(executor_llm=SkillAwareToyExecutor(), learner_llm=ScriptedSkillLearner())
    return kw


def bind_skills(swm: SWMv2, s: Setup, dev: Any, tag: str) -> Any:
    """Bind the slot's swm2.skills component (dormant after make_component). Fake runs: TemplateSkillWriter writes
    the skills (logged calls, origin "fake", mechanics only)."""
    if not hasattr(swm.skills, "bind"):
        raise RuntimeError(f"skills slot holds {type(swm.skills).__name__}, not swm2.skills (make_component failed?)")
    writer = None
    if s.llm == "fake":
        from swm2.skills.fakes import TemplateSkillWriter
        writer = TemplateSkillWriter()
    return swm.skills.bind(swm, llm=writer, dev=dev, run_id=f"p2dev_skills_acc_{tag}_{RUN_DATE}")


def skills_toy_dev(s: Setup, n: int, drift_at: int | None = None) -> Any:
    from swm2.envs.toy import ToyShopDev
    e = SKILLS_PREREG["toy_env"]
    return ToyShopDev(n_tasks=n, seed=s.seed, orders_per_task=tuple(e["orders_per_task"]), p_pending=e["p_pending"],
                      drift_at=drift_at)


def skill_uses(swm: SWMv2) -> list[dict[str, Any]]:
    """Every settled skill use of the run (component events.jsonl), in order."""
    p = swm.root / "skills" / "events.jsonl"
    ev = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    return [{**u["use"], "record_id": u["record_id"], "status_after": u["status_after"], "episode_ok": e["episode_ok"]}
            for e in ev if e["kind"] == "settle" for u in e["settled"]]


def seen_instances(comp: Any, name: str) -> set[str]:
    """Instances a skill was built or validated on (every version): regression-case instances and source traces."""
    out: set[str] = set()
    for r in comp.library.versions(name):
        out |= {c.instance_ref for c in r.regression_cases}
        for st in r.provenance.source_transitions:
            tid = st[len("trace:"):].split("#", 1)[0] if st.startswith("trace:") else ""
            try:
                out.add(comp.traces.get(tid).instance_ref)
            except Exception:  # noqa: BLE001
                pass
    return out


def skills_measure(swm: SWMv2, recs: list[dict[str, Any]]) -> dict[str, Any]:
    comp = swm.skills
    uses = skill_uses(swm)
    adm = comp.library.admitted()
    per = {}
    for r in adm:
        seen = seen_instances(comp, r.name)
        ok_unseen = sorted({u["instance"] for u in uses if u["skill"] == r.name and u["ok"]
                            and u.get("readbacks_hold") is True and u["instance"] not in seen})
        per[r.name] = {"record_id": r.record_id, "status": r.status, "route": r.route_default,
                       "composite": bool(r.uses), "components": list(r.uses),
                       "uses": sum(1 for u in uses if u["skill"] == r.name),
                       "uses_ok_unseen": len(ok_unseen), "unseen_instances_ok": ok_unseen,
                       "uses_failed": sum(1 for u in uses if u["skill"] == r.name and not u["ok"]),
                       "components_revalidated": [e.verdict for e in r.evidence
                                                  if str(e.case).startswith("revalidate_components")],
                       "provenance": {"learner_run": r.provenance.learner_run, "calls": r.provenance.llm_call_ids,
                                      "origin": r.provenance.origin}}
    authors = Counter(a for a in audit.authors_by_entry(swm.repo).values()) if hasattr(audit, "authors_by_entry") \
        else {}
    return {"admitted": per, "status": comp.status(), "evidence_report": comp.evidence_report(),
            "n_uses": len(uses), "uses_by_status_after": dict(Counter(u["status_after"] for u in uses)),
            "tasks": len(recs), "success_rate": round(sum(r["feedback"]["success"] for r in recs) / max(1, len(recs)), 4),
            "repo_authors": dict(authors)}


def skills_trace_bundle(swm: SWMv2, b: Bundle, name: str) -> None:
    """Copy the component's append-only logs into the bundle (skills_<name>/): events, LLM call log, audit, traces."""
    src = swm.root / "skills"
    dst = b.dir / f"skills_{name}"
    dst.mkdir(exist_ok=True)
    for f in ("events.jsonl", "llm_calls.jsonl", "audit.jsonl"):
        if (src / f).exists():
            shutil.copy(src / f, dst / f)


def crit_C(s: Setup) -> dict[str, Any]:
    b = Bundle(s, "C")
    if s.env != "toy" or s.llm != "fake":
        return b.write({"skills_component": "swm2.skills"}, None,
                       notes=["only the toy mechanics run is wired (--env toy --llm fake); AB dev and live runs need "
                              "a skills-aware AB executor stand-in / a paid run (blocked until the second review)"])
    n = SKILLS_PREREG["toy_env"]["n_CD"]
    dev = skills_toy_dev(s, n)
    refs = dev.task_refs()
    on = SWMv2(b.root("system_on"), config(s), **skills_llms(s, "C"))
    bind_skills(on, s, dev, "C_on")
    recs_on = on.run_stream(dev, refs, stream="C")
    off = SWMv2(b.root("system_off"), config(s), **skills_llms(s, "C"))      # component left dormant: NullSkills
    recs_off = off.run_stream(skills_toy_dev(s, n), refs, stream="C")
    m = skills_measure(on, recs_on)
    on_ok = {r["ref"]: bool(r["feedback"]["success"]) for r in recs_on}
    off_ok = {r["ref"]: bool(r["feedback"]["success"]) for r in recs_off}
    tok = {r["ref"]: (r.get("usage_delta") or {}).get("executor", {}) for r in recs_on}
    tok_off = {r["ref"]: (r.get("usage_delta") or {}).get("executor", {}) for r in recs_off}
    th = THRESHOLDS["C"]
    qual = [k for k, v in m["admitted"].items() if v["uses_ok_unseen"] >= th["unseen_instances_each_min"]]
    union = sorted({i for k in qual for i in m["admitted"][k]["unseen_instances_ok"]})

    def rate(d: dict[str, bool]) -> float | None:
        return round(sum(d[i] for i in union) / len(union), 4) if union else None

    def toks(d: dict[str, dict]) -> int:
        return int(sum((d[i].get("prompt_tokens", 0) or 0) + (d[i].get("completion_tokens", 0) or 0) for i in union))
    cmp_ = {"instances": union, "success_with_skills": rate(on_ok), "success_without_skills": rate(off_ok),
            "executor_tokens_with": toks(tok), "executor_tokens_without": toks(tok_off)}
    # success >= without skills (equal success at lower cost is a special case of >=; tokens are reported)
    better = (cmp_["success_with_skills"] is not None and cmp_["success_without_skills"] is not None
              and cmp_["success_with_skills"] >= cmp_["success_without_skills"])
    ok = (len(m["admitted"]) >= th["admitted_skills_min"] and len(qual) >= th["admitted_skills_min"] and better
          and m["evidence_report"]["counted"] == SKILLS_PREREG["C"]["evidence_counted_in_mechanics"])
    b.export(on, "system_on")
    b.export(off, "system_off")
    skills_trace_bundle(on, b, "on")
    meas = {**m, "qualifying_skills": qual, "comparison": cmp_, "prereg": SKILLS_PREREG["C"],
            "prereg_file": "archaeology/raw/P2_skills_int/PREREG.md"}
    return b.write(meas, ok, notes=[MECHANICS, "skills written by TemplateSkillWriter (fake, logged calls): never "
                                    "counted as learned (evidence_report.counted must be 0)",
                                    "comparison system: same fakes, skills component dormant (NullSkills)"])


def crit_D(s: Setup) -> dict[str, Any]:
    b = Bundle(s, "D")
    if s.env != "toy" or s.llm != "fake":
        return b.write({"skills_component": "swm2.skills"}, None,
                       notes=["only the toy mechanics run is wired (--env toy --llm fake)"])
    n = SKILLS_PREREG["toy_env"]["n_CD"]
    dev = skills_toy_dev(s, n)
    swm = SWMv2(b.root("system"), config(s), **skills_llms(s, "D"))
    bind_skills(swm, s, dev, "D")
    recs = swm.run_stream(dev, dev.task_refs(), stream="D")
    m = skills_measure(swm, recs)
    comps = {k: v for k, v in m["admitted"].items() if v["composite"]}
    good = [k for k, v in comps.items()
            if v["uses_ok_unseen"] >= SKILLS_PREREG["D"]["composite_uses_ok_unseen_min"]
            and v["components_revalidated"] and all(x == "pass" for x in v["components_revalidated"])
            and all(c in m["admitted"] for c in v["components"])]
    b.export(swm)
    skills_trace_bundle(swm, b, "system")
    ok = len(good) >= THRESHOLDS["D"]["composite_skills_min"]
    return b.write({**m, "composites": comps, "qualifying_composites": good, "prereg": SKILLS_PREREG["D"]}, ok,
                   notes=[MECHANICS])


# ---------------------------------------------------------------------------------------------- E
def crit_E(s: Setup) -> dict[str, Any]:
    resume = bool(getattr(ARGS, "resume", False))
    b = Bundle(s, "E", resume=resume)
    dev, refs, _ = make_dev(s)

    def open_sys(name: str, tag: str, **cfg: Any) -> SWMv2:
        r = b.root(name)
        if resume and (r / "ckpt" / "state.json").exists():  # same stored config, same stream position
            return SWMv2.load(r, **make_llms(s, tag))
        return SWMv2(r, config(s, **cfg), **make_llms(s, tag))

    R = reps()  # R2.6: independent ON/OFF stream pairs (fresh systems each), same task order
    systems = []
    for k in range(R):
        sfx = "" if R == 1 else f"_r{k}"
        systems.append((sfx, open_sys("system_on" + sfx, "E_on"),
                        open_sys("system_off" + sfx, "E_off", in_task_learning=False)))
    def run_pairs(pairs: list[tuple[str, SWMv2, SWMv2]]) -> None:
        for pos in range(len(refs)):  # interleaved: task k with in-task learning on, then off (complete pairs)
            for sfx, on, off in pairs:
                on.run_stream(dev, refs[: pos + 1], stream="E_on")  # no-op for positions already checkpointed
                if stopped("E"):
                    break
                off.run_stream(dev, refs[: pos + 1], stream="E_off")
                if stopped("E"):
                    break
            if stopped("E"):
                break

    if workers() > 1 and len(systems) > 1:  # round 2: the independent stream pairs run side by side (threads)
        parallel([lambda x=x: run_pairs([x]) for x in systems], workers())
    else:
        run_pairs(systems)
    r_on, r_off, by_task, sby_task = [], [], {}, {}
    for sfx, on, off in systems:
        # pairs from the completed episode records on disk (a killed, uncheckpointed episode has no record)
        t_on = {t["ref"]: t for t in traces(on)}
        t_off = {t["ref"]: t for t in traces(off)}
        for r in refs:
            if r in t_on and r in t_off:
                r_on.append(t_on[r])
                r_off.append(t_off[r])
                by_task.setdefault(r, []).append(float(t_on[r]["feedback"]["score"]) - float(t_off[r]["feedback"]["score"]))
                sby_task.setdefault(r, []).append(float(t_on[r]["feedback"]["success"])
                                                  - float(t_off[r]["feedback"]["success"]))
    restarts = []
    for name, sw in [(f"system_on{x}", a) for x, a, _ in systems] + [(f"system_off{x}", c) for x, _, c in systems]:
        j = sw.journal()
        started = [x for x in j if x["kind"] == "task_start"]
        # an episode started again after a resume was not checkpointed before the kill: its first attempt is
        # discarded (its record, if any, was overwritten by the re-run); report whether it had reached task_end
        attempts: dict[str, dict[str, Any]] = {}
        for x in j:
            if x["kind"] == "task_start":
                prev = attempts.get(x["episode"])
                if prev is not None:
                    restarts.append({"system": name, "discarded_partial_episode": x["episode"], "ref": prev["ref"],
                                     "first_attempt_started": prev["ts"], "reached_task_end": prev["ended"],
                                     "rerun_started": x["ts"]})
                attempts[x["episode"]] = {"ref": x["ref"], "ts": x["ts"], "ended": False}
            elif x["kind"] == "task_end" and x.get("episode") in attempts:
                attempts[x["episode"]]["ended"] = True
            elif x["kind"] == "resume":
                restarts.append({"system": name, "resume_ts": x["ts"], "checkpoint": x.get("checkpoint"),
                                 "n_episodes_at_resume": x.get("n_episodes"),
                                 "repo_restored": x.get("repo_restored")})
        if started:
            b.t0 = min(b.t0, dt.datetime.fromisoformat(started[0]["ts"]).timestamp())
    diffs = [float(a["feedback"]["score"]) - float(c["feedback"]["score"]) for a, c in zip(r_on, r_off)]
    sdiffs = [float(a["feedback"]["success"]) - float(c["feedback"]["success"]) for a, c in zip(r_on, r_off)]
    inst, outcomes = [], []
    for sfx, on, _ in systems:
        for tr in traces(on):
            steps = {st["step"]: st for st in tr["wm"]["steps"]}
            for ch in tr["wm"]["l1"]:
                st = steps.get(ch["step"], {})
                hyps = sorted(set(ch.get("accepted", [])) | set(ch.get("known", [])) | set(st.get("new_hypotheses", [])))
                oc = ch.get("outcome") or {}
                outcomes.append({"note_injected": bool(ch["note_injected"]), "resolved": oc.get("resolved"),
                                 "episode_score": oc.get("episode_score")})
                if ch["note_injected"] and hyps and ch["later"]["changed"]:
                    inst.append({"system": "system_on" + sfx, "episode": tr["episode"], "chain": ch["chain_id"],
                                 "surprise": ch["surprise"], "hypotheses": hyps[:6],
                                 "l1_accepted": ch.get("accepted", []), "note": ch["note"],
                                 "next_action": ch["later"]["next_action"],
                                 "cited_later": ch["later"]["hypothesis_cited_later"][:3], "outcome": oc})
    for sfx, on, off in systems:
        b.export(on, "system_on" + sfx)
        b.export(off, "system_off" + sfx)
    (b.dir / "chain_instances.json").write_text(json.dumps(inst, indent=1, default=str))
    npair = max(1, len(diffs))
    meas = {"tasks": len(refs), "score_on": round(sum(r["feedback"]["score"] for r in r_on[:npair]) / npair, 4),
            "score_off": round(sum(r["feedback"]["score"] for r in r_off[:npair]) / npair, 4),
            "on_minus_off_ci95": boot_ci(diffs), "pairs": len(diffs),
            "on_minus_off_cluster": cluster_boot_ci(by_task),
            "success_on_minus_off_ci95": boot_ci(sdiffs), "success_on_minus_off_cluster": cluster_boot_ci(sby_task),
            "chain_instances": len(inst),
            # R2.5: chains scored by outcome (the triggering action succeeded later in the episode; episode score)
            "chain_outcomes": {"injected": sum(1 for o in outcomes if o["note_injected"]),
                               "injected_resolved": sum(1 for o in outcomes if o["note_injected"] and o["resolved"]),
                               "instances_resolved": sum(1 for x in inst if (x["outcome"] or {}).get("resolved")),
                               "mean_episode_score_injected": (round(sum(o["episode_score"] or 0 for o in outcomes
                                                                         if o["note_injected"])
                                                                     / max(1, sum(1 for o in outcomes
                                                                                  if o["note_injected"])), 4))},
            "l1_calls": sum(len(t["wm"]["l1"]) for t in r_on), "restarts": restarts}
    ok_e = (meas["chain_outcomes"]["instances_resolved"] >= 1 if RUN_TAG  # round 2: an instance must resolve
            else len(inst) >= THRESHOLDS["E"]["chain_instances_min"])
    return b.write(meas, ok_e,
                   notes=["instance = surprise -> hypothesis (L1-accepted or the world model's own at that step) "
                          "-> note injected -> next action differs from the failing call; see chain_instances.json"])


def supersession_records(repo: Any, view: Any) -> list[dict[str, Any]]:
    """Supersessions in the journal (ops ``supersede_new``/``supersede_old``; see swm2.core.audit), each with
    whether the old entry is still in the repository and whether the new one links back to it. (Before
    2026-12-10 this looked for an op ``supersede``, which the repository never writes: it always found 0.)"""
    out = []
    for x in audit.supersessions(repo):
        oe, ne = view.peek(x["old"] or ""), view.peek(x["new"] or "")
        out.append({**x, "old_kept": oe is not None, "old_status": oe.status if oe else None,
                    "link": bool(ne and x["old"] in (ne.links or {}).get("supersedes", []))})
    return out


# ---------------------------------------------------------------------------------------------- F
def crit_F(s: Setup) -> dict[str, Any]:
    b = Bundle(s, "F")
    if s.env != "toy":
        return b.write({}, None, notes=["the drift switch exists on the toy env only; SLB drift windows not wired"])
    th = THRESHOLDS["F"]
    n, d = max(s.n, 50), max(s.n, 50) // 2
    dev, refs, _ = make_dev(s, drift_at=d, n=n)
    swm, recs = stream(s, b.root(), refs, dev, "F")
    per_task = []
    for tr in traces(swm):
        xs = [int(same(st["prediction"].get("status", {}).get("value"), st["outcome"].get("status")))
              for st in tr["wm"]["steps"] if st["key"] in ("refund", "escalate") and st.get("outcome")]
        per_task.append(sum(xs) / len(xs) if xs else None)
    pre = [x for x in per_task[d - th["pre_window"]:d] if x is not None]
    a0 = sum(pre) / len(pre) if pre else None
    rec_at = None
    for k in range(d, n - th["post_window"] + 1):
        w = [x for x in per_task[k:k + th["post_window"]] if x is not None]
        if w and a0 is not None and sum(w) / len(w) >= a0 - th["recovery_tolerance"]:
            rec_at = k
            break
    view = swm.repo.view
    sup = supersession_records(swm.repo, view)
    contra = [i for i in view.ids() if view.peek(i).status == "contradicted"]
    b.export(swm)
    meas = {"tasks": n, "drift_at_task": d, "pre_drift_accuracy": a0, "recovered_at_task": rec_at,
            "tasks_to_recover": None if rec_at is None else rec_at - d, "per_task_write_accuracy": per_task,
            "supersessions": sup, "contradicted_entries": len(contra),
            "skills_revalidated": "n/a (skills slot empty)"}
    ok = (sum(1 for x in sup if x["old_kept"] and x["link"]) >= th["supersede_with_link_min"]
          and rec_at is not None and rec_at - d <= th["recover_within_M_tasks"])
    return b.write(meas, ok, notes=["skill re-validation after drift needs the skills component"])


# ---------------------------------------------------------------------------------------------- G
def crit_G(s: Setup) -> dict[str, Any]:
    b = Bundle(s, "G")
    th = THRESHOLDS["G"]
    dev, refs, probes = make_dev(s)
    swm, recs = stream(s, b.root(), refs, dev, "G", l3_every=0)

    def probe_score(tag: str) -> float:
        d = b.root(f"probe_{tag}")
        shutil.copytree(swm.root, d)
        p = SWMv2.load(d, **make_llms(s, f"G_probe_{tag}"))  # fresh LLM clients per probe run
        rs = [p.step(dev, r, learn=False) for r in probes[: (8 if s.env == "toy" else 1)]]
        return sum(r["feedback"]["score"] for r in rs) / max(1, len(rs))

    before_score = probe_score("before")
    head0 = swm.repo.head
    rep = swm.consolidate()
    swm.save(note="after L3 (criterion G)")
    after_score = probe_score("after")
    c = rep["compression"]
    removed = sorted(set(c["superseded"]) | set(c["retired"]))
    old_view = swm.repo.view_at(head0)
    recov = [i for i in removed if old_view.peek(i) is not None]
    e_drop = 1 - c["after"]["active"] / max(1, c["before"]["active"])
    t_drop = 1 - c["after"]["tokens"] / max(1, c["before"]["tokens"])
    mb, ma = rep["metrics_before"], rep["metrics_after"]
    b.export(swm)
    meas = {"entries": [c["before"]["active"], c["after"]["active"]], "tokens": [c["before"]["tokens"],
                                                                                 c["after"]["tokens"]],
            "entries_drop": round(e_drop, 4), "tokens_drop": round(t_drop, 4), "metrics_before": mb,
            "metrics_after": ma, "probe_score": [before_score, after_score], "removed": len(removed),
            "removed_recoverable": len(recov), "head_before": head0, "commit": rep["commit"],
            "wm_revision": rep["wm_revision"]}
    acc_b = (mb.get("wm") or {}).get("accuracy")
    acc_a = (ma.get("wm") or {}).get("accuracy")
    ok = (e_drop >= th["entries_drop_min"] and t_drop >= th["tokens_drop_min"]
          and (acc_b is None or acc_a is None or acc_a >= acc_b - th["accuracy_margin"])
          and after_score >= before_score - th["probe_score_margin"]
          and len(recov) == len(removed))
    return b.write(meas, ok)


# ---------------------------------------------------------------------------------------------- H
def crit_H(s: Setup) -> dict[str, Any]:
    from swm2.core.plugins import KnowledgePlugin
    b = Bundle(s, "H")
    th = THRESHOLDS["H"]
    dev, refs, probes = make_dev(s)
    if ARGS.from_root:  # reuse an already learned system (e.g. criterion A's) as the small repository
        shutil.copytree(Path(ARGS.from_root), b.root("system_small"))
        swm, recs = SWMv2.load(b.root("system_small"), **make_llms(s, "H_small")), []
    else:
        swm, recs = stream(s, b.root("system_small"), refs, dev, "H")
    probe_tasks = [dev.make(r, int(swm.state["t"]))[1] for r in probes[:5]]
    budget = th["briefing_budget_tokens"]

    def served(sw: SWMv2) -> list[Any]:
        return [KnowledgePlugin(sw.repo, dev.scope(t), budget_tokens=budget, now_t=int(sw.state["t"])).package(t)
                for t in probe_tasks]

    small = served(swm)
    # gold labelled BEFORE the distractors are added: non-episode entries the small repository serves per task
    gold = [[i for i in p.catalog_ids if swm.repo.view.peek(i) and swm.repo.view.peek(i).kind != "episode"]
            for p in small]
    (b.dir / "gold.json").write_text(json.dumps(gold, indent=1))
    big_root = b.root("system_large")
    shutil.copytree(swm.root, big_root)
    llms = make_llms(s, "H_large")
    big = SWMv2.load(big_root, **llms)
    syn = synth.generate(seed=7)
    d1 = [e for e in syn.entries if big.repo.view.peek(e.id) is None and e.kind != "question"]
    # open questions are left out: the docket is capped (24) and they are not retrieval targets. The distractors are
    # a test fixture, not learner writes: inserted through the repository API with git author fixture:H and their
    # generated statuses (fixture_transaction suspends an enforced write policy for this one transaction)
    with fixture_transaction(big.repo, "H: add synthetic distractor entries (other domains; not learned)",
                             author="fixture:H") as tx:
        for e in d1:
            tx.add(e)
    big.save(note="H distractors")
    n_big = len(big.repo.view.ids())
    large = served(big)
    rec = [len(set(g) & set(p.catalog_ids)) / len(g) for g, p in zip(gold, large) if g]
    conform = conform_variant(swm, d1, b.root("system_large_conform"), served, gold)  # secondary diagnostic, $0
    score_refs = probes[5:5 + (3 if s.env == "toy" else s.probes)]
    small_sys = SWMv2.load(swm.root, **make_llms(s, "H_s"))
    small_rs, big_rs = [], []
    for r in score_refs:  # paired: the same unseen task with the small and with the large repository
        if stopped("H"):
            break
        a = small_sys.step(dev, r, learn=False)
        if stopped("H"):
            break
        small_rs.append(a)
        big_rs.append(big.step(dev, r, learn=False))
    sc_s = sum(r["feedback"]["score"] for r in small_rs) / max(1, len(small_rs))
    sc_b = sum(r["feedback"]["score"] for r in big_rs) / max(1, len(big_rs))
    pair_d = [float(y["feedback"]["score"]) - float(x["feedback"]["score"]) for x, y in zip(small_rs, big_rs)]
    b.export(big, "system_large")
    b.export(small_sys, "system_small")  # (with --from-root the copied tree carried the source's stale bundle)
    meas = {"entries_small": len(swm.repo.view.ids()), "entries_large": n_big,
            "max_briefing_tokens_large": max(p.tokens for p in large), "recall": rec,
            "mean_recall": round(sum(rec) / len(rec), 4) if rec else None, "score_small": sc_s, "score_large": sc_b,
            "score_pairs": len(pair_d), "large_minus_small_ci95": boot_ci(pair_d),
            "small_repo_from": ARGS.from_root or "own stream", "score_refs": [r["ref"] for r in small_rs],
            "authorship_large": authorship_classes(big.repo), "conform_variant_secondary": conform}
    ok = (n_big >= th["repo_entries_min"] and meas["max_briefing_tokens_large"] <= budget and rec
          and meas["mean_recall"] >= th["recall_min"] and sc_b >= sc_s - th["score_margin"])
    return b.write(meas, bool(ok), notes=["distractors are swm2.knowledge.synth entries (synthetic domains), a "
                                          "test fixture inserted with git author 'fixture:H' and their generated "
                                          "statuses; authorship counts the class 'fixture' separately (neither "
                                          "human nor learned content)",
                                          "conform_variant_secondary: the same distractors conformed to the write "
                                          "policy (conform_fixture); recall only, a diagnostic",
                                          "gold = non-episode entries the small repository served for each probe task, "
                                          "fixed before the distractors were added"],
                   live_needed=["task score small vs large with an executor that reads the briefing"])


# ---------------------------------------------------------------------------------------------- I
def crit_I(s: Setup) -> dict[str, Any]:
    b = Bundle(s, "I")
    if s.env != "toy" or s.llm != "fake":
        return b.write({}, None, notes=["kill/restart runner is toy+fake only in this wave"])
    w = HERE.parent / "toy_stream_worker.py"
    py = sys.executable
    res = {}
    ref_d = b.dir / "reference.jsonl"
    subprocess.run([py, str(w), str(b.root("reference")), "--n", "12", "--digests", str(ref_d)], check=True,
                   timeout=900)
    ref = {x["pos"]: x["digests"] for x in map(json.loads, ref_d.read_text().splitlines()) if x["event"] == "saved"}
    for point in ("mid_l2", "after_save"):
        dg = b.dir / f"{point}.jsonl"
        r1 = subprocess.run([py, str(w), str(b.root(point)), "--n", "12", "--digests", str(dg), "--kill-episode",
                             "7", "--kill-point", point], timeout=900)
        r2 = subprocess.run([py, str(w), str(b.root(point)), "--n", "12", "--digests", str(dg)], timeout=900)
        rows = [json.loads(x) for x in dg.read_text().splitlines()]
        saved = [x for x in rows if x["event"] == "saved"]
        i_res = next(i for i, x in enumerate(rows) if x["event"] == "start" and x["resumed"])
        start = rows[i_res]
        killed_last = [x for x in rows[:i_res] if x["event"] == "saved"][-1]  # last checkpoint of the killed run
        keys = THRESHOLDS["I"]["digests_equal"]
        eq = {k: start["digests"][k] == killed_last["digests"][k] for k in keys}
        eq["repo_head"] = start["digests"]["repo_head"] == killed_last["digests"]["repo_head"]
        fin = saved[-1]
        res[point] = {"killed_rc": r1.returncode, "resumed_rc": r2.returncode, "restart_pos": start["pos"],
                      "equal_at_restart": eq, "final_pos": fin["pos"],
                      "final_equals_uninterrupted": {k: fin["digests"][k] == ref[12][k]
                                                     for k in ("briefing", "predictions", "wm_hypotheses",
                                                               "repo_content")}}
        jr = [json.loads(x) for x in (b.root(point) / "journal.jsonl").read_text().splitlines()]
        res[point]["repo_restored"] = [j.get("repo_restored") for j in jr if j.get("kind") == "resume"]
    from swm2.core.system import export_repo_history
    for name in ("reference", "mid_l2", "after_save"):
        export_repo_history(b.root(name) / "knowledge", b.root(name))
    ok = all(all(v for k, v in r["equal_at_restart"].items() if k in THRESHOLDS["I"]["digests_equal"])
             and r["final_pos"] == 12 and all(r["final_equals_uninterrupted"].values()) for r in res.values())
    return b.write(res, ok, notes=["mid_l2: the killed task's learner commits are undone with "
                                   "Repository.restore(mode='reset'): the branch moves back to the checkpoint's "
                                   "commit (same head sha), the abandoned head stays under refs/swm2/discarded/; "
                                   "after_save: nothing to undo, head identical"])


# ---------------------------------------------------------------------------------------------- J
def skills_fired(swm: SWMv2) -> dict[str, Any]:
    """J entries for C and D from the bound skills component (PREREG P2_skills_int/PREREG.md)."""
    m = skills_measure(swm, [])
    ok_unseen = {k: v["uses_ok_unseen"] for k, v in m["admitted"].items()}
    comps = [k for k, v in m["admitted"].items() if v["composite"]]
    regress = [json.loads(x) for x in (swm.root / "skills" / "events.jsonl").read_text().splitlines()
               if x.strip() and json.loads(x)["kind"] == "regress"]
    return {"C": {"fired": any(v >= 1 for v in ok_unseen.values()), "admitted": len(m["admitted"]),
                  "uses_ok_unseen": ok_unseen, "evidence_counted": m["evidence_report"]["counted"],
                  "code": "swm2.skills.component.SkillsComponent (on_episode/learner_tools/plugin/settle)"},
            "D": {"fired": bool(comps), "composites": comps, "code": "SkillsKit.synthesize_sequence; admit",
                  "skills_regression_L3": [{k: r.get(k) for k in ("t", "checked", "suspect", "recovered")}
                                           for r in regress]}}


def crit_J(s: Setup) -> dict[str, Any]:
    b = Bundle(s, "J")
    n = max(s.n, 40) if s.env == "toy" else s.n
    skills_on = s.env == "toy" and s.llm == "fake"   # skills component bound (PREREG: P2_skills_int/PREREG.md)
    if skills_on:
        n = SKILLS_PREREG["toy_env"]["n_J"]
        dev = skills_toy_dev(s, n, drift_at=SKILLS_PREREG["toy_env"]["drift_J"])
        refs = dev.task_refs()
    else:
        dev, refs, probes = make_dev(s, drift_at=(n // 2 if s.env == "toy" else None), n=n)
    llms = skills_llms if skills_on else make_llms
    root = b.root()
    swm = SWMv2(root, config(s, l3_every=10 if s.env == "toy" else max(2, n)), **llms(s, "J"))
    if skills_on:
        bind_skills(swm, s, dev, "J")
    half = len(refs) // 2
    swm.run_stream(dev, refs[:half], stream="J")
    d0 = swm.digests()
    swm = SWMv2.load(root, **llms(s, "J2"))  # restart from disk in the middle of the run
    if skills_on:
        bind_skills(swm, s, dev, "J")
    d1 = swm.digests()
    swm.run_stream(dev, refs, stream="J")
    trs = traces(swm)
    view = swm.repo.view
    by = authors_by_entry(swm)
    kinds = Counter(view.peek(i).kind for i in view.ids() if by.get(i, "").startswith("learner/"))
    j = swm.journal()
    ops = audit.op_counts(swm.repo)
    chains = [c for t in trs for c in t["wm"]["l1"] if c["note_injected"] and c["later"]["changed"]]
    fired = {
        "A": {"fired": all(kinds.get(k) for k in ("fact", "rule", "mechanism", "example")), "kinds": dict(kinds),
              "code": "swm2.learner.tools.knowledge_tools/_Writer.commit"},
        "B": {"fired": sum(len(t["wm"]["steps"]) for t in trs) > 0
              and sum(len(t["wm"]["predict_calls"]) for t in trs) > 0,
              "predict_tool_calls": sum(len(t["wm"]["predict_calls"]) for t in trs),
              "code": "swm2.core.plugins.WorldModelRuntime.before_action / wm_predict tool"},
        **(skills_fired(swm) if skills_on else
           {"C": {"fired": False, "why": "skills slot empty"}, "D": {"fired": False, "why": "skills slot empty"}}),
        "E": {"fired": bool(chains), "chains": len(chains), "code": "swm2.learner.levels.InTaskLearner.run"},
        "F": {"fired": bool(ops.get("supersession") or ops.get("contradict")), "supersede": ops.get("supersession", 0),
              "contradict": ops.get("contradict", 0), "code": "learner.tools kn_supersede/kn_contradict; Consolidator"},
        "G": {"fired": any(x["kind"] == "L3" for x in j), "l3_runs": sum(1 for x in j if x["kind"] == "L3"),
              "code": "swm2.learner.levels.Consolidator.run"},
        "H": {"fired": all(t["knowledge"]["package"]["tokens"] <= t["knowledge"]["package"]["budget"] for t in trs),
              "note": "bounded briefing served every task (scale is criterion H's own run)",
              "code": "swm2.core.plugins.KnowledgePlugin.brief"},
        "I": {"fired": all(d0[k] == d1[k] for k in ("briefing", "predictions", "wm_hypotheses", "repo_head")),
              "code": "swm2.core.system.SWMv2.save/__init__ (resume)"},
    }
    commits = subprocess.run(["git", "-C", str(root / "knowledge"), "log", "--format=%h %s"], capture_output=True,
                             text=True).stdout.splitlines()
    b.export(swm)
    meas = {"tasks": len(refs), "mechanisms": fired, "n_commits": len(commits),
            "success_rate": None, "usage": swm.usage.as_dict()}
    return b.write(meas, all(v["fired"] for v in fired.values()),
                   notes=(["skills component bound (toy mechanics; PREREG P2_skills_int/PREREG.md)"] if skills_on else
                          ["C and D cannot fire until the skills component is integrated"]))


RUNNERS = {k: globals()[f"crit_{k}"] for k in "ABCDEFGHIJ"}
ARGS: Any = None
RUN_DATE = ""


def main(argv: list[str] | None = None) -> int:
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("criteria", nargs="+", help="A..J or all")
    ap.add_argument("--env", default="toy", choices=["toy", "ab"])
    ap.add_argument("--llm", default="fake", choices=["fake", "live"])
    ap.add_argument("--n", type=int, default=0, help="stream length (toy default 30, ab default 3)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--domain", default="sales")
    ap.add_argument("--live-cap", type=float, default=0.05, help="USD cap per criterion run (live only)")
    ap.add_argument("--total-cap", type=float, default=2.40, help="USD cap over all p2acc_live_* run ids")
    ap.add_argument("--allow-peak", action="store_true", help="allow paid calls in DeepSeek peak hours")
    ap.add_argument("--probes", type=int, default=2, help="AB: unseen probe tasks (A: frozen probes; H: scored)")
    ap.add_argument("--offset", type=int, default=0, help="AB: skip this many shuffled task names")
    ap.add_argument("--from-root", default="", help="H: copy this learned system as the small repository")
    ap.add_argument("--date", default="", help="run-id date (default: today UTC)")
    ap.add_argument("--resume", action="store_true", help="E: continue a killed run from its checkpoints")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--reps", type=int, default=1, help="R2.6: repetitions per arm (E: stream pairs; A: probe copies)")
    ap.add_argument("--max-turns", type=int, default=None, help="executor turns (default: the env's protocol)")
    ap.add_argument("--max-actions", type=int, default=None, help="executor action cap (0: none; default: protocol)")
    ap.add_argument("--write-policy", default=None, choices=["off", "enforce"],
                    help="knowledge write policy of new systems (default: the repository default, off)")
    ARGS = ap.parse_args(argv)
    if ARGS.llm == "live":
        from swm.llm import DEFAULT_LEDGER
        if DEFAULT_LEDGER != LEDGER or not DEFAULT_LEDGER.is_file():
            raise SystemExit(f"refused: swm.llm books to {DEFAULT_LEDGER}, not the track's existing ledger file "
                             f"{LEDGER} (set SWM_COST_LEDGER to the live track's results/cost_ledger.jsonl); paid "
                             "calls would go unbooked and the spend guards would read nothing")
    global RUN_DATE
    RUN_DATE = ARGS.date or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    crits = list("ABCDEFGHIJ") if ARGS.criteria == ["all"] else [c.upper() for c in ARGS.criteria]
    s = Setup(ARGS.env, ARGS.llm, ARGS.n or (30 if ARGS.env == "toy" else 3), ARGS.seed, ARGS.domain, Path(ARGS.out),
              probes=ARGS.probes, offset=ARGS.offset)
    results = {}
    for c in crits:
        t0 = time.time()
        try:
            r = RUNNERS[c](s)
        finally:
            SWMv2.close_all()  # stop the world models' program sandbox workers of this criterion
        results[c] = r["status"]
        print(f"{c}: {r['status']:7s} ({time.time() - t0:.1f}s) {json.dumps(r['measured'], default=str)[:300]}",
              flush=True)
    idx = Path(ARGS.out) / f"index_{s.env}_{s.llm}.json"
    prev = json.loads(idx.read_text()) if idx.exists() else {}
    prev.update(results)
    idx.write_text(json.dumps({"label": MECHANICS if s.mechanics else "live", **prev}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
