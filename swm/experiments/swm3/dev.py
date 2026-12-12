"""SWM3 development comparison on AutomationBench (dev tasks only): learn a system under a preset, then probe frozen.

    learn   --preset R2 --root DIR --run-id p3x_dev_<name>_<date> --cap USD [--stream 0:40] [--fake]
            Runs the sales stream S[a:b] with learning on under the preset (+ the SWM3 learning overrides for
            presets that learn). Resumable: an existing checkpoint under DIR is loaded and the stream continues.
    probe   --arms name=PRESET[:BASE][@turns[/actions]] ... --reps N --shard i --nshards n --run-id ... --cap USD
            Each probe runs on a pristine copy of BASE (a system directory written by ``learn`` or prepared
            offline) loaded with the preset's config, frozen (L1/L2/L3 off, learn=False). No BASE: empty stores.
    analyze --arms ... [--also DIR ...]   arm means and pairwise cluster-bootstrap CIs; ``--also`` joins rows of
            earlier runs made with the same seed and probe set (units match on (rep, task)).

Probes: S[52:87]; S = sorted sales dev names shuffled by Random(0) (the order every A run used). Unit order:
repetition-major, task order and arm order seeded by SEED + rep (same SEED as experiments/swm3/diag.py)."""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import glob
import gzip
import hashlib
import itertools
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
TRACK = HERE.parents[2]
sys.path.insert(0, str(TRACK / "src"))
SEED = 20261212
LEARN_OVERRIDES = {  # applied to presets that learn into the SWM stores (not R0/R1)
    "engine": "E4", "l3_every": 10, "l2_variant": "swm3", "l2_max_tool_calls": 20, "l2_max_writes": 8,
    "knowledge_write_policy": "enforce", "consolidation_v2": True,
}


def sales() -> list[str]:
    from swm2.envs.ab import dev_task_names
    names = sorted(x for x in dev_task_names() if x.startswith("sales."))
    random.Random(0).shuffle(names)
    if len(names) != 87:
        raise SystemExit(f"expected 87 sales dev tasks, found {len(names)}")
    return names


def probes() -> list[str]:
    return sales()[52:87]


def preset_config(name: str, *, learning: bool, turns: int | None = None, actions: int | None = None) -> Any:
    from swm2.control import presets
    p = presets.get(name)
    cfg = p.config
    if name not in ("R0", "R1"):
        cfg = dataclasses.replace(cfg, **LEARN_OVERRIDES)
    if not learning:
        cfg = dataclasses.replace(cfg, l1=False, l2=False, l3_every=0)
    cfg = dataclasses.replace(cfg, max_turns=turns, max_actions=actions)
    return p, cfg


class Guard:
    """Refuses a call once this run id's ledger spend reaches the cap; waits out DeepSeek peak hours."""

    def __init__(self, llm: Any, run_id: str, cap: float, ledger: Path, log: Any) -> None:
        self.llm, self.run_id, self.cap, self.ledger, self.log = llm, run_id, cap, ledger, log
        self._n, self._spend = 0, 0.0

    def spend(self) -> float:
        tot = 0.0
        with open(self.ledger) as f:
            for line in f:
                if self.run_id in line:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r.get("run_id") == self.run_id and r.get("provider") == "deepseek":
                        tot += float(r.get("cost_usd", 0.0))  # this guard caps the DeepSeek side only
        return tot

    def chat(self, messages: Any, **kw: Any) -> Any:
        from swm.llm import BudgetExceeded, _deepseek_is_peak
        while _deepseek_is_peak():
            self.log("peak hour: waiting")
            time.sleep(60)
        if self._n % 10 == 0:
            self._spend = self.spend()
        self._n += 1
        if self._spend >= self.cap:
            raise BudgetExceeded(f"run {self.run_id} reached cap ${self.cap:.2f} (ledger ${self._spend:.4f})")
        return self.llm.chat(messages, **kw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.llm, name)


def live_llms(run_id: str, cap: float, log: Any) -> dict[str, Any]:
    from swm.llm import DEFAULT_LEDGER, LLMClient
    ledger = Path(os.environ.get("SWM_COST_LEDGER", ""))
    if not ledger.is_file() or DEFAULT_LEDGER != ledger:
        raise SystemExit("refused: SWM_COST_LEDGER must name the track ledger file")
    if not run_id.startswith("p3x_dev_"):
        raise SystemExit("refused: run id must start with p3x_dev_")

    def mk() -> Any:
        return Guard(LLMClient("ds-flash", run_id=run_id, run_cap_usd=cap, thinking=False), run_id, cap, ledger, log)
    return {"executor_llm": mk(), "learner_llm": mk()}


def fake_llms(learning: bool) -> dict[str, Any]:
    from swm2.core.fakes import ScriptedABExecutor, ScriptedL2
    return {"executor_llm": ScriptedABExecutor(), "learner_llm": ScriptedL2() if learning else None}


def bind_skills(swm: Any, dev: Any, run_id: str, fake: bool, llm: Any = None) -> None:
    if not hasattr(swm.skills, "bind"):
        return
    writer = llm
    if fake:
        from swm2.skills.fakes import TemplateSkillWriter
        writer = TemplateSkillWriter()
    swm.skills.bind(swm, llm=writer, dev=dev, run_id=run_id, smap=getattr(swm, "smap", None))


def logger(path: Path) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a")

    def log(msg: str) -> None:
        f.write(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} {msg}\n")
        f.flush()
    return log


# ------------------------------------------------------------------------------------------------ learn
def cmd_learn(a: argparse.Namespace) -> int:
    from swm2.core.system import SWMv2
    from swm2.envs.ab import ABDev, ab_is_read
    from swm.llm import BudgetExceeded
    root = Path(a.root)
    log = logger(root.parent / f"{root.name}.learn.log")
    lo, hi = (int(x) for x in a.stream.split(":"))
    refs = sales()[lo:hi]
    p, cfg = preset_config(a.preset, learning=True)
    llms = fake_llms(True) if a.fake else live_llms(a.run_id, a.cap, log)
    skill_llm = None
    if a.learner == "opus" and not a.fake:
        # Builder = Claude Opus (post-task learner only); the executor and skill synthesis stay on ds-flash, so the
        # ledger-provenance rules of the skills library are unchanged. Separate cap, booked under provider anthropic.
        from swm2.llm_anthropic import AnthropicChat
        skill_llm = llms["learner_llm"]
        llms["learner_llm"] = AnthropicChat("claude-opus-5-5", run_id=a.run_id, run_cap_usd=a.learner_cap)
    kw = {**p.system, **llms, "is_read": ab_is_read}
    if (root / "ckpt" / "state.json").exists():
        swm = SWMv2.load(root, config=cfg, **kw)
    else:
        swm = SWMv2(root, cfg, **kw)
    dev = ABDev(list(refs))
    if p.system.get("skills") == "auto":
        bind_skills(swm, dev, a.run_id or "p3x_dev_fake", a.fake, llm=skill_llm)
    key = f"swm3dev:{lo}:{hi}"
    start = int(swm.state.get("stream", {}).get(key, 0))
    log(f"learn {a.preset} stream S[{lo}:{hi}] from pos {start}, fake={a.fake}, cap={a.cap}")
    try:
        for pos in range(start, len(refs)):
            t0 = time.time()
            rec = swm.step(dev, refs[pos], learn=True)
            tr = json.loads(Path(rec["trace_path"]).read_text())
            if tr.get("stopped") == "error" and "reached" in str(tr.get("final", "")) and "cap" in str(tr.get("final", "")):
                # the executor was refused by a cost cap: the runtime records that as an agent error and would go on
                # learning from empty episodes; stop instead (this episode is not counted in the stream position)
                log(f"cap reached inside task {pos + 1} ({refs[pos]}): stop; episode not counted")
                return 3
            swm.state.setdefault("stream", {})[key] = pos + 1
            swm.save(note=f"stream {key} pos {pos + 1}")
            log(f"pos {pos + 1}/{len(refs)} {refs[pos]} score={rec['feedback']['score']:.2f} "
                f"l2={(rec.get('l2') or {}).get('stopped')} xp={json.dumps(rec.get('experience'), default=str)[:120]} "
                f"({time.time() - t0:.0f}s)")
    except BudgetExceeded as e:
        log(f"cap reached: stop ({e})")
        return 3
    finally:
        swm.close()
    log("learn done")
    return 0


# ------------------------------------------------------------------------------------------------ probe
def parse_arm(spec: str) -> dict[str, Any]:
    name, rest = spec.split("=", 1)
    turns = actions = None
    if "@" in rest:
        rest, b = rest.rsplit("@", 1)
        t, _, ac = b.partition("/")
        turns, actions = int(t), (int(ac) if ac else None)
    preset, _, base = rest.partition(":")
    preset, _, ov = preset.partition("+")
    over = {}
    for kv in filter(None, ov.split(",")):
        k, v = kv.split("=", 1)
        over[k] = json.loads(v) if v[:1] in "[{\"0123456789-tfn" else v
    return {"name": name, "preset": preset, "base": base or None, "max_turns": turns, "max_actions": actions,
            "over": over}


def plan(arms: list[dict[str, Any]], reps: int) -> list[dict[str, Any]]:
    out = []
    for rep in range(1, reps + 1):
        rng = random.Random(SEED + rep)
        tasks = probes()
        rng.shuffle(tasks)
        for pos, ref in enumerate(tasks):
            order = [x["name"] for x in arms]
            rng.shuffle(order)
            out.append({"unit": len(out), "rep": rep, "pos": pos, "ref": ref, "order": order})
    return out


def make_probe_system(arm: dict[str, Any], root: Path, llms: dict[str, Any], dev: Any, run_id: str, fake: bool) -> Any:
    from swm2.core.system import SWMv2
    from swm2.envs.ab import ab_is_read
    if root.exists():
        shutil.rmtree(root)
    p, cfg = preset_config(arm["preset"], learning=False, turns=arm["max_turns"], actions=arm["max_actions"])
    over = arm.get("over") or {}
    if over:  # arm-level overrides: top-level SWMConfig fields, or control.<option>
        top = {k: v for k, v in over.items() if not k.startswith("control.")}
        ctl = {**cfg.control, **{k[8:]: v for k, v in over.items() if k.startswith("control.")}}
        cfg = dataclasses.replace(cfg, **top, control=ctl)
    kw = {**p.system, "executor_llm": llms["executor_llm"], "is_read": ab_is_read}
    if cfg.notes_memory or arm["preset"] == "R1":
        kw["learner_llm"] = None  # frozen: the notes file is read, never updated
    if arm["base"]:
        rj = Path(arm["base"]) / "knowledge" / "repo.json"
        if rj.exists():  # a frozen probe never writes knowledge: load the store under the policy it was created with
            have = json.loads(rj.read_text()).get("write_policy", "off")
            cfg = dataclasses.replace(cfg, knowledge_write_policy=have)
        shutil.copytree(arm["base"], root, symlinks=True, ignore=shutil.ignore_patterns("episodes", "*.log"))
        (root / "episodes").mkdir(exist_ok=True)
        if (root / "ckpt" / "state.json").exists():
            swm = SWMv2.load(root, config=cfg, **kw)
        else:  # a base without a checkpoint (the notes baseline keeps only notes.md)
            swm = SWMv2(root, cfg, **kw)
    else:
        swm = SWMv2(root, cfg, **kw)
    if swm.l1 is not None or swm.l2 is not None:
        raise RuntimeError("learner must be off in probes")
    if p.system.get("skills") == "auto" and arm["base"]:
        bind_skills(swm, dev, run_id or "p3x_dev_fake", fake)
    return swm


def run_one(item: dict[str, Any], arm: dict[str, Any], a: argparse.Namespace, llms: dict[str, Any]) -> dict[str, Any]:
    from swm2.envs.ab import ABDev
    root = Path(a.work) / f"s{a.shard}_{arm['name']}_r{item['rep']}_p{item['pos']:02d}"
    t0 = time.time()
    row: dict[str, Any] = {"unit": item["unit"], "rep": item["rep"], "pos": item["pos"], "ref": item["ref"],
                           "arm": arm["name"], "shard": a.shard}
    dev = ABDev([item["ref"]])
    swm = make_probe_system(arm, root, llms, dev, a.run_id, a.fake)
    try:
        rec = swm.step(dev, item["ref"], learn=False)
        tr = json.loads(Path(rec["trace_path"]).read_text())
        ctl_log = root / "control" / "utilization.jsonl"
        ctl = [json.loads(x) for x in ctl_log.read_text().splitlines()] if ctl_log.exists() else []
    finally:
        swm.close()
    if tr.get("stopped") == "error":
        # the executor's model call failed (network / provider): an infrastructure failure, not a scored attempt.
        # Recorded as a non-ok row so that a resume re-runs the unit; never counted in an arm's mean.
        shutil.rmtree(root, ignore_errors=True)
        row.update(status="infra_error", error=str(tr.get("final", ""))[:300], actions=len(tr.get("transitions", [])))
        return row
    trs = tr.get("transitions", [])
    acts = [t.get("action") for t in trs]
    shown = [it for d in ctl for it in (d.get("selected") or [])]
    follow = follow_counts(ctl)
    row.update(status="ok", score=float(rec["feedback"]["score"]), success=bool(rec["feedback"]["success"]),
               stopped=tr.get("stopped"), actions=len(acts), api_search=sum(1 for x in acts if x == "api_search"),
               errors=sum(1 for t in trs if not t.get("ok")), tool_calls=len(tr.get("tool_calls", []) or []),
               skill_calls=sum(1 for c in (tr.get("tool_calls") or []) if str(c.get("name", "")).startswith("skill__")),
               recall_calls=sum(1 for c in (tr.get("tool_calls") or []) if c.get("name") == "recall"),
               ctl_decisions=len(ctl), ctl_items=len(shown),
               ctl_kinds=sorted({str(it.get("kind")) for it in shown}),
               ctl_followed=follow["followed"], ctl_ignored=follow["ignored"],
               ctl_unassessed=follow["unassessed"],
               usage=(rec.get("usage_delta") or {}).get("executor"), seconds=round(time.time() - t0, 1))
    tdir = Path(a.out) / "traces" / arm["name"]
    tdir.mkdir(parents=True, exist_ok=True)
    with gzip.open(tdir / f"r{item['rep']}_{item['ref']}.json.gz", "wt") as f:
        json.dump({"trace": tr, "control": ctl}, f, default=str)
    shutil.rmtree(root, ignore_errors=True)
    return row


def cmd_probe(a: argparse.Namespace, arms: list[dict[str, Any]]) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_p = out / f"rows_shard{a.shard}.jsonl"
    log = logger(out / f"shard{a.shard}.log")
    done = set()
    if rows_p.exists():
        for line in rows_p.read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "ok":
                done.add((r["unit"], r["arm"]))
    by_name = {x["name"]: x for x in arms}
    live = None if a.fake else live_llms(a.run_id, a.cap, log)
    pl = plan(arms, a.reps)
    sha = hashlib.sha256(json.dumps([pl, arms], sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(json.dumps({"arms": arms, "reps": a.reps, "sha256": sha}, indent=1))
    items = [p for p in pl if p["unit"] % a.nshards == a.shard]
    if a.limit:
        items = items[: a.limit]
    log(f"start shard {a.shard}/{a.nshards}: {len(items)} units x {len(arms)} arms, fake={a.fake}, cap={a.cap}")
    from swm.llm import BudgetExceeded
    for it in items:
        for name in it["order"]:
            if (it["unit"], name) in done:
                continue
            base = {"unit": it["unit"], "rep": it["rep"], "pos": it["pos"], "ref": it["ref"], "arm": name,
                    "shard": a.shard}
            try:
                row = run_one(it, by_name[name], a, live if live is not None else fake_llms(False))
            except BudgetExceeded as e:
                with open(rows_p, "a") as f:
                    f.write(json.dumps({**base, "status": "aborted_cap", "error": str(e)[:300]}) + "\n")
                log(f"cap reached: stop ({e})")
                return 3
            except Exception as e:  # noqa: BLE001 -- recorded; the unit is then incomplete for this arm
                import traceback
                row = {**base, "status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}",
                       "tb": traceback.format_exc()[-1500:]}
            with open(rows_p, "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            log(f"unit {it['unit']} rep {it['rep']} {it['ref']} {name}: {row.get('status')} score={row.get('score')} "
                f"items={row.get('ctl_items')} ({row.get('seconds')}s) {row.get('error', '')}")
    log("shard done")
    return 0


# ------------------------------------------------------------------------------------------------ utilization
def follow_counts(ctl: list[dict[str, Any]]) -> dict[str, int]:
    """followed / ignored / unassessed items of one episode. The flag lives in the controller's OUTCOME records
    (``type == "outcome"``, one per shown item), not in the ``selected`` lists of its decision records."""
    out = {"followed": 0, "ignored": 0, "unassessed": 0}
    for o in ctl:
        if isinstance(o, dict) and o.get("type") == "outcome":
            k = o.get("outcome") if o.get("outcome") in out else \
                ("followed" if o.get("followed") is True else "ignored" if o.get("followed") is False else "unassessed")
            out[k] += 1
    return out


def utilization(out_dir: str | Path) -> dict[str, Any]:
    """Per arm, from the saved probe traces ``<out>/traces/<arm>/*.json.gz`` (``{"trace", "control"}``): items
    shown by kind, followed / ignored / unassessed counts, and the mean score of the episodes in which at least
    one shown item was followed against those in which none was. OBSERVATIONAL: which episodes follow an item is
    not randomized (an item is followed more often where it fits), so the score difference is not an effect."""
    arms: dict[str, Any] = {}
    for d in sorted(p for p in (Path(out_dir) / "traces").glob("*") if p.is_dir()):
        kinds: dict[str, dict[str, int]] = {}
        tot = {"followed": 0, "ignored": 0, "unassessed": 0}
        with_f: list[float] = []
        without: list[float] = []
        nothing: list[float] = []
        n = 0
        for f in sorted(d.glob("*.json.gz")):
            try:
                with gzip.open(f, "rt") as fh:
                    rec = json.load(fh)
            except (OSError, ValueError):
                continue
            n += 1
            ctl = [x for x in rec.get("control") or [] if isinstance(x, dict)]
            score = float(((rec.get("trace") or {}).get("feedback") or {}).get("score") or 0.0)
            outs = [o for o in ctl if o.get("type") == "outcome"]
            for o in outs:
                k = kinds.setdefault(str(o.get("kind")), {"shown": 0, "followed": 0, "ignored": 0, "unassessed": 0})
                k["shown"] += 1
                c = follow_counts([o])
                for key, v in c.items():
                    k[key] += v
                    tot[key] += v
            (nothing if not outs else with_f if any(o.get("followed") is True for o in outs) else without).append(score)

        def mean(v: list[float]) -> float | None:
            return round(sum(v) / len(v), 4) if v else None
        arms[d.name] = {"episodes": n, "items_shown": sum(k["shown"] for k in kinds.values()),
                        "shown_by_kind": dict(sorted(kinds.items())), **tot,
                        "episodes_any_item_followed": {"n": len(with_f), "mean_score": mean(with_f)},
                        "episodes_items_shown_none_followed": {"n": len(without), "mean_score": mean(without)},
                        "episodes_nothing_shown": {"n": len(nothing), "mean_score": mean(nothing)}}
    return {"out": str(out_dir), "basis": "OBSERVATIONAL (not an effect size): following is not randomized; an item "
                                          "is followed more often in episodes where it fits",
            "per_arm": arms}


def cmd_utilization(a: argparse.Namespace) -> int:
    rep = utilization(a.out)
    Path(a.out, "utilization.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0 if rep["per_arm"] else 1


# ------------------------------------------------------------------------------------------------ analyze
def boot_cluster(by_task: dict[str, list[float]], n: int = 4000, seed: int = 0) -> list[float] | None:
    xs = [sum(v) / len(v) for v in by_task.values() if v]
    if not xs:
        return None
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return [round(sum(xs) / len(xs), 4), round(bs[int(0.025 * n)], 4), round(bs[int(0.975 * n) - 1], 4), len(xs)]


def cmd_analyze(a: argparse.Namespace) -> int:
    rows: dict[tuple[str, int, str], dict[str, Any]] = {}
    n_err = 0
    for d in [a.out, *a.also]:
        for p in sorted(glob.glob(str(Path(d) / "rows_shard*.jsonl"))):
            for line in open(p):
                r = json.loads(line)
                if r.get("status") == "ok":
                    rows[(r["arm"], r["rep"], r["ref"])] = r
                elif d == a.out:
                    n_err += 1
    names = sorted({k[0] for k in rows})

    def mean(arm: str, f: Any) -> float | None:
        v = [f(r) for k, r in rows.items() if k[0] == arm]
        v = [x for x in v if x is not None]
        return round(sum(v) / len(v), 4) if v else None

    per_arm = {n: {"n": sum(1 for k in rows if k[0] == n), "score": mean(n, lambda r: r["score"]),
                   "success": mean(n, lambda r: float(r["success"])), "actions": mean(n, lambda r: r["actions"]),
                   "api_search": mean(n, lambda r: r.get("api_search")), "errors": mean(n, lambda r: r.get("errors")),
                   "capped": mean(n, lambda r: float(r.get("stopped") != "final")),
                   "ctl_items": mean(n, lambda r: r.get("ctl_items")),
                   "ctl_followed": mean(n, lambda r: r.get("ctl_followed")),
                   "skill_calls": mean(n, lambda r: r.get("skill_calls")),
                   "prompt_tokens": mean(n, lambda r: (r.get("usage") or {}).get("prompt_tokens")),
                   "cost_usd": mean(n, lambda r: (r.get("usage") or {}).get("cost_usd"))} for n in names}
    pairs = {}
    for x, y in itertools.combinations(names, 2):
        for key in ("score", "success"):
            bt: dict[str, list[float]] = {}
            for (arm, rep, ref), r in rows.items():
                if arm == x and (y, rep, ref) in rows:
                    bt.setdefault(ref, []).append(float(r[key]) - float(rows[(y, rep, ref)][key]))
            pairs[f"{x}-{y}:{key}"] = boot_cluster(bt)
    summary = {"dirs": [a.out, *a.also], "non_ok_rows_in_out": n_err, "per_arm": per_arm,
               "paired_diff_cluster_ci95": pairs}
    Path(a.out, "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["learn", "probe", "analyze", "utilization"])
    ap.add_argument("--preset", default="R2")
    ap.add_argument("--root", default="")
    ap.add_argument("--stream", default="0:40")
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--cap", type=float, default=0.10)
    ap.add_argument("--out", default="")
    ap.add_argument("--work", default="")
    ap.add_argument("--also", nargs="*", default=[])
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--learner", default="ds", choices=["ds", "opus"], help="learn: the post-task learner model")
    ap.add_argument("--learner-cap", type=float, default=0.0, help="learn --learner opus: USD cap (anthropic)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    a.work = a.work or (str(Path(a.out) / "work") if a.out else "")
    if a.cmd == "learn":
        return cmd_learn(a)
    if a.cmd == "probe":
        return cmd_probe(a, [parse_arm(x) for x in a.arms])
    if a.cmd == "utilization":
        return cmd_utilization(a)
    return cmd_analyze(a)


if __name__ == "__main__":
    raise SystemExit(main())
