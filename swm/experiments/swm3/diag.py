"""SWM3 transfer diagnostics: frozen probe arms, each probe from a pristine copy (nothing carries between probes).

An arm is ``name=kind[:base][@turns[/actions]]`` with kind in {plain, fresh, learned}:
  plain    no SWM plugins, no memory tools (round2.plain_config)
  fresh    SWM harness with empty stores
  learned  copy of the saved system at ``base`` (knowledge repo + checkpoint)
All arms: L1, L2, L3 off, no learner LLM, ``learn=False``; same executor (ds-flash, thinking off). ``@20/40`` caps
the executor at 20 turns / 40 actions; without it the environment protocol applies (AB: 50 turns).

Probes: sales dev tasks S[52:87] (the set every A run used). Order: repetition-major; task order and arm order
within a task seeded by SEED + rep. Sharding by unit index; resume skips finished (unit, arm) rows.

    plan    --arms ... --reps N                      print plan sha (no calls)
    run     --arms ... --reps N --shard i --nshards n --run-id p3x_diag_<name>_<date> --cap USD [--fake]
    analyze --arms ... --reps N                      summary.json: arm means, all pairwise cluster-bootstrap CIs
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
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


def probes() -> list[str]:
    from swm2.envs.ab import dev_task_names
    names = sorted(x for x in dev_task_names() if x.startswith("sales."))
    random.Random(0).shuffle(names)
    if len(names) != 87:
        raise SystemExit(f"expected 87 sales dev tasks, found {len(names)}")
    return names[52:87]


def parse_arm(spec: str) -> dict[str, Any]:
    name, rest = spec.split("=", 1)
    turns = actions = None
    if "@" in rest:
        rest, b = rest.rsplit("@", 1)
        t, _, ac = b.partition("/")
        turns, actions = int(t), (int(ac) if ac else None)
    kind, _, base = rest.partition(":")
    if kind not in ("plain", "fresh", "learned") or (kind == "learned") != bool(base):
        raise SystemExit(f"bad arm {spec!r}")
    return {"name": name, "kind": kind, "base": base or None, "max_turns": turns, "max_actions": actions}


def plan(arms: list[dict[str, Any]], reps: int) -> list[dict[str, Any]]:
    out = []
    for rep in range(1, reps + 1):
        rng = random.Random(SEED + rep)
        tasks = probes()
        rng.shuffle(tasks)
        for pos, ref in enumerate(tasks):
            order = [a["name"] for a in arms]
            rng.shuffle(order)
            out.append({"unit": len(out), "rep": rep, "pos": pos, "ref": ref, "order": order})
    return out


def plan_sha(p: list[dict[str, Any]], arms: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps([p, arms], sort_keys=True).encode()).hexdigest()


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
                    if r.get("run_id") == self.run_id:
                        tot += float(r.get("cost_usd", 0.0))
        return tot

    def chat(self, messages: Any, **kw: Any) -> Any:
        from swm.llm import BudgetExceeded, _deepseek_is_peak
        while _deepseek_is_peak():
            self.log("peak hour: waiting")
            time.sleep(60)
        if self._n % 10 == 0:  # the ledger is large; re-read every 10 calls (overshoot bounded by ~10 calls)
            self._spend = self.spend()
        self._n += 1
        if self._spend >= self.cap:
            raise BudgetExceeded(f"run {self.run_id} reached cap ${self.cap:.2f} (ledger ${self._spend:.4f})")
        return self.llm.chat(messages, **kw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.llm, name)


def stored_config(base: Path) -> Any:
    from swm2.core import SWMConfig
    st = json.loads((base / "ckpt" / "state.json").read_text())
    names = {f.name for f in dataclasses.fields(SWMConfig)}
    return SWMConfig(**{k: v for k, v in st["config"].items() if k in names}), st


def make_system(arm: dict[str, Any], ref_base: Path, root: Path, executor: Any) -> Any:
    """``ref_base``: the saved system whose stored config every arm shares (so arms differ only by design)."""
    from swm2.core import SWMv2
    from swm2.envs.ab import ab_is_read
    if root.exists():
        shutil.rmtree(root)
    base = Path(arm["base"]) if arm["base"] else ref_base
    cfg, st = stored_config(base if arm["kind"] == "learned" else ref_base)
    cfg = dataclasses.replace(cfg, l1=False, l2=False, l3_every=0)
    # always set both: a stored config may carry its own cap (the round-1 system stores 20/40); an arm without
    # "@..." means the environment protocol, i.e. no override (None)
    cfg = dataclasses.replace(cfg, max_turns=arm["max_turns"], max_actions=arm["max_actions"])
    if arm["kind"] == "plain":
        cfg = dataclasses.replace(cfg, use_knowledge_plugin=False, use_wm_plugin=False, wm_predict_tool=False,
                                  procedures=False, in_task_learning=False)
    if arm["kind"] == "learned":
        root.mkdir(parents=True)
        shutil.copytree(base / "knowledge", root / "knowledge", symlinks=True)
        shutil.copytree(base / "ckpt", root / "ckpt", symlinks=True)
        swm = SWMv2.load(root, config=cfg, executor_llm=executor, skills=None, is_read=ab_is_read)
        if swm.repo.head != st["repo_head"]:
            raise RuntimeError("learned copy does not start at the base checkpoint head")
    else:
        swm = SWMv2(root, cfg, executor_llm=executor, skills=None, is_read=ab_is_read)
        swm.state["t"] = json.loads((ref_base / "ckpt" / "state.json").read_text())["t"]
    if swm.l1 is not None or swm.l2 is not None:
        raise RuntimeError("learner must be off")
    return swm


def run_one(item: dict[str, Any], arm: dict[str, Any], a: argparse.Namespace, executor: Any) -> dict[str, Any]:
    from swm2.envs.ab import ABDev
    root = Path(a.work) / f"s{a.shard}_{arm['name']}_r{item['rep']}_p{item['pos']:02d}"
    t0 = time.time()
    row: dict[str, Any] = {"unit": item["unit"], "rep": item["rep"], "pos": item["pos"], "ref": item["ref"],
                           "arm": arm["name"], "shard": a.shard}
    swm = make_system(arm, Path(a.ref_base), root, executor)
    try:
        rec = swm.step(ABDev([item["ref"]]), item["ref"], learn=False)
        tr = json.loads(Path(rec["trace_path"]).read_text())
    finally:
        swm.close()
    kn, wm = tr.get("knowledge", {}) or {}, tr.get("wm", {}) or {}
    tc = tr.get("tool_calls", []) or []
    acts = [t.get("action") for t in tr.get("transitions", [])]
    row.update(status="ok", score=float(rec["feedback"]["score"]), success=bool(rec["feedback"]["success"]),
               stopped=tr.get("stopped"), actions=len(acts), api_search=sum(1 for x in acts if x == "api_search"),
               errors=sum(1 for t in tr.get("transitions", []) if not t.get("ok")),
               knowledge_pulls=len(kn.get("pulls", [])), briefing_tokens=(kn.get("package") or {}).get("tokens"),
               wm_predict_calls=len(wm.get("predict_calls", [])), notes=len(tr.get("notes", [])),
               tool_calls=len(tc), usage=(rec.get("usage_delta") or {}).get("executor"),
               seconds=round(time.time() - t0, 1))
    tdir = Path(a.out) / "traces" / arm["name"]
    tdir.mkdir(parents=True, exist_ok=True)
    with gzip.open(tdir / f"r{item['rep']}_{item['ref']}.json.gz", "wt") as f:
        json.dump(tr, f, default=str)
    shutil.rmtree(root, ignore_errors=True)
    return row


def cmd_run(a: argparse.Namespace, arms: list[dict[str, Any]]) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_p = out / f"rows_shard{a.shard}.jsonl"
    logf = open(out / f"shard{a.shard}.log", "a")

    def log(msg: str) -> None:
        logf.write(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} {msg}\n")
        logf.flush()

    done = set()
    if rows_p.exists():
        for line in rows_p.read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "ok":
                done.add((r["unit"], r["arm"]))
    by_name = {x["name"]: x for x in arms}
    if a.fake:
        executor = None
    else:
        from swm.llm import DEFAULT_LEDGER, LLMClient
        ledger = Path(os.environ.get("SWM_COST_LEDGER", ""))
        if not ledger.is_file() or DEFAULT_LEDGER != ledger:
            raise SystemExit("refused: SWM_COST_LEDGER must name the track ledger file")
        if not a.run_id.startswith("p3x_diag_"):
            raise SystemExit("refused: run id must start with p3x_diag_")
        executor = Guard(LLMClient("ds-flash", run_id=a.run_id, run_cap_usd=a.cap, thinking=False), a.run_id,
                         a.cap, ledger, log)
    pl = plan(arms, a.reps)
    (out / "plan.json").write_text(json.dumps({"arms": arms, "reps": a.reps, "sha256": plan_sha(pl, arms)}, indent=1))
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
                if a.fake:
                    from swm2.core.fakes import ScriptedABExecutor
                    row = run_one(it, by_name[name], a, ScriptedABExecutor())
                else:
                    row = run_one(it, by_name[name], a, executor)
            except BudgetExceeded as e:
                with open(rows_p, "a") as f:
                    f.write(json.dumps({**base, "status": "aborted_cap", "error": str(e)[:300]}) + "\n")
                log(f"cap reached: stop ({e})")
                return 0
            except Exception as e:  # noqa: BLE001 -- recorded; the unit is then incomplete for this arm
                row = {**base, "status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}"}
            with open(rows_p, "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            log(f"unit {it['unit']} rep {it['rep']} {it['ref']} {name}: {row.get('status')} "
                f"score={row.get('score')} stopped={row.get('stopped')} ({row.get('seconds')}s) {row.get('error', '')}")
    log("shard done")
    return 0


def boot_cluster(by_task: dict[str, list[float]], n: int = 4000, seed: int = 0) -> list[float] | None:
    """Mean of per-task mean differences; tasks resampled (repetitions of a task stay together)."""
    xs = [sum(v) / len(v) for v in by_task.values() if v]
    if not xs:
        return None
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return [round(sum(xs) / len(xs), 4), round(bs[int(0.025 * n)], 4), round(bs[int(0.975 * n) - 1], 4)]


def cmd_analyze(a: argparse.Namespace, arms: list[dict[str, Any]]) -> int:
    out = Path(a.out)
    rows = [json.loads(x) for p in sorted(out.glob("rows_shard*.jsonl")) for x in p.read_text().splitlines()]
    ok: dict[tuple[int, str], dict[str, Any]] = {}
    for r in rows:
        if r.get("status") == "ok":
            ok[(r["unit"], r["arm"])] = r
    names = [x["name"] for x in arms]
    pl = plan(arms, a.reps)
    complete = [p for p in pl if all((p["unit"], n) in ok for n in names)]  # only units finished in every arm

    def mean(arm: str, f: Any) -> float | None:
        v = [f(ok[(p["unit"], arm)]) for p in complete]
        v = [x for x in v if x is not None]
        return round(sum(v) / len(v), 4) if v else None

    per_arm = {n: {"score": mean(n, lambda r: r["score"]), "success": mean(n, lambda r: float(r["success"])),
                   "actions": mean(n, lambda r: r["actions"]), "api_search": mean(n, lambda r: r["api_search"]),
                   "errors": mean(n, lambda r: r["errors"]), "pulls": mean(n, lambda r: r["knowledge_pulls"]),
                   "capped": mean(n, lambda r: float(r.get("stopped") != "final")),
                   "prompt_tokens": mean(n, lambda r: (r.get("usage") or {}).get("prompt_tokens")),
                   "cost_usd": mean(n, lambda r: (r.get("usage") or {}).get("cost_usd"))} for n in names}
    pairs = {}
    for x, y in itertools.combinations(names, 2):
        for key in ("score", "success"):
            by_task: dict[str, list[float]] = {}
            for p in complete:
                by_task.setdefault(p["ref"], []).append(float(ok[(p["unit"], x)][key]) - float(ok[(p["unit"], y)][key]))
            pairs[f"{x}-{y}:{key}"] = boot_cluster(by_task)
    summary = {"arms": arms, "plan_sha256": plan_sha(pl, arms), "units_planned": len(pl), "units_complete": len(complete),
               "rows": {"ok": len(ok), "error": sum(1 for r in rows if r.get("status") == "error"),
                        "aborted_cap": sum(1 for r in rows if r.get("status") == "aborted_cap")},
               "per_arm": per_arm, "paired_diff_cluster_ci95": pairs,
               "per_task": {p["ref"] + f"#r{p['rep']}": {n: ok[(p["unit"], n)]["score"] for n in names} for p in complete}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("units_complete", "rows", "per_arm", "paired_diff_cluster_ci95")}, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "analyze"])
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--ref-base", required=True, help="saved system whose stored config all arms share")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--cap", type=float, default=0.10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    a.work = a.work or str(Path(a.out) / "work")
    arms = [parse_arm(x) for x in a.arms]
    if a.cmd == "plan":
        p = plan(arms, a.reps)
        print(json.dumps({"n_units": len(p), "arms": arms, "plan_sha256": plan_sha(p, arms)}, indent=1))
        return 0
    return cmd_run(a, arms) if a.cmd == "run" else cmd_analyze(a, arms)


if __name__ == "__main__":
    raise SystemExit(main())
