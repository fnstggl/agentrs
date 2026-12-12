"""ServeLearnBench transition extractor (development scenarios only, agent-visible fields only).

Input: result rows written by ``experiments/run_slb.py`` (``results/slb/<run>/rows.jsonl`` or the retention chain's
``p*_<scenario>.jsonl``). Each JSON row is **projected immediately** onto the fields a learner may see under the SLB
protocol -- ``instruction``, ``timestamp``, ``record`` (the episode record text, which ends with the score line on
serving episodes), ``reward`` and ``phase`` -- and nothing else is read. In particular ``task_id``, ``family``,
``slice``, ``category``, ``tier``, ``answer_detail`` and ``trace`` (which carries the executor's private reasoning
and raw tool-call ids) are never used. Only ``phase == "serving"`` episodes are used: the learner receives serving
results through ``Method.update``; test episodes give no feedback to anyone (F1 §4).

The record is parsed with v1's parser ``swm.adapters.servelearn.parse_record``. That module imports
``servelearnbench`` at import time; outside the ServeLearnBench venv we import it with throw-away stub modules for
``servelearnbench.protocol/methods`` (the parser itself uses neither) and drop the stubs afterwards.

Allowed scenarios: banking_l1, banking_l2, retail_l1 (P2 brief). Anything else raises.

Each episode becomes a list of :class:`Transition` (state features from :class:`EpisodeState`, outcome ``status``,
``shape`` and ``effect:*``). The episode's scalar feedback becomes outcome ``reward`` on its **decision
transition**: the last state-changing tool call, or ``finish`` when the agent changed nothing (a refusal/answer).
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import re
import sys
import types
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from .features import EpisodeState, classify_obs, is_read_action
from .records import Transition

ALLOWED_SCENARIOS = ("banking_l1", "banking_l2", "retail_l1")
VISIBLE_FIELDS = ("instruction", "timestamp", "record", "reward", "phase")
_TS_RE = re.compile(r"Current timestamp:\s*(\d+)")
_SCORE_RE = re.compile(r"^Score:\s*(\d+(?:\.\d+)?)/100\.?\s*$", re.M)


def load_parse_record() -> tuple[Callable[[str], list[dict[str, Any]]], str]:
    """Return v1's ``parse_record`` (and how it was loaded)."""
    try:
        mod = importlib.import_module("swm.adapters.servelearn")
        return mod.parse_record, "swm.adapters.servelearn (real servelearnbench)"
    except ImportError:
        pass
    stub_names = ["servelearnbench", "servelearnbench.protocol", "servelearnbench.methods"]
    saved = {n: sys.modules.get(n) for n in stub_names + ["swm.adapters.servelearn"]}
    try:
        pkg = types.ModuleType("servelearnbench")
        proto = types.ModuleType("servelearnbench.protocol")
        meth = types.ModuleType("servelearnbench.methods")

        class _Stub:  # stands in for EpisodeResult / Method; never instantiated by parse_record
            pass

        meth.EpisodeResult = _Stub
        meth.Method = _Stub
        pkg.protocol, pkg.methods = proto, meth
        sys.modules.update({"servelearnbench": pkg, "servelearnbench.protocol": proto,
                            "servelearnbench.methods": meth})
        sys.modules.pop("swm.adapters.servelearn", None)
        mod = importlib.import_module("swm.adapters.servelearn")
        return mod.parse_record, "swm.adapters.servelearn (imported with servelearnbench stubs)"
    finally:
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


@dataclasses.dataclass
class Episode:
    id: str
    t: int
    instruction: str
    record: str
    reward: float | None
    source: dict[str, Any]


def read_rows(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield rows projected onto VISIBLE_FIELDS (plus the run's scenario from its config header)."""
    scenario = None
    with Path(path).open() as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            if "config" in row and "record" not in row:
                scenario = row["config"].get("scenario")
                continue
            vis = {k: row.get(k) for k in VISIBLE_FIELDS}
            vis["_scenario"] = row.get("scenario", scenario)
            vis["_row"] = n
            del row
            yield vis


def episodes_from_rows(path: str | Path, run: str, scenario: str) -> list[Episode]:
    if scenario not in ALLOWED_SCENARIOS:
        raise ValueError(f"scenario {scenario!r} is not an allowed development scenario {ALLOWED_SCENARIOS}")
    eps = []
    for r in read_rows(path):
        if r["_scenario"] != scenario:
            if r["_scenario"] not in ALLOWED_SCENARIOS:
                raise ValueError(f"row of disallowed scenario {r['_scenario']!r} in {path}")
            continue
        if r["phase"] != "serving" or not r.get("record"):
            continue
        rec = r["record"]
        m = _SCORE_RE.search(rec)
        reward = float(m.group(1)) / 100.0 if m else (float(r["reward"]) if r.get("reward") is not None else None)
        t = r.get("timestamp")
        if t is None:
            mt = _TS_RE.search(r.get("instruction") or rec)
            t = int(mt.group(1)) if mt else r["_row"]
        eps.append(Episode(id=f"{run}:t{t}:r{r['_row']}", t=int(t), instruction=r.get("instruction") or "",
                           record=rec, reward=reward, source={"file": str(path), "row": r["_row"], "run": run}))
    eps.sort(key=lambda e: (e.t, e.source["row"]))
    return eps


def transitions_from_episode(ep: Episode, parse: Callable[[str], list[dict[str, Any]]], env: str = "slb"
                             ) -> list[Transition]:
    st = EpisodeState(t=ep.t)
    steps = parse(ep.record)
    trs: list[Transition] = []
    for k, s in enumerate(steps):
        action, args, obs = s["action"], s["args"], s.get("obs") or ""
        if not isinstance(args, dict):
            args = {"_raw": str(args)[:200]}
        q = st.query(action, args)
        outcome: dict[str, Any] = {}
        if action != "finish":
            status, shape, _ = classify_obs(obs)
            outcome["status"] = status
            outcome["shape"] = shape
            effects = st.observe(action, args, obs)
            if effects:
                if is_read_action(action):  # a read revealed a change: attribute it to the last write that
                    for prev in reversed(trs):  # referenced the changed entity (deferred effect)
                        if not is_read_action(prev.action) and prev.action != "finish":
                            for ek, evv in effects.items():
                                prev.outcome.setdefault(ek, evv)
                            break
                else:
                    outcome.update(effects)
        trs.append(Transition(id=f"{ep.id}:s{k}", episode=ep.id, step=k, action=action, args=args, pre=q.pre,
                              outcome=outcome, t=ep.t, obs=obs[:2000] if action == "read_docs" else obs[:300],
                              env=env, source=dict(ep.source, step=k)))
    if ep.reward is not None and trs:
        writes = [tr for tr in trs if not is_read_action(tr.action) and tr.action != "finish"]
        if writes:
            dec = writes[-1]
        else:
            fins = [tr for tr in trs if tr.action == "finish"]
            dec = fins[-1] if fins else trs[-1]
        dec.outcome["reward"] = ep.reward
        dec.source["decision"] = True
        dec.source["n_writes"] = len(writes)
    return trs


def extract(path: str | Path, run: str, scenario: str, parse: Callable | None = None) -> list[Transition]:
    parse = parse or load_parse_record()[0]
    out: list[Transition] = []
    for ep in episodes_from_rows(path, run, scenario):
        out += transitions_from_episode(ep, parse, env=f"slb/{scenario}")
    return out


def discover_runs(results_root: str | Path, scenario: str) -> list[tuple[str, Path]]:
    """Non-oracle runs of a development scenario. Oracle runs are excluded: their executor was given the hidden
    policy text, so their action choices carry hidden information even though their records are visible."""
    root = Path(results_root)
    out = []
    if scenario in ("banking_l1", "banking_l2"):
        pref = {"banking_l1": "slb_b1", "banking_l2": "slb_b2"}[scenario]
        for d in sorted((root / "slb").glob(f"{pref}*")):
            if "oracle" in d.name or not (d / "rows.jsonl").exists():
                continue
            m = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {}
            if m.get("scenario") not in (None, scenario) or m.get("method") == "oracle":
                continue
            out.append((d.name, d / "rows.jsonl"))
    elif scenario == "retail_l1":
        for d in sorted((root / "slb_chain").glob("*")):
            p = d / "p2_retail_l1.jsonl"
            if p.exists():
                out.append((d.name, p))
    else:
        raise ValueError(scenario)
    return out


def main(argv: Iterable[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rows")
    ap.add_argument("--scenario", required=True, choices=ALLOWED_SCENARIOS)
    ap.add_argument("--run", default="run")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(list(argv) if argv is not None else None)
    parse, how = load_parse_record()
    trs = extract(a.rows, a.run, a.scenario, parse)
    with open(a.out, "w") as f:
        for tr in trs:
            f.write(json.dumps(tr.to_dict(), default=str) + "\n")
    print(f"{len(trs)} transitions -> {a.out} (parser: {how})")


if __name__ == "__main__":
    main()
