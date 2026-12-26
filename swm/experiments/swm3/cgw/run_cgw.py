"""Drive the UNCHANGED SWM learner (swm2.carc.ensemble.EnsembleCarcLearner) on compositional grid worlds.

    run_cgw.py stream --name N --set S1|S2 [--per 3]          learning stream over the set's training families
    run_cgw.py test   --name N --state empty|<state.json> --kinds comp,param --sets S1,S2 [--gml <mechs.json>]
                      [--part i --nparts n] [--rep r]
    run_cgw.py fake-check                                      plumbing with a scripted proposer ($0)

Protocol (as Continual-ARC): the learner sees only grids; buying an example costs 1, a wrong answer 1, an unsolved
instance 16 (attempt cap 8, example cap 8); learner settings are the f200_ours ones, Haiku only (no escalation).
Frozen tests restore the state before every instance (state hash checked). Model calls go through the session's
guarded client (group p3x_cgw). Raw logs: /home/user/carc/cgw/<name>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "transfer"))
import common  # noqa: E402

from worlds import instance  # noqa: E402
sys.path.insert(0, str(HERE / "review"))
from design_v2 import design_checked as design  # noqa: E402  (review: admissibility filters F0-F4)

OUT = Path("/home/user/carc/cgw")
F200 = dict(k=5, min_agree=3, max_calls=20, max_buy=5, first_demos=2, max_tokens=16000, posthoc_calls=10, parallel=5)
ATTEMPT_CAP, DEMO_CAP, BUDGET = 8, 8, 16.0


def sha(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


def make_llm(name: str, cap: float, fake: bool):
    if fake:
        from swm2.carc.learner import FakeLLM
        return FakeLLM()
    from swm2.carc.budget import GuardedChat
    from swm2.llm_anthropic import AnthropicChat
    inner = AnthropicChat("claude-haiku-5-5", run_id=f"p3x_cgw_{name}", run_cap_usd=cap, timeout_s=900.0)
    inner._fallbacks = False
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return GuardedChat(inner, common.BUDGET, d / "calls.jsonl", group="p3x_cgw", group_cap=float(os.environ.get("CGW_CAP", "30")))


def play(L, fam, seed: int, step: int, log) -> dict:
    """One instance: demos and the test pair are drawn from the family with instance seed ``seed``."""
    from continual_arc.env import DemosFeedback, GiveUp, RequestDemos, Submit, SubmitFeedback
    from continual_arc.tasks import Pair
    from swm2.carc import budget as B
    B.CALL_CONTEXT["step"] = step
    tin, tout = instance(fam, 10_000 + seed)
    demos = [instance(fam, 20_000 + seed * 100 + k) for k in range(DEMO_CAP)]
    n_d = wrong = 0
    t0 = time.time()
    calls0 = L.c["llm_calls"]
    usd0 = L.c["cost_usd"]
    solved = False
    for _ in range(200):
        obs = NS(step=step, task_id=fam.fid, input=tin, demo_requests_used=n_d, demo_cap=DEMO_CAP,
                 attempts_used=wrong, attempt_cap=ATTEMPT_CAP)
        act = L.act(obs)
        if isinstance(act, RequestDemos):
            if n_d >= DEMO_CAP:
                L.observe(obs, act, DemosFeedback(pairs=[], refused=True, demo_requests_used=n_d))
                continue
            x, y = demos[n_d]
            n_d += 1
            L.observe(obs, act, DemosFeedback(pairs=[Pair(x, y)], refused=False, demo_requests_used=n_d))
        elif isinstance(act, Submit):
            ok = act.grid == tout
            wrong += 0 if ok else 1
            L.observe(obs, act, SubmitFeedback(correct=ok, valid=True, attempts_used=wrong, failed=wrong >= ATTEMPT_CAP))
            if ok or wrong >= ATTEMPT_CAP:
                solved = ok
                break
        elif isinstance(act, GiveUp):
            break
    L.end_round()
    charge = (n_d + wrong) if solved else BUDGET
    rec = {"step": step, "design": int(os.environ.get("CGW_DESIGN", "-1")), "fid": fam.fid, "set": fam.set, "kind": fam.kind, "solved": solved, "charge": charge,
           "demos": n_d, "wrong": wrong, "calls": int(L.c["llm_calls"] - calls0),
           "usd": round(L.c["cost_usd"] - usd0, 5), "wall": round(time.time() - t0, 1)}
    log(rec)
    return rec


def learner(llm, *, state, learn: bool, gml: str = "", compose: str = ""):
    if compose:
        from swm2.gml.compose import ComposeCarcLearner
        lib = json.loads(Path(compose).read_text())
        return ComposeCarcLearner(llm, library=lib, learn=learn, learn_knowledge=learn, state=state,
                                  restore_on_reset=not learn, **F200)
    if gml:
        from swm2.gml.learner import GMLCarcLearner
        mstate = json.loads(Path(gml).read_text())
        return GMLCarcLearner(llm, mech_state=mstate, learn=learn, learn_knowledge=learn, state=state,
                              restore_on_reset=not learn, **F200)
    from swm2.carc.ensemble import EnsembleCarcLearner
    return EnsembleCarcLearner(llm, learn=learn, learn_knowledge=learn, state=state, restore_on_reset=not learn, **F200)


def cmd_stream(a) -> None:
    fams = [f for f in design(a.design)[a.set] if f.kind == "train"]
    order = [(f, k) for k in range(a.per) for f in fams]
    random.Random(f"stream-{a.set}-{a.design}").shuffle(order)
    llm = make_llm(a.name, a.cap, a.fake)
    L = learner(llm, state=None, learn=True)
    d = OUT / a.name
    d.mkdir(parents=True, exist_ok=True)
    tr = (d / "trace.jsonl").open("a")
    L._log = lambda ev: (tr.write(json.dumps(ev) + "\n"), tr.flush())
    recs = (d / "records.jsonl").open("w")
    snaps = d / "snapshots"
    snaps.mkdir(exist_ok=True)
    met = set()
    for step, (f, k) in enumerate(order):
        if f.fid not in met:
            (snaps / f"f{len(met):02d}_i{step:03d}.json").write_text(json.dumps({"families_met": len(met),
                                                                               "instances_played": step,
                                                                               "stores": L.stores.export()}))
            met.add(f.fid)
        r = play(L, f, seed=k, step=step, log=lambda rec: (recs.write(json.dumps(rec) + "\n"), recs.flush()))
        print(json.dumps(r), flush=True)
    (d / "final-state.json").write_text(json.dumps({"stores": L.stores.export(), "counters": dict(L.c)}))
    print(json.dumps({"stores": L.stores.counts(), "usd": round(L.c["cost_usd"], 4)}), flush=True)


def cmd_test(a) -> None:
    fams = [f for s in a.sets.split(",") for f in design(a.design)[s] if f.kind in a.kinds.split(",")]
    if a.fids:
        fams = [f for f in fams if f.fid in a.fids.split(",")]
    fams = fams[a.part::a.nparts]
    state = None if a.state == "empty" else json.loads(Path(a.state).read_text())["stores"]
    llm = make_llm(a.name, a.cap, a.fake)
    L = learner(llm, state=state, learn=False, gml=a.gml, compose=a.compose)
    want = sha(L.stores.state)
    d = OUT / a.name
    d.mkdir(parents=True, exist_ok=True)
    tr = (d / "trace.jsonl").open("a")
    L._log = lambda ev: (tr.write(json.dumps(ev) + "\n"), tr.flush())
    recs = (d / "records.jsonl").open("a")
    for i, f in enumerate(fams):
        L.reset()
        assert sha(L.stores.state) == want, "state isolation broken"
        r = play(L, f, seed=1000 + a.rep, step=i, log=lambda rec: (recs.write(json.dumps({**rec, "rep": a.rep}) + "\n"),
                                                                   recs.flush()))
        print(json.dumps(r), flush=True)
    meta = {"state_sha256": want, "gml": a.gml, "compose": a.compose, "kinds": a.kinds, "sets": a.sets, "part": a.part, "nparts": a.nparts,
            "rep": a.rep, "code": common.code_hashes(["experiments/swm3/cgw/worlds.py", "experiments/swm3/cgw/run_cgw.py",
                                                "experiments/swm3/cgw/review/design_v2.py"])}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("stream", "test"):
        q = sub.add_parser(n)
        q.add_argument("--name", required=True)
        q.add_argument("--design", type=int, default=0)
        q.add_argument("--cap", type=float, default=5.0)
        q.add_argument("--fake", action="store_true")
        if n == "stream":
            q.add_argument("--set", required=True)
            q.add_argument("--per", type=int, default=3)
        else:
            q.add_argument("--state", required=True)
            q.add_argument("--kinds", default="comp,param")
            q.add_argument("--sets", default="S1,S2")
            q.add_argument("--gml", default="")
            q.add_argument("--compose", default="", help="learned primitive library (swm2.gml.compose) for the live arm")
            q.add_argument("--part", type=int, default=0)
            q.add_argument("--nparts", type=int, default=1)
            q.add_argument("--rep", type=int, default=0)
            q.add_argument("--fids", default="")
    a = p.parse_args()
    os.environ["CGW_DESIGN"] = str(a.design)
    {"stream": cmd_stream, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
