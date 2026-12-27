"""Time per step of the representative workloads, single process, one thread unless OMP_NUM_THREADS says otherwise. Same numbers of steps on every machine.

    PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/swm3/investigation/bench.py [name ...]"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
from swm2.investigation import decide as D, episodes as E, invent as V, investigator as I, nested as N, rule as R  # noqa: E402


def timed(f, n, skip=1):
    for i in range(skip):
        f(i)
    a, c = time.perf_counter(), time.process_time()
    for i in range(skip, skip + n):
        f(i)
    return {"seconds_per_step": round((time.perf_counter() - a) / n, 4), "cpu_seconds_per_step": round((time.process_time() - c) / n, 4), "steps": n}


def investigator(B=32):
    torch.manual_seed(0)
    m, bank = I.Investigator(core="gated", d=192, blocks=4, slots=32, K=4, depth=2), E.Bank("train", ["Ecdat/HI", "Ecdat/Wages", "psych/bfi"])
    o = torch.optim.AdamW(m.parameters(), lr=3e-4)

    def f(i, T=4, n=64):
        ep = I.tensors(E.batch(("bench", i), B, n, 64, 0.5, bank, 0))
        P, w, z = m(ep, 2)
        l = I.mixture(I.logp(I.study(P, z, ep, T, m.K), ep["Xq"], ep, m.K), w, ep["yq"]).mean()
        o.zero_grad()
        l.backward()
        o.step()
    return timed(f, 4)


def practice(deep=0.0, n=20):
    torch.manual_seed(0)
    who = N.Researcher(48)
    p = N.Pupil(who, ("bench",), 16, deep, [N.Researcher(16)], 8)
    P = p.init()
    return timed(lambda i: p.grad(P, i, False), n)


def inventor(world, n=8):
    torch.manual_seed(0)
    net = V.Inventor(ops=world.ops)
    a, c = time.perf_counter(), time.process_time()
    V.practise(net, n, world=world)
    return {"seconds_per_step": round((time.perf_counter() - a) / n, 4), "cpu_seconds_per_step": round((time.process_time() - c) / n, 4), "steps": n}


def twins(n=4):
    torch.manual_seed(0)
    net = D.Policy(D.Twins.FT, D.Twins.FA, answers=4, d=64, blocks=2, depth=2, slots=6)
    a, c = time.perf_counter(), time.process_time()
    D.learn(lambda r, B: D.Twins(r, B, True), net, rounds=n, B=96)
    return {"seconds_per_step": round((time.perf_counter() - a) / n, 4), "cpu_seconds_per_step": round((time.process_time() - c) / n, 4), "steps": n, "step": "round of 96 problems, all branches, 6 updates"}


def problems(n=200):
    bank = E.Bank("train", ["Ecdat/HI", "Ecdat/Wages", "psych/bfi"])
    return dict(timed(lambda i: E.items(("bench", i), 1, 64, 64, 0.5, bank), n), step="one drawn problem (numpy, one core)")


def judge():
    ev, who = N.IndependentEvaluator(999, count=4), N.Researcher(48)
    return dict(timed(lambda i: ev.measure(who, 2), 2, 0), step="evaluator with 4 unseen and 2 near sets of 12")


ALL = {"investigator training step (3.4M parameters, B=32, 4 inner updates)": investigator, "research practice step (B=8 networks, second order)": practice,
       "deep practice step (improving a researcher)": lambda: practice(1.0, 3), "inventor step (B=24, 3 turns)": lambda: inventor(V.Problems), "sequence inventor step": lambda: inventor(V.Sequences, 4),
       "twins round": twins, "problem drawing": problems, "independent evaluation": judge}

if __name__ == "__main__":
    pick = sys.argv[1:]
    for k, f in ALL.items():
        if not pick or any(p in k for p in pick):
            print(json.dumps({k: f()}), flush=True)
