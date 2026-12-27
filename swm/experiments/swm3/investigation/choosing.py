"""Development: how much depends on the order in which tasks are attempted, when nobody sorts them by level (swm2.investigation.agenda)?"""
import time

import numpy as np

from swm2.investigation import agenda as A
from swm2.investigation import ladder as L
from swm2.investigation import meta as M

ORDERS = ("unsolved", "news", "level", "pilot", "learned", "shuffled", "no memory")


def headroom(seed=0, orders=ORDERS, rounds=40):
    t0, W, out = time.time(), L.ladder(seed), {}
    for o in orders:
        t = time.process_time()
        r, _ = A.live(seed, o, W, rounds)
        c = A.curve(r, rounds)
        out[o] = dict(r, cpu_s=round(time.process_time() - t))
        print("agenda", seed, o, "found after 5, 10, 20, 30, 40 rounds", c[[5, 10, 20, 30, 40]].tolist() if rounds >= 40 else c.tolist(), "per level", r["rounds"][-1]["found"], "area", round(float(c.mean()), 2), "attempts on hopeless", sum(k < 1 for q in r["rounds"] for k in q["kinds"]), "candidates", r["rounds"][-1]["candidates"], round(time.time() - t0), "s", flush=True)
    M.save(f"choosing_headroom_{seed}", {"seed": seed, "mechanisms": [[str(t) for t in l] for l in W], "lives": out})
