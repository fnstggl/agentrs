"""R2-CAP check on X2: cost of ledger-backfilled promotion (lace_p) at 1,000+ task shifts.

X2 claims (PROPOSAL §6.2, C-X2-9): one greedy promotion step with exact ledger backfill recovers order-4 mechanisms
"at 1/6 of [lace4's] statistics"; the cost is "a 210 k-integer ledger and ~7.4 M sample-reads" per 100-task run;
F10 concedes sleep cost O(n^2/period).  The "1/6" excludes the ledger.  Here X2's own PromotingLACE (read-only import,
every = 5 tasks, margin 3 nats, max_order 6) is run on X2's own A2 world (order-4 mechanisms, d = 10) for T tasks,
recording per sleep: history size n, candidate groups scored, samples re-read, wall time; and at checkpoints:
statistics, ledger, promotions, held-out accuracy (30 unseen task combinations x 200 samples).
Comparator: lace4 (order-4 dictionary, no ledger) = 951,420 integers, constant in T (X2 SUMMARY.md, A2).
Usage: taskset -c 49 python R2-CAP_on_X2_ledger_promotion_scaling.py [T] [seed]
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../proposals/X2/proto")))
from world import FactoredWorld  # noqa: E402
from lace_promote import PromotingLACE  # noqa: E402

LACE4_INTS = 951_420


class TimedPL(PromotingLACE):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.sleep_log = []

    def sleep(self):
        n = sum(len(x) for x in self.ledgerX)
        b0 = self.backfill_samples
        t0 = time.process_time()
        super().sleep()
        self.sleep_log.append({"task": self.ntask, "n": n, "reads": self.backfill_samples - b0,
                               "cpu_s": time.process_time() - t0, "promotions_total": len(self.promotions)})


def main():
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ckpts = sorted({c for c in (100, 200, 500, 1000, 2000, 5000) if c <= T} | {T})
    w = FactoredWorld(d=10, K=3, A=3, n_parents=3, noise=0.1, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    held = [w.sample_task(rng) for _ in range(30)]
    htest = [w.sample(t, 200, rng) for t in held]
    m = TimedPL(w.card, w.d, w.K, order=3, beta=0.5, every=5)
    fast_cpu = 0.0
    rows = []
    t_start = time.time()
    for t in range(1, T + 1):
        X, Y, _ = w.sample(w.sample_task(rng), 100, rng)
        c0 = time.process_time()
        LACE_update = super(PromotingLACE, m).update   # fast path only (statistics), timed separately
        LACE_update(X, Y)
        fast_cpu += time.process_time() - c0
        # the remaining part of PromotingLACE.update (ledger append, promoted-group counts, sleep) -- replicated
        m.ledgerX.append(X); m.ledgerY.append(Y)
        for j in range(m.d_out):
            for k, (g, C) in enumerate(m.extra[j]):
                m.extra[j][k] = (g, C + m._counts(X, Y[:, j], g))
        m.ntask += 1
        if m.ntask % m.every == 0:
            m.sleep()
        if t in ckpts:
            s = m.state_size()
            acc = float(np.mean([(m.predict(Xh) == Yc).mean() for Xh, _, Yc in htest]))
            tot = s["lazy_ints"] + s["ledger_ints"]
            rows.append({"T": t, "stat_ints": s["lazy_ints"], "ledger_ints": s["ledger_ints"],
                         "total_persistent_ints": tot, "ratio_to_lace4": tot / LACE4_INTS,
                         "backfill_reads_cum": s["backfill_samples"], "promotions": s["promotions"],
                         "sleep_cpu_cum_s": float(sum(e["cpu_s"] for e in m.sleep_log)),
                         "fast_path_cpu_cum_s": fast_cpu, "heldout_acc": acc,
                         "map_group_orders": [len(g) for g in m.map_groups()],
                         "wall_s": time.time() - t_start})
            r = rows[-1]
            print(f"T={t:5d} stats={r['stat_ints']:,} ledger={r['ledger_ints']:,} total/lace4={r['ratio_to_lace4']:.2f} "
                  f"reads={r['backfill_reads_cum']:,} promos={r['promotions']} sleepCPU={r['sleep_cpu_cum_s']:.1f}s "
                  f"fastCPU={fast_cpu:.1f}s held={acc:.3f} orders={r['map_group_orders']}", flush=True)
    # fit reads-per-sleep ~ a * n and extrapolate cumulative reads / sleep CPU to T = 10,000
    L = m.sleep_log
    n = np.array([e["n"] for e in L], float); rd = np.array([e["reads"] for e in L], float)
    cpu = np.array([e["cpu_s"] for e in L], float)
    late = n >= n.max() / 2
    a_reads = float((rd[late] / n[late]).mean()); a_cpu = float(np.polyfit(n[late], cpu[late], 1)[0])
    extrap = {}
    for TT in (1_000, 10_000, 100_000):
        ns = 500.0 * np.arange(1, TT // 5 + 1)
        extrap[TT] = {"cum_backfill_reads": float(a_reads * ns.sum()), "cum_sleep_cpu_s": float(a_cpu * ns.sum()),
                      "ledger_ints": TT * 2100, "total_ints_vs_lace4": (151_950 + TT * 2100) / LACE4_INTS}
    out = {"check": "R2-CAP_on_X2_ledger_promotion_scaling", "T": T, "seed": seed, "rows": rows,
           "sleep_log": L, "reads_per_sleep_per_history_sample": a_reads, "sleep_cpu_per_history_sample_s": a_cpu,
           "crossover_tasks_vs_lace4": (LACE4_INTS - 151_950) / 2100, "extrapolation": extrap,
           "wall_s": time.time() - t_start}
    print(json.dumps({k: out[k] for k in ("reads_per_sleep_per_history_sample", "sleep_cpu_per_history_sample_s",
                                           "crossover_tasks_vs_lace4", "extrapolation")}, indent=1))
    base = os.path.join(HERE, f"R2-CAP_on_X2_ledger_promotion_scaling_T{T}_s{seed}")
    with open(base + ".json.tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(base + ".json.tmp", base + ".json")


if __name__ == "__main__":
    main()
