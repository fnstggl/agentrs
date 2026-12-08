"""R2-CAP check on X2 Exp C (E7, C-X2-11): is the additive hashed count memory an efficient fact store?
DIRECTIVE Part 5 §19: "A neural memory system that merely stores facts less efficiently than a hash map is not a
sufficient result."

X2 Exp C: 10,000 random facts (32-bit key -> label in 0..9), budget 40,960 stored numbers.  X2's `hashmem`
(proto/exp_c.py:HashMem, m = 4096 buckets x 10 int64 counts) recalls 0.476, uniformly in time; MLP 0.186.
X2 reports "the additive memory also stores 1.6-2.6x more facts" (than the MLPs).  The plain hash map was not run.

Learners compared at the SAME budget of 40,960 stored numbers (X2's unit: one stored number = one int64 / float):
  hashmem      X2's class, imported read-only (4096 x 10 counts)
  dict         Python dict key -> label (2 numbers per fact); exact while n <= 20,480
  bottom_m     order-invariant bounded exact store: keep the m = 20,480 facts with the smallest 64-bit hash of the
               key (a bottom-m sketch: commutative, mergeable by union+truncate, insensitive to order, 2 numbers/fact)
  labeltab     40,960 hashed slots storing ONE label each, slot value = label of the key with the smallest secondary
               hash among keys mapped to that slot (order-invariant; keys are not stored; 1 number per slot)
Facts n in {2.5k, 5k, 10k, 20k, 40k, 80k}; 3 seeds; recall on all trained facts; first/last-10%-of-stream recall
(time symmetry) and reversed-order equality for every learner.  Also bits of label information recalled per
stored number (mutual information of a K-ary symmetric channel with the measured error).
Run: taskset -c 49, 1 thread, < 1 CPU-min.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../proposals/X2/proto")))
from exp_c import HashMem  # noqa: E402  (X2's class, read-only)

BUDGET = 40_960
L = 10
MASK = np.uint64(0xFFFFFFFFFFFFFFFF)


def mix(keys, salt):
    """splitmix64-style hash of int keys (vectorised, deterministic; arithmetic is intentionally mod 2^64)."""
    with np.errstate(over="ignore"):
        return _mix(keys, salt)


def _mix(keys, salt):
    z = (keys.astype(np.uint64) + np.uint64(salt) * np.uint64(0x9E3779B97F4A7C15)) & MASK
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & MASK
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & MASK
    return z ^ (z >> np.uint64(31))


class DictMem:
    def __init__(self, cap):
        self.cap, self.d = cap, {}

    def update(self, keys, y):
        for k, l in zip(keys.tolist(), y.tolist()):
            if k in self.d or len(self.d) < self.cap:      # first-come within capacity (order-DEPENDENT when full)
                self.d[k] = l

    def predict(self, keys):
        return np.array([self.d.get(k, 0) for k in keys.tolist()])


class BottomM:
    """Keep the m facts with the smallest hash: order-invariant, mergeable, exact for the kept facts."""

    def __init__(self, m, seed):
        self.m, self.salt = m, seed + 17
        self.h = np.zeros(0, dtype=np.uint64); self.k = np.zeros(0, dtype=np.int64); self.y = np.zeros(0, dtype=np.int64)

    def update(self, keys, y):
        h = mix(keys, self.salt)
        H = np.concatenate([self.h, h]); K = np.concatenate([self.k, keys]); Y = np.concatenate([self.y, y])
        o = np.argsort(H, kind="stable")[: self.m]
        self.h, self.k, self.y = H[o], K[o], Y[o]

    def predict(self, keys):
        d = dict(zip(self.k.tolist(), self.y.tolist()))
        return np.array([d.get(k, 0) for k in keys.tolist()])


class LabelTable:
    """m slots holding one label each; slot keeps the label of the key with smallest secondary hash (order-invariant)."""

    def __init__(self, m, seed):
        self.m, self.s1, self.s2 = m, seed + 101, seed + 202
        self.best = np.full(m, np.iinfo(np.uint64).max, dtype=np.uint64)
        self.lab = np.zeros(m, dtype=np.int64)

    def update(self, keys, y):
        slot = (mix(keys, self.s1) % np.uint64(self.m)).astype(np.int64)
        pr = mix(keys, self.s2)
        for s, p, l in zip(slot, pr, y):
            if p < self.best[s]:
                self.best[s] = p; self.lab[s] = l

    def predict(self, keys):
        return self.lab[(mix(keys, self.s1) % np.uint64(self.m)).astype(np.int64)]


def mi_bits(acc, K=L):
    e = 1.0 - acc
    if e <= 0:
        return np.log2(K)
    h = -(acc * np.log2(acc) + e * np.log2(e)) if 0 < acc < 1 else 0.0
    return max(0.0, np.log2(K) - h - e * np.log2(K - 1))


def run(n, seed, n_tasks=50):
    rng = np.random.default_rng(seed)
    keys = rng.choice(2 ** 32, size=n, replace=False).astype(np.int64)
    ys = rng.integers(0, L, size=n)
    per = n // n_tasks
    tasks = [(keys[t * per:(t + 1) * per], ys[t * per:(t + 1) * per]) for t in range(n_tasks)]
    makers = {"hashmem": lambda: HashMem(BUDGET // L, seed=seed),
              "dict": lambda: DictMem(BUDGET // 2),
              "bottom_m": lambda: BottomM(BUDGET // 2, seed),
              "labeltab": lambda: LabelTable(BUDGET, seed)}
    out = {}
    for name, mk in makers.items():
        accs = {}
        for order in ("fwd", "rev"):
            m = mk()
            seq = range(n_tasks) if order == "fwd" else range(n_tasks)[::-1]
            for t in seq:
                m.update(*tasks[t])
            accs[order] = np.array([float((m.predict(k) == y).mean()) for k, y in tasks])
        a = accs["fwd"]
        out[name] = {"recall": float(a.mean()), "first10pct": float(a[: n_tasks // 10].mean()),
                     "last10pct": float(a[-n_tasks // 10:].mean()),
                     "order_invariant": bool(np.array_equal(accs["fwd"], accs["rev"])),
                     "bits_recalled_per_stored_number": n * mi_bits(float(a.mean())) / BUDGET}
    return out


def main():
    t0 = time.time()
    res = {"check": "R2-CAP_on_X2_hashmap_budget", "budget_numbers": BUDGET, "rows": []}
    lines = [f"budget = {BUDGET} stored numbers; label alphabet {L}; mean over seeds 0,1,2 (recall; first/last 10% of stream; order-invariant; bits/number)"]
    for n in (2_500, 5_000, 10_000, 20_000, 40_000, 80_000):
        per_seed = [run(n, s) for s in (0, 1, 2)]
        row = {"n_facts": n, "per_seed": per_seed}
        res["rows"].append(row)
        lines.append(f"n = {n:,}")
        for name in per_seed[0]:
            r = np.array([p[name]["recall"] for p in per_seed])
            f10 = np.mean([p[name]["first10pct"] for p in per_seed]); l10 = np.mean([p[name]["last10pct"] for p in per_seed])
            oi = all(p[name]["order_invariant"] for p in per_seed)
            b = np.mean([p[name]["bits_recalled_per_stored_number"] for p in per_seed])
            lines.append(f"   {name:9s} recall {r.mean():.3f} (seeds {', '.join(f'{x:.3f}' for x in r)})  first10% {f10:.3f}"
                         f"  last10% {l10:.3f}  order-invariant {oi}  bits/number {b:.3f}")
    res["time_s"] = time.time() - t0
    txt = "\n".join(lines)
    print(txt)
    base = os.path.join(HERE, "R2-CAP_on_X2_hashmap_budget")
    with open(base + ".json.tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(base + ".json.tmp", base + ".json")
    with open(base + ".out", "w") as f:
        f.write(txt + f"\n(total {res['time_s']:.1f}s)\n")


if __name__ == "__main__":
    main()
