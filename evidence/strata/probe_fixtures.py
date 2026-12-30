"""Synthetic stratum priors, independent score check and menu comparison."""
from hashlib import sha256
import json
from math import fsum, log2
from random import Random
from time import process_time_ns

import numpy as np

from strata import buyer
if __package__:
    from . import probe
else:
    import probe


def make(kind, size, seed):
    rng = Random(f"independent-word-fixture/{kind}/{size}/{seed}")

    def walk():
        out = [rng.randrange(12)]
        for _ in range(15):
            out.append(min(11, max(0, out[-1]+rng.choice((-1, 0, 1)))))
        return out

    def neighbors(path):
        out = path.copy()
        for _ in range(rng.randrange(1, 7)):
            k = rng.randrange(16)
            near = out[max(k-1, 0):k+2]
            out[k] = rng.randint(max(max(near)-1, 0), min(min(near)+1, 11))
        return out

    base = [walk(), walk()]
    bank = []
    w = []
    for i in range(size):
        sensor = 0 if kind == "dose" else 1 if kind == "recovery" else i % 2
        paths = [neighbors(x) for x in base] if kind == "local" else [walk(), walk()]
        if kind == "twins" and i%2:
            paths = bank[-1][1::-1]
        bank.append([*paths, sensor])
        w.append(rng.randint(1, 10)**2 if kind in ("local", "weighted") else 1)
    if kind == "weighted":
        w[0] = sum(w[1:])  # half of all mass on one candidate
    masses = np.array(w, float)/sum(w)
    states = np.array([[min(abs(r-a[c]), abs(r-b[c])) < 2
                        for c in range(16) for r in range(12)] + [False]
                       for a, b, _ in bank])
    passive = [rng.randrange(192) for _ in range(32)]
    coded = buyer.code([rng.randrange(192) for _ in range(4)])
    menu = buyer.candidates(passive, coded, states, masses, 10000+seed)
    return bank, masses, states, menu


def verify(bank, weights, active, words):
    """Count rising edges of a padded series for every recovery atom."""
    bits = active[:, np.asarray(words)]
    running = np.diff(bits.astype(np.int8), axis=2, prepend=0)
    points = np.where(np.asarray([g[-1] for g in bank])[:, None],
                      (running == 1).sum(2), bits.sum(2))
    if np.any((running == 1).sum(2) > 16):
        raise ArithmeticError("too many runs")
    hist = [np.bincount(v, weights=weights, minlength=33) for v in points.T]
    return [-fsum(float(x)*log2(x) for x in counts if x) for counts in hist], hist


def exercise(kind, size, seed):
    bank, masses, states, menu = make(kind, size, seed)
    tick = process_time_ns()
    word, cost = probe.propose(bank, masses, menu)
    elapsed = process_time_ns()-tick
    scores, hist = verify(bank, masses, states, [*menu, word])
    base = max(scores[:-1])
    got = scores[-1]
    if (abs(base-cost["menu_entropy"]) > 2e-11 or
            abs(scores[cost["menu_pick"]]-base) > 2e-11 or
            abs(got-cost["entropy"]) > 2e-11 or
            got < base-2e-11 or got > cost["upper"]+2e-11 or
            not np.allclose(cost["expected"], hist[-1], atol=1e-13, rtol=0)):
        raise ArithmeticError("independent reference disagrees")
    return dict(kind=kind, size=size, seed=seed, word_sha256=sha256(bytes(word)).hexdigest(),
                cpu_ns=elapsed, **{k:v for k,v in cost.items() if k in (
                    "menu_entropy", "gain", "entropy", "upper", "origin", "atoms", "profiles",
                    "evaluated", "generated", "full_words", "moves", "reached_upper", "cap_hit")})


def run():
    probe.prepare()
    return [exercise(kind, n, seed)
            for n in (12, 32, 96)
            for kind in ("dose", "recovery", "mixed", "twins", "weighted", "local")
            for seed in (70, 71)]


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
