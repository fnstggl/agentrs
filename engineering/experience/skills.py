"""Experiential tests with three goal types. All adapters hide simulator internals."""

import numpy as np
from memory import Memory, regress
from plant import plant, rollout
from codec import codec

# 36 opaque commands, each executing a two-stage navigation instruction.
# The learner gets neither this grid key nor the two component identities.
L = 6
A = L**2
MAP = np.random.default_rng(967).permutation(A)
POINTS = np.stack(np.unravel_index(np.arange(A), (L, L)), 1)
SYMBOLS = np.eye(L)[POINTS].reshape(A, 2 * L)
BUDGETS = (0, 1, 2, 4, 8)


def grid(seed, b, shift=False):
    r = np.random.default_rng(seed)
    # In practice one random lexicon is paired with a second random lexicon.
    # Prevent *any* exact practice/test dictionary match by splitting on parity
    # of the product permutation. Construct via swapping two translations.
    p = r.random((b, 2, L)).argsort(-1)
    parity = (p[:, :, :, None] > p[:, :, None, :])[
        :, :, np.triu_indices(L, 1)[0], np.triu_indices(L, 1)[1]
    ].sum((1, 2)) % 2
    wrong = parity != int(shift)
    p[wrong, 0, :2] = p[wrong, 0, :2][:, ::-1]
    ids = (L * p[:, 0, :, None] + p[:, 1, None, :]).reshape(b, A)[:, MAP]
    return ids


def corpus(domain, seed, n):
    if domain == "commands":
        return SYMBOLS[grid(seed, n)]
    if domain == "plant":
        ep = plant(seed, n)
        return regress(ep[2], ep[3][:, :, None])
    if domain == "codec":
        # Exactly one sample block, no independent deployment outcomes are used.
        from codec import _chunk, _measure, SAMPLE_BYTES

        seeds = np.random.default_rng(seed).integers(2**63, size=(n, 2))
        return np.array([_measure(_chunk(src, draw, SAMPLE_BYTES)) for src, draw in seeds])[
            :, :, None
        ]
    raise ValueError(domain)


def test(domain, seed, b):
    if domain == "commands":
        ids = grid(seed, b, True)
        action = np.broadcast_to(np.eye(A), (b, A, A))
        return action, SYMBOLS[ids], action, SYMBOLS[ids], ids
    if domain == "plant":
        _, _, x, y, q, t, _, world = plant(seed, b)
        return x, y[:, :, None], q, t[:, :, None], world
    _, _, _, y, _, t, _ = codec(seed, b)
    eye = np.broadcast_to(np.eye(16), (b, 16, 16))
    return eye, y[:, :, None], eye, t[:, :, None], None


def fit(data, mode, seed):
    mem = Memory(*data.shape[1:])
    r = np.random.default_rng(seed)
    for w in data:
        mem.consolidate(w[r.permutation(len(w))] if mode == "scramble" else w)
    return mem


def run(domain, mem, ep, seed, policy="variance", mode="learned", log=False):
    X, Y, Q, T, hidden = ep
    b, n = X.shape[:2]
    idx = np.arange(b)
    r = np.random.default_rng(seed)
    # Same randomized tie-breaking in paired comparisons.
    lottery = r.random((b, n))
    st = mem.start(b, {"plant": 0.012, "commands": 0.001, "codec": 0.004}[domain], mode)
    seen = np.zeros((b, n), bool)
    out = {}
    for k in range(max(BUDGETS) + 1):
        pred = st.predict(Q)
        if k in BUDGETS:
            row = out[k] = {"mse": ((pred - T) ** 2).mean((1, 2))}
            if domain == "plant":
                row["cost"] = rollout(hidden, lambda a: st.predict(a)[:, :, 0])
            if domain == "commands":
                # Choose an action for each possible destination, then execute it.
                # Ties are broken independent of the test command dictionary.
                score = pred @ SYMBOLS.T + lottery[:, :, None] * 1e-9
                action = score.argmax(1)
                matches = hidden[idx[:, None], action] == np.arange(A)
                row["success"] = matches.mean(1)
                visited = np.zeros_like(seen)
                visited[idx[:, None], hidden] = seen
                row["novel"] = (matches & ~visited).sum(1) / (n - k)
            if domain == "codec":
                choice = pred[:, :, 0].argmax(1)
                row["fraction"] = (2 - T[idx, choice, 0]) / 4
                # Difference vs merely copying the best measured setting.
                if k:
                    selected = np.where(seen, Y[:, :, 0], -np.inf).argmax(1)
                    row["copy"] = (2 - T[idx, selected, 0]) / 4
        if k == max(BUDGETS):
            break
        if policy == "random":
            value = lottery
        else:
            value = st.decide(X, Q, policy) + lottery * 1e-10
        probe = np.where(seen, -np.inf, value).argmax(1)
        if log and k in BUDGETS:
            out[k]["probe"] = probe
        seen[idx, probe] = True
        st.update(X[idx, probe], Y[idx, probe])
    return out


def means(d):
    return {
        k: {name: round(float(arr.mean()), 8) for name, arr in row.items()} for k, row in d.items()
    }


def sweep(domain, seed, b, dev=False):
    import time

    start = time.process_time()
    sizes = [4, 16, 64, 256]
    data = corpus(domain, seed + 231000, max(sizes))
    testdata = test(domain, seed + 771000, b)
    dl = time.process_time() - start
    res = {}
    for n in sizes:
        mem = fit(data[:n], "learned", seed)
        for pol in ["random", "variance"] + (["decision"] if domain == "codec" else []):
            res[f"{pol}{n}"] = means(run(domain, mem, testdata, seed, pol))
    for mode in ("diagonal", "scramble"):
        mem = fit(data, mode, seed)
        res[mode] = means(run(domain, mem, testdata, seed, "variance", mode))
    res["generation_cpu"] = round(dl, 5)
    res["evaluation_cpu"] = round(time.process_time() - start - dl, 5)
    if dev:
        for tag, line in res.items():
            if type(line) == dict:
                print(
                    tag,
                    [
                        round(z[dict(commands="novel", plant="cost", codec="fraction")[domain]], 4)
                        for z in line.values()
                    ],
                    flush=True,
                )
    return res


if __name__ == "__main__":
    import argparse, json
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--b", type=int, default=128)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--out", default="/tmp/skill-scores")
    a = p.parse_args()
    Path(a.out).mkdir(exist_ok=True, parents=True)
    metrics = dict(seed=a.seed, b=a.b)
    for domain in ("commands", "plant", "codec"):
        print(domain, a.seed, flush=True)
        metrics[domain] = sweep(domain, a.seed, a.b, a.dev)
    Path(a.out, f"{a.seed}.json").write_text(json.dumps(metrics, separators=(",", ":")))
