"""Independent recount of cycle 12: rescore every claimed solution of a circuit stream from the raw files, one input vector at a time.

    python p8_circ_recount.py --tag esp_test

Shares no code with the learner, the set engine or the file readers: own PLA / BLIF reading, rules evaluated on single vectors with True / False.
The split of the vectors is recomputed from its published recipe. Checks: fits all visible and feedback labels; right on hidden vectors.
"""
import argparse
import json
import multiprocessing as mp
import pickle
from pathlib import Path

import numpy as np

ROOT = Path("/home/user/carc")
OUT, RES = ROOT / "p8" / "circ", Path(__file__).resolve().parents[3] / "results" / "swm3" / "phase8"
PLA, BLIF = ROOT / "cand" / "esp" / "espresso-book-examples" / "examples", ROOT / "cand" / "mcnc" / "x" / "LGSynth91" / "blif"


def pla(path):
    """vector -> list of '1', '0', '-' per output (types f / fd: what no row turns on is off)."""
    n = o = None
    rows, kind = [], "fd"
    for l in path.read_text(errors="replace").splitlines():
        l = l.split("#")[0].strip()
        if l.startswith("."):
            w = l.split()
            n, o = (int(w[1]) if w[0] == ".i" else n), (int(w[1]) if w[0] == ".o" else o)
            kind = w[1] if w[0] == ".type" else kind
            if w[0] in (".e", ".end"):
                break
        elif l:
            t = l.replace(" ", "").replace("\t", "").replace("|", "")
            rows.append((t[:n], t[n:]))
    m = np.arange(1 << n)
    on, dc, off = (np.zeros((o, 1 << n), dtype=bool) for _ in range(3))
    for a, b in rows:
        hit = np.ones(1 << n, dtype=bool)
        for i, ch in enumerate(a):
            if ch in "01":
                hit &= ((m >> i) & 1) == int(ch)
        for j, ch in enumerate(b):
            if ch in "14":
                on[j] |= hit
            elif ch in "-2" and "d" in kind:
                dc[j] |= hit
            elif ch == "0" and "r" in kind:
                off[j] |= hit
    if kind == "fr":
        dc = ~(on | off)
    return [[bool(k >> i & 1) for i in range(n)] for k in range(1 << n)], on & ~dc, ~dc


def blif(path, columns):
    """Evaluate the gates for each vector by recursion."""
    txt, ins, outs, gates, cur = path.read_text(errors="replace").replace("\\\n", " "), [], [], {}, None
    for l in txt.splitlines():
        w = l.split("#")[0].split()
        if not w:
            continue
        if w[0] == ".inputs":
            ins += w[1:]
        elif w[0] == ".outputs":
            outs += w[1:]
        elif w[0] == ".names":
            cur = gates.setdefault(w[-1], (w[1:-1], []))
        elif w[0] in (".end", ".exdc"):
            break
        elif w[0][0] != ".":
            cur[1].append((w[0], w[1]) if len(w) == 2 else ("", w[0]))
    vecs = np.array(columns, dtype=bool).T
    val = {}

    def get(s):
        if s in val:
            return val[s]
        if s in ins:
            r = vecs[:, ins.index(s)]
        else:
            fan, rows = gates[s]
            hit = np.zeros(len(vecs), dtype=bool)
            for a, _ in rows:
                h = np.ones(len(vecs), dtype=bool)
                for f, ch in zip(fan, a):
                    if ch != "-":
                        h &= get(f) == (ch == "1")
                hit |= h
            r = hit if not rows or rows[0][1] == "1" else ~hit
        val[s] = r
        return r
    return vecs.tolist(), np.array([get(s) for s in outs])


def ev(e, x, need, memo):
    n = e[0]
    if len(e) == 1:
        if n in need:
            if n not in memo:
                memo[n] = ev(need[n], x, need, memo)
            return memo[n]
        return x[int(n[1:]) - 1]
    if len(e) == 2:
        return not ev(e[1], x, need, memo)
    a, b = ev(e[1], x, need, memo), ev(e[2], x, need, memo)
    return (a and b) if n == "and" else (a or b) if n == "or" else a != b


def check(r):
    name, d = r["name"], _S[r["name"]]
    ml = len(d) == 5
    bits = lambda v, N: np.unpackbits(np.frombuffer(v.to_bytes((N + 7) // 8, "little"), dtype=np.uint8), bitorder="little")[:N].astype(bool)
    if ml:                                                                    # only the random input vectors come from the stored split
        n, N, cols, kept, _ = d
        X, on = blif(BLIF / f"{name}.blif", [bits(c, N) for c in cols])
        care = np.ones_like(on)
    else:
        X, on, care = pla(next(PLA.rglob(name)))
        n, N, kept = d[0], 1 << d[0], [k[0] for k in d[1]]
    table = {}
    for j in range(len(on)):
        table.setdefault(on[j].tobytes(), j)
    if ml:
        s = int(np.random.default_rng([42, n]).integers(max(1, len(kept) - 24 + 1)))
        kept = kept[s:s + 24]
    perm = np.random.default_rng([31, n if ml or N != 2048 else 11, len(kept)]).permutation(N)
    a = int(N * r["frac"])
    b = (N + a) // 2
    res = {"answers": 0, "claimed": 0, "misfit": 0, "right": 0, "differs from the run": 0}
    for q in r["rows"]:
        res["answers"] += 1
        if not q["solved"]:
            continue
        res["claimed"] += 1
        j = table[bits(kept[q["out"]], N).tobytes()]                          # which output of the raw file this is
        e, need = q["rule"]
        ok = lambda ks: all((not care[j][k]) or ev(e, X[k], need, {}) == bool(on[j][k]) for k in ks)
        res["misfit"] += not ok(perm[:b])
        right = ok(perm[b:])
        res["right"] += right
        res["differs from the run"] += right != q["right"]
    return r["arm"], res


_S: dict = {}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="esp_test")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    rows, tot = [json.loads(l) for l in (OUT / f"stream_{a.tag}.jsonl").open()], {}
    for f in ("splits.pkl", "ml.pkl"):
        with (OUT / f).open("rb") as h:
            d = pickle.load(h)
        s = {**d["design"], **d["test"]}
        if all(r["name"] in s for r in rows):
            _S.update(s)
            break
    with mp.get_context("fork").Pool(a.workers) as p:
        for m, c in p.imap_unordered(check, rows, chunksize=1):
            t = tot.setdefault(m, dict.fromkeys(c, 0))
            for k, v in c.items():
                t[k] += v
    print(json.dumps(tot, indent=1))
    if "test" in a.tag:
        (RES / f"circ_recount_{a.tag}.json").write_text(json.dumps(tot, indent=1))
