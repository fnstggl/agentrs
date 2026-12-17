"""content_info (a): cross-explanation WITHIN the evaluation distribution (experimenter only, free; sandbox).

Every distinct correct program of a held-out family (up to 2 per family) is run on every OTHER family's example pairs
and test pair, as is and with colour parameters re-fitted: (i) grid-colour permutations aligning the target's
palette with the source's (rank alignment + bijections of the top-4 colours, at most 12), (ii) substitution of the program's
integer colour literals by colours of the target palette (all injective maps if few, else a seeded sample; at most 12).
Controls given the SAME re-fitting search: one verified program per stream family (f200r final state) and one
inconsistent proposal per held-out family (arm A, seeded).

Scores per target pair: pair_score (share of changed cells right minus unchanged spoiled; other shapes: cell accuracy)
and an ADJUSTED score for shape-changing pairs: (acc - acc_const) / (1 - acc_const), acc_const the best constant
grid's accuracy (so a blank grid of the right shape scores 0). Output (count-only, families as ordinals):
$CI_SCRATCH/cross.jsonl (container disk) -> summarised by report.py.
"""
from __future__ import annotations

import ast
import itertools
import json
import os
import pickle
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/home/user/agentrs/swm/experiments/swm3/transfer")
import common  # noqa: E402,F401
import swm2.carc.sandbox as sb  # noqa: E402
from swm2.gml.mechanisms import pair_score  # noqa: E402

sb.CALL_S = 0.5
SCR = Path(os.environ.get("CI_SCRATCH", "/tmp/claude-0/s/454347990715/scratchpad/ci"))
N_PERM, N_LIT = 12, 12


def palette(pairs, tin) -> list[int]:
    c = Counter()
    for a, b in pairs:
        for g in (a, b):
            c.update(v for r in g for v in r)
    c.update(v for r in tin for v in r)
    return [k for k, _ in c.most_common()]


def full_bij(partial: dict[int, int]) -> dict[int, int]:
    """Complete an injective partial map on 0..9 to a bijection."""
    m = dict(partial)
    free_src = [c for c in range(10) if c not in m]
    free_dst = [c for c in range(10) if c not in m.values()]
    for a in free_src:
        if a in free_dst:
            m[a] = a
            free_dst.remove(a)
    rest = [a for a in free_src if a not in m]
    for a, b in zip(rest, free_dst):
        m[a] = b
    return m


WRAP = """

_ci_t0 = transform
def transform(grid, _ci_i={inv}, _ci_f={fwd}, _ci_t=_ci_t0):
    _g = [[_ci_i.get(c, c) for c in r] for r in grid]
    _o = _ci_t(_g)
    return [[_ci_f.get(c, c) for c in r] for r in _o]
"""


def perm_variants(src: str, pal_s: list[int], pal_t: list[int]) -> list[tuple[str, str]]:
    out = []
    k = min(4, len(pal_t), len(pal_s))
    seen = set()
    rank = full_bij({t: s for t, s in zip(pal_t, pal_s)})            # target colour -> source colour
    cands = [rank] + [full_bij(dict(zip(pal_t[:k], p))) for p in itertools.permutations(pal_s[:k])]
    for inv in cands:
        key = tuple(sorted(inv.items()))
        if key in seen or all(a == b for a, b in inv.items()):
            continue
        seen.add(key)
        fwd = {b: a for a, b in inv.items()}
        out.append(("perm", src + WRAP.format(inv=inv, fwd=fwd)))
        if len(out) >= N_PERM:
            break
    return out


class _Sub(ast.NodeTransformer):
    def __init__(self, m):
        self.m = m

    def visit_Constant(self, node):
        if isinstance(node.value, int) and not isinstance(node.value, bool) and node.value in self.m:
            return ast.copy_location(ast.Constant(self.m[node.value]), node)
        return node


def literal_variants(src: str, pal_t: list[int], rng: random.Random) -> list[tuple[str, str]]:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    cnt = Counter(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, int)
                  and not isinstance(n.value, bool) and 0 <= n.value <= 9)
    lits = [v for v, _ in cnt.most_common(4)]
    dst = list(dict.fromkeys(pal_t[:6] + [0]))
    if not lits:
        return []
    allmaps = list(itertools.permutations(dst, len(lits))) if len(dst) >= len(lits) else []
    rng.shuffle(allmaps)
    out = []
    for img in allmaps:
        m = dict(zip(lits, img))
        if all(a == b for a, b in m.items()):
            continue
        try:
            out.append(("lit", ast.unparse(_Sub(m).visit(ast.parse(src)))))
        except Exception:  # noqa: BLE001
            continue
        if len(out) >= N_LIT:
            break
    return out


def adj_score(x, want, got) -> float:
    if got is None:
        return 0.0
    if got == want:
        return 1.0
    if len(got) != len(want) or len(got[0]) != len(want[0]):
        return 0.0
    if len(x) == len(want) and len(x[0]) == len(want[0]):
        return pair_score(x, want, got)
    cells = [v for r in want for v in r]
    acc = sum(1 for r in range(len(want)) for c in range(len(want[0])) if got[r][c] == want[r][c]) / len(cells)
    const = Counter(cells).most_common(1)[0][1] / len(cells)
    return max(0.0, (acc - const) / (1 - const)) if const < 1 else 0.0


def one(job) -> dict:
    sid, skind, sfam, src, tfam, pairs_t, pal_s, pal_t = job
    rng = random.Random(hash((sid, tfam)) & 0xFFFF)
    variants = [("asis", src)] + perm_variants(src, pal_s, pal_t) + literal_variants(src, pal_t, rng)
    grids = [p[0] for p in pairs_t]
    res = sb.run_programs([v[1] for v in variants], grids)
    best = {"asis": None, "perm": None, "lit": None}
    for (kind, _), outs in zip(variants, res):
        sc = [pair_score(p[0], p[1], g if e is None else None) for (g, e), p in zip(outs, pairs_t)]
        ad = [adj_score(p[0], p[1], g if e is None else None) for (g, e), p in zip(outs, pairs_t)]
        ex = sum(1 for (g, e), p in zip(outs, pairs_t) if e is None and g == p[1])
        cur = {"score": sum(sc) / len(sc), "adj": sum(ad) / len(ad), "n_exact": ex, "n": len(pairs_t),
               "min_adj": min(ad)}
        if best[kind] is None or (cur["n_exact"], cur["adj"]) > (best[kind]["n_exact"], best[kind]["adj"]):
            best[kind] = cur
    return {"sid": sid, "skind": skind, "sfam": sfam, "tfam": tfam, "n_variants": len(variants),
            **{k: v for k, v in best.items()}}


def sources(data) -> list[tuple[str, str, int, str]]:
    rows = [json.loads(x) for x in (SCR / "progs.jsonl").read_text().splitlines()]
    out = []
    by_fam: dict[int, list] = {}
    for r in rows:
        if r["correct"] and r["prog"]:
            by_fam.setdefault(r["fam"], []).append(r)
    for f, rs in sorted(by_fam.items()):
        rs.sort(key=lambda r: (r["model"] != "haiku", r["run"], r["step"], r["order"]))
        texts, picked = set(), []
        # one per model first, then any other distinct text
        for model in ("haiku", "opus"):
            for r in rs:
                if r["model"] == model and r["prog"] not in texts:
                    texts.add(r["prog"]); picked.append(r); break
        for r in rs:
            if len(picked) >= 2:
                break
            if r["prog"] not in texts:
                texts.add(r["prog"]); picked.append(r)
        for i, r in enumerate(picked):
            out.append((f"c{f}_{i}_{r['model']}", "correct", f, r["prog"]))
    rng = random.Random(7)
    for f in range(24):
        cand = [r for r in rows if r["fam"] == f and r["arm"] == "A" and r["prog"] and r.get("parse_ok")
                and not r["consistent"]]
        if cand:
            out.append((f"w{f}", "wrong", f, rng.choice(cand)["prog"]))
    state = json.loads(Path("/home/user/carc/runs/f200r_ours/final-state.json").read_text())["stores"]
    for i, (task, mem) in enumerate(sorted(state["ens"].items())):
        if mem:
            m = mem[0]
            out.append((f"s{i}", "stream", 100 + i, (m.get("lib") or "") + "\n\n" + m["program"]))
            STREAM_PAL[100 + i] = palette([tuple(p) for p in state["demos"][task]], [[0]])
    return out


STREAM_PAL: dict[int, list[int]] = {}


def main() -> None:
    data = pickle.load(open(SCR / "d24.pkl", "rb"))
    pairs = {f: [list(p) for p in v[0]] + [[v[1], v[2]]] for f, v in data.items()}
    pal = {f: palette(v[0], v[1]) for f, v in data.items()}
    srcs = sources(data)
    print(Counter(s[1] for s in srcs))
    jobs = []
    for sid, kind, sfam, src in srcs:
        if kind == "stream":
            ps = STREAM_PAL[sfam]
        else:
            ps = pal[sfam]
        for t in range(24):
            if t == sfam:
                continue
            jobs.append((sid, kind, sfam, src, t, pairs[t], ps, pal[t]))
    if os.environ.get("CI_LIMIT"):
        jobs = jobs[: int(os.environ["CI_LIMIT"])]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("CI_WORKERS", "2"))) as ex, \
            (SCR / "cross.jsonl").open("w") as f:
        for i, r in enumerate(ex.map(one, jobs, chunksize=4)):
            f.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                print(i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
