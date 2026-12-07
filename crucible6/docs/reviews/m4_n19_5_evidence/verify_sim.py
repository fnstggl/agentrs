"""Reviewer: the simulation's seed discipline (D6-55 / D6-58). Re-runs t5follow.py's own functions on a subset of
cells and checks that (1) t5cal.npz rows are seed 1001's calibration draws (and not 2002's or 3003's), (2) t5val.json
cells are seed 2002's validation at c = 0.35, (3) t5pow.json cells are seed 3003's power at c = 0.35, (4) the chooser
on t5cal.npz alone selects c = 0.35, and (5) SHA256SUMS hold. Cells are independent RNG streams (cell_rng(seed, key)),
so a subset reproduces exactly. Usage: python verify_sim.py <sim_dir> out.json"""
import hashlib, io, itertools, json, os, subprocess, sys, contextlib
import importlib.util

import numpy as np

D = sys.argv[1]
spec = importlib.util.spec_from_file_location("t5follow", os.path.join(D, "t5follow.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
out = {}

# (5) checksums
sums = {}
for line in open(os.path.join(D, "SHA256SUMS")):
    h, n = line.split()
    sums[n] = hashlib.sha256(open(os.path.join(D, n), "rb").read()).hexdigest() == h
out["sha256sums_ok"] = sums

# (4) the chooser, on the calibration file only
buf = subprocess.run([sys.executable, os.path.join(D, "t5cal_choose.py"), os.path.join(D, "t5cal.npz")],
                     capture_output=True, text=True).stdout
out["chooser_output_tail"] = buf.strip().splitlines()[-3:]
out["chooser_selects"] = buf.strip().splitlines()[-1]
buf15 = subprocess.run([sys.executable, os.path.join(D, "t5cal_choose.py"), os.path.join(D, "t5cal.npz"), "0.015"],
                       capture_output=True, text=True).stdout
out["chooser_selects_at_bar_0.015"] = buf15.strip().splitlines()[-1]
out["chooser_full_output"] = buf.strip().splitlines()

# (1) calibration rows
Z = np.load(os.path.join(D, "t5cal.npz"))
rows, cells = Z["rows"], [str(c) for c in Z["cells"]]
assert cells == [str(c) for c in S.cells()]
R = int(np.bincount(rows[:, 0].astype(int)).max())
varying = [ci for ci in range(len(cells)) if np.unique(rows[rows[:, 0] == ci][:, 1]).size > 50]   # seed-sensitive cells
pick = varying[::max(1, len(varying) // 12)][:12]
out["calibration_cells_checked"] = [cells[ci] for ci in pick]
cal = {}
for seed in (1001, 2002, 3003):
    ok = 0
    for ci in pick:
        L, share, r, tau, p0 = S.cells()[ci]
        g = S.cell_rng(seed, (L, share, r, tau, p0))
        p = min(max(S.pop_rate(p0, tau), 1 / 1024), 1023 / 1024)
        mine = []
        for _ in range(R):
            n, e, eo = S.world(g, L, share, r, tau, p0)
            st, c_, sk, below, th = S.t5(e, eo, p, None)
            mine.append((ci, -1.0 if th is None else th, float(c_), float(st == "INC")))
        ok += bool(np.array_equal(np.array(mine), rows[rows[:, 0] == ci]))
    cal[seed] = f"{ok}/{len(pick)} cells equal"
out["calibration_rows_reproduce_with_seed"] = cal
out["calibration_reps_per_cell"] = R

# (2) validation cells
V = json.load(open(os.path.join(D, "t5val.json")))
Vl = [json.loads(x) for x in open(os.path.join(D, "t5val.jsonl"))]
out["t5val_json_equals_jsonl"] = V == Vl
val = {}
vmid = [i for i, v in enumerate(V) if 0.05 < v["abstain"] < 0.95]
vpick = vmid[::max(1, len(vmid) // 6)][:6]
out["validation_cells_checked"] = [[V[i][k] for k in ("L", "share", "r", "tau", "p0")] for i in vpick]
for seed in (2002, 1001):
    ok = 0
    for ci in vpick:
        L, share, r, tau, p0 = S.cells()[ci]
        g = S.cell_rng(seed, (L, share, r, tau, p0))
        p = min(max(S.pop_rate(p0, tau), 1 / 1024), 1023 / 1024)
        Rv = V[ci]["R"]
        inc = rej = 0
        for _ in range(Rv):
            n, e, eo = S.world(g, L, share, r, tau, p0)
            st, c_, sk, below, th = S.t5(e, eo, p, 0.35)
            inc += st == "INC"; rej += c_
            S.sample_cases(g, n, e, eo, r)                        # consumes the cell's stream as the run did
        v = V[ci]
        ok += (v["L"], v["share"], v["r"], v["tau"], v["p0"]) == (L, share, r, tau, p0) and \
            abs(v["abstain"] - inc / Rv) < 1e-12 and abs(v["size_T5c"] - rej / Rv) < 1e-12
    val[seed] = f"{ok}/6 cells equal"
out["validation_cells_reproduce_with_seed_c035"] = val

# (3) power cells
P = json.load(open(os.path.join(D, "t5pow.json")))
Pl = [json.loads(x) for x in open(os.path.join(D, "t5pow.jsonl"))]
out["t5pow_json_equals_jsonl"] = P == Pl
ALTS = [("b", 0.01), ("b", 0.1), ("b", 0.3), ("f0.1", 0.3), ("f0.2", 0.3), ("f0.1", 0.5), ("f0.2", 0.5), ("f0.2", 0.7)]
keys = [(L, share, r, tau, kind, q0) for (L, share, r, tau) in itertools.product(S.GRID["L"], S.GRID["share"],
                                                                                   S.GRID["r"], (0.5, 1.0))
        for kind, q0 in ALTS]
pw = {}
pmid = [i for i, v in enumerate(P) if 0.05 < v["abstain_T5c"] < 0.95 and 0.02 < v["power_T5c"] < 0.98]
ppick = pmid[::max(1, len(pmid) // 6)][:6]
out["power_cells_checked"] = [[P[i][k] for k in ("L", "share", "r", "tau", "kind", "q")] for i in ppick]
for seed in (3003, 2002):
    ok = 0
    for i in ppick:
        L, share, r, tau, kind, q0 = keys[i]
        g = S.cell_rng(seed, (L, share, r, tau, kind, q0))
        pt = S.pop_rate(q0, tau)
        p = 1016 / 1024 if kind == "b" else min(1016 / 1024, pt + float(kind[1:]))
        tgt = "REFUTED" if kind == "b" else "OVERCONFIDENT"
        Rp = P[i]["R"]
        inc = hit = 0
        for _ in range(Rp):
            n, e, eo = S.world(g, L, share, r, tau, q0)
            st, c_, sk, below, th = S.t5(e, eo, p, 0.35)
            if st == "INC":
                inc += 1
            else:
                hit += S.cls(c_, sk, below) == tgt
            S.sample_cases(g, n, e, eo, r)
        v = P[i]
        ok += (v["L"], v["share"], v["r"], v["tau"], v["kind"], v["q"]) == (L, share, r, tau, kind, q0) and \
            abs(v["abstain_T5c"] - inc / Rp) < 1e-12 and abs(v["power_T5c"] - hit / Rp) < 1e-12
    pw[seed] = f"{ok}/6 cells equal"
out["power_cells_reproduce_with_seed_c035"] = pw
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "chooser_full_output"}, indent=1))
