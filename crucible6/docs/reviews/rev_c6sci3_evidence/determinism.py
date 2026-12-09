"""WS-REV: re-run selected chunks of WS-STAT's own cells with its code and committed banks; compare with the committed
per-subsample records (verdict and component columns)."""
import json, shutil, sys
from pathlib import Path
import numpy as np
EV, SRC, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, SRC)
from crucible6.statval import evaluate as E, models as M
(OUT / "bank").mkdir(parents=True, exist_ok=True)
for t in ("intake", "thermal", "ignition", "mixing", "catalysis"):
    for suf in (".npz", ".manifest.json"):
        shutil.copy(f"{EV}/bank_{t}{suf}", OUT / "bank" / f"bank_{t}{suf}")
jobs = [("thermal", "P5_k1", 0, 2000), ("intake", "P6_k1", 3, 2000), ("ignition", "L-P1_wait_only", 20, 8000),
        ("mixing", "G-P4_random", 1, 2000), ("thermal", "G-P1_wait_only", 31, 8000)]
for t, name, ch, n in jobs:
    b = M.Bank(OUT / "bank" / f"bank_{t}.npz")
    import dataclasses
    cell = dataclasses.replace(E.cell_by_name(t, name), n=n)
    sol, q, qv = E.solution(OUT, b, cell)
    ref_x = json.load(open(f"{EV}/solutions_{t}.json"))[name]["solution"]["x"]
    f = E.run_unit(OUT, b, cell, ch, sol, q, qv)
    z = np.load(f)
    rec = np.load(f"{EV}/records_{t}.npz")
    i = z["i"].astype(int)
    ri = rec[f"{name}|i"].astype(int)
    pos = np.searchsorted(ri, i)
    ok = {}
    for col in ("verdict", "rep", "abl", "random:lfc", "wait_only:lfc", "frozen:lfc", "random:boot", "wait_only:boot", "short_circuit"):
        if f"{name}|{col}" in rec.files and col in z.files:
            a = np.nan_to_num(z[col], nan=-9).astype(int); bref = np.nan_to_num(rec[f"{name}|{col}"][pos].astype(float), nan=-9).astype(int)
            ok[col] = bool(np.array_equal(a, bref))
    print(t, name, f"chunk {ch} (i {i.min()}-{i.max()})", "x equal" if sol["x"] == ref_x else f"x DIFF {sol['x']} {ref_x}", ok, flush=True)
