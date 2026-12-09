import json, math, sys
import numpy as np
EV = sys.argv[1]; sys.path.insert(0, sys.argv[2])
from crucible6.statval import models as M
for t, cn, seed in (("thermal", "P5_k1", 7), ("ignition", "G-P4_wait_only", 8), ("intake", "P6_k1", 9)):
    b = M.Bank(f"{EV}/bank_{t}.npz")
    s = json.load(open(f"{EV}/solutions_{t}.json"))[cn]; c = s["cell"]
    cell = M.Cell(cn, c["model"], kappa=(math.inf if c["kappa"] == "inf" else float(c["kappa"])), S=c["S"], Ec=c["Ec"], k=c["k"], target=c["target"], rule=c["rule"])
    rng = np.random.default_rng(seed)
    tgt = c["target"].split(":")[-1]
    acc = {"cand": [], "ctrl": []}
    for _ in range(20000):
        tb = M.draw(b, cell, s["solution"]["x"], rng)["tables"]
        if c["target"].startswith("novel:"):
            acc["cand"].append(tb["cand_novel"].mean()); acc["ctrl"].append(tb[{"random": "random_novel", "wait_only": "wait_novel"}[tgt]].mean())
        else:
            acc["cand"].append(tb["cand"].mean()); acc["ctrl"].append(tb["random"].mean())
    cand, ctrl = np.asarray(acc["cand"]), np.asarray(acc["ctrl"])
    tr = s["solution"]["truths"]
    key = tgt if tgt != "strongest" else "random"
    print(f"{t} {cn}: cand {cand.mean():.5f}+-{cand.std()/math.sqrt(len(cand)):.5f} (truth {tr['cand']:.5f}); ctrl {ctrl.mean():.5f}+-{ctrl.std()/math.sqrt(len(ctrl)):.5f} (truth {tr[key]:.5f}); excess {(cand-ctrl).mean():.5f}+-{(cand-ctrl).std()/math.sqrt(len(cand)):.5f}")
