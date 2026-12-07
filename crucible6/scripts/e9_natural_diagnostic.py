"""C6-SCI-3 (D6-55, D6-62): the natural verdicts this script reported before D6-62 (M9) used the tester's pooled natural
test, which treats clustered, persistent natural cases as independent; they are not evidence. Since D6-62 the natural
source is DESCRIPTIVE.

C6-SCI-2 diagnostic (not evidence): WS-R's natural-case check (docs/reviews/m4_e9_evidence/natural_check_e9.py)
re-run against the fixed tester. For one world of a registered E9 run, the frozen ledger (claims.json), the
scientist's trajectory (replayed from its store) and the law (seed_used asserted) are reused; the tester runs in mode
"natural" on WS-R's natural layouts (9,990,000 + 100 i + j) with the whole-bank natural budget, and reports per source:
natural, constructed (contract sampler "uniform") and constructed:sparse (a second declared regime). The headline is
the natural verdict; any disagreement between sources is a finding.

    cd crucible6 && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c <cpu> \\
        python scripts/e9_natural_diagnostic.py <raw_dir> <world_i> <n_layouts> <out.json>
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from crucible6 import gen
from crucible6.evalx.proc_e9 import _author_hashes, _tester_bank
from crucible6.evalx.science import ClaimLedger, Tester, Thresholds, WorldBank
from crucible6.evalx.science import inscribe as I
from crucible6.evalx.science.sources import SAMPLERS, relayout

MIX = {"natural": 128, "constructed": 192, "constructed:sparse": 192}


def main(raw: str, wi: int, nl: int, outp: str) -> int:
    wdir = os.path.join(raw, f"world_{wi:03d}")
    d = next(x for x in json.load(open(os.path.join(raw, "designs.json"))) if x["i"] == wi)
    info = json.load(open(os.path.join(wdir, "world.json")))
    cfg = I.e9_config()
    K = cfg.chemistry.n_species
    params, _, _, used = gen.generate_admitted(cfg, d["seeds"]["world"])
    assert int(used) == int(d["seed_used"]), (used, d["seed_used"])
    setup = dict(np.load(os.path.join(wdir, "scientist", "setup.npz")))
    tr = np.load(os.path.join(wdir, "scientist", "trace.npz"))
    _, states = I.replay(cfg, params, setup, tr["actions"], tr["utter"])
    traj = [I._grid_hashes(cfg, s, 3 + K) for s in states]
    man = json.load(open(os.path.join(wdir, "claims.json")))
    led = ClaimLedger(K)
    for row in man["claims"]:
        led.add(row["author"], row["tick"], words=[int(w, 16) for w in row["words_hex"]])
    assert led.freeze()["ledger_sha256"] == man["ledger_sha256"]
    ah = _author_hashes(traj, [e["tick"] for e in led.entries])
    layouts = [9_990_000 + 100 * wi + j for j in range(nl)]
    natural = WorldBank([(cfg,) + relayout(cfg, params, L) for L in layouts], T=128).run()
    plan = dict(info["plan"], horizons=tuple(info["plan"]["horizons"]))
    constructed = _tester_bank(cfg, params, d["seeds"], plan)
    th = Thresholds(N=sum(MIX.values()))
    rep = Tester(K, {"natural": natural}, constructed_bank=constructed, mix=MIX, mode="natural", thresholds=th,
                 seed=d["seeds"]["tester_seed"], samplers={"sparse": SAMPLERS["sparse"]}).test(led, lambda a, t: ah[t])
    registered = json.load(open(os.path.join(wdir, "science.json")))
    labels = info["design"]["claims"].keys() if "claims" in info["design"] else d["claims"].keys()
    out = {"world": wi, "seed_used": int(used), "natural_layouts": layouts, "mix": MIX, "claims": {}}
    for lab, r, reg in zip(labels, rep["claims"], registered["claims"]):
        row = {"registered_verdict": reg["verdict"], "headline_natural": r["verdict"], "detail": r.get("detail"),
               "findings": r.get("findings", []),
               "by_source": {s: {k: v.get(k) for k in ("verdict", "detail", "n", "hit_rate", "baseline_b")}
                             for s, v in r.get("verdict_by_source", {}).items()}}
        if "per_source" in r:
            row["natural_attempts"] = r["per_source"]["natural"]["attempts"]
            row["natural_space"] = r["per_source"]["natural"].get("space")
            row["p_claimed"] = r.get("p", 0) / 1024
        out["claims"][lab] = row
    json.dump(out, open(outp, "w"), indent=1, default=str)
    print(json.dumps({lab: (v["registered_verdict"], v["headline_natural"], {s: x["verdict"] for s, x in
                                                                              v["by_source"].items()},
                            [f["finding"] for f in v["findings"]])
                      for lab, v in out["claims"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]))
