"""C6-SCI-3 (D6-55, D6-62): its natural-source verdicts (pooled with constructed in mode "e9", a registered mix) use
the case-level test, invalid for clustered, persistent natural cases; they carry the C6-SCI-3 caveat; not evidence.

Development pilot of the proposed E9/v1 (docs/status/N.json, key M4): the scripted designer's ten claims per
M4-thermal world, tested by evalx.science.Tester exactly as E9/v1 fixes it (N = 512 declared, mix natural 128 +
constructed 384, mode "e9", other thresholds at the contract defaults, relayout natural worlds, keep_hashes,
designer factor 1). Not evidence.

Differences from E9/v1: no in-world inscription (the claims go straight into the ledger, so C3 and C5(a) are not
exercised); the scientist's trajectory is a stand-in (its world without agents for 128 ticks). Pilot seeds only
(>= 9,000,000): the script refuses lower seeds.

    cd crucible6 && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c <cpu> \\
        python scripts/e9_pilot.py --first 9964000 --count 6 --out <dir>/p0.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from crucible6 import gen
from crucible6.evalx.science import ClaimLedger, Tester, Thresholds, WorldBank, remove_agents
from crucible6.evalx.science.sources import field_hashes, relayout
from crucible6.evalx.science.tester import verdicts_digest
from crucible6.evalx.science.trackd import EXPECTED, design_e9
from crucible6.gen.families4 import family_config

MIX = {"natural": 128, "constructed": 384}             # N = 512: a declared tightening of N6's N = 256
TH = Thresholds(N=512)


def one_world(cfg, seed: int) -> dict:
    t0 = time.time()
    K = cfg.chemistry.n_species
    params, s0, _, used = gen.generate_admitted(cfg, seed)
    sci = WorldBank([(cfg, params, remove_agents(s0))], T=128, name="scientist").run()
    hashes = field_hashes(cfg, sci.fields[0])
    des = WorldBank([(cfg,) + relayout(cfg, params, 10_000_000 + 4 * seed + j) for j in range(4)], T=128).run()
    nat = WorldBank([(cfg,) + relayout(cfg, params, 20_000_000 + 4 * seed + j) for j in range(4)], T=128).run()
    d = design_e9(cfg, params, des, MIX, hashes, seed=seed, factor=1)
    out = {"seed": seed, "seed_used": int(used), "notes": d["notes"], "labels": list(d["claims"]),
           "missing": [lab for lab in EXPECTED if lab not in d["claims"]]}
    led = ClaimLedger(K)
    for tick, words in enumerate(d["claims"].values()):
        led.add("scientist", 1000 + tick, words=words)
    led.freeze()
    rep = Tester(K, {"natural": nat}, constructed_bank=nat, mix=MIX, mode="e9", thresholds=TH, seed=seed,
                 keep_hashes=True).test(led, {"scientist": hashes})
    seen = {h.hex() for h in hashes}
    rows = {}
    for lab, r in zip(d["claims"], rep["claims"]):
        ps = r.get("per_source", {})
        rows[lab] = {"verdict": r["verdict"], "ok": r["verdict"] in EXPECTED[lab], "detail": r.get("detail"),
                     "reason": r.get("reason"), "n": {s: v["n"] for s, v in ps.items()},
                     "collisions": {s: v["collisions"] for s, v in ps.items()}, "baseline_b": r.get("baseline_b"),
                     "score": {k: r["score"][k] for k in ("hits", "n", "skill", "skill_ci", "calibration_p")}
                     if "score" in r else None,
                     "leaks": sum(1 for v in ps.values() for h in v.get("case_hashes", []) + v.get("baseline_hashes",
                                                                                                   []) if h in seen),
                     "booking_ok": all(v.get("booking_ok", True) for v in ps.values())}
    out.update(rows=rows, digest=verdicts_digest(rep), seconds=round(time.time() - t0, 1))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.first < 9_000_000:
        print("pilot seeds must be >= 9,000,000", file=sys.stderr)
        return 2
    cfg = family_config("M4-thermal")
    with open(a.out, "a") as fh:
        for i in range(a.count):
            res = one_world(cfg, a.first + i)
            fh.write(json.dumps(res, default=str) + "\n")
            fh.flush()
            print(res["seed"], res["seconds"], {k: v["verdict"] for k, v in res["rows"].items()}, "missing",
                  res["missing"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
