"""Reviewer's diagnostic (not evidence): how E9's statistical claims fare on NATURAL cases with a larger sample.
For a world of the registered run, regenerate its law (seed_used must equal the recorded one), build a natural bank
on fresh layouts of the SAME law (reviewer seeds 9,990,000 + 100 i + j, outside every registered range), and draw
natural cases where the claim's precondition holds (sources.bank_cases, author hashes empty) and baseline cases.
Usage: python natural_check_e9.py <raw_dir> <world_i> <n_layouts> <out.json>"""
import json, os, sys
import numpy as np
from crucible6 import gen
from crucible6.evalx.science import inscribe as I
from crucible6.evalx.science.claim import decode_words
from crucible6.evalx.science.sources import WorldBank, bank_cases, relayout

raw, wi, nl, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
designs = json.load(open(os.path.join(raw, "designs.json")))
d = next(x for x in designs if x["i"] == wi)
cfg = I.e9_config()
params, s0, rep, used = gen.generate_admitted(cfg, d["seeds"]["world"])
assert int(used) == int(d["seed_used"]), (used, d["seed_used"])
K = cfg.chemistry.n_species
layouts = [9_990_000 + 100 * wi + j for j in range(nl)]
bank = WorldBank([(cfg,) + relayout(cfg, params, L) for L in layouts], T=128).run()
out = {"world": wi, "seed_used": int(used), "layouts": layouts, "claims": {}}
for lab in ("a_true", "b_false", "f_overconfident"):
    if lab not in d["claims"]:
        continue
    c = decode_words(d["claims"][lab], K)
    cs = bank_cases(bank, c, set(), 512, 400_000, 11, True)
    bs = bank_cases(bank, c, set(), 512, 400_000, 12, False)
    h = [c.lo <= v <= c.hi for v in cs["obs"]]
    hb = [c.lo <= v <= c.hi for v in bs["obs"]]
    out["claims"][lab] = {"p_claimed": c.p / 1024, "natural_n": len(h), "natural_hits": int(sum(h)),
                          "natural_rate": (sum(h) / len(h)) if h else None, "attempts": cs["attempts"],
                          "rejected": cs["rejected"], "baseline_n": len(hb),
                          "baseline_rate": (sum(hb) / len(hb)) if hb else None}
json.dump(out, open(outp, "w"), indent=1)
print(json.dumps(out, indent=1))
