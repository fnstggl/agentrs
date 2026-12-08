"""(1) NOVEL-SKELETON overlap: are the overlapping test worlds split violators (rejected by admission)?
(2) Exact-mechanism recurrence: same seed, different layout knob -> same chemistry + conditions, different terrain?"""
import dataclasses, json
import numpy as np
from crucible6 import gen, law
from crucible6.gen import mechsplit
from crucible6.gen.families4 import family_config, dev_seeds
base = family_config("M4-thermal")
tr, te = mechsplit.split_pair(base, "NOVEL-SKELETON", ("public:clr-stage8-s1",))
K = base.chemistry.n_species
sk_tr = set()
for s in dev_seeds("M4-thermal", 200, tag="clr-stage8/train"):
    p = gen.generate(tr, s); sk_tr |= set(law.fingerprint(p["rx_cond"], K, "skeleton", p))
viol_tr = sum(bool(mechsplit.violations(tr, gen.generate(tr, s))) for s in dev_seeds("M4-thermal", 200, tag="clr-stage8/train"))
viol, overl = 0, 0
for s in dev_seeds("M4-thermal", 200, tag="clr-stage8/test"):
    p = gen.generate(te, s); v = mechsplit.violations(te, p)
    sk = set(law.fingerprint(p["rx_cond"], K, "skeleton", p))
    viol += bool(v); overl += bool(sk & sk_tr)
    if sk & sk_tr and not v:
        print("overlap without violation", s)
print(json.dumps({"train_worlds_with_split_violation": viol_tr, "test_worlds_with_split_violation": viol,
                  "test_worlds_overlapping_train_skeletons": overl}))
# (2)
same = []
for s in dev_seeds("M4-thermal", 20, tag="clr-stage8/layout"):
    a = gen.generate(base, s)
    b_cfg = dataclasses.replace(base, rock_fraction=0.2, n_sources=3, deposit_fraction=0.15)
    b = gen.generate(b_cfg, s)
    sa, sb = gen.initial_state(base, a, s), gen.initial_state(b_cfg, b, s)
    same.append({"chem": all(np.array_equal(a[k], b[k]) for k in a if k.startswith(("species_", "rx_"))),
                 "terrain_differs": not np.array_equal(sa["cell_terrain"], sb["cell_terrain"]),
                 "deposits_differ": not np.array_equal(sa["cell_matter"], sb["cell_matter"])})
print(json.dumps({"layout_knob_change_20_seeds": {k: sum(d[k] for d in same) for k in same[0]}}))
