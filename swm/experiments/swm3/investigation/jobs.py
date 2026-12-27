"""All long jobs by name. A name says everything: what is trained, on what, with which seed."""
from swm2.investigation import classic as K
from swm2.investigation import meta as M

import twins as TW

SMALL = dict(d=192, blocks=4, slots=32, K=4)
J = {}
# stage 1: learning rate (old table pipeline, before R000004/F11; developmental only)
for lr in (3e-4, 1e-3, 2e-3, 4e-3):
    J[f"lr.gated.{lr:g}"] = (M.train, dict(name=f"lr.gated.{lr:g}", steps=1000, lr=lr, core="gated", depth=2, depths=[1, 2, 4], **SMALL))
# stage 2: main arms, same problems for the same seed
MAIN = dict(steps=3000, lr=3e-4, depth=2, depths=[1, 2, 4], **SMALL)
for core in ("gated", "hrm", "flat", "untied"):
    for seed in (0, 1, 2):
        J[f"main.{core}.{seed}"] = (M.train, dict(name=f"main.{core}.{seed}", core=core, seed=seed, **MAIN))
for seed in (0, 1, 2):
    J[f"main.blind.{seed}"] = (M.train, dict(name=f"main.blind.{seed}", core="gated", blind=True, seed=seed, **MAIN))
J["main.wrong.0"] = (M.train, dict(name="main.wrong.0", core="gated", wrong=True, **MAIN))
J["main.gated_low.0"] = (M.train, dict(name="main.gated_low.0", core="gated", **dict(MAIN, lr=1.2e-4)))
# conventional learners
for n in (8, 16, 32, 64, 128):
    J[f"tune.{n}"] = (K.tune, dict(n=n, seconds=150))
    for kind in ("known", "tables", "mech", "newmech"):
        J[f"cmp.{kind}.{n}"] = (K.compare, dict(kind=kind, n=n))
# delayed value of a decision (F6)
for arm in TW.ARMS:
    for seed in range(3):
        J[f"twins.{arm}.{seed}"] = (TW.run, dict(arm=arm, seed=seed))


def find(name):
    return J[name]
