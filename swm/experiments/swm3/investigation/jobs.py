"""All long jobs by name. A name says everything: what is trained, on what, with which seed."""
from swm2.investigation import meta as M

SMALL = dict(d=192, blocks=4, slots=32, K=4)
J = {}
for lr in (3e-4, 1e-3, 2e-3, 4e-3):
    J[f"lr.gated.{lr:g}"] = (M.train, dict(name=f"lr.gated.{lr:g}", steps=1000, lr=lr, core="gated", depth=2, depths=[1, 2, 4], **SMALL))


def find(name):
    return J[name]
