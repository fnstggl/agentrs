"""Does experience with simulated physics help to learn how real neural networks train?

Order of events, enforced here: the physics learner is frozen (``confirm.freeze``) before any trained learner is scored in the training laboratory. Then, with settings that are the
same for every arm and were written down before the first score:

physics    the frozen physics learner, practised further on k training-lab worlds
scratch    the same architecture from random weights on the same k worlds with the same steps
shuffled   the physics learner with the values inside every weight matrix permuted (same sizes and scales, no knowledge), then like the others
zero       the frozen physics learner without any training-lab experience
scratch4   like scratch with four times the steps (24 worlds only): is a deficit of ``scratch`` a lack of steps or of experience?

The final test uses other data sources (surveys, text) and other architectures (residual, attention) than the practice worlds (UCI data, linear and MLP models).
"""
from __future__ import annotations

import os
import pickle

import numpy as np

from . import confirm as CF
from . import neural as N
from . import neural_jobs as NJ
from . import records as R
from . import worlds as W
from .neural_eval import ckpt, data, generate

ARMS = ("physics", "scratch", "shuffled")
SETS = {"ml_train": ("mltrain", 264), "ml_dev": ("mldev", 40), "confirm_ml": ("mlconfirm", 72)}
STEPS, RATE = 600, 1e-3


def _locked():
    d, changed = CF.frozen()                                                                 # raises if there is no freeze
    if [c for c in changed if c in d["checkpoints"]]:
        raise RuntimeError(f"checkpoints changed after the freeze: {changed}")
    return d


def build(name):
    d = _locked()
    split, n = SETS[name]
    return {"dataset": name, "groups": {str(k): v for k, v in generate(name, split, ("train",), n, salt=d["salt"] if name == "confirm_ml" else "ml", block=88).items()}}


def tasks(name):
    """Data source and architecture of every stored world, in stored order (the order of ``neural.curves``): the cluster for intervals."""
    return [f"{w['data']}/{w['arch']}" for w in (W.World(*k).w for g in data(name).values() for k in g["key"])]


def start(arm, tag, seed):
    """Checkpoint an arm begins with, or None."""
    if arm == "scratch":
        return None
    if arm == "physics":
        return tag
    rec, r = ckpt(tag)["model"], np.random.default_rng([seed, 77])
    st = {k: (r.permutation(v.ravel()).reshape(v.shape) if v.size > 1 else v) for k, v in rec["state"].items()}
    name = f"ml_shuffled_{tag}_{seed}"
    pickle.dump({"model": dict(rec, state=st), "tag": name}, open(os.path.join(R.ART, f"N_{name}.pkl"), "wb"))
    return name


def arm(which, role, k, seed=0, steps=STEPS, lr=RATE, freeze=()):
    d = _locked()
    tag = d["tags"][role]
    base, steps = (which[:-1], 4 * steps) if which.endswith("4") else (which, steps)
    cfg = {q: v for q, v in ckpt(tag)["model"]["cfg"].items() if q not in ("kind", "seed")}
    kind = ckpt(tag)["model"]["cfg"]["kind"]
    return NJ.train(f"ml.{which}.{role}.{k}.s{seed}", kind, steps=steps, lr=lr, worlds=k, seed=seed, dataset="ml_train", valid="ml_dev", init=start(base, tag, seed), freeze=freeze, horizon=16, rel=0.5, **cfg)


def score(tag, name="confirm_ml", role=None):
    """Matched evidence on stored training-lab worlds. ``role`` = a frozen learner without training-lab experience; ``eng:…`` = an engineered rule."""
    d = _locked()
    G = data(name)
    if tag.startswith("eng:"):
        from . import learner as LL
        from . import reference as RF
        th = pickle.load(open(os.path.join(R.ART, CF.ENG), "rb"))["th"] if tag[4:] == "net" else None
        f, c = RF.curves(G, LL.seed_genome()["features"], tag[4:], th)
        return {"tag": tag, "dataset": name, "family": tasks(name), "curve": np.round(c, 5).tolist()}
    m = N.load(ckpt(d["tags"][role] if role else tag)["model"])
    f, c = N.curves(m, G)
    return {"tag": tag, "role": role, "dataset": name, "family": tasks(name), "curve": np.round(c, 5).tolist(), "futures_after": [1, 3, 6, 10], "futures": np.round(N.futures(m, G)[1], 5).tolist()}


def episodes(learners, first, n, split="mlconfirm", engineered=(("engineered", "disagree", "net"),)):
    """Whole investigations: own choice of experiments, error of long predictions, and how much worse the training schedule the learner would pick is than the best one on the menu."""
    from . import compare as CP
    d = _locked()
    salt, out = (d["salt"] if split == "mlconfirm" else "ml") + "_episodes", []
    for i in range(first, first + n):
        r = CP.world_job((split, "train", i, salt, 0), learners, engineered)
        if not r.get("unusable"):
            w = W.World(split, "train", i, salt, 0).w
            out.append(dict(r, family=f"{w['data']}/{w['arch']}"))
    return {"dataset": "confirm_ml_episodes" if split == "mlconfirm" else "ml_dev_episodes", "worlds": out}


def transfer(prefix_a, prefix_b):
    """Per world, averaged over the trainings of each arm: log error of b minus log error of a (positive = a learns training runs better)."""
    A, B = ([v["result"] for v in R.load(q).values() if "result" in v] for q in (prefix_a, prefix_b))
    if len({tuple(r["family"]) for r in A + B}) != 1:
        raise ValueError("records of different worlds")
    s = lambda rs, f: np.mean([f(r) for r in rs], 0)
    long = lambda r: np.log(np.asarray(r["futures"]) + 0.01).mean(1)
    both = all("futures" in r for r in A + B)                                                 # the engineered learners predict no whole futures
    return {"difference": np.round(s(B, lambda r: NJ.score(r["curve"])) - s(A, lambda r: NJ.score(r["curve"])), 5).tolist(), "cluster": A[0]["family"], "dataset": A[0]["dataset"], "trainings": [len(A), len(B)],
            "difference_long": np.round(s(B, long) - s(A, long), 5).tolist() if both else None}
