"""Confirmation on worlds that did not exist before the freeze. ``freeze`` stores hashes of the code and of the chosen checkpoints and draws the salt from which all final worlds are made.
Every function writes raw per-world numbers; the audit turns them into claims.

``mode="dev"`` runs the same code on development worlds of the training laws (a rehearsal that must work before the freeze); it can never produce a SUPPORTED claim.
"""
from __future__ import annotations

import os
import pickle
import secrets
import time

import numpy as np

from . import compare as CP
from . import neural as N
from . import pool
from . import records as R
from . import reference as RF
from . import worlds as W
from .core import digest, read_json, write_json
from .neural_eval import ckpt, data
from .neural_jobs import score

FREEZE = os.path.join(R.ROOT, "FREEZE.json")
CODE = ("neural", "neural_agent", "neural_eval", "neural_jobs", "grow", "compare", "confirm", "worlds", "episodes", "evaluate", "learner", "reference", "updaters", "detect", "audit", "library", "engine_bodies",
        "engine_fields", "engine_reactions", "engine_coupled", "engine_crucible", "engine_train", "final", "rsi", "novel", "unseen", "chooser", "planner", "mllab", "ladder", "ladder_high")
SETS = {"known": (W.TRAIN_FAMILIES, 220), "combos": (W.COMBO_FAMILIES, 80), "laws": (W.HELDOUT_FAMILIES, 160), "simulators": (W.INDEPENDENT_FAMILIES, 90), "crucible": (W.CRUCIBLE_FAMILIES, 80)}
REHEARSAL = {"known": (W.TRAIN_FAMILIES, 44), "combos": (W.DEV_COMBOS, 16)}
ENG = CP.ENG


def file_hash(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def freeze(tags, note="", extra=(), pending=()):
    """``tags``: role -> checkpoint tag. ``extra``: other files in the artifact folder that the final jobs read. ``pending``: tags still in training; they are fully determined by the frozen code, their seeds
    and the old practice worlds. Any other missing checkpoint stops the freeze. Refuses to run twice: a second freeze needs a new file name and is a new experiment."""
    if os.path.exists(FREEZE):
        raise RuntimeError("already frozen")
    missing = [t for t in tags.values() if not os.path.exists(os.path.join(R.ART, f"N_{t}.pkl")) and t not in pending]
    if missing:
        raise RuntimeError(f"no checkpoint: {missing}")
    d = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "code": {m: R.code_digest(m) for m in CODE}, "tags": tags,
         "checkpoints": {t: file_hash(os.path.join(R.ART, f"N_{t}.pkl")) for t in tags.values() if os.path.exists(os.path.join(R.ART, f"N_{t}.pkl"))},
         "extra": {x: file_hash(os.path.join(R.ART, x)) for x in extra}, "pending": sorted(set(pending) & set(tags.values())), "engineered": file_hash(os.path.join(R.ART, ENG)), "salt": secrets.token_hex(8), "sets": {k: [list(f), n] for k, (f, n) in SETS.items()}, "note": note}
    d["digest"] = digest({k: v for k, v in d.items() if k != "digest"})
    write_json(FREEZE, d)
    return d


def frozen():
    d = read_json(FREEZE)
    changed = [m for m, h in d["code"].items() if R.code_digest(m) != h] + [t for t, h in d["checkpoints"].items() if file_hash(os.path.join(R.ART, f"N_{t}.pkl")) != h] + \
        [x for x, h in d.get("extra", {}).items() if file_hash(os.path.join(R.ART, x)) != h]
    return d, changed


def where(name, mode):
    if mode == "dev":
        return f"dev_final_{name}", "dev4", "rehearsal", REHEARSAL[name]
    d, _ = frozen()
    return f"confirm_{name}", "confirm", d["salt"], SETS[name]


def build(name, mode="confirm"):
    """Matched evidence: ten runs per world, the same for every learner."""
    from . import episodes as EP
    tag, split, salt, (fams, n) = where(name, mode)
    res = pool.pmap(EP.episode, [((split, fams[i % len(fams)], i // len(fams), salt, 0), 10, 4, "mix", 0, None) for i in range(n)], chunk=4)
    bad = [r[1] for r in res if not r[0]]
    if bad:
        raise RuntimeError(bad[0])
    G = EP.groups([r[1][0] for r in res if r[1][0] is not None])
    pickle.dump(G, open(os.path.join(R.ART, f"ep_{tag}.pkl"), "wb"), protocol=5)
    return {"dataset": tag, "worlds": {str(k): int(len(g["n"])) for k, g in G.items()}, "unusable": sum(r[1][0] is None for r in res)}


def matched(role, tag, name, mode="confirm"):
    """One learner on stored evidence. ``tag`` starting with ``eng:`` = an engineered rule."""
    ds = where(name, mode)[0]
    G = data(ds)
    if tag.startswith("eng:"):
        from . import learner as LL
        kind = tag[4:]
        th = pickle.load(open(os.path.join(R.ART, ENG), "rb"))["th"] if kind == "net" else None
        f, c = RF.curves(G, LL.seed_genome()["features"], kind, th)
        return {"role": role, "tag": tag, "kind": kind, "dataset": ds, "valid": ds, "order": "stored", "family": f.tolist(), "curve": np.round(c, 5).tolist()}
    m = N.load(ckpt(tag)["model"])
    f, c = N.curves(m, G)
    return {"role": role, "tag": tag, "kind": m.kind, "dataset": ds, "valid": ds, "order": "stored", "family": f.tolist(), "curve": np.round(c, 5).tolist(), "futures_after": [1, 3, 6, 10],
            "futures": np.round(N.futures(m, G)[1], 5).tolist()}


def episodes(name, neural, first, n, mode="confirm", engineered=(("engineered", "disagree", "net"),), planner=(), start=None):
    """Whole episodes with own choice of experiments. neural: (label, tag, select)."""
    ds, split, salt, (fams, _) = where(name, mode)
    out, bad = [], []
    for f in fams:
        for i in range(first, first + n):
            r = CP.world_job((split, f, i, salt + "_episodes", 0), neural, engineered, planner)
            (bad if r.get("unusable") else out).append(r)
    return {"dataset": ds.replace("confirm_", "confirm_episodes_"), "worlds": out, "unusable": [r["key"] for r in bad]}


# ---- claims ----------------------------------------------------------------------------------------------------------------------------------------
def paired(a, b, what=score):
    """b minus a per world (positive = a is better), with the law as cluster."""
    if a["family"] != b["family"] or a["dataset"] != b["dataset"]:
        raise ValueError("records of different worlds")
    return {"difference": np.round(what(b["curve"]) - what(a["curve"]), 5).tolist(), "cluster": a["family"], "dataset": a["dataset"]}


def gained(curve):
    """How much the runs themselves taught: log error before the first run minus the mean log error afterwards. Independent of how good the first guess was."""
    c = np.log(np.asarray(curve) + 0.01)
    return c[:, 0] - c[:, 1:].mean(1)


def paired_episodes(res, a, b):
    """J of a minus J of b, per world."""
    return {"difference": [round(w["res"][a]["J"] - w["res"][b]["J"], 5) for w in res["worlds"]], "cluster": [w["family"] for w in res["worlds"]], "dataset": res["dataset"]}
