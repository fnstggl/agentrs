"""Levels 4 to 10 of the competence ladder, assembled from raw records of the final measurements (``final.py``, ``mllab.py``, ``rsi.py``). Written on 2026-12-26 before any of the final
measurements existed; development results on some of the same questions were known (they are in the failure ledger) and are never used as values here.

For a comparison the value is the lower end of the 95% cluster interval of the paired difference, so "needed 0" means: better, and not by luck of the laws that were drawn.
"""
from __future__ import annotations

import numpy as np

from . import detect as D
from . import final as FI
from . import records as R
from .ladder import _pack


def _res(j):
    r = R.load(j)
    if j not in r or "result" not in r[j]:
        raise RuntimeError(f"needs {j}")
    return r[j]["result"]


def low(v):
    return float(D.boot(v["difference"], by=v["cluster"])[1])


def mean(v):
    return float(np.mean(v["difference"]))


def level4(mode="confirm"):
    """Share of what a privileged one-step planner gains over random choice that the learner's own choice reaches. Adversarial part: tasks in which the decisive experiment has no immediate value."""
    w = FI.joined(("F" if mode == "confirm" else "FD") + ".episodes.known.")["worlds"]
    J = {k: float(np.mean([x["res"][k]["J"] for x in w])) for k in ("random", "fixed", "disagree", "learned", "planner")}
    room = max(J["planner"] - J["random"], 1e-3)
    share = lambda k: (J[k] - J["random"]) / room
    late = {}
    for env in ("scan_read", "finder", "chain"):
        for pre, get in (("C.delayed.", lambda r: r["credit_learned"]["accuracy"][-1]), ("C.scaffold.", lambda r: r["belief_unbalanced"]["backward_balanced"]["accuracy"][-1])):
            r = [get(v["result"]) for v in R.load(f"{pre}{env}.").values() if "result" in v]
            if r:
                late[f"{pre}{env}"] = round(float(np.mean(r)), 3)
    best = {e: max(v for k, v in late.items() if k.endswith(e)) for e in ("scan_read", "finder", "chain")}
    e = np.mean([x["res"]["learned"]["e"] for x in w], 0)
    return _pack(0.5, share("learned"), 1.0, 0.0, max(share("fixed"), share("disagree")), e, min(best.values()), 0.9, {"J": {k: round(v, 4) for k, v in J.items()}, "delayed": late}, {"unit": "share of the planner's gain"})


def level5():
    """New activations learned from 32 worlds of a law never practised, judged on other worlds of this law, with the learner's own evidence deciding whether they speak. Positive control: 128 worlds.
    Negative control: the same new activations in worlds of another unfamiliar law. Adversarial: nothing may be lost in familiar worlds (allowed: 0.05). Growth inside one single world, the first form of
    this test, is reported beside it."""
    v, one = _res("X.new_kind.new_member.confirm"), _res("X.representation.confirm")
    dose = [mean(_res(f"X.new_kind.{k}.confirm")) for k in ("new_member8", "new_member", "new_member128")]
    return _pack(0.0, low(v), low(_res("X.new_kind.new_member128.confirm")), low(_res("X.new_kind.wrong_member.confirm")), 0.0, dose, low(_res("X.new_kind.no_forgetting.confirm")), -0.05,
                 {"gain": mean(v), "against_rehearsal": mean(_res("X.new_kind.rehearsal.confirm")), "inside_one_world": {"gain": mean(one), "lower_end": low(one), "gain_from_an_unrelated_world": float(np.mean(one["unrelated_gain"]))},
                  "per_law": {c: round(float(np.mean([d for d, q in zip(v["difference"], v["cluster"]) if q == c])), 3) for c in sorted(set(v["cluster"]))}}, {"unit": "log error"})


def level6():
    """Practice in 2,200 instead of 16 worlds: do the runs of a world with an unfamiliar law teach more? First guess not counted."""
    v, home, twin = _res("X.experience_new_laws.few16.confirm"), _res("X.experience.few16.confirm"), _res("X.experience_new_laws.twin.confirm")
    steps = [mean(_res(f"X.experience_new_laws.{f}.confirm")) for f in ("few256", "few64", "few16")]
    eng = _res("X.transfer.families.confirm")
    return _pack(0.0, low(v), low(home), low(twin), 0.0, steps, mean(eng), 0.0, {"gain": mean(v), "score_difference": v["score_difference"], "against_engineered": mean(eng), "practice_worlds_with_and_without_earlier_experience": low(_res("X.new_kind.earlier_experience.confirm"))}, {"unit": "log error"})


def level7():
    v, home = _res("X.transfer.simulators.confirm"), _res("X.beats.known.confirm")
    raw = _res("X.transfer.untrained.confirm")
    return _pack(0.0, low(v), low(home), low(raw), 0.0, np.mean(_res("F.simulators.main0")["curve"], 0), mean(_res("X.transfer.crucible.confirm")), 0.0,
                 {"gain": mean(v), "per_law": FI.laws(("simulators", "crucible"))}, {"unit": "log error"})


def level8():
    v = _res("X.transfer.ml.scratch24")
    more = FI_ml("ML.scratch.264.s", "ML.scratch.24.s")
    shuffled = FI_ml("ML.shuffled.24.s", "ML.scratch.24.s")
    eng = FI_ml("ML.physics.24.s", "ML.eng.net")
    return _pack(0.0, low(v), low(more), low(shuffled), 0.0, np.mean(_res("ML.physics.24.s0")["curve"], 0), low(_res("X.transfer.ml.shuffled24")), 0.0,
                 {"gain": mean(v), "against_engineered": mean(eng), "at_264_worlds": mean(_res("X.transfer.ml.scratch264"))}, {"unit": "log error"})


def FI_ml(a, b):
    from . import mllab
    return mllab.transfer(a, b)


def level9(st="apprentice"):
    """The learner at the end of a lineage against its untouched ancestor with the same compute. ``apprentice``: an improver that practised on other ancestors; ``learner``: one that starts blank."""
    v, u = _res(f"X.self_improvement.{st}.confirm"), _res("X.self_improvement.uniform.confirm")
    hand = _res("X.self_improvement.told.confirm")
    twin = _res("X.self_improvement.twin.confirm")
    log = [x for q in range(2) for x in _res(f"X.self_improvement.small.{st}.{q}")["log"]]
    return _pack(0.0, low(v), low(hand), low(twin), mean(u), [float(np.mean(x["learner"]["gain_at_equal_compute"])) for x in log], min(x for x in v["per_lineage"].values()), 0.0,
                 {"gain": mean(v), "random_editing": mean(u), "blank_improver": mean(_res("X.self_improvement.learner.confirm")), "edits": [[x["learner"]["edit"], x["learner"]["accepted"]] for x in log]}, {"unit": "log error"})


def level10():
    """The improver after practice against the same improver before it: who makes the better child from the same parents at the same compute? Beside it: an improver that edited itself during a lineage."""
    def d(r, a, b):
        z = [(o["target"], np.array(o["improvers"][a]["gain"]) - np.array(o["improvers"][b]["gain"])) for x in r for o in x["targets"]]
        return {"difference": np.concatenate([v for _, v in z]).tolist(), "cluster": [f"{i}:{t}" for i, (t, v) in enumerate(z) for _ in v]}
    r = [_res(f"X.improver.small.apprentice.{q}") for q in range(2)]
    v = d(r, "apprentice", "blank")
    try:
        own = d([_res(f"X.improver.small.learner.{q}") for q in range(2)], "improved", "ancestor")
    except RuntimeError:
        own = None
    return _pack(0.0, low(v), low(d(r, "told", "blank")), low(d(r, "uniform", "blank")), mean(d(r, "uniform", "blank")), [mean({"difference": np.concatenate([np.array(o["improvers"][k]["gain"]) for x in r for o in x["targets"]])})
                 for k in ("blank", "uniform", "apprentice", "told")], low(d(r, "apprentice", "uniform")), 0.0,
                 {"gain": mean(v), "told": mean(d(r, "told", "blank")), "edited_itself": own and {"gain": mean(own), "lower_end": low(own)}}, {"unit": "log error"})
