"""Resumable runner. ``python run.py list [pattern]`` or ``python run.py go <pattern> [procs]``. Finished jobs are skipped; delete a record to repeat it."""
import fnmatch
import sys

from swm2.discovery import backward as BW
from swm2.discovery import diagnostics as D
from swm2.discovery import neural_eval as NE
from swm2.discovery import neural_jobs as NJ
from swm2.discovery import ladder as LD
from swm2.discovery import records as R
from swm2.discovery import chooser as CH_
from swm2.discovery import compare as CP
from swm2.discovery import curriculum as CU
from swm2.discovery import derive as DR
from swm2.discovery import grow as GR
from swm2.discovery import novel as NV
from swm2.discovery import rsi as RSI
from swm2.discovery import unseen as UN
from swm2.discovery import worlds as W


def jobs():
    J = {}
    for s in range(5):
        J[f"B.shortcut.with_cue.{s}"] = (D.shortcut, (1, s))
        J[f"B.shortcut.cue_randomised.{s}"] = (D.shortcut, (0, s))
        J[f"E.history.{s}"] = (D.history, (s,))
    for e in D.ENVS:
        for s in range(3):
            J[f"C.delayed.{e}.{s}"] = (D.delayed, (e, s))
            J[f"C.scratch.{e}.{s}"] = (D.from_scratch, (e, s))
            if e != "scan_read":
                J[f"C.scaffold.{e}.{s}"] = (BW.experiment, (e, s), {}, ("diagnostics", "backward"))
    J.update(training())
    J.update(measuring())
    return J


NEURAL = ("neural", "neural_jobs", "neural_eval", "episodes")


def training():
    """Star-shaped adequacy study around one base setting, for every kind of learner that starts from random weights (E), and the staged comparison (S) on shared trained features."""
    J = {}

    def add(tag, kind, **kw):
        J[f"N.train.{tag}"] = (NJ.train, (tag, kind), kw, NEURAL)

    # G: star-shaped adequacy study with the present recipe, learners trained from random weights. The long budget is N.train.W.<kind> (2,500 steps).
    recipe = dict(horizon=25, rel=0.5, logs="wide")
    for k in ("solve", "fast", "rwm"):
        base = dict(steps=1200, **recipe)
        for s in range(2 if k != "solve" else 1):
            add(f"G.{k}.base.s{s}", k, seed=s, **base)
        add(f"G.{k}.steps300", k, **dict(base, steps=300))
        for w in (16, 64, 256):
            add(f"G.{k}.worlds{w}", k, worlds=w, **base)
        for d in (16, 128):
            add(f"G.{k}.size{d}", k, D=d, width=d, **base)
        for lr in (7e-4, 5e-3):
            add(f"G.{k}.lr{lr:g}", k, lr=lr, **base)
    add("G.solve.nomem", "solve", mem=0, **base)                                              # same number of activations, no hidden state
    # S: only the update is learned, on the frozen activations of one trained learner (staged training); ``refine`` also gets its own adequacy study
    st = dict(init="W.solve.s0", freeze=("slow.",), steps=1000, lr=2e-3, B=24, mem=8, **recipe)
    for k in ("tied", "fast", "rwm", "gd", "solve"):
        add(f"S.{k}", k, **st)
    for n, kw in (("steps300", {"steps": 300}), ("steps2500", {"steps": 2500}), ("worlds16", {"worlds": 16}), ("worlds64", {"worlds": 64}), ("worlds256", {"worlds": 256}), ("size16", {"D": 16}), ("size128", {"D": 128}),
                  ("lr7e-4", {"lr": 7e-4}), ("lr5e-3", {"lr": 5e-3})):
        add(f"S.refine.{n}", "refine", **{**st, **kw})
    for k in ("solve", "fast", "sie", "rwm"):                                                 # H: does practice on whole predicted futures repair long predictions? equal extra steps
        for h in (0, 25):
            add(f"H.{k}.h{h}", k, init=f"{k}_a", steps=600, lr=1e-3, horizon=h)
    for n, k, kw in (("control", "solve", {}), ("recall", "recall", {}), ("logs", "solve", {"logs": True})):      # M: one new mechanism at a time, from the same learner, equal extra steps
        add(f"M.{n}", k, init="H.solve.h25", steps=800, lr=1e-3, horizon=25, **kw)
    add("M.recall2", "recall", init="M.recall", freeze=("slow.",), steps=600, lr=5e-3)        # the weighing network alone, fast: did it only learn too slowly?
    for s in range(2):                                                                        # W: features on a logarithmic scale that start with many different exponents, from scratch
        add(f"W.solve.s{s}", "solve", seed=s, steps=2500, horizon=25, rel=0.5, logs="wide", B=24, mem=8)
        add(f"W.touch.s{s}", "solve", seed=s, steps=2500, horizon=25, rel=0.5, logs="wide", B=24, mem=8, touch=True)      # hidden state may multiply the present (F11)
        add(f"W.old.s{s}", "solve", seed=s, steps=2500, horizon=25, rel=0.5, B=24, mem=8)
        for k in ("rwm", "fast"):                                                             # the same features and losses for the two learners whose update is learned
            add(f"W.{k}.s{s}", k, seed=s, steps=2500, horizon=25, rel=0.5, logs="wide", B=24, mem=8)
        add(f"W.recall.s{s}", "recall", init=f"W.solve.s{s}", freeze=("slow.",), steps=600, lr=5e-3, horizon=25, rel=0.5, logs="wide", B=24, mem=8, seed=s)
        add(f"W.recall4.s{s}", "recall", init=f"W.solve.s{s}", freeze=("slow.",), steps=600, often=("regime", "cut"), lr=5e-3, horizon=25, rel=0.5, logs="wide", B=24, mem=8, seed=s)
        add(f"W.revise.s{s}", "revise", init=f"W.solve.s{s}", freeze=("slow.",), steps=600, often=("regime", "cut"), lr=5e-3, horizon=25, rel=0.5, logs="wide", B=24, mem=8, seed=s)
        add(f"W.calm.s{s}", "revise", init=f"W.revise.s{s}", freeze=("slow.",), steps=500, lr=3e-3, horizon=25, rel=0.5, logs="wide", B=24, mem=8, seed=20 + s)      # then the ordinary mixture: is suspicion in stable worlds the price of one-sided practice?
        add(f"W.revise1.s{s}", "revise", init=f"W.solve.s{s}", freeze=("slow.",), steps=1100, lr=5e-3, horizon=25, rel=0.5, logs="wide", B=24, mem=8, seed=s)      # the ordinary mixture from the start, equal steps
        add(f"W.refine.s{s}", "refine", init=f"W.solve.s{s}", freeze=("slow.",), steps=1000, lr=2e-3, horizon=25, rel=0.5, logs="wide", B=24, mem=8, seed=s)
        add(f"main.solve.s{s}", "solve", init=f"W.solve.s{s}", steps=5000, lr=2e-3, units=0.4, frame=0.5, horizon=25, rel=0.5, logs="wide", B=24, mem=8, seed=10 + s)      # was still improving: twice the training again
        add(f"main.recall.s{s}", "recall", init=f"main.solve.s{s}", freeze=("slow.",), steps=600, units=0.4, frame=0.5, often=("regime", "cut"), lr=5e-3, horizon=25, rel=0.5, logs="wide", B=24, mem=8, seed=s)
    for s in range(3):                                                                        # law: a learned form of laws (F14). Frozen functions, then functions and form together; control = S.solve and J.solve with equal steps
        add(f"S.law.s{s}", "law", **{**st, "init": f"W.solve.s{min(s, 1)}"}, seed=s)
        add(f"J.law.s{s}", "law", init=f"W.solve.s{min(s, 1)}", steps=1500, lr=2e-3, seed=30 + s, B=24, mem=8, **recipe)
        add(f"J.solve.s{s}", "solve", init=f"W.solve.s{min(s, 1)}", steps=1500, lr=2e-3, seed=30 + s, B=24, mem=8, **recipe)
        for n, fi in (("coarse", 0), ("fine", 2)):                                            # D: evidence read along the measured path and midpoint steps forward, against more of the same (equal steps)
            add(f"D.{n}.s{s}", "law", init=f"J.law.s{s}", steps=1500, lr=1.5e-3, seed=60 + s, fine=fi, B=24, mem=8, **recipe)
    for s in range(3):                                                                        # main: the strongest line. Long practice of functions and form, then revision learned on top
        add(f"main.law.s{s}", "law", init=f"D.fine.s{s}", steps=5000, lr=2e-3, units=0.4, frame=0.5, seed=10 + s, fine=2, B=24, mem=8, **recipe)
        parts = ("slow.", "fast.U", "fast.a", "fast.V", "fast.P", "fast.which", "fast.trust", "fast.lam", "fast.prior")
        rev = dict(freeze=parts, horizon=25, rel=0.5, logs="wide", B=24, mem=8)
        for n, a, fi in (("S.whole", f"S.law.s{s}", 0), ("D.whole", f"D.fine.s{s}", 2), ("main.whole", f"main.law.s{s}", 2)):
            add(f"{n}.s{s}", "whole", init=a, also="W.calm.s0", steps=600, often=("regime", "cut"), lr=3e-3, seed=80 + s, fine=fi, **rev)
    for q in CU.PLANS:                                                                        # K: order and shares of the practised laws; same steps, same worlds
        add(f"K.solve.{q}", "solve", steps=1200, plan=q, **recipe)
    for f, names in (("power", ("n",)), ("contact", ("n", "rc")), ("valve", ("hi", "lo")), ("screened", ("n", "lam"))):      # U: is a weak law weak because its nonlinear constants cannot be learned inside a world?
        for n, kw in (("plain", {}), ("told", {"told": names})):
            add(f"U.{f}.{n}", "solve", steps=800, families=(f,), B=24, mem=8, **recipe, **kw)
    for w in (1.0, 4.0):                                                                      # Q: is the long error traded against the one-step error by the loss? same start, same steps
        add(f"Q.weight{w:g}", "solve", init="W.solve.s0", steps=1000, lr=1e-3, weight=w, B=24, mem=8, **recipe)
    for fl in (1e-3, 1e-4):                                                                    # Q.floor: below which unexplained share does the loss stop asking for precision? control = Q.weight1
        add(f"Q.floor{fl:g}", "solve", init="W.solve.s0", steps=1000, lr=1e-3, floor=fl, B=24, mem=8, **recipe)
    for f, fl in (("power", 1e-4),):
        add(f"U.{f}.floor", "solve", steps=800, families=(f,), floor=fl, B=24, mem=8, **recipe)
    for f in ("valve", "trail", "release"):                                                    # SP: one law alone. Is a weak score in this law the architecture, or the sharing of capacity?
        for n, kw in (("mem8", {}), ("mem16", {"mem": 16}), ("touch", {"touch": True})):
            add(f"SP.{f}.{n}", "solve", steps=800, families=(f,), **{**dict(horizon=25, rel=0.5, logs="wide", B=24, mem=8), **kw})
    keep = [f for f in W.TRAIN_FAMILIES if f not in UNSEEN]
    for s in range(2):
        add(f"unseen.solve.s{s}", "solve", seed=s, families=keep, steps=1600)
    return J


UNSEEN = ("gyro", "trail", "valve", "release")                                               # left out of training to study new mechanisms without touching reserved families


def measuring():
    J = {}
    for n, k, w in (("ridge", "ridge", None), ("eb", "eb", None), ("net200", "net", "U_net_1_2200_200_0.pkl"), ("net800", "net", "U_net_1_2200_800_0.pkl"), ("net2400", "net", "U_net_1_2200_2400_0.pkl")):
        J[f"N.ref.{n}.dev"] = (NJ.reference, (n, k, w, "dev"), {}, ("reference", "neural_jobs", "meta", "updaters"))
    for f in W.TRAIN_FAMILIES:
        J[f"F.grow.unseen.solve.s0.{f}"] = (GR.family_job, ("unseen.solve.s0", f), {"n": 12}, NEURAL + ("grow",))
    folds = {"gyro-valve": ("gyro", "valve"), "trail-release": ("trail", "release")}          # F2: growth with a start learned on two laws, tested on all four laws the base never practised
    for n, f in folds.items():
        J[f"F2.meta.{n}"] = (GR.meta, ("unseen.solve.s0", f), {"steps": 400, "name": f"SP2_{n}.pkl"}, NEURAL + ("grow",))
    for n in ("none", *folds):
        for f in UNSEEN:
            J[f"F2.grow.{n}.{f}"] = (GR.family_job2, ("unseen.solve.s0", f), {"n": 20, "steps": 8, "start": None if n == "none" else f"SP2_{n}.pkl"}, NEURAL + ("grow",))
    for f in W.TRAIN_FAMILIES:                                                                # does growth inside the world also sharpen laws the learner has practised (F8)?
        J[f"F2.known.{f}"] = (GR.family_job2, ("W.solve.s0", f), {"n": 12, "steps": 24, "start": "SP2_trail-release.pkl"}, NEURAL + ("grow",))
    recipe, RS = {"horizon": 24, "rel": 0.5, "lr": 1e-3}, NEURAL + ("rsi", "novel")
    for st in ("learner", "uniform", "racer"):                                                # X.self_improvement: three generations at equal compute; X.improver: does the improver itself get better?
        for q in range(2):
            J[f"X.self_improvement.{st}.{q}"] = (RSI.lineage_job, (st, "W.solve.s0", q, 3, 400, recipe), {}, RS)
            if st != "uniform":
                J[f"X.improver.{st}.{q}"] = (RSI.ancestor_job, (st, "W.solve.s0", q, (("W.solve.s1", recipe), ("W.old.s0", recipe), ("unseen.solve.s0", recipe)), 400), {}, RS)
    CH = NEURAL + ("chooser", "planner", "neural_agent")
    for q in range(6):
        J[f"V.branches.{q}"] = (CH_.branches, ("W.solve.s0", W.TRAIN_FAMILIES, 3 * q, 3), {}, CH)
    J["V.fit"] = (CH_.fit, ("W.solve.s0", "V.branches."), {}, CH)
    for q in range(4):
        J[f"V.dev.{q}"] = (DR.chooser_part, ("W.solve.s0", "V_W.solve.s0.pkl", W.TRAIN_FAMILIES, q, 1), {}, CH + ("compare", "derive"))
    J["X.selector.dev"] = (DR.selector, ("V.dev.", "learned", ("random", "fixed", "disagree"), "dev5"), {}, ("derive",))
    J["X.representation.dev"] = (DR.representation, (), {}, ("derive",))
    for few in ("worlds16", "worlds64", "worlds256"):
        J[f"X.experience.{few}"] = (DR.experience, ("G.solve.base.s0", f"G.solve.{few}"), {}, ("derive",))
    for t in ("pilot.solve", "W.solve.s0", "W.rwm.s0", "main.recall.s0"):
        J[f"X.novelty.{t}"] = (NV.novelty, (t if t != "pilot.solve" else "solve_a",), {}, NEURAL + ("novel", "reference"))
    for t in ("W.solve.s0", "W.recall.s0", "W.calm.s0", "W.refine.s0", "main.solve.s0", "main.union.s0"):      # P: whole episodes with own choice of experiments, development worlds
        for q in range(3):
            J[f"P.{t}.{q}"] = (CP.part, (t, W.TRAIN_FAMILIES, 2 * q, 2), {}, NEURAL + ("compare", "planner", "neural_agent"))
    for t in ("W.solve.s0", "W.fast.s0", "W.rwm.s0", "W.refine.s0", "W.recall.s0", "W.calm.s0", "main.solve.s0"):
        J[f"A.evidence.{t}"] = (NE.evidence, (t,), {}, NEURAL)
    for t in ("J.law.s0", "J.law.s1", "D.fine.s0", "D.whole.s0", "main.whole.s0"):              # U: entities nobody measures (F13)
        J[f"U.unseen.{t}"] = (UN.study, (t, "dev"), {"n": 25}, NEURAL + ("unseen",))
    J["U.levels.D.fine.s0"] = (UN.study, ("D.fine.s0", "dev", "lvl"), {"n": 25}, NEURAL + ("unseen",))
    LM = NEURAL + ("ladder", "reference")
    for t in ("W.solve.s0", "W.calm.s0", "W.rwm.s0", "W.fast.s0", "main.solve.s0", "G.solve.base.s0"):                        # L: levels 0-3; the memoryless twin has the training of G.solve.base
        J[f"L.0.{t}"] = (LD.level0, (t,), {}, LM)
        J[f"L.1.{t}"] = (LD.level1, (t,), {}, LM)
        J[f"L.2.{t}"] = (LD.level2_record, (t, "G.solve.nomem"), {}, LM)
        J[f"L.3.{t}"] = (LD.level3, (t, "G.solve.nomem"), {}, LM)
    return J


def one(j):
    f, a, *more = jobs()[j]
    kw, mods = more if more else ({}, ("diagnostics",))
    return R.execute(j, f, a, kw, mods)


if __name__ == "__main__":
    cmd, pat = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "*")
    todo = list(dict.fromkeys(j for q in pat.split(",") for j in jobs() if fnmatch.fnmatch(j, q)))      # several patterns = that order
    if cmd == "list":
        for j in todo:
            print("done" if R.done(j) else "open", j)
    else:
        from multiprocessing import get_context
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 2
        with get_context("fork").Pool(n, maxtasksperchild=1) as p:
            for r in p.imap_unordered(one, [j for j in todo if not R.done(j)][:int(sys.argv[4]) if len(sys.argv) > 4 else None]):
                print(*r, flush=True)
