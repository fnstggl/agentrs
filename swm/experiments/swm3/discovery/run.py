"""Resumable runner. ``python run.py list [pattern]`` or ``python run.py go <pattern> [procs]``. Finished jobs are skipped; delete a record to repeat it."""
import fnmatch
import json
import os
import sys

from swm2.discovery import doubt as DB
from swm2.discovery import library as LB
from swm2.discovery import backward as BW
from swm2.discovery import diagnostics as D
from swm2.discovery import neural_eval as NE
from swm2.discovery import neural_jobs as NJ
from swm2.discovery import ladder as LD
from swm2.discovery import ladder_high as LH
from swm2.discovery import variety as VA
from swm2.discovery import quick as QU
from swm2.discovery import courses as CO
from swm2.discovery import records as R
from swm2.discovery import chooser as CH_
from swm2.discovery import compare as CP
from swm2.discovery import curriculum as CU
from swm2.discovery import derive as DR
from swm2.discovery import confirm as CF
from swm2.discovery import final as FI
from swm2.discovery import grow as GR
from swm2.discovery import mllab as ML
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
    for s in range(3):
        J[f"C.chain_limit.{s}"] = (BW.chain_limit, (s,), {}, ("diagnostics", "backward"))
    J.update(training())
    J.update(measuring())
    J.update(final("dev"))
    if os.path.exists(CF.FREEZE):                                                            # these exist only after the freeze
        J.update(final("confirm"))
        J.update(laboratory())
        for n, f in enumerate((LH.level4, LH.level5, LH.level6, LH.level7, LH.level8, LH.level9, LH.level10), 4):
            J[f"L.{n}.main.calm.s0"] = (f, (), {}, ("ladder_high", "final"))
    return J


NEURAL = ("neural", "neural_jobs", "neural_eval", "episodes")


def training():
    """Star-shaped adequacy study around one base setting, for every kind of learner that starts from random weights (E), and the staged comparison (S) on shared trained features."""
    J = {}

    def add(tag, kind, **kw):
        J[f"N.train.{tag}"] = (NJ.train, (tag, kind), kw, NEURAL)

    # G: star-shaped adequacy study with the present recipe, learners trained from random weights. The long budget is N.train.W.<kind> (2,500 steps).
    recipe = dict(horizon=25, rel=0.5, logs="wide")
    for k in ("solve", "fast", "rwm", "law"):                                                 # law from scratch is also the control for the staged line W.solve -> J.law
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
    add("G.law.steps2500", "law", **dict(base, steps=2500))
    for n in (2500, 10000, 40000):                                                            # next experiment: how far do steps carry, judged on 11 practised and 10 never practised laws (needs V.build.judge)
        add(f"Z.law.{n}", "law", valid="variety_judge", **dict(base, steps=n))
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
    for n, kw in (("adam", {}), ("turn1", {"turn": 1.0}), ("turn4", {"turn": 4.0}), ("adam.bs48", {"bs": 48, "steps": 150}), ("adam.lr3", {"lr": 4.5e-3})):      # O: more runs no longer help, so the learned functions bind. Is it the optimiser that makes them slow to sharpen? equal worlds seen
        add(f"O.{n}", "law", **{**dict(init="J.law.s0", steps=600, lr=1.5e-3, seed=70, B=24, mem=8, **recipe), **kw})
    for s in range(6):                                                                        # T: small learners as starting points for self-improvement (a fifth of the cost per step)
        add(f"T.small.s{s}", "solve", seed=s, steps=1500, lr=3e-3, horizon=12, rel=0.5, logs="wide", B=12, mem=4, width=24)
    for f in W.TRAIN_FAMILIES:                                                                  # O.only: do the laws compete for shared capacity? the same start practises one law alone
        add(f"O.only.{f}", "law", init="D.coarse.s0", families=(f,), steps=400, lr=1.5e-3, seed=71, B=24, mem=8, **recipe)
    add("O.all", "law", init="D.coarse.s0", steps=400, lr=1.5e-3, seed=71, B=24, mem=8, **recipe)
    add("O.wide", "law", init="D.coarse.s0", steps=400, lr=1.5e-3, seed=71, B=40, mem=12, width=96, **recipe)      # more room for all laws, same steps (about three times the compute)
    for s in range(3):                                                                        # main: the strongest line. Long practice of functions and form, then revision learned on top
        add(f"main.law.s{s}", "law", init=f"D.fine.s{s}", steps=5000, lr=2e-3, units=0.4, frame=0.5, seed=10 + s, fine=2, B=24, mem=8, **recipe)
        parts = ("slow.", "fast.U", "fast.a", "fast.V", "fast.P", "fast.which", "fast.trust", "fast.lam", "fast.prior")
        rev = dict(freeze=parts, horizon=25, rel=0.5, logs="wide", B=24, mem=8)
        for n, a, fi in (("S.whole", f"S.law.s{s}", 0), ("D.whole", f"D.fine.s{s}", 2), ("main.whole", f"main.law.s{s}", 2)):
            add(f"{n}.s{s}", "whole", init=a, also="W.calm.s0", steps=600, often=("regime", "cut"), lr=3e-3, seed=80 + s, fine=fi, **rev)
            add(f"{n.split('.')[0]}.calm.s{s}", "whole", init=f"{n}.s{s}", steps=400, lr=2e-3, seed=90 + s, fine=fi, **rev)      # then the ordinary mixture, as W.calm after W.revise
    LIB = NEURAL + ("library",)
    for name, start, a, b, revision, kw in (("coarse.s0", "D.coarse.s0", 150, 250, None, dict(lr=1.5e-3)), ("main.s0", "main.law.s0", 150, 350, "main.calm.s0", dict(lr=1.5e-3, fine=2))):        # LB: a library of specialised activations, kinds found by the learner itself (F15)
        m, dom = 12, ["kin"] * 6 + ["lvl"] * 6
        mem = {**dict(B=24, mem=8, **recipe), **kw}
        J[f"LB.{name}.kinds"] = (LB.kinds, (start,), {}, LIB)
        for j in range(m):
            add(f"LB.{name}.a{j}", "law", init=start, only=(f"LB.{name}.kinds", j), steps=a, seed=100 + j, **mem)
            add(f"LB.{name}.b{j}", "law", init=f"LB.{name}.a{j}", only=(f"LB.{name}.again", j), steps=b, seed=200 + j, **mem)
        J[f"LB.{name}.again"] = (LB.again, (start, [f"LB.{name}.a{j}" for j in range(m)], dom), {}, LIB)
        J[f"N.train.LB.{name}"] = (LB.study, (f"LB.{name}", start, [f"LB.{name}.b{j}" for j in range(m)], dom), {"revision": revision}, LIB)
    J["N.train.LB.base"] = (LB.study, ("LB.base", "main.law.s0", [], []), {"revision": "main.calm.s0"}, LIB)       # the declared learner as a library with one member; new kinds of worlds are added to it
    J["DB.strange"] = (DB.strange, ("dev_final_known", "dev_strange"), {}, NEURAL + ("doubt",))    # DB: doubt about the own experience (F17, designed after the first confirmation showed the failure in Crucible)
    for ds in ("dev", "dev_new", "nov_other_units", "dev_strange"):
        J[f"DB.dev.{ds}"] = (DB.study, ("main.calm.s0", ds), {}, NEURAL + ("doubt", "library"))
    J["DB.dev.mixed_up"] = (DB.study, ("main.calm.s0", "dev_final_known"), {"scramble": "outcomes"}, NEURAL + ("doubt", "library"))
    if os.path.exists(CF.FREEZE):                                                            # diagnosis on worlds already used by the first confirmation: explains F17, proves nothing
        J["DB.look.crucible"] = (DB.study, ("main.calm.s0", "confirm_crucible"), {}, NEURAL + ("doubt", "library"))
    if os.path.exists(os.path.join(R.ROOT, "FREEZE2.json")):                                  # one-time confirmation of doubt
        D2 = NEURAL + ("doubt", "library")
        for q, slack in (("crucible", 0.0), ("known", 0.05)):
            J[f"F2nd.build.{q}"] = (DB.build2, (q,), {}, D2)
            J[f"F2nd.doubt.{q}"] = (DB.study, ("main.calm.s0", f"confirm2_{q}"), {"leads": (0.1,)}, D2)
            J[f"X.doubt.{q}.confirm"] = (DB.claim, (f"F2nd.doubt.{q}", 0.1), {}, ("doubt",))
    VM = NEURAL + ("variety", "worlds")                                                       # variety of laws at a fixed number of worlds and steps
    J["V.build.practice"], J["V.build.judge"] = (VA.build, (0, 120, "variety_practice"), {}, VM), (VA.build, (1000, 12, "variety_judge"), {}, VM)
    for r in range(3):
        for a in VA.ARMS:
            J[f"N.train.V.{a}.r{r}"] = (VA.arm, (r, a), {}, VM)
    for w in ("runs", "score"):
        for a, b in (("laws16", "laws2"), ("laws16", "laws4"), ("laws16", "laws8"), ("laws16w960", "laws16")):
            J[f"X.variety.{w}.{a}_{b}.dev"] = (VA.contrast, (a, b, w), {}, ("variety",))
    QM = VM + ("quick", "library")                                                            # a start trained to be adapted quickly, against ordinary practice with the same compute
    for r in range(3):
        for h in ("quick", "mixed"):
            J[f"Q.prepare.{h}.r{r}"] = (QU.prepare, (r, h), {}, QM)
            J[f"Q.adapt.{h}.r{r}"] = (QU.adapt, (f"Q.{h}.r{r}", r), {}, QM)
        J[f"Q.adapt.start.r{r}"] = (QU.adapt, (QU.start(r), r), {}, QM)
    for a, b in (("quick", "mixed"), ("quick", "start"), ("mixed", "start")):
        for t in ("before", "after"):
            for w in ("score", "runs", "long"):
                J[f"X.quick.{a}_{b}.{t}.{w}.dev"] = (QU.contrast, (a, b, t, w), {}, ("quick",))
    J["CO.new"] = (CO.study, ("main.calm.s0", W.HELDOUT_FAMILIES, 5), {}, NEURAL + ("courses",))                       # error along whole courses, both learners on the same runs
    J["CO.known"] = (CO.study, ("main.calm.s0", W.TRAIN_FAMILIES, 4), {}, NEURAL + ("courses",))
    J["NK.bank"] = (LB.bank, ("dev_new", W.DEV_COMBOS, 14), {}, LIB)                          # NK: a kind of world the learner has never met gets a member of its own (development: combinations of practised laws)
    for f in W.DEV_COMBOS:
        for n, src in ((32, "start"), (32, "scratch"), (32, "rehearse"), (8, "start"), (128, "start")):
            J[f"NK.dev.{f}.{n}.{src}"] = (LB.new_kind, ("LB.base", f, n, "dev_new", "dev"), {"source": src}, LIB)
    J["NK.stream.dev"] = (LB.stream, ("LB.base", W.DEV_COMBOS, "dev_new", "dev"), {}, LIB)      # the same new worlds without labels, mixed with familiar ones
    J["N.train.LB.told"] = (LB.study, ("LB.told", "D.coarse.s0", [f"O.only.{f}" for f in W.TRAIN_FAMILIES], ["kin"] * 6 + ["lvl"] * 5), {}, LIB)       # kinds given by the names of the laws: privileged comparison
    add("LB.more", "law", init="D.coarse.s0", steps=4800, lr=1.5e-3, seed=71, B=24, mem=8, **recipe)      # the same compute spent on the shared mixture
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
    for st in ("learner",):                                                                   # first design (steps too few for a structural edit to pay, F16); one lineage was run and stays
        J[f"X.self_improvement.{st}.0"] = (RSI.lineage_job, (st, "W.solve.s0", 0, 3, 600, recipe), {}, RS)
    small = {"horizon": 12, "rel": 0.5, "lr": 2e-3}                                           # second design: small learners, 1,000 steps per arm. told = positive control (knows one good edit), uniform = guesses and never learns
    for q in (2, 3):                                                                         # third design (F16): the improver first practises on other ancestors
        for part in range(3):
            J[f"T.sweep.s{q}.{part}"] = (RSI.sweep, (f"T.small.s{q}", q, 8 * part, 8, 250, small), {}, RS)
    J["T.apprentice"] = (RSI.apprentice, ("T.sweep.",), {}, RS)                             # s0, s1, s4 and s5 are never part of its practice
    for q in range(2):
        J[f"X.improver.small.apprentice.{q}"] = (RSI.experience_job, (q, ((f"T.small.s{q}", small), (f"T.small.s{q + 4}", small)), 1000), {"dataset": f"confirm_rsi_exp{q}_{SALT}" if os.path.exists(CF.FREEZE) else None}, RS)
    for st, edit in (("learner", True), ("uniform", False), ("told", False), ("apprentice", False)):
        for q in range(2):
            J[f"X.self_improvement.small.{st}.{q}"] = (RSI.lineage_job, (st, f"T.small.s{q}", q, 3, 1000, small), {"self_edit": edit}, RS)
            if edit:
                J[f"X.improver.small.{st}.{q}"] = (RSI.ancestor_job, (st, f"T.small.s{q}", q, ((f"T.small.s{1 - q}", small), (f"T.small.s{q + 4}", small)), 1000), {"dataset": f"confirm_rsi_anc_{st}{q}_{SALT}" if os.path.exists(CF.FREEZE) else None}, RS)
    for q in range(2):
        J[f"T.twin.{q}"] = (RSI.twin_job, (f"T.small.s{q}", q, 3000, small), {}, RS)
    CH = NEURAL + ("chooser", "planner", "neural_agent")
    for q in range(6):
        J[f"V.branches.{q}"] = (CH_.branches, ("W.solve.s0", W.TRAIN_FAMILIES, 3 * q, 3), {}, CH)
    J["V.fit"] = (CH_.fit, ("W.solve.s0", "V.branches."), {}, CH)
    for q in range(4):
        J[f"V.dev.{q}"] = (DR.chooser_part, ("W.solve.s0", "V_W.solve.s0.pkl", W.TRAIN_FAMILIES, q, 1), {}, CH + ("compare", "derive"))
    J["X.selector.dev"] = (DR.selector, ("V.dev.", "learned", ("random", "fixed", "disagree"), "dev5"), {}, ("derive",))
    J["X.representation.dev"] = (DR.representation, (), {}, ("derive",))
    for few in ("worlds16", "worlds64", "worlds256"):
        J[f"X.experience.law.{few}"] = (DR.experience, ("G.law.base.s0", f"G.law.{few}"), {}, ("derive",))
        J[f"X.experience.{few}"] = (DR.experience, ("G.solve.base.s0", f"G.solve.{few}"), {}, ("derive",))
    for t in ("pilot.solve", "W.solve.s0", "W.rwm.s0", "D.fine.s0", "main.calm.s0"):
        J[f"X.novelty.{t}"] = (NV.novelty, (t if t != "pilot.solve" else "solve_a",), {}, NEURAL + ("novel", "reference"))
    for t in ("W.solve.s0", "W.recall.s0", "W.calm.s0", "W.refine.s0", "main.solve.s0", "D.fine.s0", "main.calm.s0"):      # P: whole episodes with own choice of experiments, development worlds
        for q in range(3):
            J[f"P.{t}.{q}"] = (CP.part, (t, W.TRAIN_FAMILIES, 2 * q, 2), {}, NEURAL + ("compare", "planner", "neural_agent"))
    for t in ("W.solve.s0", "W.fast.s0", "W.rwm.s0", "W.refine.s0", "W.recall.s0", "W.calm.s0", "main.solve.s0", "D.fine.s0", "main.law.s0", "main.calm.s0"):
        J[f"A.evidence.{t}"] = (NE.evidence, (t,), {}, NEURAL)
    for t in ("J.law.s0", "D.fine.s0", "main.calm.s0"):              # U: entities nobody measures (F13)
        J[f"U.unseen.{t}"] = (UN.study, (t, "dev"), {"n": 25}, NEURAL + ("unseen",))
    J["U.levels.D.fine.s0"] = (UN.study, ("D.fine.s0", "dev", "lvl"), {"n": 25}, NEURAL + ("unseen",))
    LM = NEURAL + ("ladder", "reference")
    for t in ("W.solve.s0", "W.calm.s0", "W.rwm.s0", "W.fast.s0", "main.solve.s0", "G.solve.base.s0", "main.calm.s0"):                        # L: levels 0-3; the memoryless twin has the training of G.solve.base
        J[f"L.0.{t}"] = (LD.level0, (t,), {}, LM)
        J[f"L.1.{t}"] = (LD.level1, (t,), {}, LM)
        J[f"L.2.{t}"] = (LD.level2_record, (t, "G.solve.nomem"), {}, LM)
        J[f"L.3.{t}"] = (LD.level3, (t, "G.solve.nomem"), {}, LM)
    return J


ROLES = {**{f"main{s}": f"main.calm.s{s}" for s in range(3)}, **{f"law{s}": f"main.law.s{s}" for s in range(3)}, **{f"solve{s}": f"J.solve.s{s}" for s in range(3)}, "rwm0": "W.rwm.s0", "fast0": "W.fast.s0", "base": "G.law.base.s0", "base1": "G.law.base.s1",
         "few16": "G.law.worlds16", "few64": "G.law.worlds64", "few256": "G.law.worlds256", "main": "main.calm.s0"}
FIN = NEURAL + ("confirm", "final", "compare")
CHOOSER = {"value": "V_W.solve.s0.pkl"}


SALT = json.load(open(CF.FREEZE))["salt"] if os.path.exists(CF.FREEZE) else ""                # read once: ``CF.frozen`` also checks every hash


def final(mode):
    """The one-time measurements after the freeze (mode confirm, jobs F.*), and the same code on development worlds (mode dev, jobs FD.*)."""
    J, F, X = {}, "F" if mode == "confirm" else "FD", "confirm" if mode == "confirm" else "devfinal"
    sets = CF.SETS if mode == "confirm" else CF.REHEARSAL
    m = {"mode": mode}
    g = {**m, "given": ROLES} if mode == "dev" else m
    for q in sets:
        J[f"{F}.build.{q}"] = (CF.build, (q, mode), {}, FIN)
        for r in [k for k in ROLES if k != "main"] + ["raw", "eng:net", "eng:eb", "eng:ridge"]:
            J[f"{F}.{q}.{r}"] = (FI.matched, (r, q), g, FIN)
    new = [q for q in sets if q in ("combos", "laws")]
    s3 = {"seeds": ("0", "1", "2")}
    C = lambda name, f, a, k: J.__setitem__(f"X.{name}.{X}", (f, a, k, ("final", "derive")))
    C("transfer.families", FI.contrast, ("main", "eng:net", new), {**m, **s3})
    C("mechanism.form", FI.contrast, ("law", "solve", ["known"]), {**m, **s3})
    C("mechanism.form_new_laws", FI.contrast, ("law", "solve", new), {**m, **s3})
    C("mechanism.revision", FI.contrast, ("main", "law", ["known"]), {**m, **s3, "what": "long"})
    C("beats.known", FI.contrast, ("main", "eng:net", ["known"]), {**m, **s3})
    for few in ("few16", "few64", "few256"):
        C(f"experience.{few}", FI.experience, (few, "known"), m)
        C(f"experience_new_laws.{few}", FI.experience, (few, new[-1]), m)
    C("experience_new_laws.twin", FI.experience, ("base1", new[-1]), m)
    if mode == "confirm":
        for q in ("known", "combos", "laws"):                                                # the equal-step pair promised for C2 in the protocol; forgotten in ROLES, checkpoints older than the freeze
            for k in range(3):
                J[f"F.{q}.jlaw{k}"] = (CF.matched, (f"jlaw{k}", f"J.law.s{k}", q), {}, FIN)
        C("mechanism.form_equal", FI.contrast, ("jlaw", "solve", ["known"]), {**m, **s3})
        C("mechanism.form_equal_new_laws", FI.contrast, ("jlaw", "solve", new), {**m, **s3})
        C("transfer.untrained", FI.contrast, ("raw", "eng:net", ["simulators"]), m)
        C("transfer.simulators", FI.contrast, ("main", "eng:net", ["simulators"]), {**m, **s3})
        C("transfer.crucible", FI.contrast, ("main", "eng:net", ["crucible"]), {**m, **s3})
        for f in W.HELDOUT_FAMILIES:
            same = [q for q in W.HELDOUT_FAMILIES if W.ENGINE_OF[q] == W.ENGINE_OF[f]]
            for n_, src in ((32, "start"), (32, "scratch"), *(((32, "rehearse"), (8, "start"), (128, "start")) if f in W.HELDOUT_FAMILIES[1::2] else ())):      # cut on 2026-12-26 13:50, see PROTOCOL
                J[f"F.new.{f}.{n_}.{src}"] = (LB.new_kind, ("LB.base", f, n_, "confirm_laws", "confirm_known"), {"source": src, "brief": n_ != 32, "other": same[(same.index(f) + 1) % len(same)] if (n_, src) == (32, "start") else None, "split": "confirm", "salt": SALT + "_practice"}, FIN + ("library",))
            J[f"F.grown.{f}"] = (FI.grown, ("law0", "laws", f), {**m, "n": 12}, FIN + ("grow",))
        J["F.stream"] = (LB.stream, ("LB.base", W.HELDOUT_FAMILIES, "confirm_laws", "confirm_known"), {"k": 5, "split": "confirm", "salt": SALT + "_practice"}, FIN + ("library",))
        for name, on in (("unlabelled", "new"), ("unlabelled_known", "known")):
            C(f"new_kind.{name}", LB.stream_claim, ("F.stream", on), {})
        w, a, z = (32, "start", "with"), (32, "start", "alone"), (32, "start", "before")
        for name, x, y, on in (("new_member", w, z, "new"), ("new_member8", (8, "start", "with"), z, "new"), ("new_member128", (128, "start", "with"), z, "new"), ("earlier_experience", a, (32, "scratch", "alone"), "new"),
                               ("no_forgetting", w, z, "known"), ("forgetting_without_library", a, z, "known"), ("rehearsal", w, (32, "rehearse", "alone"), "new"), ("rehearsal_known", w, (32, "rehearse", "alone"), "known"),
                               ("wrong_member", w, z, "other")):
            C(f"new_kind.{name}", LB.new_claim, ("F.new.", x, y, on), {})
        C("representation", FI.grown_claim, ("F.grown.",), {})
        for q in range(4):
            J[f"F.unseen.{q}"] = (FI.unseen, ("main0", "known"), {**m, "n": 60, "parts": 4, "part": q}, FIN + ("unseen",))
        C("unseen", FI.unseen_claim, ("F.unseen.",), {})
        C("unseen_none", FI.unseen_claim, ("F.unseen.",), {"hidden": 0})
        for st in ("learner", "apprentice", "uniform", "told", "twin"):
            for q in range(1 if st in ("told", "learner") else 2):
                J[f"F.lineage.{st}.{q}"] = (FI.lineage, (st, q, f"T.small.s{q}"), m, FIN + ("rsi",))
            C(f"self_improvement.{st}", FI.pooled, (f"F.lineage.{st}.",), {})
    J[f"A.evidence.{X}"] = (NE.evidence, ("main.calm.s0", CF.where("known", mode)[0] if mode == "dev" or os.path.exists(CF.FREEZE) else ""), {}, NEURAL)
    ways = [("random", "main0", "random"), ("fixed", "main0", "fixed"), ("disagree", "main0", "disagree"), ("learned", "main0", "disagree", CHOOSER), ("solve", "solve0", "fixed")]
    n = 6 if mode == "confirm" else 1
    for q in range(n):
        J[f"{F}.episodes.known.{q}"] = (FI.episodes, ("known", q, 1, ways), {**g, "planner": True}, FIN + ("chooser", "planner", "neural_agent"))
    if mode == "confirm":
        for q in range(3):
            J[f"F.episodes.laws.{q}"] = (FI.episodes, ("laws", q, 1, ways), g, FIN + ("chooser", "neural_agent"))
            J[f"F.episodes.simulators.{q}"] = (FI.episodes, ("simulators", 2 * q, 2, ways), g, FIN + ("chooser", "neural_agent"))
    C("selector", FI.choice, (f"{F}.episodes.known.", "learned", ("random", "fixed", "disagree")), {})
    C("episodes.engineered", FI.choice, (f"{F}.episodes.known.", "fixed", "engineered"), {})
    for q in ("laws", "simulators"):
        C(f"episodes.{q}", FI.choice, (f"{F}.episodes.{q}.", "fixed", "engineered"), {})
    return J


def laboratory():
    """Training runs of real networks as worlds. Every arm has the same steps and the same worlds; settings were fixed in ``mllab`` before the first score."""
    J, MLM = {}, NEURAL + ("mllab", "confirm", "engine_train")
    for q in ML.SETS:
        J[f"ML.build.{q}"] = (ML.build, (q,), {}, MLM)
    for k in (24, 88, 264):
        for a in ML.ARMS:
            for s in range(2):
                J[f"N.train.ml.{a}.law0.{k}.s{s}"] = (ML.arm, (a, "law0", k, s), {}, MLM)
                J[f"ML.{a}.{k}.s{s}"] = (ML.score, (f"ml.{a}.law0.{k}.s{s}",), {}, MLM)
    J["N.train.ml.scratch4.law0.24.s0"] = (ML.arm, ("scratch4", "law0", 24, 0), {}, MLM)
    J["ML.scratch4.24.s0"] = (ML.score, ("ml.scratch4.law0.24.s0",), {}, MLM)
    J["X.transfer.ml.steps24"] = (ML.transfer, ("ML.physics.24.s", "ML.scratch4.24.s"), {}, ("mllab",))
    for q in range(3):                                                                       # whole investigations: own runs of real trainings, and how good the schedule is that the learner would pick
        J[f"ML.episodes.{q}"] = (ML.episodes, ([("physics", "ml.physics.law0.264.s0", "fixed"), ("scratch", "ml.scratch.law0.264.s0", "fixed"), ("zero", "main.calm.s0", "fixed")], 8 * q, 8), {}, MLM)
    J["ML.zero"] = (ML.score, ("zero",), {"role": "main"}, MLM)
    for e in ("net", "eb", "ridge"):
        J[f"ML.eng.{e}"] = (ML.score, (f"eng:{e}",), {}, MLM)
    for k in (24, 88, 264):
        for b in ("scratch", "shuffled"):
            J[f"X.transfer.ml.{b}{k}"] = (ML.transfer, (f"ML.physics.{k}.s", f"ML.{b}.{k}.s"), {}, ("mllab",))
    return J


def one(j):
    f, a, *more = jobs()[j]
    kw, mods = more if more else ({}, ("diagnostics",))
    return R.execute(j, f, a, kw, mods)


if __name__ == "__main__":
    cmd, pat = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "*")
    ALL = list(jobs())
    todo = list(dict.fromkeys(j for q in pat.split(",") for j in ALL if fnmatch.fnmatch(j, q)))      # several patterns = that order
    if cmd == "list":
        for j in todo:
            print("done" if R.done(j) else "open", j)
    else:
        import time
        from multiprocessing import get_context
        n, limit = int(sys.argv[3]) if len(sys.argv) > 3 else 2, int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
        ctx, alive = get_context("fork"), {}                                                 # one process per job: a killed one (out of memory) is reported, not waited for, and a job may start its own workers
        todo = [j for j in todo if not R.done(j)][:limit]
        while todo or alive:
            while todo and len(alive) < n:
                j = todo.pop(0)
                if not R.done(j):
                    alive[j] = ctx.Process(target=lambda j=j: print(*one(j), flush=True))
                    alive[j].start()
            time.sleep(0.5)
            for j in [j for j, p in alive.items() if not p.is_alive()]:
                p = alive.pop(j)
                if not R.done(j):
                    print(j, "KILLED, exit code", p.exitcode, flush=True)
