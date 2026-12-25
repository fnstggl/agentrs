"""Resumable runner. ``python run.py list [pattern]`` or ``python run.py go <pattern> [procs]``. Finished jobs are skipped; delete a record to repeat it."""
import fnmatch
import sys

from swm2.discovery import backward as BW
from swm2.discovery import diagnostics as D
from swm2.discovery import neural_eval as NE
from swm2.discovery import neural_jobs as NJ
from swm2.discovery import records as R
from swm2.discovery import grow as GR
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

    for k in ("solve", "tied", "fast", "rwm"):
        base = dict(steps=1200)
        for s in range(3):
            add(f"{k}.base.s{s}", k, seed=s, **base)
        for st in (300, 4000):
            add(f"{k}.steps{st}", k, steps=st)
        for w in (16, 64, 256):
            add(f"{k}.worlds{w}", k, worlds=w, **base)
        for d in (16, 128):
            add(f"{k}.size{d}", k, D=d, width=d, **base)
        for lr in (7e-4, 5e-3):
            add(f"{k}.lr{lr:g}", k, lr=lr, **base)
    add("solve.nomem", "solve", mem=0, **base)                                               # same number of activations, no hidden state
    add("sie.base.s0", "sie", **base)
    for k in ("refine", "tied", "fast", "rwm", "gd"):                                        # updater only: features of the trained reference, frozen, then free
        add(f"S.{k}.frozen", k, init="solve.base.s0", freeze=("slow.",), steps=600)
        add(f"S.{k}.free", k, init="solve.base.s0", steps=600, lr=1e-3)
    add("S.solve.frozen", "solve", init="solve.base.s0", freeze=("slow.",), steps=600)
    add("S.solve.free", "solve", init="solve.base.s0", steps=600, lr=1e-3)                   # control: the same extra training without a new updater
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
    for t in ("solve.base.s0", "tied.base.s0", "fast.base.s0", "rwm.base.s0", "S.refine.free"):
        J[f"A.evidence.{t}"] = (NE.evidence, (t,), {}, NEURAL)
    return J


def one(j):
    f, a, *more = jobs()[j]
    kw, mods = more if more else ({}, ("diagnostics",))
    return R.execute(j, f, a, kw, mods)


if __name__ == "__main__":
    cmd, pat = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "*")
    todo = [j for j in jobs() if fnmatch.fnmatch(j, pat)]
    if cmd == "list":
        for j in todo:
            print("done" if R.done(j) else "open", j)
    else:
        from multiprocessing import get_context
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 2
        with get_context("fork").Pool(n, maxtasksperchild=1) as p:
            for r in p.imap_unordered(one, [j for j in todo if not R.done(j)][:int(sys.argv[4]) if len(sys.argv) > 4 else None]):
                print(*r, flush=True)
