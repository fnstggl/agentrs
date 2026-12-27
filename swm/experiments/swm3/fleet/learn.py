"""How much does a researcher gain from practice, from observing, and from size? One width per process; all rows side by side.

Rows: (observing or blind) x two step sizes x seeds. Blind rows know time, horizon and the tensor's kind, so they can learn a schedule but no reaction.
Judged on 1024 problems common to all rows: ``near`` (new rows of known tables, known mechanisms) and ``develop`` (unknown tables, unknown mechanisms).
python learn.py WIDTH FAMILY STEPS [NAME LIMIT PUSH [write] [blind] [seedsFIRST] [lrA,B] [n=SEEDS]]
With a NAME: only observing rows, 32 seeds per step size, step size with warm-up and linear decay, running mean of the weights judged as well; LIMIT and PUSH of the guarded
learning signal (engine.Guard), LIMIT 0 = plain gradient. ``write``: the researcher also writes an update function with a memory (engine.EXT numbers per tensor);
``blind``: nobody observes anything but the schedule. ``terms`` (with ``write``): instead of a function the researcher writes the strengths of three given terms, the ones that practice
had pointed to when it could write functions (ledger G23, G25); the other numbers it writes are ignored."""
import contextlib
import hashlib
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

from swm2.fleet import banks as BK, engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R, supervision as SV

LR, SEEDS, MARKS = (3e-3, 1e-2), 6, (0, 32, 64, 128, 256, 512, 1024, 2048)


def judge(who, rows, pools, family):
    return {k: RC.evaluate(who, p, ["common"] * rows, family, 4, 256, name="learn " + k).cpu().numpy().round(5).tolist() for k, p in pools.items()}


def judge_rows(c, th, sees, pools, family, n=16):
    """The same numbers for many rows, a few at a time."""
    d = [judge(c.bind(th[i:i + n], sees[i:i + n]), len(th[i:i + n]), pools, family) for i in range(0, len(th), n)]
    return {k: sum((x[k] for x in d), []) for k in pools}


def strengths(x, size, spread, g, mh, vh, a, P, scale, s):
    """In place of a written function: gradient/sqrt(v), weight/rms(weights) and weight, with strengths from the first three numbers. A new researcher starts with (1, 0, 0) there, which is
    read as no term at all, so it starts as the same AdamW as everybody. The memory is never used."""
    k = [spread(x[..., i] - float(i == 0)) for i in range(3)]
    return k[0] * g / torch.sqrt(vh) + k[1] * P / (scale + 1e-3) + k[2] * P, s


@contextlib.contextmanager
def form(name):
    """``terms``: inside, what is written beyond the 12 numbers is read by ``strengths``. Anything else: nothing changes."""
    usual = F.apply_written
    if name == "terms":
        F.apply_written, old = strengths, dict(F.FAST["fn"])
        F.FAST["fn"].clear()                                                                 # compiled updates know the function they were compiled with
    try:
        yield
    finally:
        if name == "terms":
            F.apply_written = usual
            F.FAST["fn"].clear()
            F.FAST["fn"].update(old)


def contents(kind):
    """What a pool really holds, computed from its tensors and not read from its label (R000018/F53): digest of everything, after the digest it carries and, for judging pools, the count of new rows
    that decides which problems may be used have been recomputed."""
    d = torch.load(os.path.join(PO.DIR, kind + ".pt"), map_location="cpu", weights_only=True)
    if hashlib.sha256(b"".join(d[k].numpy().tobytes() for k in ("X", "y", "Xq", "yq", "n", "k"))).hexdigest()[:16] != d["digest"]:
        raise RuntimeError(f"{kind}: other problems than its digest says")
    if kind != "practice" and not np.array_equal(PO.novelty(d), d["novel"].numpy()):
        raise RuntimeError(f"{kind}: other problems may be used than its rows allow")
    return BK.full(d)


def mark(x):
    """Digest of one researcher's weights, or of one fixed rule."""
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().astype(np.float32).tobytes()).hexdigest()[:16]


if __name__ == "__main__":
    width, family, T = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    F.FAST["on"] = True
    name = sys.argv[4] if len(sys.argv) > 4 else ""
    guard = (float(sys.argv[5]), float(sys.argv[6])) if name and float(sys.argv[5]) else ()
    first = next((int(a[5:]) for a in sys.argv if a.startswith("seeds")), 0)                 # "seeds1000": new seeds, for a confirmation
    LR = tuple(float(x) for x in next((a[2:] for a in sys.argv if a.startswith("lr")), "3e-3,1e-2").split(","))
    SEEDS = next((int(a[2:]) for a in sys.argv if a[:2] == "n=" ), 64 // len(LR)) if name else SEEDS
    rows = list(itertools.product(("blind" not in sys.argv,) if name else (True, False), LR, range(first, first + SEEDS)))
    F.FAST["again"] = "write" in sys.argv or family == "varied"                              # half the memory, the same numbers (tested)
    c, pool, pools = F.Controller(width, write="write" in sys.argv), PO.Pool("practice"), {k: PO.Pool(k) for k in ("near", "develop")}
    kind = "12 numbers" if "write" not in sys.argv else "terms" if "terms" in sys.argv else "function"
    sees = F.sight([r[0] for r in rows], c.nf, "cuda")
    th = c.fresh(*[("learn", s) for _, _, s in rows])                                         # same start and same problems for the arms of a seed
    q = RC.Pupils(c, th, [("learn", s) for _, _, s in rows], RC.World(family=family, guard=guard), pool, T, sees=sees)
    Z, t0, out = torch.stack([R.inverse(lr=l, wd=1e-4, **(dict(warmup=0.05, cool=1.0) if name else {})) for _, l, _ in rows]).cuda(), time.time(), {}

    inputs, me = contents("practice"), hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]
    mean, tag = {"P": th.clone()}, f"learn_{family}_{width}" + (f"_{name}" if name else "")

    def after(s):
        mean["P"] = mean["P"] + (s["P"] - mean["P"]) / min(8, s["a"] / 8)
        if s["a"] in MARKS and name:
            out[s["a"]] = {k: judge_rows(c, x, sees, pools, family) for k, x in (("last", s["P"]), ("mean", mean["P"]))}
            m = {k: {p: np.array(v).mean(1).reshape(len(LR), SEEDS) for p, v in d.items()} for k, d in out[s["a"]].items()}
            print(tag, s["a"], json.dumps({k: {p: {"median": np.median(v, 1).round(4).tolist(), "worst": v.max(1).round(3).tolist()} for p, v in d.items()} for k, d in m.items()}), round(time.time() - t0), "s", flush=True)
            RD.keep(tag, dict({k: v for k, v in s.items() if k != "rules"}, mean=mean["P"]))     # weights first: a record never speaks of weights that are not there (R000017/F50)
            RD.save(tag, dict(width=width, params=c.layout.N, family=family, rows=rows, guard=guard, write=c.out, curve=out, planned=T, wall_s=round(time.time() - t0), target_steps=q.targets, pools={k: p.digest for k, p in pools.items()},
                              weights={"step": s["a"], "rows": [mark(x) for x in s["P"]]}, form=kind, practice=inputs, learned_by=me))
        elif s["a"] in MARKS:
            out[s["a"]] = judge(c.bind(s["P"], sees), len(rows), pools, family)
            m = {k: np.array(v).mean(1).reshape(2, len(LR), SEEDS).mean(2).round(4).tolist() for k, v in out[s["a"]].items()}
            print(width, family, s["a"], json.dumps(m), round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "GB", flush=True)
            RD.save(f"learn_{family}_{width}", dict(width=width, params=c.layout.N, family=family, rows=rows, curve=out, planned=T, wall_s=round(time.time() - t0), target_steps=q.targets, pools={k: p.digest for k, p in pools.items()}))
            RD.keep(f"learn_{family}_{width}", {k: v for k, v in s.items() if k != "rules"})
        SV.breathe()
    with form(kind):
        out[0] = judge_rows(c, th, sees, pools, family)
        print(width, family, 0, kind, {k: round(float(np.mean(v)), 4) for k, v in out[0].items()}, flush=True)
        RC.course(F.fixed(Z), q, T, after=after)
