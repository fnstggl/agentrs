"""Preparation of the first editor. 64 researchers side by side (8 seeds x 8 step sizes or fewer) practise a mixture of training networks and improving researchers.

Judged at marks on development problems: ``networks`` (what its rules do for networks) and ``young`` / ``mature``: it edits researchers nobody practised on (3 fresh ones,
1 with 256 steps of other origin) with 32 steps; the edited ones are judged on 512 common problems. Every fixed rule of ``opponents3`` edits the same recipients.
The practice step size warms up over 5% and falls linearly to 0 (constant step sizes left researchers that jump between good and useless, records learn_wide_*); next to the last
weights their running mean (rate 1/8 per 8 steps) is judged as well.
Seeds: 100 and up for choosing the preparation, 0-63 for the editors of lineages 0-55.
python prepare.py NAME FAMILY WIDTH DEEP STEPS lr,lr,.. FIRST_SEED [CONTINUE_FROM] [end=WEIGHT] [untrained=SHARE] [curved=STEP] [write=1] [each=RECIPIENTS] [length=STEPS]
end: weight of the final loss in the lesson of an editor (ledger G8). untrained: share of practice recipients without any practice of their own (0.25 = one of the four ages).
curved: the lesson contains the curvature of the pupil's losses (recurse.Curved).
write: the editor also writes an update function with a memory for every tensor of its pupil (engine.EXT numbers).
each: recipients that an editor practises on in one editing step (64 in all, so 64 / each editors); its lesson is their mean. length: steps of an edit in practice (the test has 32)."""
import json
import os
import sys
import time

import numpy as np
import torch

from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R, supervision as SV

M = 32
GUARD = (0.3, 0.1)                                                                           # learning signal of all level-3 experiments (engine.Guard), the same for every arm; judging never uses it


START = 5e-3                                                                                 # editors start as tuned AdamW (the best step size for networks and for young researchers alike)
FEW = 8                                                                                      # problems per practice step of a recipient, in practice and in the test alike


ALONG = 10.0                                                                                 # weight of the losses along an edit in the lesson of an editor: inverse-variance weight measured with gradsize.py (agreement of two tasks 0.148 along, 0.038 at the end)


def editor(width=48, write=False):
    """Editors see the size of a recipient's weights before their first step: otherwise the first 8 steps of an edit, a quarter of the tested length, are written blindly and must suit
    untrained and mature recipients alike (ledger G6)."""
    return F.Controller(width, lr=START, early=True, write=write)


def world(fam, **k):
    return RC.World(**{**dict(family=fam, guard=GUARD, sub_B=FEW, along=ALONG), **k})


SETS = 16
BROAD = ((8, 4), (8, 16), (16, 2), (16, 8), (32, 2), (32, 8), (64, 2), (64, 4))             # kinds of practice edits (steps, problems per step); mean product 128, as 16 steps with 8


def recipients(fam, untrained=0.25):
    """The researchers that editors practise on, of four ages (0, 16, 64, 256 practice steps) and two widths; ``untrained``: share of age 0, made of whole copies. The same for the
    preparation of I0, for every later generation and for the search of the opponents."""
    out = []
    for w in (24, 48):
        g = RD.load(f"grown_{fam}_{w}")
        young, rest = g["theta"][g["age"] == 0], g["theta"][g["age"] > 0]
        k = untrained / (1 - untrained) * len(rest) / len(young)
        assert abs(k - round(k)) < 1e-6, "share cannot be made of whole copies"
        out.append((F.Controller(w), (g["theta"] if untrained == 0.25 else torch.cat([young] * round(k) + [rest])).cuda()))
    return out


def olds(fam, width=24, tag="old"):
    """64 mature researchers (128 practice steps under tuned AdamW), one origin each; made once, side by side. tag "old": number l belongs to lineage l only; "old dev": for development. Later tags have a practice schedule of their own."""
    keep = f"olds_{fam}_{width}_{tag}".replace(" ", "_")
    if not os.path.exists(f"{RD.RUNS}/{keep}.pt"):
        fast, F.FAST["on"] = F.FAST["on"], True
        c, who = F.Controller(width), [(tag, i) for i in range(64)]
        RD.keep(keep, {"P": RC.course(F.fixed(R.inverse(lr=3e-3, wd=1e-4).cuda()), RC.Pupils(c, c.fresh(*who), who, world(fam), PO.Pool("practice"), 128, tag="practice" if tag in ("old", "old b", "old dev") else tag), 128)["P"].cpu()})
        F.FAST["on"] = fast
    return RD.load(keep)["P"].cuda()


class Bench:
    """Editing measured the same way for everybody. 16 sets of recipients (three untrained, one mature, practice streams and judging problems of their own); editor i of n gets set
    i mod 16, so a group of 16 editors, or a fixed rule repeated 16 times, is judged on the same 64 recipients. One set alone is not enough: rounding differences between batch
    shapes grow during an edit and moved the result of one rule by 0.009 (ledger G3)."""

    def __init__(self, fam, pool, dev, width=24, salt="bench"):
        self.c, self.fam, self.pool, self.dev, self.salt = F.Controller(width), fam, pool, dev, salt
        old = olds(fam, width, "old dev")[{"bench": 0, "search": 16}[salt]:][:SETS]
        self.practice, self.judging = 0, [0]                                                 # updates of small networks spent on edits and on judging (R000010/F31)
        self.rec = torch.stack([torch.cat([self.c.fresh(*[(salt, r, i) for i in range(3)]), old[r][None]]) for r in range(SETS)])
        self.before = self.judge(self.rec.flatten(0, 1), range(SETS))

    def judge(self, th, sets):
        name = [(str(self.salt), r) for r in sets for _ in range(4)]
        out = [RC.evaluate(self.c.bind(x), self.dev, name[i:i + 32], self.fam, 4, 64, name="bench", bill=self.judging).mean(1) for i, x in zip(range(0, len(th), 32), th.split(32))]
        return torch.cat(out).reshape(-1, 4).cpu().numpy()

    def __call__(self, who_of, n, m=M, sets=None):
        """``who_of(lo, hi)`` -> the editors lo..hi as a callable. Returns {young, mature}: loss of the edited researchers [n]. ``sets``: another assignment of editors to sets."""
        sets = [i % SETS for i in range(n)] if sets is None else sets
        out = []
        for lo in range(0, n, 32):
            k = min(32, n - lo)
            r = sets[lo:lo + k]
            q = RC.Pupils(self.c, self.rec[r].flatten(0, 1), [(self.salt, x, i) for x in r for i in range(4)], world(self.fam, B=FEW), self.pool, m)
            out.append(RC.course(who_of(lo, lo + k), q, m)["P"])
            self.practice += q.targets
        a = np.nan_to_num(self.judge(torch.cat(out), sets), nan=9.0)
        return {"young": a[:, :3].mean(1).round(5).tolist(), "mature": a[:, 3].round(5).tolist()}

    def rules(self, Z):
        """Fixed rules [k, 12], each on all sets -> {kind: [k, sets]}."""
        Z = torch.as_tensor(np.asarray(Z), dtype=torch.float32, device="cuda").repeat_interleave(SETS, 0)
        return {a: np.reshape(v, (-1, SETS)) for a, v in self(lambda lo, hi: F.fixed(Z[lo:hi]), len(Z)).items()}


def networks(who, n, dev, fam, bill=None):
    return RC.evaluate(who, dev, ["common"] * n, fam, 4, 128, name="bench networks", bill=bill).mean(1).cpu().numpy().round(5).tolist()


if __name__ == "__main__":
    opt = {k: float(v) for k, v in (x.split("=") for x in sys.argv if "=" in x)}
    sys.argv = [x for x in sys.argv if "=" not in x]
    end, share, curved = opt.pop("end", 1.0), opt.pop("untrained", 0.25), opt.pop("curved", 0.0)
    write, each, length = bool(opt.pop("write", 0)), int(opt.pop("each", 1)), int(opt.pop("length", 16))
    broad = BROAD if opt.pop("broad", 0) else ()
    assert not opt, opt
    name, fam, width, deep, T, lrs = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), [float(x) for x in sys.argv[6].split(",")]
    F.FAST.update(on=True, unroll=8, again=write or each > 1 or length > 16 or bool(broad))                 # again: half the memory, the same numbers
    t0, rows = time.time(), 64 // each
    seeds = rows // len(lrs)                                                                 # 16, 32 or 64 seeds per step size: every group meets all sets of recipients equally often
    c, pool, dev = editor(width, write), PO.Pool("practice"), PO.Pool("near")
    sub = recipients(fam, share)
    lab = [(l, int(sys.argv[7]) + s) for l in lrs for s in range(seeds)]
    th = c.fresh(*[("prepare", s) for _, s in lab])
    if len(sys.argv) > 8:
        th = RD.load(sys.argv[8])["mean"].cuda()
    bench = Bench(fam, pool, dev)
    q = RC.Pupils(c, th, [("prepare", s) for _, s in lab], world(fam, deep=deep, end=end, curved=curved, sub_Q=each, sub_steps=length, broad=broad), pool, T, sub)
    out = {"rows": lab, "deep": deep, "width": width, "family": fam, "planned": T, "before": bench.before.tolist(), "start": START, "along": ALONG, "end": end, "untrained": share, "curved": curved, "write": write, "each": each, "length": length, "broad": broad, "early": True, "guard": GUARD, "recipient_B": FEW, "marks": {}}

    mean = {"P": th.clone()}

    def met(x):
        """Every editor on ``each`` sets of recipients (64 pairs in all, every set equally often); its mean over them."""
        i = [e for e in range(rows) for _ in range(each)]
        r = bench(lambda lo, hi: c.bind(x[i[lo:hi]]), len(i), sets=[(e + j * max(1, SETS // each)) % SETS for e in range(rows) for j in range(each)])
        return {k: np.reshape(v, (rows, each)).mean(1).round(5).tolist() for k, v in r.items()}

    def mark(P, a):
        r = {}
        for tag, x in (("", P), ("mean ", mean["P"])):
            if tag and a == 0:
                break
            r.update({tag + k: v for k, v in {"networks": networks(c.bind(x), rows, dev, fam, bench.judging), **met(x)}.items()})
        out["marks"][a] = r
        RD.save(f"prepare_{name}", dict(out, wall_s=round(time.time() - t0), target_steps=q.spent, total_updates=q.spent + bench.practice + bench.judging[0], made=F.MADE[0]))
        print(name, a, json.dumps({k: np.mean(np.reshape(v, (len(lrs), -1)), 1).round(4).tolist() for k, v in r.items()}), round(time.time() - t0), "s", flush=True)

    def after(s):
        if s["a"] < 64:
            print(name, s["a"], "of", T, round(time.time() - t0), "s", "loss", round(float(s["L"].mean()), 4), round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "GB", flush=True)
        mean["P"] = mean["P"] + (s["P"] - mean["P"]) / min(8, s["a"] / 8)
        if s["a"] in (64, 128, 256, 384, 512, 768, 1024) or s["a"] == T:
            RD.keep(f"prepare_{name}", dict({k: v for k, v in s.items() if k != "rules"}, mean=mean["P"]))
            mark(s["P"], s["a"])
        SV.breathe()
    o3 = f"{RD.RUNS}/opponents3_{fam}.json"
    ref = {"none": {"young": bench.before[:, :3].mean(1), "mature": bench.before[:, 3]}}
    names = {"adamw 0.001": R.inverse(lr=1e-3, wd=1e-4).numpy(), "adamw 0.005": R.inverse(lr=5e-3, wd=1e-4).numpy(), "adamw 0.01": R.inverse(lr=1e-2, wd=1e-4).numpy(), "searched": np.array(json.load(open(o3))["searched"])}
    r = bench.rules(list(names.values()))
    ref.update({n: {k: v[i] for k, v in r.items()} for i, n in enumerate(names)})
    out["reference"] = {n: {k: np.round(v, 5).tolist() for k, v in x.items()} for n, x in ref.items()}
    print("reference (16 sets of recipients)", json.dumps({n: {k: round(float(np.mean(v)), 4) for k, v in x.items()} for n, x in ref.items()}), flush=True)
    mark(th, 0)
    RC.course(F.fixed(torch.stack([R.inverse(lr=l, wd=1e-4, warmup=0.05, cool=1.0) for l, _ in lab]).cuda()), q, T, after=after)
