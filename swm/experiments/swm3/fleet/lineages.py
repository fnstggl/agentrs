"""Frozen-ancestor experiment on the batched engine: 8 lineages x 10 arms in one batch, generations I0 -> I1 -> I2 -> I3.

Same recipient I(g-1) of the live line, same practice stream, same number of gradient steps, different editor:
  live          I(g-1) with the memory of its earlier edits        live_nomem   I(g-1) without memory
  frozen0       I0 without memory                                  frozen0_mem  I0 with the live editor's memory
  renamed0      a copy of I0 in another row: must equal frozen0 bit by bit
  adamw         tuned AdamW (ordinary extra training)              searched     the best of 112 fixed editing rules, found on practice recipients
  random        one random rule of the same space
Own line, i.e. what a whole programme with one constant editor reaches at the same total cost:
  line0         I0 edits its own line for ever                     lineS        the searched rule edits its own line
Each descendant is frozen and edits four researchers R0 of its lineage (three young, one mature) with 32 steps; editors gone, those are judged on 512 problems of the pool
``unseen`` that belong to the lineage, and so are the descendants themselves as trainers of networks. Every single problem is stored, every applied rule too.
python lineages.py NAME FAMILY FIRST_LINEAGE PREPARED_FILE ROW_LR DEEP M GENERATIONS POOL [MR LINEAGES]   (the last two only for trials of the code)"""
import hashlib
import json
import sys
import time

import numpy as np
import torch

from prepare import FEW, GUARD, START, olds, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R, sources as S, supervision as SV

ARMS = ("live", "live_nomem", "frozen0", "frozen0_mem", "renamed0", "adamw", "searched", "random", "line0", "lineS")
LIN, MR, WR = 8, 32, 24


class Mixed:
    """One editor per row: learned rows read their own weights, fixed rows a constant rule."""

    def __init__(self, ctl, theta, z):
        self.who, self.z = ctl.bind(torch.nan_to_num(theta)), z

    def __call__(self, f, h=None):
        r, h = self.who(f, h)
        q = f.shape[0] // len(self.z)
        z = self.z.repeat_interleave(q, 0)[:, None].expand_as(r)
        return torch.where(torch.isnan(z), r, z), h


def raw(x):
    return np.round(x.cpu().numpy().astype(np.float64), 5).tolist()


def prints(P):
    """A fingerprint per row, so that a reader can tell who was edited and what came out."""
    return [hashlib.sha1(x.tobytes()).hexdigest()[:12] for x in P.cpu().numpy()]


def judge(c, th, streams, pool, fam, name):
    a, b = [], []
    for i in range(0, len(th), 32):
        x, k = RC.evaluate(c.bind(th[i:i + 32]), pool, streams[i:i + 32], fam, 4, 128, name=name, raw=True)
        a.append(x)
        b.append(k)
    return torch.cat(a), torch.cat(b)


class Improving:
    """The worth of an editor: it edits the R0 of its lineage; every recipient and every problem is kept."""

    def __init__(self, first, fam, practice, unseen):
        self.fam, self.p, self.u, self.first, self.c = fam, practice, unseen, first, F.Controller(WR)
        key = [("R0", first + l, i) for l in range(LIN) for i in range(4)]
        self.r = self.c.fresh(*key)
        self.r[3::4] = olds(fam, WR)[first:first + LIN]
        self.key = key
        self.before, self.ids = judge(self.c, self.r, [("lineage", first + l) for l in range(LIN) for _ in range(4)], unseen, fam, "R0")

    def __call__(self, editor, lin):
        """``editor(rows)`` -> callable for these rows; ``lin``: lineage index per row. Returns losses [rows, 4, problems], the rules applied [rows, 4, chunks, 12] and the fingerprints of the edited."""
        out, rules = [], []
        for lo in range(0, len(lin), 40):
            row = list(range(lo, min(lo + 40, len(lin))))
            pick = [4 * lin[i] + j for i in row for j in range(4)]
            q = RC.Pupils(self.c, self.r[pick], [("develop", *self.key[k][1:]) for k in pick], world(self.fam, B=FEW), self.p, MR)
            s = RC.course(editor(row), q, MR)
            out.append(s["P"])
            rules.append(torch.stack(s["rules"], 1))
        done = torch.cat(out)
        x, _ = judge(self.c, done, [("lineage", self.first + lin[i]) for i in range(len(lin)) for _ in range(4)], self.u, self.fam, "R0")
        n = len(lin)
        return x.reshape(n, 4, -1), torch.cat(rules).reshape(n, 4, -1, 12), np.reshape(prints(done), (n, 4)).tolist()


def main(name, fam, first, prepared, lr, deep, M, gens, where):
    t0, F.FAST["on"] = time.time(), True
    practice, unseen, C = PO.Pool("practice"), PO.Pool(where), F.Controller(48, lr=START)
    d, info = RD.load(prepared), json.load(open(f"{RD.RUNS}/{prepared}.json"))
    use = [i for i, (l, s) in enumerate(info["rows"]) if abs(l - lr) < 1e-9 and first <= s < first + LIN]
    if len(use) != LIN:
        raise RuntimeError(f"{len(use)} prepared editors for {LIN} lineages")
    I0 = d["mean"][use].cuda()
    rule = {"adamw": R.inverse(lr=RD.load(f"opponents3_{fam}")["adamw"], wd=1e-4), "searched": torch.tensor(RD.load(f"opponents3_{fam}")["searched"], dtype=torch.float32)}
    sub = [(F.Controller(w), RD.load(f"grown_{fam}_{w}")["theta"].cuda()) for w in (24, 48)]
    imp, A, nA = Improving(first, fam, practice, unseen), {a: i for i, a in enumerate(ARMS)}, len(ARMS)
    lin = [l for l in range(LIN) for _ in ARMS]
    nan = torch.full((12,), float("nan"))
    z = torch.stack([rule["adamw"] if a == "adamw" else rule["searched"] if a in ("searched", "lineS") else torch.as_tensor(S.rng("random rule", first + l).uniform(-1, 1, 12), dtype=torch.float32) if a == "random" else nan
                     for l in range(LIN) for a in ARMS]).cuda()
    at = lambda a: torch.arange(LIN, device="cuda") * nA + A[a]
    rec = {"name": name, "family": fam, "lineages": list(range(first, first + LIN)), "arms": ARMS, "M": M, "MR": MR, "deep": deep, "guard": GUARD, "recipient_B": FEW, "start": START, "prepared": prepared, "lr": lr, "pool": [where, unseen.digest], "gens": [],
           "R0": {"loss": raw(imp.before.reshape(LIN, 4, -1)), "problems": imp.ids.reshape(LIN, 4, -1).cpu().tolist(), "who": np.reshape(prints(imp.r), (LIN, 4)).tolist()}, "digest": {}}
    nets = lambda th, li: judge(C, th, [("lineage", first + l) for l in li], unseen, fam, "networks")[0].reshape(len(li), -1)
    F.FAST["on"] = False                                                                     # only here: another batch size, not worth a compilation
    w0, r0, made = imp(lambda row: C.bind(I0[row]), list(range(LIN)))
    rec["I0"] = {"as_improver": raw(w0), "networks": raw(nets(I0, list(range(LIN)))), "rules": raw(r0), "who": prints(I0), "developed": made}
    F.FAST["on"] = True
    say = lambda x: round(float(np.mean(1 - np.array(x).mean(-1) / imp.before.reshape(LIN, 4, -1).mean(-1).cpu().numpy())), 4)
    print(name, "I0 worth", say(rec["I0"]["as_improver"]), "networks", round(float(np.mean(rec["I0"]["networks"])), 4), round(time.time() - t0), "s", flush=True)
    cur, line, mem = I0.clone(), {"line0": I0.clone(), "lineS": I0.clone()}, None
    for g in range(1, gens + 1):
        P = cur.repeat_interleave(nA, 0)
        for a in line:
            P[at(a)] = line[a]
        E = I0.repeat_interleave(nA, 0)
        E[at("live")], E[at("live_nomem")] = cur, cur
        h = None
        if mem is not None:                                                                  # memory: the editor's state after its last edit, for the rows that may use it
            h = torch.zeros(LIN * nA, *mem.shape[1:], device="cuda")
            h[at("live")], h[at("frozen0_mem")] = mem, mem
        q = RC.Pupils(C, P, [("gen", first + l, g) for l in lin], world(fam, deep=deep), practice, M, sub, tag="edit")
        s = RC.course(Mixed(C, E, z), q, M, state=None if h is None else dict(a=0, P=q.init(1), m=P * 0, v=P * 0, old=None, L=None, l0=None, h=h, loss=[], rules=[]), after=lambda _: SV.breathe())
        D = s["P"]
        if not torch.equal(D[at("frozen0")], D[at("renamed0")]):
            raise RuntimeError("a new name changed the result")
        if g == 1 and not torch.equal(D[at("live")], D[at("frozen0")]):
            raise RuntimeError("in generation 1 the live editor is I0")
        w, rl, made = imp(lambda row: C.bind(D[row]), lin)
        n = nets(D, lin)
        rec["gens"].append({"as_improver": raw(w), "applied": raw(rl), "networks": raw(n), "changed": (D != P).any(1).cpu().tolist(), "recipient": prints(P), "editor": prints(E), "who": prints(D), "developed": made, "edit_rules": raw(torch.stack(s["rules"], 1)), "edit_loss": raw(torch.cat(s["loss"], 1)), "steps": M,
                            "memory": [a in ("live", "frozen0_mem") and mem is not None for a in ARMS] * LIN, "target_steps": q.targets, "wall_s": round(time.time() - t0)})
        mem = s["h"][at("live")].clone()
        cur, line = D[at("live")].clone(), {a: D[at(a)].clone() for a in line}
        RD.save(f"lineages_{name}", dict(rec, complete=g == gens))
        RD.keep(f"lineages_{name}_{g}", {"D": D.cpu(), "mem": mem.cpu(), "g": g})
        W = 1 - w.mean(-1).cpu().numpy() / imp.before.reshape(LIN, 4, -1).mean(-1).cpu().numpy()[lin]
        print(name, "gen", g, {a: [round(float(W[i::nA].mean()), 4), round(float(n[i::nA].mean()), 4)] for a, i in A.items()}, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) > 9:
        MR, LIN = int(a[9]), int(a[10])
        F.FAST["again"] = True
    main(a[0], a[1], int(a[2]), a[3], float(a[4]), float(a[5]), int(a[6]), int(a[7]), a[8])
