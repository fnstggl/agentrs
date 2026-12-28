"""The sequential learner over relations on the hidden mechanisms of the GPU worker (their ``v3gpu/worlds.py``, read from an export of their branch, never changed): a second test bed, and the evidence that
belongs to a handoff. Trains on their training families only; examines on the very problems of their published headroom table (known and development families; the sealed families stay closed).

  foreign.py EXPORT train NAME [steps=600 lr=0.003 seed=0 rule=learned ...]      foreign.py EXPORT examine NAME [NAME ...]"""
import json
import math
import os
import sys
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.v3cpu import pins, practice as PR, relations as RE                                 # noqa: E402

CUTS = ((8, 16, 32, 64), (8, 16, 32, 64), (8, 32, 128))


def worlds(export):
    p = types.ModuleType("v3gpu")
    p.__path__ = [os.path.join(export, "swm", "src", "swm2", "v3gpu")]
    sys.modules["v3gpu"] = p
    from v3gpu import keyed, worlds
    return keyed, worlds


def episode(KE, W, name, B, fams, most, q, judge="practice judge"):
    w = W.World(KE.keys(name, B, "cpu"), fams)
    X, y, _ = W.Public(w, most, 8).rows(torch.full((B,), most))
    J = W.Judge(w, q, judge)
    flat = lambda x: x[..., :W.CH].flatten(2).float()
    return {"X": flat(X), "y": y, "Xq": flat(J.X), "yq": J.y, "k": w.k, "tag": [w.name(b) for b in range(B)]}


def train(KE, W, name, steps=600, lr=0.003, seed=0, B=32, **cfg):
    torch.manual_seed(seed)
    m = RE.Relations(D=W.CH * 8, **cfg)
    par, hist = list(m.parameters()), []
    o = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.98), weight_decay=1e-4)
    for s in range(steps):
        cut = CUTS[s % len(CUTS)]
        l, q = RE.lesson(m, episode(KE, W, f"cpu practice {seed} {s}", B, W.TRAIN, max(cut), 64), cut)
        o.zero_grad()
        l.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(par, 1.0))
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 50) * (0.5 + 0.5 * math.cos(math.pi * s / steps)) + 1e-6
        if math.isfinite(gn):
            o.step()
        hist.append([s, max(cut), round(float(l.detach()), 4), round(gn, 3), round(q[0], 4), round(q[-1], 4)])
        if s % 50 == 49:
            h = hist[-50:]
            print(name, s + 1, "loss", round(np.mean([x[2] for x in h]), 4), "at 8", round(np.mean([x[4] for x in h]), 4), "at 64", round(np.mean([x[5] for x in h if x[1] == 64]), 4), "at 128", round(np.mean([x[5] for x in h if x[1] == 128]), 4), flush=True)
            PR.keep(name, m, "relations", dict(steps=s + 1), hist)
    PR.keep(name, m, "relations", dict(steps=steps, planned=steps, B=B, lr=lr, seed=seed, cuts=CUTS, worlds="GPU worker, training families", problems=steps * B), hist)


def examine(KE, W, names, run=0, batches=4, single=None):
    """``single``: list that receives the loss of every single problem"""
    out = []
    for part, fams in (("known", W.TRAIN), ("new", W.DEVELOP)):
        L, tags, chance = {n: [] for n in names}, [], []
        for i in range(batches):
            ep = episode(KE, W, f"headroom {run} {part} {i}", 24, fams, 128, 512, "headroom judge")
            tags += ep["tag"]
            chance.append(torch.log(ep["k"].float()))
            for n in names:
                with torch.no_grad():
                    o, _ = PR.load(n).acquire(ep["X"], ep["y"], ep["k"], (8, 16, 32, 64, 128), ep["Xq"][:, :256], graph=False)
                L[n].append(torch.stack([-RE.right(x[0], ep["yq"][:, :256]).mean(1) for x in o], 1))
        c = torch.cat(chance)
        if single is not None:
            single += [dict(part=part, batch=f"headroom {run} {part} {j // 24}", place=j % 24, family=t, chance=round(float(c[j]), 5), **{n: [round(float(v), 5) for v in torch.cat(L[n])[j]] for n in names}) for j, t in enumerate(tags)]
        for n in names:
            l = torch.cat(L[n])
            out.append(dict(part=part, learner=n, problems=len(l), chance=round(float(c.mean()), 4), loss={str(k): round(float(v), 4) for k, v in zip((8, 16, 32, 64, 128), l.mean(0))},
                            families={f: {"chance": round(float(c[[t == f for t in tags]].mean()), 3), "32": round(float(l[[t == f for t in tags], 2].mean()), 3), "128": round(float(l[[t == f for t in tags], 4].mean()), 3)} for f in fams if f in tags}))
            print(json.dumps(out[-1]), flush=True)
    return out


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    KE, W = worlds(sys.argv[1])
    if sys.argv[2] == "train":
        kw = {k: (v if k == "rule" else float(v) if k == "lr" else int(v)) for k, v in (a.split("=") for a in sys.argv[4:])}
        train(KE, W, sys.argv[3], **kw)
    else:
        single = []
        rows = examine(KE, W, sys.argv[3:], single=single)
        f = os.path.join(pins.ROOT, "swm", "results", "swm3", "v3cpu", "FOREIGN_headroom.json")
        json.dump({"status": "DEVELOPMENT", "problems": "headroom 0 of the GPU worker (v3_headroom_a), same rows and judging rows, sealed families closed", "read_with": receipt,
                   "learners": {n: {k: v for k, v in torch.load(PR.path(n), weights_only=True)["info"].items()} for n in sys.argv[3:]}, "rows": rows}, open(f, "w"), indent=1)
        open(f.replace(".json", "_problems.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in single))       # losses after 8, 16, 32, 64, 128 rows
