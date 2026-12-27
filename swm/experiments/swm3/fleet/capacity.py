"""Investigator on the GPU: the reference model (investigator.py, core.py, child.py, unchanged) trained on large batches from the pool; one property varied at a time.

Loss, exact derivatives through the specialist's own learning, depths per step and the independent exam are those of meta.train / exam.Exam; new are only device, batch size and
bfloat16 inside the reasoning core. Judged on the development exams (tables never seen, known mechanisms, new mechanisms), by depth and by number of learning steps.
python capacity.py NAME SEED key=value ..   (d, blocks, depth, low, slots, K, hidden, layers, dec, core, blind; steps, B, lr, depths=1/2/4, compile)"""
import json
import os
import math
import sys
import time

import numpy as np
import torch

from swm2.fleet import records as RD
from swm2.investigation import episodes as E, exam as EX, investigator as I, sources as S
from swm2.investigation.meta import SIZES
from episodes import OUT

KINDS, NS, STEPS, INNER = ("known", "tables", "mech", "newmech"), (16, 64), (0, 8, 32), (0, 0, 4, 8)


class Problems:
    """Training problems on the GPU. Columns and class names are exchanged anew at every use, so a problem rarely comes back in the same form."""

    def __init__(self, device="cuda"):
        self.t = {n: {k: v.to(device) for k, v in torch.load(f"{OUT}/train_{n}.pt", weights_only=True).items()} for n in SIZES}

    def draw(self, n, B, gen):
        t = self.t[n]
        i = torch.randint(len(t["k"]), (B,), generator=gen)
        e = {k: v[i] for k, v in t.items()}
        d, k = e["d"].long(), e["k"].long()
        D, C = E.D, E.C
        a = torch.rand(B, D, generator=gen) + (torch.arange(D)[None] >= d[:, None]) * 2.0                          # present columns stay in front
        a = a.argsort(1)
        c = (torch.rand(B, C, generator=gen) + (torch.arange(C)[None] >= k[:, None]) * 2.0).argsort(1)
        col = lambda x: torch.gather(x.float(), 2, a[:, None].expand(-1, x.shape[1], -1))
        return {"X": col(e["X"]), "Xq": col(e["Xq"]), "y": torch.gather(c, 1, e["y"].long()), "yq": torch.gather(c, 1, e["yq"].long()), "d": d, "k": k}


@torch.no_grad()
def judge(m, depths, B=128, salt=1000):
    """Independent exam. {kind: {n: {depth: {learning steps: loss of every problem}}}}"""
    out = {}
    for kind in KINDS:
        with torch.device("cpu"):
            ex = EX.Exam(kind, B, salt)
        for n in NS:
            with torch.device("cpu"):
                pub = {k: v for k, v in ex.public(n).items() if k != "tag"}
            g = {k: v.to("cuda") for k, v in pub.items()}
            for dep in depths:
                with torch.autocast("cuda", torch.bfloat16):
                    z = m.think(g, dep)[0]
                P, w, r = m.decode(z)
                for s in STEPS:
                    with torch.enable_grad():
                        q = I.study(P, r, g, s, m.K, exact=False)
                    with torch.device("cpu"):
                        l, _ = ex.grade(n, [x.detach().cpu() for x in q], w.cpu())
                    out.setdefault(kind, {}).setdefault(n, {}).setdefault(dep, {})[s] = np.round(l, 5).tolist()
    return out


def short(j):
    return {k: {n: {d: [round(float(np.mean(v)), 4) for v in s.values()] for d, s in x.items()} for n, x in y.items()} for k, y in j.items()}


if __name__ == "__main__":
    name, seed, kw = sys.argv[1], int(sys.argv[2]), dict(a.split("=") for a in sys.argv[3:])
    kw = {k: (v if k in ("core", "depths") else float(v) if k == "lr" else v == "1" if k in ("blind", "compile") else int(v)) for k, v in kw.items()}
    steps, B, lr = kw.pop("steps", 6000), kw.pop("B", 256), kw.pop("lr", 3e-4)
    depths, comp = [int(x) for x in str(kw.pop("depths", "1/2/4")).split("/")], kw.pop("compile", False)
    torch.set_default_device("cuda")
    torch.manual_seed(seed)
    I.FAST[0] = False                                                                        # the reference's processor autocast
    m = I.Investigator(**{**dict(core="gated", d=384, blocks=4, depth=2, slots=32, K=4), **kw})
    par, pool, gen, t0 = [p for p in m.parameters() if p.requires_grad], Problems(), torch.Generator("cuda").manual_seed(seed), time.time()
    o = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.98), weight_decay=0.01, fused=True)
    info = dict(name=name, seed=seed, cfg=m.cfg, steps=steps, B=B, lr=lr, depths=depths, params=sum(p.numel() for p in par), parts={k: sum(p.numel() for p in q.parameters()) for k, q in m.named_children()})
    print(name, seed, info["params"], info["parts"], flush=True)
    hist, bad, first, spent, half = [], 0, 0, 0.0, f"capacity_{name}_{seed}_half"
    if os.path.exists(f"{RD.RUNS}/{half}.pt"):                                               # interrupted: goes on with the same weights, optimiser, draws and losses
        d = RD.load(half)
        if d["info"] != json.loads(json.dumps(info)):
            raise SystemExit("the unfinished run had other settings")
        m.load_state_dict(d["m"])
        o.load_state_dict(d["o"])
        gen.set_state(d["gen"])
        hist, bad, first, spent = list(d["hist"].cuda()), d["bad"], d["s"], d["spent"]
        print(name, "goes on at", first, flush=True)
    for s in range(first, steps):
        r = S.rng("fleet investigator", seed, s)
        n, T, dep = int(r.choice(SIZES)), int(r.choice(INNER)), int(r.choice(depths))
        ep = pool.draw(n, B, gen)
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 200) * (0.5 + 0.5 * math.cos(math.pi * s / steps)) + 1e-6
        with torch.autocast("cuda", torch.bfloat16):
            z = m.think(ep, dep)[0]
        P, w, rule = m.decode(z)
        P = I.study(P, rule, ep, T, m.K)
        loss = I.mixture(I.logp(P, ep["Xq"], ep, m.K), w, ep["yq"]).mean()
        o.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(par, 1.0)
        ok = torch.isfinite(gn)
        if s % 50 == 0:
            bad += int(not ok)
        if ok:
            o.step()
        hist.append(loss.detach())
        if s % 500 == 499 or s == 20:
            h = torch.stack(hist[-500:]).mean().item()
            print(name, s + 1, round(h, 4), round(spent + time.time() - t0, 1), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
        if s % 500 == 499:
            RD.keep(half, dict(info=json.loads(json.dumps(info)), m=m.state_dict(), o=o.state_dict(), gen=gen.get_state(), hist=torch.stack(hist).cpu(), bad=bad, s=s + 1, spent=spent + time.time() - t0))
    c = torch.stack(hist).float().cpu().numpy()
    train_s = spent + time.time() - t0
    m.eval()
    j = judge(m, (1, 2, 4, 8))
    RD.save(f"capacity_{name}_{seed}", dict(info, train_s=round(train_s), curve=[round(float(x.mean()), 4) for x in np.array_split(c, 40)], bad=bad, exam=j, problems=steps * B, summary=short(j)))
    RD.keep(f"capacity_{name}_{seed}", {k: v.cpu() for k, v in m.state_dict().items()})
    if os.path.exists(f"{RD.RUNS}/{half}.pt"):
        os.remove(f"{RD.RUNS}/{half}.pt")
    print(name, seed, json.dumps(short(j)), round(time.time() - t0), "s", flush=True)
