"""EXECUTION_PRIORITIES 7: a recurrent specialist constructed from examples, executed far beyond the length it was built on.

The inventor builds programs whose nodes may carry a state (``invent.Sequences``); everything is estimated on 16 sequences of 12 steps. Judged at 12 and at 96 steps.
Opponents: random programs at the same number of evaluations; a gated recurrent network trained by gradient descent on the same sequences (settings chosen on
practice problems, early stopping on the same validation sequences)."""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from swm2.investigation import invent as V
from swm2.investigation import meta as M

GRID = [(h, lr, wd) for h in (16, 48) for lr in (3e-3, 1e-2) for wd in (1e-3, 1e-1)]


def run(arm, seed, steps=800):
    torch.manual_seed(seed)
    net = V.Inventor(ops=V.Sequences.ops)
    salt = 100 + seed if seed else 9                                                          # seed 0 is the development run
    look = lambda a: {q: V.judge(net, q, a, salt=salt, world=V.Long) for q in V.KINDS}
    out = {"arm": arm, "seed": seed, "practice": V.practise(net, steps, arm, seed=seed, log=100, world=V.Sequences), "trained": look(arm)}
    if arm == "full":
        out["interventions"] = {a: look(a) for a in ("nofailure", "targetonly", "shuffled")}
    M.save(f"sequences_{arm}_{seed}", out)
    torch.save({"state": net.state_dict(), "cfg": net.cfg}, f"{M.ART}/sequences_{arm}_{seed}.pt")
    print(arm, seed, {q: short(v) for q, v in out["trained"].items()}, flush=True)


def short(v):
    d = lambda k: round(float(np.log(np.array(v[f"{k}end"]) / np.array(v[f"{k}start"])).mean()), 3)
    return d(""), d("long_")


class Nets(nn.Module):
    """One gated recurrent network per problem, side by side."""

    def __init__(self, B, h):
        super().__init__()
        self.p = nn.ParameterDict({"w": nn.Parameter(torch.randn(B, 3 * h, V.D + h) / (V.D + h) ** 0.5), "b": nn.Parameter(torch.zeros(B, 3 * h)), "o": nn.Parameter(torch.randn(B, 1, h + V.D) * 0.1), "c": nn.Parameter(torch.zeros(B, 1, 1))})
        self.h = h

    def forward(self, X):
        """X [B, sequences, steps, D] -> [B, sequences, steps]."""
        B, C, L, _ = X.shape
        s, out = X.new_zeros(B, C, self.h), []
        w, b = self.p["w"].split(self.h, 1), self.p["b"][:, None].split(self.h, 2)
        for t in range(L):
            x = X[:, :, t]
            q = torch.cat([x, s], -1)
            u, r = torch.sigmoid(q @ w[0].mT + b[0] - 1), torch.sigmoid(q @ w[1].mT + b[1] + 1)
            s = (1 - u) * s + u * torch.tanh(torch.cat([x, r * s], -1) @ w[2].mT + b[2])
            out.append((torch.cat([s, x], -1) @ self.p["o"].mT)[..., 0])
        return torch.stack(out, 2) + self.p["c"]


def network(pb, h, lr, wd, steps=400):
    """Returns independent losses at trained and at long length, per problem, at the step with the lowest validation loss."""
    X, y, parts, i = torch.as_tensor(pb.Z[:, :V.D], dtype=torch.float32), torch.as_tensor(pb.y, dtype=torch.float32), [], 0
    for c, L in pb.seg:
        parts.append((X[..., i:i + c * L].reshape(pb.B, V.D, c, L).permute(0, 2, 3, 1), y[:, i:i + c * L].reshape(pb.B, c, L)))
        i += c * L
    net = Nets(pb.B, h)
    o = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    best = np.full(pb.B, 9e9)
    res = np.zeros((2, pb.B))
    for s in range(steps + 1):
        if s % 20 == 0:
            with torch.no_grad():
                e = [((net(a) - b) ** 2).mean((1, 2)).numpy() for a, b in parts[1:]]
            m = e[0] < best
            best[m] = e[0][m]
            for k in range(len(e) - 1):
                res[k][m] = e[k + 1][m]
        for g in o.param_groups:
            g["lr"] = lr * (1 - 0.9 * s / steps)
        l = ((net(parts[0][0]) - parts[0][1]) ** 2).mean((1, 2)).sum()
        o.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0 * pb.B ** 0.5)
        o.step()
    return best, res


def tune():
    t0, sc = time.process_time(), {}
    pb = V.Sequences(("tune networks",), 24)
    for g in GRID:
        torch.manual_seed(0)
        best, _ = network(pb, *g)
        sc[str(g)] = float(np.log(best / pb.va).mean())
    k = min(sc, key=sc.get)
    M.save("sequences_network", {"best": list(GRID[[str(g) for g in GRID].index(k)]), "all": sc, "cpu_s": round(time.process_time() - t0, 1)})
    print("network", k, sc, round(time.process_time() - t0), "s", flush=True)


def opponents(seed, B=64):
    """Random programs and tuned recurrent networks on the judging problems of one seed."""
    salt = 100 + seed if seed else 9
    h, lr, wd = json.load(open(os.path.join(M.RUNS, "sequences_network.json")))["best"]
    out = {"seed": seed, "random": {q: V.judge(None, q, salt=salt, world=V.Long) for q in V.KINDS}, "random32": {q: V.judge(None, q, K=32, salt=salt, world=V.Long) for q in V.KINDS}, "network": {}}
    for q in V.KINDS:
        pb = V.Long(("judge", salt), B, q, slots=6)
        torch.manual_seed(seed)
        _, r = network(pb, int(h), lr, wd)
        out["network"][q] = {"start": pb.te.round(5).tolist(), "end": r[0].round(5).tolist(), "long_start": pb.far.round(5).tolist(), "long_end": r[1].round(5).tolist(), "truth": pb.truth[:4]}
    M.save(f"sequences_opponents_{seed}", out)
    print(seed, {a: {q: short(v) for q, v in out[a].items()} for a in ("random", "random32", "network")}, flush=True)
