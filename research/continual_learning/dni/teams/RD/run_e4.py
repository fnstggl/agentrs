"""E4 — PROPOSAL_RD2 (FMH-LA) pilot: frozen-meaning stem + 4-bit latent archive + immutable upper families trained by
latent replay + exact cumulative ridge head BACKFILLED on the latent archive (THEORY RD-3).

Stream as E1: split_cifar100(seed, 10), tasks 0-7 trained, tasks 8-9 (20 classes) held out for the probe.
  stem h      conv1(3->16)+pool+conv2(16->32)+pool -> 32x8x8 = 2,048 values; trained with CE on task 0 only, then frozen
  quantiser   per-channel uniform 4 bits on [0, q99.9] fitted on task-0 latents (1,024 bytes / sample; raw CIFAR = 3,072)
  archive     class-balanced, --budget bytes (0 = keep every latent)
  family j    conv3(32->64)+ReLU+avgpool2 -> 256-d on dequantised latents; trained at task j with CE over all seen
              classes on current latents + replayed archive latents (equal compute to mono-rep: half of each batch replay)
  head        exact ridge over [1, psi_0..psi_t]: archived history backfilled exactly (at quantisation error); evicted
              history: old blocks exact (in S), new-block cross terms by linN transport fitted ON THE ARCHIVE
Usage: python run_e4.py SEED [--budget 6160000] [--epochs 8] [--tag ...]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rdlib import HERE, Stats, Timer, aug1, augment, kshot_probe, predict, probe, solve, to_t
from dni.lab.streams import split_cifar100


class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(3, 16, 3, padding=1), nn.Conv2d(16, 32, 3, padding=1)

    def forward(self, x):
        return F.max_pool2d(F.relu(self.c2(F.max_pool2d(F.relu(self.c1(x)), 2))), 2)


class Upper(nn.Module):
    def __init__(self):
        super().__init__()
        self.c3 = nn.Conv2d(32, 64, 3, padding=1)
        self.register_buffer("scale", torch.ones(()))

    def forward(self, h):
        return F.adaptive_avg_pool2d(F.relu(self.c3(h)), 2).flatten(1) / self.scale


@torch.no_grad()
def latents(stem, X, bs=500):
    return torch.cat([stem(to_t(X[i:i + bs])) for i in range(0, len(X), bs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("--budget", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--ntasks", type=int, default=8)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    timer = Timer()
    torch.manual_seed(a.seed)
    tasks = split_cifar100(a.seed, n_tasks=10)
    tr, held = tasks[:8], tasks[8:]
    hx = np.concatenate([t["x_train"] for t in held]); hy = np.concatenate([t["y_train"] for t in held])
    vx = np.concatenate([t["x_val"] for t in held]); vy = np.concatenate([t["y_val"] for t in held])
    rng = np.random.default_rng([a.seed, 99])
    gen = torch.Generator().manual_seed(a.seed)
    steps = a.epochs * len(tr[0]["y_train"]) // 128
    # ---- stem: CE on task 0 (through a throw-away conv3 + readout), then frozen with everything it depends on
    stem = Stem()
    tmp = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(256, 10))
    loc = {c: i for i, c in enumerate(tr[0]["classes"])}
    y0 = torch.tensor([loc[c] for c in tr[0]["y_train"]])
    opt = torch.optim.Adam(list(stem.parameters()) + list(tmp.parameters()), 1e-3)
    X0 = tr[0]["x_train"]
    for s in range(steps):
        idx = torch.randint(0, len(X0), (128,), generator=gen)
        loss = F.cross_entropy(tmp(stem(augment(to_t(X0[idx.numpy()]), gen))), y0[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    for p in stem.parameters():
        p.requires_grad_(False)
    H0 = latents(stem, X0)
    hi = torch.quantile(H0.transpose(0, 1).reshape(32, -1), 0.999, dim=1).clamp_min(1e-6)   # per channel
    q = lambda H: torch.clamp(torch.round(H / hi[None, :, None, None] * 15), 0, 15).to(torch.uint8)
    dq = lambda Q: Q.float() / 15 * hi[None, :, None, None]
    L_h, L_v = dq(q(latents(stem, hx))), dq(q(latents(stem, vx)))     # held-out latents (eval only)
    Lval = [dq(q(latents(stem, t["x_val"]))) for t in tr]
    arch_q, arch_y = torch.zeros((0, 32, 8, 8), dtype=torch.uint8), np.zeros(0, np.int64)
    fams, heads = [], {}
    st = None
    n_hist = 0
    out = {"seed": a.seed, "args": vars(a), "acc": {"exact": [[None] * 8 for _ in range(9)]}, "probe": [None] * 9,
           "probe10": [None] * 9, "info": []}
    feat = lambda Lt, upto=None: torch.cat([f(Lt) for f in (fams if upto is None else fams[:upto])], 1).numpy()
    # S_arch bookkeeping: statistics of the ARCHIVED rows (so evicted = total - archived is exact for old blocks)
    for t, task in enumerate(tr[:a.ntasks]):
        classes = sorted(sum((tt["classes"] for tt in tr[:t + 1]), []))
        X, Y = task["x_train"], task["y_train"]
        Qc = q(latents(stem, X))
        Lc = dq(Qc)
        fam = Upper()
        ro = nn.Linear(256, 100)
        mask = torch.full((100,), -1e9); mask[classes] = 0.0
        opt = torch.optim.Adam(list(fam.parameters()) + list(ro.parameters()), 1e-3)
        yt = torch.from_numpy(Y)
        for s in range(steps):
            if len(arch_y):
                i = torch.randint(0, len(Y), (64,), generator=gen); j = torch.randint(0, len(arch_y), (64,), generator=gen)
                xb = torch.cat([Lc[i], dq(arch_q[j])]); yb = torch.cat([yt[i], torch.from_numpy(arch_y[j.numpy()])])
            else:
                i = torch.randint(0, len(Y), (128,), generator=gen); xb, yb = Lc[i], yt[i]
            if torch.rand(1, generator=gen).item() < 0.5:
                xb = xb.flip(3)
            loss = F.cross_entropy(ro(fam(xb)) + mask, yb)
            opt.zero_grad(); loss.backward(); opt.step()
        for p in fam.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            fam.scale.fill_(float(fam(Lc).pow(2).mean().sqrt()))
        fams.append(fam)
        with torch.no_grad():
            Zc = feat(Lc)
            Za = feat(dq(arch_q)) if len(arch_y) else None
        info = {"t": t, "archive_rows": int(len(arch_y)), "hist_rows": int(n_hist)}
        # ---- head statistics with the new block
        if st is None:
            st = Stats(Zc.shape[1])
        else:
            n_ev = n_hist - len(arch_y)
            S_new = Stats(Zc.shape[1])
            S_new.add(Za, arch_y)                                  # archived history: exact backfill (quantised)
            if n_ev > 0:                                           # evicted history: old blocks exact, new block linN
                Da = Za.shape[1] - 256
                sa = Stats(Da); sa.add(Za[:, :Da], arch_y)
                ev = Stats(Da); ev.S, ev.B, ev.n = st.S - sa.S, st.B - sa.B, n_ev
                ev.grow("linN", 256, Za[:, :Da], Za[:, Da:])        # transport fitted on ARCHIVED old data
                S_new.S += ev.S; S_new.B += ev.B; S_new.n += ev.n
                info["evicted_rows"] = int(n_ev)
            st = S_new
        st.add(Zc, Y)
        n_hist += len(Y)
        W = solve(st, a.lam * st.n / 1000.0, classes)
        with torch.no_grad():
            for k in range(t + 1):
                out["acc"]["exact"][t + 1][k] = float((predict(W, feat(Lval[k]), classes) == tr[k]["y_val"]).mean())
            Fh, Fv = feat(L_h), feat(L_v)
        out["probe"][t + 1], _ = probe(Fh, hy, Fv, vy, rng)
        out["probe10"][t + 1] = kshot_probe(Fh, hy, Fv, vy, k=10, draws=5, seed=a.seed)
        # ---- archive update (class-balanced, byte budget; 1,024 bytes per latent)
        aq, ay = torch.cat([arch_q, Qc]), np.concatenate([arch_y, Y])
        if a.budget:
            per = (a.budget // 1024) // len(classes)
            keep = np.concatenate([np.flatnonzero(ay == c)[:per] for c in classes])
            aq, ay = aq[keep], ay[keep]
        arch_q, arch_y = aq, ay
        info["archive_bytes"] = int(len(arch_y) * 1024)
        info["cpu_s"] = timer()
        out["info"].append(info)
        print(f"[fmh s{a.seed} b{a.budget}] task {t}: acc {np.mean(out['acc']['exact'][t + 1][:t + 1]):.3f} "
              f"probe {out['probe'][t + 1]:.3f} p10 {out['probe10'][t + 1]:.3f} | arch {len(arch_y)} | {timer():.0f}s",
              flush=True)
    with torch.no_grad():
        Fh, Fv = L_h.flatten(1).numpy(), L_v.flatten(1).numpy()
    out["stem_probe"], _ = probe(Fh, hy, Fv, vy, rng)
    out["arch"] = {"total_params": int(sum(p.numel() for p in stem.parameters()) + sum(p.numel() for f in fams for p in f.parameters())),
                   "feature_dim": 256 * len(fams), "archive_bytes": int(len(arch_y) * 1024),
                   "head_state_bytes_fp32": int(4 * (st.S.size + st.B.size))}
    out["cpu_s"] = timer()
    fn = os.path.join(HERE, "runs", f"e4_fmh_s{a.seed}_b{a.budget}{a.tag}.json")
    json.dump(out, open(fn, "w"))
    print("wrote", fn, "stem probe", out["stem_probe"], "cpu", timer())


if __name__ == "__main__":
    main()
