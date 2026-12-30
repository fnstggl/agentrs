"""Round 47 on the CPU worker's 24 secret kinds (KINDS1, DESIGN_KINDS.md): every problem answered by itself after 0, 4, 8, 16, 24, 32, 48 labels.   python kinds1.py PUBLIC.npz OUT.npz arms=span,net [kinds=0:24 gb=8 steps=1500]
Arms: "span, own" / "span, mixed": mean and full covariance learned from the kind's 1,024 past problems, or from 1,024 of mixed kinds; "net, own" / "net, mixed": the trained investigator going on to practise on the same past; "net before"; "generic": near-exact reader, no experience.
Settings are those of the practice kinds 1.0 to 1.3 (ledger, round 47), frozen before the packet is read. The readout is known exactly: its classes over the unknown value are averaged over a bin."""
import math
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from swm2.v3gpu import contract, inventor as I, kindmaker as KM, maker as MK, prior as PR, records as RD, span as SP
import family as FA
import refined as F

COUNTS = (0, 4, 8, 16, 24, 32, 48)


def curves(R, r, v, fine=16):
    """Exact readouts R, their numbers r [B], the known quantity v [B, n] -> log chance of every class over a bin of the unknown one [B, n, C, BINS]"""
    step = 8 / (I.BINS - 1)
    d = (torch.arange(-fine, fine + 1, device="cuda") / fine).float() * step
    w = (step - d.abs()).clamp(min=0)
    w = w / w.sum()
    u = (I.GRID.cuda()[:, None] + d[None]).flatten()                                         # [BINS * (2 fine + 1)]
    out = []
    for i in torch.arange(len(r), device="cuda").split(64):
        W, p, o, cuts = (R[q][r[i]] for q in ("W", "p", "o", "cuts"))                        # [b, 2, 12], [b, 12], [b, 12], [b, 3]
        z = u[None, None, :, None] * W[:, None, None, 0] + v[i][:, :, None, None] * W[:, None, None, 1] + p[:, None, None]
        s = torch.einsum("bnuw,bw->bnu", torch.sin(z), o)
        y = (s[..., None] > cuts[:, None, None]).sum(-1).view(len(i), v.shape[1], I.BINS, -1)
        out.append(((torch.nn.functional.one_hot(y, I.C) * w[None, None, None, :, None]).sum(3).clamp(min=.01).log()).transpose(2, 3).half())
    return torch.cat(out)


def readouts(z):
    t = lambda q: torch.as_tensor(z["readout_" + q]).cuda()
    return dict(W=t("W").float(), p=t("p").float(), o=t("o").float(), cuts=t("cuts").float(), k=t("k").long())


def past(z, R, k):
    """The past of kind ``k`` or, "mixed", of many"""
    pick = (lambda q: z["mixed_" + q]) if k == "mixed" else (lambda q: z["past_" + q][k])
    x, v, y, r = torch.as_tensor(pick("x")).cuda().float(), torch.as_tensor(pick("v")).cuda().float(), torch.as_tensor(pick("y")).cuda().long(), torch.as_tensor(pick("r")).cuda().long()
    c = curves(R, r, v)
    return SimpleNamespace(x=x, curves=c.float(), y=y, z=x[:, :1], asked=c[:, :1].float(), asked_y=y[:, :1], k=R["k"][r], u=torch.zeros_like(v[:, :1]))


def new(z, R, k):
    x, v, r = torch.as_tensor(z["new_x"][k]).cuda().float(), torch.as_tensor(z["new_v"][k]).cuda().float(), torch.as_tensor(z["new_r"][k]).cuda().long()
    c = curves(R, r, v).float()
    return SimpleNamespace(x=x[:, :48], curves=c[:, :48], y=torch.as_tensor(z["new_y"][k]).cuda().long(), z=x[:, 48:], asked=c[:, 48:], asked_y=torch.zeros(len(r), 64, dtype=torch.long, device="cuda"), k=R["k"][r])


def said(read, D):
    """``read(D')``: {labels: log chance of asked_y}. The chance of every class of every question, without any answer: each class is put in the place of the answer"""
    out, kept = [], {}
    for c in range(I.C):
        q = SimpleNamespace(**vars(D))
        if getattr(read, "keeps", False):
            q.kept = kept
        q.asked_y = torch.full_like(D.asked_y, c)
        out.append(read(q))
    p = {m: torch.stack([o[m] for o in out], 2).exp() * (torch.arange(I.C, device="cuda") < D.k[:, None, None]) for m in out[0]}
    return torch.stack([p[m] / p[m].sum(2, keepdim=True) for m in COUNTS], 0).half().cpu().numpy()      # [7, 64, 64, 4]


def codes(M):
    """The codes are drawn once for a problem set; the chance of every class is read from the same ones. They are kept with the one call of ``said`` that asks, never by the identity of a tensor (F152: an identity can come back)"""
    def f(D):
        o, have = {m: [] for m in COUNTS}, D.kept.setdefault(M, {})
        D = SimpleNamespace(**{k: v for k, v in vars(D).items() if k != "kept"})
        for i in torch.arange(len(D.k), device="cuda").split(32):
            d = FA.cut(D, i)
            for m in COUNTS:
                key = (int(i[0]), m)
                if key not in have:
                    g = torch.Generator("cuda").manual_seed(int(i[0]) * 100 + m)
                    have[key] = MK.read(M, d, m, g, **({} if m else dict(K=1024)))
                o[m].append(MK.forecast(M, have[key], d.z, d.asked, d.k, d.asked_y))
        return {m: torch.cat(v) for m, v in o.items()}
    f.keeps = True
    return f


if __name__ == "__main__":
    contract.check()
    packet, dest, kw, t0 = sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 8))), "GB", flush=True)
    z = dict(np.load(packet, allow_pickle=False))
    R, (a, b), arms, out, sec = readouts(z), (int(q) for q in kw.get("kinds", "0:24").split(":")), kw.get("arms", "span").split(","), {}, {}
    mixed = past(z, R, "mixed")

    def fitted(who, P):
        t = time.time()
        if who == "span":
            n, note = SP.practise(SP.Span(D=192, lengths=(.5, 1., 2.)), P, FA.cut)
            f = lambda q: {m: SP.read(n, q, m) for m in COUNTS}
        elif who in ("maker", "life"):                                                       # round 51: a net from a short code to an operation, from nothing; "life": the same after a life of other kinds (round 52), then this kind's past
            if who == "maker":
                torch.manual_seed(0)
                n, note = MK.practise(MK.Maker(z=8, wide=96, layers=3, rest=32).cuda(), P, FA.cut, its=2000)      # frozen 00:58 UTC 2026-12-30 (ledger, round 51): batch 64, 2,048 codes, 32 drawn, seed 0
            else:
                import makers as ML
                n, note = KM.learned(ML.loaded(kw["life"])[0], P, FA.cut, how=kw.get("way", "tuned"), its=int(kw.get("tune", 300)))
            f = codes(n)
        else:
            first = torch.load(f"{RD.RUNS}/v3_invent_in43.pt", weights_only=False)
            n = I.Inventor(**first["cfg"]).cuda().eval()
            n.load_state_dict(first["m"])
            if P is not None:
                n, note = FA.practised(n, P, pool, int(kw.get("steps", 1500)), log=lambda *a: None)
            f = lambda q: FA.answers(n, q, COUNTS)
        sec[who] = sec.get(who, 0) + time.time() - t
        return f
    pool = I.readouts(1024, 7901) if "net" in arms else None
    common = {f"{who}, mixed": fitted(who, mixed) for who in arms} | ({"net before": fitted("net", None)} if "net" in arms else {})
    for k in range(a, b):
        D = new(z, R, k)
        fs = {**common, **{f"{who}, own": fitted(who, past(z, R, k)) for who in arms}}
        for name, f in fs.items():
            out.setdefault(name, []).append(said(f, D))
        print(k, round(time.time() - t0), "s", {n: [round(float(-(v[-1][i] * np.log(np.maximum(v[-1][i], 1e-6))).sum(-1).mean()), 3) for i in range(7)] for n, v in out.items()}, flush=True)      # own doubt, no answer is known here
    np.savez_compressed(dest, kinds=np.arange(a, b), **{f"arm:{k}": np.stack(v) for k, v in out.items()}, seconds=np.array([f"{k}={v:.0f}" for k, v in sec.items()]))
    print("done", round(time.time() - t0), "s", {k: round(v) for k, v in sec.items()})
