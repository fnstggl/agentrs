"""E1/E2: exactness of layer-wise null-space projection (Thm A1), optimiser counterexamples (Prop A2), first-order
OGD contrast, component breakers (biases, normalisation, attention, routing, positional embeddings), bitwise
behaviour in floating point, and restart persistence.

Run: taskset -c 48-55,96-103 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /workspace/venvs/clr/bin/python exp_exact.py
Writes ../results/exact.json
"""
from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from nsp import Net, Opt, Protector  # noqa: E402

torch.set_num_threads(1)
OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def rel_dev(now: torch.Tensor, ref: torch.Tensor) -> float:
    return float((now - ref).abs().max() / max(float(ref.abs().max()), 1e-300))


# ---------------------------------------------------------------------------------------------------------------------
# Part 1: optimiser x projection mode, growing protected set, large steps
# ---------------------------------------------------------------------------------------------------------------------
def part1(seed: int, opt_kind: str, proj: str, dtype=torch.float64, n_tasks=25, per_task=6, n_probe=50,
          steps=20, act="tanh") -> dict:
    g = torch.Generator().manual_seed(seed)
    net = Net(32, 8, (256, 256, 256), act, seed=seed, dtype=dtype)
    prot = Protector(net.dims_in, "exact", dtype=dtype)
    lr = {"sgd": 0.05, "momentum": 0.02, "adam": 1e-2, "adamw": 1e-2}[opt_kind]
    wd = 0.05 if opt_kind == "adamw" else 0.0
    opt = Opt(net.W, "adam" if opt_kind == "adamw" else opt_kind, lr, wd=wd, proj=proj)
    probes = torch.randn(n_probe, 32, generator=g, dtype=dtype)
    with torch.no_grad():
        ref_out, ins = net.forward(probes, return_inputs=True)
    prot.add(ins)
    protected = [(probes, ref_out)]
    losses_first, losses_last = [], []
    for t in range(n_tasks):
        x = torch.randn(per_task, 32, generator=g, dtype=dtype)
        y = torch.randn(per_task, 8, generator=g, dtype=dtype)
        for s in range(steps):
            out = net.forward(x)
            loss = ((out - y) ** 2).mean()
            if s == 0:
                losses_first.append(float(loss.detach()))
            loss.backward()
            opt.step(prot)
        with torch.no_grad():
            losses_last.append(float(((net.forward(x) - y) ** 2).mean()))
            o, ins = net.forward(x, return_inputs=True)
        prot.add(ins)                                  # protect this task too (protected set grows; momentum is stale)
        protected.append((x, o))
    with torch.no_grad():
        dev_all = max(rel_dev(net.forward(X), R) for X, R in protected)
        dev_probe = rel_dev(net.forward(probes), ref_out)
        bit = float(np.mean([bool((net.forward(X) == R).all(1).all()) for X, R in protected]))
        bit_rows = sum(int((net.forward(X) == R).all(1).sum()) for X, R in protected) / sum(len(X) for X, _ in protected)
    return {"seed": seed, "opt": opt_kind, "proj": proj, "dtype": str(dtype), "max_rel_dev_all_protected": dev_all,
            "max_rel_dev_initial_probes": dev_probe, "bitwise_row_frac": bit_rows,
            "plasticity_loss_ratio": float(np.mean(losses_last) / np.mean(losses_first)), "rank": prot.rank()}


# ---------------------------------------------------------------------------------------------------------------------
# Part 1b: first-order OGD (Farajtabar et al.) vs exact layer-wise projection, step-size sweep
# ---------------------------------------------------------------------------------------------------------------------
def part1b(seed: int, lr: float, method: str, steps=200) -> dict:
    g = torch.Generator().manual_seed(seed)
    net = Net(16, 2, (64, 64), "tanh", seed=seed)
    probes = torch.randn(20, 16, generator=g, dtype=torch.float64)
    with torch.no_grad():
        ref, ins = net.forward(probes, return_inputs=True)
    prot = Protector(net.dims_in, "exact")
    if method == "layerwise":
        prot.add(ins)
    else:  # OGD: orthonormal basis of the output Jacobian rows at the protection time (first-order constraint)
        rows = []
        for i in range(len(probes)):
            for k in range(2):
                out = net.forward(probes[i:i + 1])
                gr = torch.autograd.grad(out[0, k], net.W)
                rows.append(torch.cat([x.reshape(-1) for x in gr]))
        J = torch.stack(rows)
        Qj, _ = torch.linalg.qr(J.T)
    x = torch.randn(64, 16, generator=g, dtype=torch.float64)
    y = torch.randn(64, 2, generator=g, dtype=torch.float64) * 2
    for s in range(steps):
        loss = ((net.forward(x) - y) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            if method == "layerwise":
                for l, W in enumerate(net.W):
                    W.add_(-lr * prot.project(l, W.grad))
                    W.grad = None
            else:
                gv = torch.cat([W.grad.reshape(-1) for W in net.W])
                gv = gv - Qj @ (Qj.T @ gv)
                o = 0
                for W in net.W:
                    n = W.numel()
                    W.add_(-lr * gv[o:o + n].reshape(W.shape))
                    o += n
                    W.grad = None
    with torch.no_grad():
        dev = rel_dev(net.forward(probes), ref)
        fl = float(((net.forward(x) - y) ** 2).mean())
    return {"seed": seed, "lr": lr, "method": method, "max_rel_dev": dev, "final_new_loss": fl}


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: component breakers (each a small explicit model; every linear map's committed displacement is projected
# onto the annihilator of its protected inputs unless the case says otherwise)
# ---------------------------------------------------------------------------------------------------------------------
def _basis(H: torch.Tensor) -> torch.Tensor:
    U, s, Vt = torch.linalg.svd(H, full_matrices=False)
    k = int((s > 1e-10 * s[0]).sum())
    return Vt[:k].T


def _proj(M: torch.Tensor, Q) -> torch.Tensor:
    if Q is None:
        return M
    if isinstance(Q, str) and Q == "frozen":
        return torch.zeros_like(M)
    return M - (M @ Q) @ Q.T


class Case:
    """Generic: params dict name -> tensor; forward(x, train) -> out, ins(dict name -> protected-input matrix)."""

    def __init__(self, seed):
        self.g = torch.Generator().manual_seed(seed)

    def P(self, *shape, scale=None):
        scale = scale if scale is not None else 1.0 / math.sqrt(shape[-1])
        return (torch.randn(*shape, generator=self.g, dtype=torch.float64) * scale).requires_grad_(True)


def run_case(case: str, seed: int, steps=200, lr=1e-2) -> dict:
    g = torch.Generator().manual_seed(seed + 5)
    C = Case(seed)
    seq = case.startswith("attn")
    d, hdim, T = (48, 64, 6) if seq else (32, 64, 6)
    n_probe = 6 if seq else 10                        # keep every protected rank below its layer width
    if seq:
        probes = torch.randn(n_probe, T, d, generator=g, dtype=torch.float64)
        xnew = torch.randn(64, T, d, generator=g, dtype=torch.float64)
    else:
        probes = torch.randn(n_probe, d, generator=g, dtype=torch.float64)
        xnew = torch.randn(64, d, generator=g, dtype=torch.float64)
    ynew = torch.randn(64, 2, generator=g, dtype=torch.float64)
    p = {}
    bn_state = {}

    def aug(h):
        return torch.cat([h, torch.ones(h.shape[0], 1, dtype=h.dtype)], 1)

    if case in ("mlp-aug-bias", "bias-unprojected", "residual"):
        p["W1"] = C.P(hdim, d + 1); p["W2"] = C.P(hdim, hdim + 1); p["W3"] = C.P(2, hdim + 1)
        if case == "bias-unprojected":
            p["b1"] = C.P(hdim, scale=0.1); p["b2"] = C.P(hdim, scale=0.1)

        def fwd(x, train=False):
            ins = {}
            if case == "bias-unprojected":   # weights see inputs WITHOUT the constant; separate free biases
                h0 = aug(x); h0 = torch.cat([x, torch.zeros(len(x), 1, dtype=x.dtype)], 1)
                ins["W1"] = h0; h1 = torch.tanh(h0 @ p["W1"].T + p["b1"])
                hb = torch.cat([h1, torch.zeros(len(x), 1, dtype=x.dtype)], 1)
                ins["W2"] = hb; h2 = torch.tanh(hb @ p["W2"].T + p["b2"])
                hb2 = aug(h2); ins["W3"] = hb2
                return hb2 @ p["W3"].T, ins
            h0 = aug(x); ins["W1"] = h0; h1 = torch.tanh(h0 @ p["W1"].T)
            hb = aug(h1); ins["W2"] = hb; h2 = torch.tanh(hb @ p["W2"].T)
            if case == "residual":
                h2 = h1 + h2
            hb2 = aug(h2); ins["W3"] = hb2
            return hb2 @ p["W3"].T, ins
    elif case.startswith("layernorm"):
        p["W1"] = C.P(hdim, d + 1); p["W2"] = C.P(2, hdim + 1)
        p["gamma"] = (torch.ones(hdim, dtype=torch.float64)).requires_grad_(True)
        p["beta"] = (torch.zeros(hdim, dtype=torch.float64)).requires_grad_(True)

        def fwd(x, train=False):
            ins = {}
            h0 = aug(x); ins["W1"] = h0
            a = h0 @ p["W1"].T
            a = (a - a.mean(1, keepdim=True)) / torch.sqrt(a.var(1, unbiased=False, keepdim=True) + 1e-5)
            h = torch.tanh(a * p["gamma"] + p["beta"])
            hb = aug(h); ins["W2"] = hb
            return hb @ p["W2"].T, ins
    elif case.startswith("batchnorm"):
        p["W1"] = C.P(hdim, d + 1); p["W2"] = C.P(2, hdim + 1)
        bn_state["mean"] = torch.zeros(hdim, dtype=torch.float64)
        bn_state["var"] = torch.ones(hdim, dtype=torch.float64)

        def fwd(x, train=False):
            ins = {}
            h0 = aug(x); ins["W1"] = h0
            a = h0 @ p["W1"].T
            if train and case == "batchnorm-train-stats":
                mu, var = a.mean(0), a.var(0, unbiased=False)
                with torch.no_grad():
                    bn_state["mean"].mul_(0.9).add_(0.1 * mu); bn_state["var"].mul_(0.9).add_(0.1 * var)
            else:
                mu, var = bn_state["mean"], bn_state["var"]
            a = (a - mu) / torch.sqrt(var + 1e-5)
            h = torch.tanh(a)
            hb = aug(h); ins["W2"] = hb
            return hb @ p["W2"].T, ins
    elif seq:
        p["Wq"] = C.P(d, d + 1); p["Wk"] = C.P(d, d + 1); p["Wv"] = C.P(d, d + 1); p["Wo"] = C.P(d, d + 1)
        p["Wr"] = C.P(2, d + 1)
        p["pos"] = C.P(T, d, scale=0.1)

        def fwd(x, train=False):
            ins = {}
            n = x.shape[0]
            xe = x + p["pos"][None]
            tok = aug(xe.reshape(n * T, d))
            if case == "attn-pooled-only":
                ins["Wq"] = ins["Wk"] = ins["Wv"] = aug(xe.mean(1))
            else:
                ins["Wq"] = ins["Wk"] = ins["Wv"] = tok
            q = (tok @ p["Wq"].T).reshape(n, T, d); k = (tok @ p["Wk"].T).reshape(n, T, d)
            v = (tok @ p["Wv"].T).reshape(n, T, d)
            att = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(d), dim=-1)
            z = att @ v
            zt = aug(z.reshape(n * T, d)); ins["Wo"] = zt
            o = (zt @ p["Wo"].T).reshape(n, T, d) + xe          # residual
            pooled = aug(o.mean(1)); ins["Wr"] = pooled
            return pooled @ p["Wr"].T, ins
    elif case.startswith("moe"):
        E, cap = 4, None
        p["Wg"] = C.P(E, d + 1)
        for e in range(E):
            p[f"We{e}"] = C.P(hdim, d + 1); p[f"Wo{e}"] = C.P(2, hdim + 1)

        def fwd(x, train=False):
            ins = {}
            h0 = aug(x); ins["Wg"] = h0
            r = (h0 @ p["Wg"].T).argmax(1)
            out = torch.zeros(len(x), 2, dtype=x.dtype)
            capacity = max(1, int(1.0 * len(x) / E)) if case == "moe-capacity-drop" else len(x)
            for e in range(E):
                idx = torch.nonzero(r == e).flatten()[:capacity]
                if len(idx) == 0:
                    ins[f"We{e}"] = torch.zeros(0, d + 1, dtype=x.dtype); ins[f"Wo{e}"] = torch.zeros(0, hdim + 1, dtype=x.dtype)
                    continue
                he = aug(x[idx]); ins[f"We{e}"] = he
                hh = aug(torch.tanh(he @ p[f"We{e}"].T)); ins[f"Wo{e}"] = hh
                out = out.index_add(0, idx, hh @ p[f"Wo{e}"].T)
            return out, ins
    else:
        raise ValueError(case)

    with torch.no_grad():
        ref, ins = fwd(probes)
    Qs = {}
    for name in p:
        if name in ins and ins[name].shape[0]:
            Qs[name] = _basis(ins[name])
        elif name in ins:
            Qs[name] = None
        elif case in ("layernorm-affine-frozen",) and name in ("gamma", "beta"):
            Qs[name] = "frozen"
        elif name == "pos":
            Qs[name] = None if case == "attn-free-pos" else "frozen"
        else:
            Qs[name] = None                              # free parameter (the breaker under test)
    names = list(p)
    m = {k: torch.zeros_like(v) for k, v in p.items()}
    v2 = {k: torch.zeros_like(v) for k, v in p.items()}
    losses = []
    for s in range(1, steps + 1):
        idx = torch.randint(0, len(xnew), (16,), generator=g)
        out, _ = fwd(xnew[idx], train=True)
        loss = ((out - ynew[idx]) ** 2).mean()
        losses.append(float(loss.detach()))
        gr = torch.autograd.grad(loss, [p[k] for k in names], allow_unused=True)
        with torch.no_grad():
            for k, gk in zip(names, gr):
                if gk is None:
                    continue
                m[k].mul_(0.9).add_(0.1 * gk); v2[k].mul_(0.999).add_(0.001 * gk * gk)
                dsp = -lr * (m[k] / (1 - 0.9 ** s)) / ((v2[k] / (1 - 0.999 ** s)).sqrt() + 1e-8)
                Q = Qs[k]
                if Q is not None and not isinstance(Q, str) and dsp.dim() == 2:
                    dsp = _proj(dsp, Q)
                elif isinstance(Q, str):
                    dsp = torch.zeros_like(dsp)
                p[k].add_(dsp)
    with torch.no_grad():
        now, _ = fwd(probes)
        res = {"case": case, "seed": seed, "max_rel_dev": rel_dev(now, ref),
               "loss_first10": float(np.mean(losses[:10])), "loss_last10": float(np.mean(losses[-10:])),
               "protected_ranks": {k: (int(q.shape[1]) if torch.is_tensor(q) else q) for k, q in Qs.items()}}
        if case.startswith("moe"):     # batch-composition dependence: evaluate probes inside a batch with new data
            mixed, _ = fwd(torch.cat([probes, xnew]))
            res["max_rel_dev_in_mixed_batch"] = rel_dev(mixed[:n_probe], ref)
        if case.startswith("batchnorm"):
            res["note"] = "probes evaluated with running statistics (eval mode)"
    return res


# ---------------------------------------------------------------------------------------------------------------------
# Part 3: floating-point behaviour: deviation growth vs number of committed steps; dense vs slot (axis-aligned)
# ---------------------------------------------------------------------------------------------------------------------
def part3(seed: int, mode: str, dtype, n_steps=2000, check_every=400) -> dict:
    g = torch.Generator().manual_seed(seed)
    kw = 16 if mode == "slot" else 0
    hidden = (512, 512) if mode == "slot" else (256, 256)
    net = Net(32, 4, hidden, "relu", seed=seed, kwta=kw, dtype=dtype)
    prot = Protector(net.dims_in, mode, dtype=dtype)
    probes = torch.randn(40, 32, generator=g, dtype=dtype)
    with torch.no_grad():
        ref, ins = net.forward(probes, return_inputs=True)
    prot.add(ins)
    opt = Opt(net.W, "adam", 1e-3, proj="both")
    curve = []
    x = torch.randn(512, 32, generator=g, dtype=dtype)
    y = torch.randn(512, 4, generator=g, dtype=dtype)
    l0 = None
    for s in range(1, n_steps + 1):
        idx = torch.randint(0, 512, (32,), generator=g)
        loss = ((net.forward(x[idx]) - y[idx]) ** 2).mean()
        if l0 is None:
            l0 = float(loss.detach())
        loss.backward()
        opt.step(prot)
        if s % check_every == 0 or s == 1:
            with torch.no_grad():
                now = net.forward(probes)
                curve.append({"step": s, "max_rel_dev": rel_dev(now, ref),
                              "bitwise_row_frac": float((now == ref).all(1).double().mean())})
    with torch.no_grad():
        lf = float(((net.forward(x) - y) ** 2).mean())
    return {"seed": seed, "mode": mode, "dtype": str(dtype), "curve": curve, "loss_first": l0, "loss_final": lf,
            "rank": prot.rank()}


# ---------------------------------------------------------------------------------------------------------------------
# Part 4: persistence: save -> fresh process -> reload -> bitwise-equal predictions
# ---------------------------------------------------------------------------------------------------------------------
def part4(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    net = Net(32, 4, (256, 256), "relu", seed=seed)
    prot = Protector(net.dims_in, "exact")
    probes = torch.randn(40, 32, generator=g, dtype=torch.float64)
    with torch.no_grad():
        _, ins = net.forward(probes, return_inputs=True)
    prot.add(ins)
    opt = Opt(net.W, "adam", 1e-2, proj="disp")
    for _ in range(100):
        x = torch.randn(32, 32, generator=g, dtype=torch.float64)
        loss = (net.forward(x) ** 2).mean()
        loss.backward()
        opt.step(prot)
    with torch.no_grad():
        pred = net.forward(probes).numpy()
    path = os.path.join(OUT, f"_restart_{seed}.pkl")
    with open(path, "wb") as f:
        pickle.dump({"W": net.state(), "Q": [q.numpy() for q in prot.Q], "probes": probes.numpy(), "pred": pred,
                     "seed": seed}, f)
    code = ("import pickle,sys,numpy as np,torch;sys.path.insert(0,%r);from nsp import Net;"
            "d=pickle.load(open(%r,'rb'));n=Net(32,4,(256,256),'relu',seed=d['seed']);n.load(d['W']);"
            "p=n.forward(d['probes']).detach().numpy();print(int((p==d['pred']).all()), float(np.abs(p-d['pred']).max()))"
            % (os.path.dirname(os.path.abspath(__file__)), path))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ,
                         "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    os.remove(path)
    a, b = out.stdout.split()
    return {"seed": seed, "bitwise_equal_after_restart": bool(int(a)), "max_abs_diff": float(b)}


def main():
    t0 = time.time()
    res = {"part1": [], "part1b": [], "part2": [], "part3": [], "part4": []}
    for seed in range(3):
        for ok in ("sgd", "momentum", "adam", "adamw"):
            for pj in ("none", "grad", "disp", "both"):
                res["part1"].append(part1(seed, ok, pj))
        res["part1"].append({**part1(seed, "adam", "disp", dtype=torch.float32), "note": "float32"})
        for lr in (1e-3, 1e-2, 1e-1):
            for mth in ("ogd", "layerwise"):
                res["part1b"].append(part1b(seed, lr, mth))
        for case in ("mlp-aug-bias", "bias-unprojected", "residual", "layernorm-affine-free", "layernorm-affine-frozen",
                     "batchnorm-train-stats", "batchnorm-frozen-stats", "attn-per-token", "attn-pooled-only",
                     "attn-free-pos", "moe-top1", "moe-capacity-drop"):
            res["part2"].append(run_case(case, seed))
        for mode, dt in (("exact", torch.float64), ("exact", torch.float32), ("slot", torch.float64),
                         ("slot", torch.float32)):
            res["part3"].append(part3(seed, mode, dt))
        res["part4"].append(part4(seed))
        print("seed", seed, "done", round(time.time() - t0, 1), flush=True)
    res["wall_s"] = time.time() - t0
    with open(os.path.join(OUT, "exact.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
