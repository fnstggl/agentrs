"""Numerical checks for THEOREMS.md H-T1 (label-free certified region: the overlap price).

  taskset -c 49 /workspace/venvs/clr/bin/python dni/teams/H/tv_check.py gauss
  taskset -c 49 ... tv_check.py rotpair        # TV / NP power vs rotation gap (MNIST val as held-out)
  taskset -c 49 ... tv_check.py mix50          # per-birth replay of Team A's mix-50 seed-0 stream (CRG-D v2)
  taskset -c 49 ... tv_check.py cifar          # split CIFAR-100 seed 0 (T = 20): pixel witnesses vs CLIP witness

Every quantity is evaluator-side: the witnesses may use more data from the same laws than the learner had, because
they estimate a property of the laws (TV, Neyman-Pearson power), not a learner's performance. Held-out evaluation
points are never used for fitting. MNIST / CIFAR validation splits only; no test data."""
from __future__ import annotations

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlab as H  # noqa: E402  (sets threads first)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import norm  # noqa: E402

OUT = os.path.join(H.HERE, "runs")


def dump(name, obj):
    p = os.path.join(OUT, name)
    with open(p, "w") as f:
        json.dump(obj, f, indent=1)
    print("wrote", p)


# ---------------------------------------------------------------------------------------------------------------
def gauss():
    """Exact check of H-T1(a),(d) where TV and the NP power are known in closed form."""
    rng = np.random.default_rng(0)
    rows = []
    for mu in (0.5, 1.0, 2.0, 4.0):
        tv = 2 * norm.cdf(mu / 2) - 1
        for alpha in (0.01, 0.05):
            beta = 1 - norm.cdf(norm.ppf(1 - alpha) - mu)
            for m in (50, 1000):
                fpr, opn, eps_l = [], [], []
                for _ in range(2000):
                    tau, eps = H.conformal_tau(rng.normal(size=m), alpha)    # score = x itself (the NP statistic)
                    fpr.append(1 - norm.cdf(tau))                            # exact P_old(open | tau)
                    opn.append(1 - norm.cdf(tau - mu))                       # exact P_new(open | tau)
                    eps_l.append(eps)
                rows.append({"mu": mu, "alpha": alpha, "m": m, "TV": tv, "np_power_beta_star": beta,
                             "alpha_plus_tv": alpha + tv, "eps_certified": float(np.mean(eps_l)),
                             "mean_FPR": float(np.mean(fpr)), "mean_open_new": float(np.mean(opn)),
                             "bound_ok": bool(np.mean(opn) <= float(np.mean(eps_l)) + tv + 1e-12),
                             "coverage_ok": bool(np.mean(fpr) <= float(np.mean(eps_l)) + 3 * np.std(fpr) / math.sqrt(2000))})
    # level actually certified under Team A's summable schedule vs the horizon-free alpha/k schedule
    sched = {}
    for J in (50, 100, 1000):
        for b in (50, 100):
            summ = sum(k * max(0.01 * 6 / (math.pi ** 2 * k ** 2), 1 / (b * k + 1)) for k in range(1, J)) / J
            hf = sum(k * max(0.01 / k, 1 / (b * k + 1)) for k in range(1, J)) / J
            sched[f"J{J}_b{b}"] = {"summable_avg_bound": summ, "alpha_over_k_avg_bound": hf}
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(json.dumps(sched, indent=1))
    dump("t1_gauss.json", {"rows": rows, "schedules": sched})


# ---------------------------------------------------------------------------------------------------------------
def _rot(x, deg):
    from dni.lab.streams import _rotate
    return _rotate(x, deg)


def rotpair():
    d = H.mnist()
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(d["y_train"]))
    fp_i, fq_i = idx[:15000], idx[15000:30000]
    rows = []
    for dth in (0, 5, 10, 20, 45, 90, 180):
        t0 = time.time()
        th1 = float(rng.uniform(0, 360))
        th2 = th1 + dth
        xp = H.to_t(_rot(d["x_train"][fp_i], th1))
        xq = H.to_t(_rot(d["x_train"][fq_i], th2))
        m = H.train_witness(H.MLP(784), xp, xq, epochs=4, seed=dth)
        vp = H.scores(m, H.to_t(_rot(d["x_val"], th1)))
        vq = H.scores(m, H.to_t(_rot(d["x_val"], th2)))
        s = H.roc_summary(vp, vq)
        # per-digit overlap at 180 deg: digits whose rotated law overlaps (0, 1, 8; 6 <-> 9)
        r = {"dtheta": dth, "theta1": th1, **s, "sec": round(time.time() - t0, 1)}
        rows.append(r)
        print(dth, round(s["tv_hat"], 3), round(s["tv_lcb"], 3), round(s["auc"], 3), s["np_power"]["0.01"], r["sec"])
    dump("t1_rotpair.json", {"witness": "MLP 784-256-256-1, 15k vs 15k MNIST-train, 4 epochs; held-out MNIST-val 5k vs 5k",
                             "rows": rows})


# ---------------------------------------------------------------------------------------------------------------
def _mix50_transforms(seed=0, n_tasks=50, per_task=1000, val_per_task=200):
    """Replicates dni.lab.streams.mnist_shift(seed, n_tasks, 'mix') RNG calls to recover the transforms."""
    d = H.mnist()
    rng = np.random.default_rng([seed, 29])
    out = []
    for t in range(n_tasks):
        k = "perm" if rng.random() < 0.5 else "rot"
        tr = ("perm", rng.permutation(784)) if k == "perm" else ("rot", float(rng.uniform(0, 360)))
        itr = rng.choice(len(d["y_train"]), per_task, replace=False)
        rng.choice(len(d["y_val"]), val_per_task, replace=False)
        out.append((tr, itr))
    return out


def _apply(x, tr):
    return x[:, tr[1]] if tr[0] == "perm" else _rot(x, tr[1])


def _apply_mixture(x, trs, rng):
    """One transform per image, uniform over trs (independent samples of the old mixture law)."""
    lab = rng.integers(0, len(trs), len(x))
    out = np.empty_like(x)
    for j, tr in enumerate(trs):
        sel = lab == j
        if sel.any():
            out[sel] = _apply(x[sel], tr)
    return out


def mix50(births=None):
    from dni.lab.streams import mnist_shift
    d = H.mnist()
    trs = _mix50_transforms()
    st = mnist_shift(0, 50, "mix")
    for t in (0, 7, 31):                                      # the replication must be exact
        assert np.array_equal(st[t]["x_train"], _apply(d["x_train"][trs[t][1]], trs[t][0])), t
    del st
    A = json.load(open(os.path.join(H.ROOT, "dni/teams/A/runs/mnist_mix_T50_s0_crgd_v2.json")))
    ev = {e["task"]: e for e in A["extra"]["events"]}
    rng = np.random.default_rng(2)
    ntr = len(d["y_train"])
    rows = []
    kinds = [tr[0] for tr, _ in trs]
    if births is None:
        births = [k for k in range(1, 50) if kinds[k] == "rot"] + [k for k in range(1, 50) if kinds[k] == "perm"][:3]
    for k in births:
        t0 = time.time()
        old = [tr for tr, _ in trs[:k]]
        new = trs[k][0]
        # ---- (i) replica of the learner's discriminator (Team A Disc 784-64-1, AdamW wd 0.1, 10 epochs, 1:1 batches)
        xfit_new = H.to_t(_apply(d["x_train"][trs[k][1][200:]], new))             # x_fit = 800 new images
        buf_tr = torch.cat([H.to_t(_apply(d["x_train"][trs[j][1][:50]], trs[j][0])) for j in range(k)])
        buf_cal = torch.cat([H.to_t(_apply(d["x_train"][trs[j][1][50:100]], trs[j][0])) for j in range(k)])
        torch.manual_seed(k)
        dA = H.MLP(784, (64,))
        opt = torch.optim.AdamW(dA.parameters(), lr=1e-3, weight_decay=0.1)
        g = torch.Generator().manual_seed(k)
        for _ in range(10):
            perm = torch.randperm(len(xfit_new), generator=g)
            for i in range(0, len(perm), 64):
                b = perm[i:i + 64]
                r = torch.randint(0, len(buf_tr), (len(b),), generator=g)
                xb = torch.cat([xfit_new[b], buf_tr[r]])
                yb = torch.cat([torch.ones(len(b)), torch.zeros(len(b))])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(dA(xb), yb)
                opt.zero_grad(); loss.backward(); opt.step()
        dA.eval()
        a_k = 0.01 * 6 / (math.pi ** 2 * k ** 2)                                   # summable schedule, n_disc = k
        tauA, epsA = H.conformal_tau(H.scores(dA, buf_cal), a_k)
        sA_fit = H.scores(dA, xfit_new)
        # ---- (ii) ample-data witness: old mixture vs new law, 15k vs 15k MNIST-train images (disjoint from cal/test)
        idx = rng.permutation(ntr)
        xp = H.to_t(_apply_mixture(d["x_train"][idx[:15000]], old, rng))
        xq = H.to_t(_apply(d["x_train"][idx[15000:30000]], new))
        W = H.train_witness(H.MLP(784), xp, xq, epochs=4, seed=k)
        cal = H.scores(W, H.to_t(_apply_mixture(d["x_train"][idx[30000:55000]], old, rng)))   # 25k old cal points
        vp = H.scores(W, H.to_t(_apply_mixture(d["x_val"], old, rng)))
        vq = H.scores(W, H.to_t(_apply(d["x_val"], new)))
        s = H.roc_summary(vp, vq)
        cert = {}
        for a in (epsA, 0.01, 0.02, 0.05):
            tau, eps = H.conformal_tau(cal, a)
            cert[f"{a:.5f}"] = {"eps": eps, "open_new_heldout": float((vq > tau).mean()),
                                "fpr_old_heldout": float((vp > tau).mean())}
        # nearest old rotation (angular distance) for rotation births
        near = None
        if new[0] == "rot":
            ang = [abs((new[1] - tr[1] + 180) % 360 - 180) for tr in old if tr[0] == "rot"]
            near = float(min(ang)) if ang else None
        e = ev.get(k, {})
        row = {"birth": k, "kind": new[0], "angle": new[1] if new[0] == "rot" else None, "nearest_old_rot_deg": near,
               "teamA_frac_fit_gate_fully_open": e.get("frac_fit_gate_open"), "teamA_grown": e.get("grown"),
               "replica_eps_certified": epsA, "replica_open_fit": float((sA_fit > tauA).mean()),
               "replica_fully_open_fit": float((sA_fit >= tauA + 0.5).mean()),
               "witness": s, "witness_certified": cert, "sec": round(time.time() - t0, 1)}
        rows.append(row)
        print(k, new[0], near and round(near, 1), "A:", e.get("frac_fit_gate_open") and round(e["frac_fit_gate_open"], 3),
              "replica:", round(row["replica_fully_open_fit"], 3), round(row["replica_open_fit"], 3),
              "| witness TV>=", round(s["tv_lcb"], 3), "cert@epsA:", round(cert[f"{epsA:.5f}"]["open_new_heldout"], 3),
              "@.02:", round(cert["0.02000"]["open_new_heldout"], 3), row["sec"], flush=True)
        dump("t1_mix50.json", {"note": "per-birth: Team A's logged fully-open fraction (g>=1), a replica of its "
                                       "discriminator, and an ample-data witness (old mixture vs new law)",
                               "rows": rows})


# ---------------------------------------------------------------------------------------------------------------
def cifar():
    from dni.lab.streams import split_cifar100
    tasks = split_cifar100(0, 20)
    C = H.clip_cifar()
    d = H.cifar()
    # map task membership onto the global train/val index sets (labels identify the classes)
    rows = []
    rng = np.random.default_rng(3)
    for old_ids, new_id in (([0], 1), (list(range(10)), 10), (list(range(19)), 19)):
        t0 = time.time()
        oc = np.concatenate([tasks[j]["classes"] for j in old_ids])
        nc = np.array(tasks[new_id]["classes"])
        po = np.flatnonzero(np.isin(d["y_train"], oc)); vo = np.flatnonzero(np.isin(d["y_val"], oc))
        pn = np.flatnonzero(np.isin(d["y_train"], nc)); vn = np.flatnonzero(np.isin(d["y_val"], nc))
        po, pn = rng.permutation(po), rng.permutation(pn)
        # old train: half fit, half cal; old val + new val (+ half of new train) = held-out test
        nfo = len(po) // 2
        fit_o, cal_o = po[:nfo], po[nfo:]
        fit_n, test_n_tr = pn[: len(pn) // 2], pn[len(pn) // 2:]
        out = {"old_tasks": old_ids, "new_task": new_id}
        # ---- CLIP witnesses
        for tag, fo in (("clip_all", fit_o), ("clip_buf50", np.concatenate(
                [rng.permutation(np.flatnonzero(np.isin(d["y_train"], tasks[j]["classes"])))[:50] for j in old_ids]))):
            f = H.logistic_witness(C["f_train"][fo], C["f_train"][fit_n], C=1.0)
            cal = f(C["f_train"][cal_o]) if tag == "clip_all" else f(C["f_train"][np.concatenate(
                [rng.permutation(np.setdiff1d(np.flatnonzero(np.isin(d["y_train"], tasks[j]["classes"])), fo))[:50]
                 for j in old_ids])])
            vp = f(C["f_val"][vo])
            vq = np.concatenate([f(C["f_val"][vn]), f(C["f_train"][test_n_tr])])
            out[tag] = {"roc": H.roc_summary(vp, vq), "certified": _cert(cal, vp, vq)}
        # ---- pixel witnesses: Team A's small Disc on a 50-image/old-task buffer, and a wider CNN on all fit data
        def px(ix, val=False):
            x = (d["x_val"] if val else d["x_train"])[ix].astype(np.float32) / 255.0
            return torch.as_tensor(x)
        for tag, fo, big, ep in (("pix_smallcnn_buf50", None, False, 10), ("pix_cnn_all", fit_o[:6000], True, 8)):
            if fo is None:
                fo = np.concatenate([rng.permutation(np.flatnonzero(np.isin(d["y_train"], tasks[j]["classes"])))[:50]
                                     for j in old_ids])
            torch.manual_seed(new_id)
            m = H.train_witness(H.SmallCNN(big=big), px(fo), px(fit_n), epochs=ep, wd=0.1 if not big else 0.0,
                                bs=64, seed=new_id)
            calx = cal_o[:6000] if big else np.concatenate(
                [rng.permutation(np.setdiff1d(np.flatnonzero(np.isin(d["y_train"], tasks[j]["classes"])), fo))[:50]
                 for j in old_ids])
            cal = H.scores(m, px(calx))
            vp = H.scores(m, px(vo, True))
            vq = np.concatenate([H.scores(m, px(vn, True)), H.scores(m, px(test_n_tr))])
            out[tag] = {"roc": H.roc_summary(vp, vq), "certified": _cert(cal, vp, vq)}
        out["sec"] = round(time.time() - t0, 1)
        rows.append(out)
        print(old_ids[-1], new_id, {k: (round(v["roc"]["tv_lcb"], 3), round(v["roc"]["auc"], 3),
                                        {a: round(c["open_new"], 3) for a, c in v["certified"].items()})
                                    for k, v in out.items() if isinstance(v, dict)}, out["sec"], flush=True)
        dump("t1_cifar.json", {"stream": "split_cifar100(seed=0, n_tasks=20)", "rows": rows})


def _cert(cal, vp, vq):
    res = {}
    for a in (0.01, 0.02, 0.05, 0.2):
        tau, eps = H.conformal_tau(cal, a)
        res[str(a)] = {"eps": eps, "open_new": float((vq > tau).mean()), "fpr_old": float((vp > tau).mean())}
    return res


if __name__ == "__main__":
    {"gauss": gauss, "rotpair": rotpair, "mix50": mix50, "cifar": cifar}[sys.argv[1]]()
