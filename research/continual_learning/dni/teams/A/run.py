"""Team A runner: one method on one shared stream -> accuracy matrix, scorecard, npz, (optional) LOG.jsonl record.

  taskset -c 48 /workspace/venvs/clr/bin/python dni/teams/A/run.py --stream mnist --method crg --n_tasks 50 \
      --kind mix --seed 0 --tag v0
Run from the research root with PYTHONPATH=src:. (record.py needs it). Discovery mode: train / validation only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import alab  # noqa: E402  (sets thread env before torch)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dni.lab import streams  # noqa: E402
from dni.lab.scorecard import scorecard  # noqa: E402

RUNS = os.path.join(HERE, "runs")


def get_stream(a):
    if a.stream == "mnist":
        raw = streams.mnist_shift(seed=a.seed, n_tasks=a.n_tasks, kind=a.kind, per_task=a.per_task)
        return alab.prep_tasks(raw, "mnist"), 10, False
    raw = streams.split_cifar100(seed=a.seed, n_tasks=a.n_tasks, train_per_class=a.train_per_class)
    return alab.prep_tasks(raw, "cifar"), 100, True


def eval_rows(n_tasks, every):
    return set(list(range(every - 1, n_tasks, every)) + [n_tasks - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", default="mnist", choices=["mnist", "cifar"])
    ap.add_argument("--method", required=True)
    ap.add_argument("--n_tasks", type=int, default=50)
    ap.add_argument("--kind", default="mix")
    ap.add_argument("--per_task", type=int, default=1000)
    ap.add_argument("--train_per_class", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--h", type=int, default=100)
    ap.add_argument("--cnn_c", type=int, default=16)
    ap.add_argument("--n_par", type=int, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--band", type=float, default=1.0)
    ap.add_argument("--grow_min_gain", type=float, default=0.01)
    ap.add_argument("--buf", type=int, default=-1, help="replay buffer size; -1 = bytes-matched to CRG state")
    ap.add_argument("--big_h", type=int, default=0, help="er_large width (0 = match CRG total params from file)")
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--buf_per_task", type=int, default=100)
    ap.add_argument("--band_logit", type=float, default=2.0)
    ap.add_argument("--disc_epochs", type=int, default=20)
    ap.add_argument("--disc_wd", type=float, default=0.0)
    ap.add_argument("--alpha_sched", default="const")
    ap.add_argument("--takeover", action="store_true")
    ap.add_argument("--takeover_eps", type=float, default=0.0)
    ap.add_argument("--trunk_h", type=int, default=0, help="CRG-D hybrid: plastic replay trunk width (0 = none)")
    ap.add_argument("--delta", type=float, default=0.02, help="ITG interference threshold")
    ap.add_argument("--theta", type=float, default=0.9, help="STG separability threshold")
    ap.add_argument("--pointer_vs", default="col", choices=["col", "all"], help="STG trunk-pointer negatives")
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--no_record", action="store_true")
    ap.add_argument("--hyp", default="H-A1")
    ap.add_argument("--decision", default="iterate")
    ap.add_argument("--reason", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    t_start = time.process_time()
    tasks, nout, class_il = get_stream(a)
    T = len(tasks)
    kind = "cifar" if a.stream == "cifar" else "mnist"
    base = f"{a.stream}_{a.kind if a.stream == 'mnist' else 'split'}_T{T}_s{a.seed}"
    rows = eval_rows(T, a.eval_every)
    A = np.full((T, T), np.nan)
    arch = {}
    extra = {}
    crg_ref = os.path.join(RUNS, f"{base}_crg_{a.tag}.json")

    # ---- buffer size for replay: bytes-matched to CRG's region state -------------------------------------------
    img_bytes = tasks[0]["x_raw"].shape[1] + 1
    if a.method in ("er", "er_large", "knn") and a.buf < 0:
        if os.path.exists(crg_ref):
            sb = json.load(open(crg_ref))["architecture"]["state_bytes"]
        else:
            D = tasks[0]["x_raw"].shape[1]
            sb = 4 * T * ((a.k + 1) * D + a.k + 2)
        a.buf = int(sb // img_bytes)

    if a.method in ("crg", "crgd", "itg", "stg"):
        if a.method in ("itg", "stg"):
            model = (alab.STG if a.method == "stg" else alab.ITG)(kind, nout, h=a.h, n_par=a.n_par, alpha=a.alpha, class_il=class_il, cnn_c=a.cnn_c,
                             buf_per_task=a.buf_per_task, band_logit=a.band_logit, disc_epochs=a.disc_epochs,
                             disc_wd=a.disc_wd, alpha_sched=a.alpha_sched, trunk_h=a.trunk_h or 1000,
                             delta=a.delta, seed=a.seed, **({"theta": a.theta, "pointer_vs": a.pointer_vs} if a.method == "stg" else {}))
        elif a.method == "crg":
            model = alab.CRG(kind, nout, h=a.h, n_par=a.n_par, k=a.k, alpha=a.alpha, band=a.band,
                             grow_min_gain=a.grow_min_gain, class_il=class_il, cnn_c=a.cnn_c)
        else:
            model = alab.CRGD(kind, nout, h=a.h, n_par=a.n_par, alpha=a.alpha, grow_min_gain=a.grow_min_gain,
                              class_il=class_il, cnn_c=a.cnn_c, buf_per_task=a.buf_per_task,
                              band_logit=a.band_logit, disc_epochs=a.disc_epochs,
                              disc_wd=a.disc_wd, alpha_sched=a.alpha_sched, takeover=a.takeover,
                              takeover_eps=a.takeover_eps)
            if a.trunk_h:
                model.attach_trunk(a.trunk_h, seed=a.seed)
        born = {}
        snap = {}
        for t, task in enumerate(tasks):
            ev = model.learn_task(task, a.epochs, seed=a.seed)
            born[t] = len(model.cols)          # columns existing right after task t
            with torch.no_grad():
                snap[t] = model.probs(task["x_val"]).clone()     # f_t on task t's validation inputs (integrity ref)
            for j in (range(t + 1) if t in rows else [t]):
                A[t, j] = alab.accuracy(model.predict, tasks[j]["x_val"], tasks[j]["y_val"])
            info = (f"blocked={ev['frac_cal_in_old_regions']:.2f}" if a.method == "crg" else
                    f"gate_open={ev['frac_fit_gate_open']:.2f} tau={ev['tau']} TO={ev.get('took_over')}")
            if a.method in ("itg", "stg"):
                info = f"sep={ev.get('separability', float('nan')):.2f} served={ev['served']} I={ev['interference']:.3f} ntrunk={ev['n_trunk_tasks']} " + info
            tr = task["transform"] if kind == "mnist" else ""
            print(f"t={t} {tr} acq={A[t, t]:.3f} grown={ev['grown']} old={ev['acc_old_cal']:.3f} "
                  f"new={ev['acc_new_cal']:.3f} par={ev['parents']} {info} cols={len(model.cols)} {ev['sec']}s",
                  flush=True)
        # diagnostics on validation inputs of every task
        cov, blk, integ, serve_own = [], [], [], []
        with torch.no_grad():
            for j, task in enumerate(tasks):
                xv = task["x_val"]
                p = model.probs(xv)
                if a.method == "crg":
                    S = model._scores(xv)
                    cov.append(float((S[:, j] <= 1).float().mean()))
                    blk.append(float((S[:, :j].min(1).values <= 1).float().mean()) if j else 0.0)
                    inR = S[:, j] <= 1
                else:   # protected = every column born after task j has gate exactly 0 on the input
                    G, _ = model.gates_all(xv)
                    later = G[:, born[j]:]
                    inR = (later.max(1).values == 0) if later.shape[1] else torch.ones(len(xv), dtype=torch.bool)
                    cov.append(float(inR.float().mean()))
                    blk.append(float("nan"))
                integ.append(float((p[inR] - snap[j][inR]).abs().max()) if inR.any() else 0.0)
            xall = torch.cat([tk["x_val"][:40] for tk in tasks])
            act = model.active_params(xall)
        if a.method in ("itg", "stg"):
            served = [model.served[tk["id"]] for tk in tasks]
            fin, acq = A[-1], np.diag(A)
            forg = [np.nanmax(A[j:T - 1, j]) - fin[j] if j < T - 1 else np.nan for j in range(T)]
            kinds_ = [tk["transform"][0] for tk in tasks]
            itg_diag = {"served": served, "n_col": served.count("col"), "n_trunk": served.count("trunk")}
            for sv in ("col", "trunk"):
                idx = [j for j in range(T) if served[j] == sv]
                if idx:
                    itg_diag[sv] = {"final": float(np.mean(fin[idx])), "acq": float(np.mean(acq[idx])),
                                    "forgetting": float(np.nanmean([forg[j] for j in idx])),
                                    "worst_forgetting": float(np.nanmax([forg[j] for j in idx])) if len(idx) > 1 else 0.0,
                                    "n_perm": sum(kinds_[j] == "perm" for j in idx),
                                    "n_rot": sum(kinds_[j] == "rot" for j in idx)}
            # certified inputs: column-served task j, own column fully open, every later gate closed
            cert = []
            with torch.no_grad():
                for j, task in enumerate(tasks):
                    if served[j] != "col":
                        continue
                    xv = task["x_val"]
                    G, _ = model.gates_all(xv)
                    own = born[j] - 1
                    m = (G[:, own] >= 1) & ((G[:, born[j]:].max(1).values == 0) if G.shape[1] > born[j] else True)
                    p = model.probs(xv)
                    cert.append((float(m.float().mean()), float((p[m] - snap[j][m]).abs().max()) if m.any() else 0.0))
            capt, tro = [], []
            with torch.no_grad():
                ci = [i for i, c in enumerate(model.cols) if c["net"] is not None]
                for j, task in enumerate(tasks):
                    if served[j] != "trunk":
                        continue
                    _, _, W = model.probs(task["x_val"], return_info=True)
                    capt.append(float(W[:, ci].sum(1).mean()) if ci else 0.0)
                    tro.append(alab.accuracy(model.trunk.predict, task["x_val"], task["y_val"]))
            itg_diag["trunk_served_weight_on_columns"] = float(np.mean(capt)) if capt else None
            itg_diag["trunk_served_trunk_alone_final"] = float(np.mean(tro)) if tro else None
            itg_diag["certified_frac_mean"] = float(np.mean([c[0] for c in cert])) if cert else None
            itg_diag["certified_integrity_max"] = max([c[1] for c in cert]) if cert else None
            print("ITG", json.dumps(itg_diag)[:1500])
        else:
            itg_diag = None
        ae = getattr(model, "alpha_eff", [])
        extra = {"itg": itg_diag, "alpha_eff_per_gate": ae, "alpha_eff_sum": float(np.sum(ae)) if ae else 0.0,
                 "coverage_own_region": cov, "blocked_by_earlier_regions": blk,
                 "integrity_max_abs_dprob_in_region": integ, "events": model.events}
        arch = {"total_params": model.total_params(), "active_params": act, "state_bytes": model.state_bytes(),
                "n_columns": sum(c["net"] is not None for c in model.cols),
                "growth_events": int(sum(e["grown"] for e in model.events)),
                "trainable_params_per_update": int(np.mean([alab.n_params(c["net"]) for c in model.cols
                                                            if c["net"] is not None] or [0]))}
        if getattr(model, "trunk", None) is not None:
            tp = alab.n_params(model.trunk.net)
            arch["trunk_params"] = tp
            arch["total_params"] += tp
            arch["active_params"] += tp
        print("coverage mean", np.mean(cov), "min", np.min(cov), "blocked mean", np.mean(blk),
              "integrity max", max(integ), "active", act, "total", arch["total_params"])
    elif a.method in ("pnn", "fresh"):
        model = alab.PNN(kind, nout, h=a.h, cnn_c=a.cnn_c, class_il=class_il)
        for t, task in enumerate(tasks):
            if a.method == "fresh":
                model.cols = []
                model.task_col = {}
            model.learn_task(task, a.epochs, seed=a.seed, laterals=(a.method == "pnn"))
            A[t, t] = alab.accuracy(lambda x: model.predict_task(x, task["id"]), task["x_val"], task["y_val"])
            if a.method == "pnn" and t in rows:
                for j in range(t):
                    A[t, j] = alab.accuracy(lambda x, j=j: model.predict_task(x, j), tasks[j]["x_val"],
                                            tasks[j]["y_val"])
            print(f"t={t} acq={A[t, t]:.3f}", flush=True)
        if a.method == "fresh":
            for t in rows:   # an ideal expert system with ORACLE task id never forgets
                A[t, :t + 1] = np.diag(A)[:t + 1]
            arch = {"total_params_per_column": model.total_params(),
                    "total_params": model.total_params() * T, "active_params": model.total_params(),
                    "note": "ORACLE task id"}
        else:
            arch = {"total_params": model.total_params(), "active_params": model.total_params() / T,
                    "note": "ORACLE task id; active = mean column incl. its laterals (parents' h1 not counted)"}
        json.dump({"fresh": np.diag(A).tolist()}, open(os.path.join(RUNS, f"{base}_{a.method}_diag.json"), "w"))
    elif a.method == "ncroute":
        model = alab.NCRoute(h=a.h, nout=nout)
        racc = []
        for t, task in enumerate(tasks):
            model.learn_task(task, a.epochs, seed=a.seed)
            for j in (range(t + 1) if t in rows else [t]):
                A[t, j] = alab.accuracy(model.predict, tasks[j]["x_val"], tasks[j]["y_val"])
            print(f"t={t} acq={A[t, t]:.3f}", flush=True)
        with torch.no_grad():
            racc = [float((model.route(tk["x_val"]) == j).float().mean()) for j, tk in enumerate(tasks)]
        extra = {"routing_acc": racc}
        per = alab.n_params(model.cols[0])
        arch = {"total_params": per * T + T * 784, "active_params": per + T * 784, "state_bytes": T * 784 * 4,
                "note": "fresh column per task + nearest-centroid router (critic K/A control); router = T x 784"}
        print("routing acc mean", np.mean(racc))
    elif a.method in ("ft", "er", "er_large", "knn"):
        h = a.h
        if a.method == "er_large":
            if a.big_h:
                h = a.big_h
            else:
                P = json.load(open(crg_ref))["architecture"]["total_params"]
                h = alab.match_width(kind, nout, P, a.cnn_c) if kind == "cifar" else int(
                    (-(784 + 10 + 2) + np.sqrt((784 + 12) ** 2 + 4 * P)) / 2)
        if kind == "cifar":
            c = h if a.method == "er_large" else a.cnn_c
            net = alab.CNN(c, nout)
        else:
            net = alab.MLP(784, h, nout)
        buf = 0 if a.method == "ft" else a.buf
        model = alab.Single(net, nout, buf_size=buf, class_il=class_il, seed=a.seed)
        pred = model.knn_predict if a.method == "knn" else model.predict
        for t, task in enumerate(tasks):
            if a.method == "knn":
                model._reservoir(task["x"], task["y"])
                model.seen = sorted(set(model.seen) | set(task["classes"]))
            else:
                model.learn_task(task, a.epochs, seed=a.seed)
            for j in (range(t + 1) if t in rows else [t]):
                A[t, j] = alab.accuracy(pred, tasks[j]["x_val"], tasks[j]["y_val"])
            print(f"t={t} acq={A[t, t]:.3f}", flush=True)
        arch = {"total_params": 0 if a.method == "knn" else alab.n_params(net),
                "active_params": 0 if a.method == "knn" else alab.n_params(net),
                "state_bytes": buf * img_bytes, "buffer_examples": buf, "width": h}
    else:
        raise SystemExit(f"unknown method {a.method}")

    cpu_s = time.process_time() - t_start
    fresh_p = os.path.join(RUNS, f"{base}_fresh_diag.json")
    fresh = json.load(open(fresh_p))["fresh"] if os.path.exists(fresh_p) else None
    card = scorecard(A, list(range(T)), fresh=fresh, **arch)
    kinds = [tk["transform"][0] if tk["transform"] else "split" for tk in tasks]
    for kd in sorted(set(kinds)):
        idx = [i for i, k in enumerate(kinds) if k == kd]
        fin = A[-1, idx]
        acq = np.diag(A)[idx]
        card.setdefault("by_kind", {})[kd] = {
            "n": len(idx), "final": float(np.nanmean(fin)), "acquisition": float(np.nanmean(acq)),
            "fresh": float(np.mean([fresh[i] for i in idx])) if fresh else None}
    card["cpu_s"] = cpu_s
    out = {"config": vars(a), "A": A.tolist(), "architecture": arch, "scorecard": card, "extra": extra}
    os.makedirs(RUNS, exist_ok=True)
    fn = os.path.join(RUNS, f"{base}_{a.method}_{a.tag}.json")
    json.dump(out, open(fn, "w"))
    r = card["retention"]
    print(json.dumps({"method": a.method, "final_avg": r["final_avg"], "avg_forgetting": r["avg_forgetting"],
                      "worst_forgetting": r["worst_forgetting"], "acq": card["learning"]["acquisition"],
                      "plasticity": card["learning"].get("plasticity"), "by_kind": card.get("by_kind"),
                      "arch": arch, "cpu_s": round(cpu_s)}, indent=None))
    if not a.no_record:
        from dni.lab.record import record
        rid = record(team="A", hypothesis=a.hyp, name=f"{a.method} {base} {a.tag}", config=vars(a), card=card,
                     decision=a.decision, reason=a.reason or f"{a.method} baseline/arm on {base}",
                     split="validation", seeds=[a.seed], cpu_s=cpu_s,
                     artifacts=[os.path.relpath(fn, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))])
        print("run_id", rid)


if __name__ == "__main__":
    main()
