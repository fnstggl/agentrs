#!/usr/bin/env python
"""First sanity comparison of the neural baselines (clr.neural) and AnalyticLearner (clr.analytic), IMPL-N.

Streams (3 seeds, stream seed = learner seed = s in {0,1,2}; dev seed 100 is used only for the small HP sweep):
  cls  : streams.gaussian_class_incremental(n_tasks=20, seed=s)                    (40 classes, single head)
  comp : streams.split_heldout(streams.compositional_nonlinear(n_tasks=50, seed=s)) (50 trained + 20 held-out tasks)
Setting: BOUNDARIES (task-agnostic test, boundaries known). PNN additionally under ORACLE (reported separately).

Usage (from research/continual_learning):
  PYTHONPATH=src taskset -c 48-55,96-103 python results/baselines_sanity/run_sanity.py dev    [--workers 2]
  PYTHONPATH=src taskset -c 48-55,96-103 python results/baselines_sanity/run_sanity.py main   [--workers 2]
  PYTHONPATH=src python results/baselines_sanity/run_sanity.py report
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))

from clr import BOUNDARIES, ORACLE, RunConfig, run_stream, streams  # noqa: E402
from clr.core import RunResult  # noqa: E402

RUNS = os.path.join(HERE, "runs")
DEV = os.path.join(HERE, "dev")
SEEDS = [0, 1, 2]
DEV_SEED = 100
CFG = dict(batch_size=16, epochs=5, eval_every=1, curve_points=8)
BUDGET = {"cls": 200, "comp": 500}            # stored samples for rehearsal methods (~17% / ~16% of the stream)
MEM_PER_TASK = {"cls": 10, "comp": 10}        # GEM / A-GEM: same total budget (20*10, 50*10)


def make_stream(name: str, seed: int):
    if name == "cls":
        return streams.gaussian_class_incremental(n_tasks=20, seed=seed), []
    s, held = streams.split_heldout(streams.compositional_nonlinear(n_tasks=50, seed=seed))
    return s, held


def learner_specs(stream_name: str, hp: dict) -> dict:
    """name -> (registry key or 'analytic', kwargs, setting)."""
    M, m = BUDGET[stream_name], MEM_PER_TASK[stream_name]
    lr = hp.get("lr", 1e-3)
    base = dict(hidden=(128, 128), activation="relu", optimizer="adam", lr=lr)
    S = {
        "finetune-adam": ("finetune", dict(base), BOUNDARIES),
        "finetune-sgd": ("finetune", dict(base, optimizer="sgd", lr=hp.get("sgd_lr", 0.05)), BOUNDARIES),
        "frozen-random": ("frozen", dict(base), BOUNDARIES),
        "frozen-after-t0": ("frozen_t0", dict(base), BOUNDARIES),
        "frozen-knn": ("frozen_knn", dict(base, encoder="random", k=5, budget=0), BOUNDARIES),
        "joint": ("joint", dict(base, joint_epochs=CFG["epochs"], joint_batch=CFG["batch_size"]), BOUNDARIES),
        "replay": ("replay", dict(base, budget=M), BOUNDARIES),
        "mir": ("mir", dict(base, budget=M), BOUNDARIES),
        "derpp": ("derpp", dict(base, budget=M, alpha=0.5, beta=0.5), BOUNDARIES),
        "ewc": ("ewc", dict(base, lam=hp.get("ewc_lam", 100.0)), BOUNDARIES),
        "si": ("si", dict(base, c=hp.get("si_c", 0.1)), BOUNDARIES),
        "agem": ("agem", dict(base, mem_per_task=m), BOUNDARIES),
        "gem": ("gem", dict(base, mem_per_task=m), BOUNDARIES),
        "ogd-grad": ("ogd_grad", dict(base, ogd_samples=20), BOUNDARIES),
        "ogd-disp": ("ogd_disp", dict(base, ogd_samples=20), BOUNDARIES),
        "gpm-grad": ("gpm_grad", dict(base, threshold=0.97), BOUNDARIES),
        "gpm-disp": ("gpm_disp", dict(base, threshold=0.97), BOUNDARIES),
        "gpm-both": ("gpm_both", dict(base, threshold=0.97), BOUNDARIES),
        "ogd-both": ("ogd_both", dict(base, ogd_samples=20), BOUNDARIES),
        "experts": ("experts", dict(base), BOUNDARIES),
        "cbp": ("cbp", dict(base, replacement_rate=1e-4, maturity_threshold=100), BOUNDARIES),
        "redo": ("redo", dict(base, tau=0.1, period=100), BOUNDARIES),
        "snp-boundary": ("snp", dict(base, mode="boundary", shrink=0.4, perturb=0.1), BOUNDARIES),
        # control: shrink 1 / perturb 0 = fine-tuning whose Adam state is reset at every boundary
        "finetune-adam+opt-reset": ("snp", dict(base, mode="boundary", shrink=1.0, perturb=0.0), BOUNDARIES),
        "analytic-rf1024": ("analytic", dict(kind="relu", width=1024, lam=1.0), BOUNDARIES),
        # PNN cost grows quadratically with the number of columns (laterals): (32,32) columns on the 50-task stream
        "pnn[ORACLE]": ("pnn", dict(base, col_hidden=(64, 64) if stream_name == "cls" else (32, 32)), ORACLE),
    }
    if stream_name == "cls":
        S["clear-sup"] = ("clear_sup", dict(base, budget=M), BOUNDARIES)
        # shared-lr protocol hurts the regularisers on cls: also report them at lr 1e-3 with the strengths that were
        # best at lr 1e-3 in the first dev sweep on seed 100 (EWC lam=100: 0.329, SI c=1: 0.342 acc_final)
        S["ewc[lr=1e-3]"] = ("ewc", dict(base, lr=1e-3, lam=100.0), BOUNDARIES)
        S["si[lr=1e-3]"] = ("si", dict(base, lr=1e-3, c=1.0), BOUNDARIES)
    return S


def build(key: str, kw: dict, stream, seed: int):
    if key == "analytic":
        from clr.analytic import AnalyticLearner, FeatureMap
        fm = FeatureMap(kw["kind"], stream.in_dim, kw["width"], seed=seed)
        return AnalyticLearner(fm, stream.out_dim, lam=kw["lam"], classification=stream.kind == "classification")
    from clr.neural import make
    return make(key, stream, seed=seed, **kw)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
        return None
    return o


def run_job(job: tuple) -> str:
    stream_name, lname, seed, hp, outdir = job
    out = os.path.join(outdir, stream_name, f"{lname}__s{seed}.json")
    if os.path.exists(out):
        return f"skip {out}"
    try:
        import torch
        torch.set_num_threads(1)
        stream, held = make_stream(stream_name, seed)
        key, kw, setting = learner_specs(stream_name, hp)[lname]
        L = build(key, kw, stream, seed)
        t0 = time.time()
        r = run_stream(L, stream, setting, RunConfig(seed=seed, **CFG))
        rec = {"stream_name": stream_name, "learner_label": lname, "seed": seed, "key": key, "kwargs": kw,
               "hp": hp, "result": r.to_json(), "wall_total_s": time.time() - t0}
        if held:
            tid = None
            rec["heldout_scores"] = [float(t.score(L.predict(t.x_test, task_id=tid))) for t in held]
        probe = np.concatenate([t.x_test[:20] for t in stream.tasks])
        if hasattr(L, "diagnostics"):
            rec["diagnostics_end"] = L.diagnostics(probe)
        if hasattr(L, "protected_log"):
            rec["protected_log"] = L.protected_log
            rec["saturation_log"] = L.saturation_log
        if hasattr(L, "route"):
            accs = []
            n_exp = len(L.net)
            for i, t in enumerate(stream.tasks[:n_exp]):
                accs.append(float((L.route(t.x_test) == i).mean()))
            rec["routing_acc"] = accs
        for attr in ("n_projections", "n_replaced", "n_recycled"):
            if hasattr(L, attr):
                rec[attr] = getattr(L, attr)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".tmp", "w") as f:
            json.dump(_jsonable(rec), f)
        os.replace(out + ".tmp", out)
        return f"done {stream_name} {lname} s{seed} {time.time() - t0:.1f}s final={np.nanmean(r.R[-1]):.3f}"
    except Exception:
        return f"FAIL {stream_name} {lname} s{seed}\n{traceback.format_exc()}"


def load_result(path: str) -> tuple[dict, RunResult]:
    rec = json.load(open(path))
    d = dict(rec["result"])
    d["R"] = np.array(d["R"], dtype=float)
    return rec, RunResult(**d)


# ---------------------------------------------------------------------------------------------------------------------
def phase_dev(workers: int) -> None:
    """Small sweep on the dev seed only (never on the reported seeds)."""
    jobs = []
    for sname in ("cls", "comp"):
        for lr in (1e-3, 3e-3):
            jobs.append((sname, "finetune-adam", DEV_SEED, {"lr": lr}, os.path.join(DEV, f"lr{lr:g}")))
            jobs.append((sname, "joint", DEV_SEED, {"lr": lr}, os.path.join(DEV, f"lr{lr:g}")))
        for sgd_lr in (0.01, 0.05):
            jobs.append((sname, "finetune-sgd", DEV_SEED, {"sgd_lr": sgd_lr}, os.path.join(DEV, f"sgd{sgd_lr:g}")))
    _pool(jobs, workers)
    # stage 2: regulariser strengths at the Adam learning rate chosen in stage 1
    lrs = {s: choose_hp()[s]["lr"] for s in ("cls", "comp")}
    jobs = []
    for sname in ("cls", "comp"):
        for lam in (1.0, 10.0, 100.0, 1000.0, 10000.0):
            jobs.append((sname, "ewc", DEV_SEED, {"ewc_lam": lam, "lr": lrs[sname]}, os.path.join(DEV, f"ewc{lam:g}")))
        for c in (0.01, 0.1, 1.0, 10.0):
            jobs.append((sname, "si", DEV_SEED, {"si_c": c, "lr": lrs[sname]}, os.path.join(DEV, f"si{c:g}")))
    _pool(jobs, workers)


def choose_hp() -> dict:
    from clr.metrics import summarize
    hp = {}
    for sname in ("cls", "comp"):
        def best(prefix, label, vals, fmt):
            scores = {}
            for v in vals:
                p = os.path.join(DEV, f"{prefix}{fmt(v)}", sname, f"{label}__s{DEV_SEED}.json")
                if os.path.exists(p):
                    _, r = load_result(p)
                    scores[v] = summarize(r)["acc_final"] if label not in ("finetune-adam", "finetune-sgd") \
                        else summarize(r)["learning_acc"]
            return max(scores, key=scores.get) if scores else None, scores
        h = {}
        h["lr"], s1 = best("lr", "finetune-adam", (1e-3, 3e-3), lambda v: f"{v:g}")
        h["sgd_lr"], s2 = best("sgd", "finetune-sgd", (0.01, 0.05), lambda v: f"{v:g}")
        h["ewc_lam"], s3 = best("ewc", "ewc", (1.0, 10.0, 100.0, 1000.0, 10000.0), lambda v: f"{v:g}")
        h["si_c"], s4 = best("si", "si", (0.01, 0.1, 1.0, 10.0), lambda v: f"{v:g}")
        h["_dev_scores"] = {"finetune_adam_learning_acc_by_lr": s1, "finetune_sgd_learning_acc_by_lr": s2,
                            "ewc_acc_final_by_lam": s3, "si_acc_final_by_c": s4}
        hp[sname] = h
    with open(os.path.join(HERE, "hp_choice.json"), "w") as f:
        json.dump(_jsonable(hp), f, indent=1)
    return hp


def phase_main(workers: int, only: list[str] | None) -> None:
    hp_all = choose_hp()
    jobs = []
    for sname in ("cls", "comp"):
        hp = {k: v for k, v in hp_all[sname].items() if not k.startswith("_") and v is not None}
        for lname in learner_specs(sname, hp):
            if only and lname not in only:
                continue
            for s in SEEDS:
                jobs.append((sname, lname, s, hp, RUNS))
    # longest first for better packing
    slow = ("gem", "ogd", "pnn", "joint", "mir", "ewc", "experts")
    jobs.sort(key=lambda j: (0 if any(x in j[1] for x in slow) else 1, j[0] != "comp"))
    _pool(jobs, workers)


def _pool(jobs, workers):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for msg in pool.imap_unordered(run_job, jobs):
            print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
def fmt_ci(vals, digits=3, pct=False):
    from clr.metrics import mean_ci
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return "n/a"
    m, lo, hi = mean_ci(v)
    s = 100.0 if pct else 1.0
    return f"{m * s:.{digits}f} ± {(hi - m) * s:.{digits}f}"


def phase_report() -> None:
    from clr.metrics import summarize
    hp = json.load(open(os.path.join(HERE, "hp_choice.json")))
    agg = {}
    for sname in ("cls", "comp"):
        d = os.path.join(RUNS, sname)
        if not os.path.isdir(d):
            continue
        joint = {}
        for s in SEEDS:
            p = os.path.join(d, f"joint__s{s}.json")
            if os.path.exists(p):
                joint[s] = load_result(p)[1].R[-1]
        rows = {}
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".json"):
                continue
            rec, r = load_result(os.path.join(d, fn))
            s = rec["seed"]
            sm = summarize(r, joint=joint.get(s))
            T = r.R.shape[1]
            k = max(1, T // 5)
            dg = np.array([c[-1] for c in r.curves])
            sm["learning_first20"] = float(dg[:k].mean())
            sm["learning_last20"] = float(dg[-k:].mean())
            sm["heldout_mean"] = float(np.mean(rec["heldout_scores"])) if rec.get("heldout_scores") else None
            sm["routing_acc"] = float(np.mean(rec["routing_acc"])) if rec.get("routing_acc") else None
            sm["routing_acc_min"] = float(np.min(rec["routing_acc"])) if rec.get("routing_acc") else None
            de = rec.get("diagnostics_end") or {}
            sm["dormant_end"] = float(np.mean(de["dormant_frac"])) if de.get("dormant_frac") else None
            sm["erank_end"] = float(np.mean(de["eff_rank"])) if de.get("eff_rank") else None
            pl = rec.get("protected_log")
            if pl:
                later = [x for x in pl[1:]] or pl
                sm["prot_ratio_mean"] = float(np.mean([x["ratio_mean"] for x in later]))
                sm["prot_ratio_max"] = float(np.max([x["ratio_max"] for x in later]))
                sat = rec["saturation_log"][-1]
                sm["saturation_end"] = sat if isinstance(sat, list) else sat.get("frac_global")
            rows.setdefault(rec["learner_label"], []).append(sm)
        agg[sname] = rows
    lines = _report_lines(agg, hp)
    with open(os.path.join(HERE, "TABLES.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    sys.path.insert(0, HERE)
    import report_text as rt
    with open(os.path.join(HERE, "REPORT.md"), "w") as f:
        f.write(rt.HEAD + rt.PROTOCOL + "\n## 6. Results (generated tables)\n" + "\n".join(lines) + "\n"
                + getattr(rt, "RESULTS", "") + "\n")
    with open(os.path.join(HERE, "summary.json"), "w") as f:
        json.dump(_jsonable(agg), f)
    print("\n".join(lines))


def _report_lines(agg, hp) -> list[str]:
    L = []
    W = L.append
    order = ["joint", "analytic-rf1024", "frozen-knn", "replay", "mir", "derpp", "clear-sup", "gem", "agem", "ewc",
             "si", "ewc[lr=1e-3]", "si[lr=1e-3]", "ogd-grad", "ogd-disp", "ogd-both", "gpm-grad", "gpm-disp", "gpm-both", "experts", "cbp", "redo", "snp-boundary",
             "finetune-adam", "finetune-adam+opt-reset", "finetune-sgd", "frozen-after-t0", "frozen-random", "pnn[ORACLE]"]
    W("<!-- generated by run_sanity.py report -->")
    for sname, title, unit in (("cls", "gaussian_class_incremental(n_tasks=20) — accuracy, single head over 40 classes",
                                "acc"),
                               ("comp", "compositional_nonlinear(n_tasks=50) — R² (floored at -1), 20 held-out tasks",
                                "R²")):
        rows = agg.get(sname, {})
        if not rows:
            continue
        W(f"\n### {title}\n")
        W(f"mean ± 95% CI half-width over seeds {SEEDS} (t-interval, clr.metrics.mean_ci). Final = mean over all "
          f"{20 if sname == 'cls' else 50} tasks after the last task; min = worst task; forgetting = max-previous − final "
          "(mean / max over tasks 0..T-2); learn = just-trained score (plasticity); gap = Joint − final (mean).\n")
        hdr = "| learner | final | min task | learn (all) | learn first/last 20% | BWT | forget mean | forget max | gap to joint |"
        if sname == "comp":
            hdr += " held-out (unseen combos) |"
        hdr += " stored samples | persist. MB | params total/active | train GFLOP | wall s |"
        W(hdr)
        W("|" + "---|" * (hdr.count("|") - 1))
        for name in order + sorted(set(rows) - set(order)):
            if name not in rows:
                continue
            ss = rows[name]
            g = lambda k: [s.get(k) for s in ss]
            res = [s["resources_final"] for s in ss]
            line = (f"| {name} | {fmt_ci(g('acc_final'))} | {fmt_ci(g('acc_final_min'))} | {fmt_ci(g('learning_acc'))} | "
                    f"{fmt_ci(g('learning_first20'), 2)} / {fmt_ci(g('learning_last20'), 2)} | {fmt_ci(g('bwt'))} | "
                    f"{fmt_ci(g('forgetting_mean'))} | {fmt_ci(g('forgetting_max'))} | {fmt_ci(g('gap_to_joint_mean'))} |")
            if sname == "comp":
                line += f" {fmt_ci(g('heldout_mean'))} |"
            line += (f" {int(np.mean([x.get('stored_samples', 0) for x in res]))} | "
                     f"{np.mean([x.get('persistent_bytes', 0) for x in res]) / 1e6:.2f} | "
                     f"{int(np.mean([x.get('n_params_total', 0) for x in res]))}/"
                     f"{int(np.mean([x.get('n_params_active', 0) for x in res]))} | "
                     f"{np.mean([x.get('train_flops', 0) for x in res]) / 1e9:.2f} | {np.mean(g('wall_s')):.0f} |")
            W(line)
        # projection / plasticity diagnostics
        W(f"\n#### Diagnostics ({sname})\n")
        W("| learner | protected-subspace component of applied displacement, mean / max over steps after task 0 | "
          "saturation at end (per layer or global) | dormant frac (end, mean over layers) | eff. rank (end) | routing acc |")
        W("|---|---|---|---|---|---|")
        for name in order:
            if name not in rows:
                continue
            ss = rows[name]
            g = lambda k: [s.get(k) for s in ss]
            pr = (f"{fmt_ci(g('prot_ratio_mean'), 4)} / max {np.max([x for x in g('prot_ratio_max') if x is not None]):.2e}"
                  if ss[0].get("prot_ratio_mean") is not None else "—")
            sat = ss[0].get("saturation_end")
            sat = (", ".join(f"{x:.2f}" for x in sat) if isinstance(sat, list) else
                   (f"{sat:.3f}" if isinstance(sat, float) else "—"))
            ra = fmt_ci(g("routing_acc")) + f" (min task {np.mean(g('routing_acc_min')):.2f})" \
                if ss[0].get("routing_acc") is not None else "—"
            W(f"| {name} | {pr} | {sat} | {fmt_ci(g('dormant_end'))} | {fmt_ci(g('erank_end'), 1)} | {ra} |")
    W("\nHyper-parameters chosen on dev seed 100 (hp_choice.json): " + json.dumps(
        {k: {kk: vv for kk, vv in v.items() if not kk.startswith('_')} for k, v in hp.items()}))
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["dev", "main", "report", "hp"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.phase == "dev":
        phase_dev(a.workers)
    elif a.phase == "hp":
        print(json.dumps(choose_hp(), indent=1))
    elif a.phase == "main":
        phase_main(a.workers, a.only)
    else:
        phase_report()
