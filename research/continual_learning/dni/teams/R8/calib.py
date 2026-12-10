"""R8 calibration driver (reviews/R8/PLAN.md §6.4): dev-seed cells of E-B13 / E-B14 / E-B15 through the evalx
evaluator (clr.evalx.runner.run_cell), UNREGISTERED (calibration only; nothing here is a pre-registered run).

    cd research/continual_learning
    PYTHONPATH=src:. taskset -c 100 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        /workspace/venvs/clr/bin/python dni/teams/R8/calib.py run <cell> --seed 0
    PYTHONPATH=src:. /workspace/venvs/clr/bin/python dni/teams/R8/calib.py list | summarize

Outputs: dni/teams/R8/runs/calib/<cell>__s<seed>/ (the evalx cell files: R.npz, metrics.json, resources.json, ...).
Each finished cell is appended to dni/lab/LOG.jsonl (team R8, hypothesis R8-CALIB) with a dni scorecard.
Dev seeds only: the episode factories are called with seed < 2^31, so the official test sets are never loaded.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "runs", "calib")
MiB = 1 << 20

CNN_S = dict(x_shape=[3, 32, 32], arch="cnn", widths=[40, 80, 160], norm="gn", optimizer="sgd", lr=0.03,
             momentum=0.9)
CNN_L = dict(CNN_S, widths=[96, 192, 384])                       # realistic: ~0.9M params
MLP_S = dict(x_shape=[784], arch="mlp", hidden=[100, 100], optimizer="sgd", lr=0.01, momentum=0.9)
MLP_L = dict(MLP_S, hidden=[1000, 1000])                         # realistic: ~1.8M params

EV13 = dict(eval_batch=128, single_per_cap=4, curve_points=4, fresh_reference=True, persistence=["mid", "final"])
EV14 = dict(eval_batch=512, single_per_cap=1, curve_points=2, fresh_reference=True, persistence=["mid", "final"],
            eval_every_segments=50)
EV15 = dict(eval_batch=512, single_per_cap=4, curve_points=4, fresh_reference=True, persistence=["mid", "final"])


def ep(family: str, config: dict | None = None) -> dict:
    return {"factory": "clr.bench:make", "kwargs": {"family": family, "config": dict(config or {})}}


def ln(key: str, base: dict, **kw) -> dict:
    return {"factory": "clr.vision:build", "kwargs": {"key": key, **base, **kw}}


# cell name -> (episode, learner, eval config); buffer sizes from clr.baselines.sizing.size_vision_for_budget
CELLS: dict = {}


def _add(name, episode, learner, ev, budget=None, note=""):
    e = dict(ev)
    if budget:
        e["budget_bytes"] = int(budget)
    CELLS[name] = {"episode": episode, "learner": learner, "eval": e, "note": note}


def define(sizes: dict) -> None:
    b13 = ep("E-B13")
    _add("b13_finetune", b13, ln("finetune", CNN_S), EV13, note="lower reference")
    _add("b13_joint", b13, ln("joint", CNN_S, joint_epochs=sizes.get("joint_epochs", 10), retrain_every=20,
                              joint_batch=32), dict(EV13, timeout_s=7200),
         note="offline reference: all 45k, retrained once at the end (one end_task call ~20 min: timeout 2 h)")
    for mib in (2, 4, 16):
        m = sizes.get(("replay", mib))
        if m:
            _add(f"b13_er_{mib}m", b13, ln("replay", CNN_S, budget=m), EV13, mib * MiB)
        m = sizes.get(("derpp", mib))
        if m:
            _add(f"b13_derpp_{mib}m", b13, ln("derpp", CNN_S, budget=m), EV13, mib * MiB)
        m = sizes.get(("gdumb", mib))
        if m:
            _add(f"b13_gdumb_{mib}m", b13, ln("gdumb", CNN_S, budget=m, epochs=10, train_batch=32), EV13, mib * MiB)
    for mib in (2, 4, 16):
        m = sizes.get(("replay", mib))
        if m:
            _add(f"b13_er_{mib}m_rb50", b13, ln("replay", CNN_S, budget=m, replay_batch=50), EV13, mib * MiB,
                 note="replay batch 50 per incoming batch of 10 (budget sensitivity probe)")
    # coordinator request (F-K-3): the no-feature-learning killer baseline, fixed random features declared at t = 0
    # + exact cumulative ridge head (RanPAC-style head on random conv features instead of CLIP features)
    rc = {"factory": "clr.vision:build", "kwargs": {"key": "randconv_ridge", "x_shape": [3, 32, 32],
                                                    "n_families": 8, "c": 16, "pool": 2, "lam": "auto"}}
    _add("b13_randconv_ridge", b13, rc, EV13, note="8 random conv families x 256 = 2,048-d fixed at t=0, auto lam")
    _add("b13_randconv_ridge_n1000", b13, {"factory": rc["factory"], "kwargs": {**rc["kwargs"], "lam_per_sample": 1e-3}},
         EV13, note="as above with the critic's lam = n / 1000 rule")
    _add("b13_randconv_mono", b13, {"factory": rc["factory"], "kwargs": {**rc["kwargs"], "n_families": 1, "c": 45}},
         EV13, note="one random conv family c=45 (720-d), auto lam")
    _add("b13_lwf", b13, ln("lwf", CNN_S), EV13)
    _add("b13_ewc", b13, ln("ewc", CNN_S, lam=100.0, fisher_samples=200), EV13,
         note="DIVERGED at the 20th boundary (NaN logits), ~fine-tune before: lr x lam x F too large")
    _add("b13_ewc_l1", b13, ln("ewc", CNN_S, lam=1.0, fisher_samples=200), EV13, note="EWC lam 1")
    _add("b13_prog", b13, ln("prog", CNN_S, col_widths=[16, 32, 64]), EV13, note="expandable: per-column heads")
    m = sizes.get(("prog", 16))
    if m:
        _add("b13_prog_er_16m", b13, ln("prog", CNN_S, col_widths=[16, 32, 64], replay_budget=m), EV13,
             note="expandable + replay; bytes grow with columns (budget not enforced: Pareto)")
    m = sizes.get(("widen_replay", 16))
    if m:
        _add("b13_widen_er_16m", b13, ln("widen_replay", dict(CNN_S, widths=[16, 32, 64]), budget=m,
                                         widen_add=[8, 16, 32]), EV13,
             note="expandable: widened at every boundary to (168, 336, 672) at task 20 (~2.3M params)")
    m = sizes.get(("replay_L", 10))
    if m:
        _add("b13_er_L_10pct", b13, ln("replay", CNN_L, budget=m), EV13, note="realistic: 0.9M CNN, buffer 10%")
    _add("b13_finetune_L", b13, ln("finetune", CNN_L), EV13, note="realistic CNN lower reference")

    b14 = ep("E-B14")
    _add("b14_finetune", b14, ln("finetune", MLP_S), EV14, note="plasticity reference (fresh pass on)")
    for mib in (1, 2, 8):
        m = sizes.get(("replay14", mib))
        if m:
            _add(f"b14_er_{mib}m", b14, ln("replay", MLP_S, budget=m), EV14, mib * MiB)
    _add("b14_finetune_m0", b14, ln("finetune", dict(MLP_S, momentum=0.0)), EV14,
         note="sensitivity: plain SGD (no momentum), lr 0.01")
    _add("b14_l2init", b14, ln("l2init", MLP_S, l2init_lam=1e-3), EV14, note="plasticity: L2-init")
    _add("b14_snp", b14, ln("snp", MLP_S, mode="step", sigma=1e-3, weight_decay=1e-4), EV14,
         note="plasticity: shrink&perturb (step variant)")
    _add("b14_cbp", b14, ln("cbp", MLP_S, replacement_rate=1e-4, maturity_threshold=100), EV14)
    m = sizes.get(("replay_cbp14", 2))
    if m:
        _add("b14_er_cbp_2m", b14, ln("replay_cbp", MLP_S, budget=m, replacement_rate=1e-4), EV14, 2 * MiB)
    _add("b14_randfeat_ridge", b14, {"factory": "clr.vision:build",
                                     "kwargs": {"key": "ranpac", "width": 2048, "lam": "auto"}}, EV14,
         note="no feature learning: fixed random ReLU features (2,048) of the L2-normalised pixels + exact ridge")
    _add("b14_randfeat_ridge_w1000", b14, {"factory": "clr.vision:build",
                                           "kwargs": {"key": "ranpac", "width": 1000, "lam": "auto",
                                                      "lam_per_sample": 1e-3}}, EV14,
         note="no feature learning: fixed random ReLU features (1,000) + exact ridge, lam = n/1000 (no per-boundary "
              "eigendecomposition: the auto-lam 2,048 version needs ~2 h at 1,000 boundaries)")
    _add("b14_finetune_L", b14, ln("finetune", MLP_L), EV14, note="realistic MLP 784-1000-1000-10")

    b15 = ep("E-B15")
    _add("b15_ranpac", b15, {"factory": "clr.vision:build", "kwargs": {"key": "ranpac", "width": 2048,
                                                                       "lam": "auto"}}, EV15)
    _add("b15_ncm", b15, {"factory": "clr.vision:build", "kwargs": {"key": "ncm"}}, EV15)
    _add("b15_finetune", b15, {"factory": "clr.evalx.learners:build",
                               "kwargs": {"key": "finetune", "hidden": [], "optimizer": "sgd", "lr": 0.003,
                                          "momentum": 0.9}}, EV15, note="linear head fine-tuned on CLIP features")
    _add("b15_knn_all", b15, {"factory": "clr.evalx.learners:build",
                              "kwargs": {"key": "frozen_knn", "encoder": "identity", "k": 10, "hidden": [],
                                         "budget": 0}}, EV15, note="retrieval comparator storing every sample")
    _add("b15_knn_4m", b15, {"factory": "clr.evalx.learners:build",
                             "kwargs": {"key": "frozen_knn", "encoder": "identity", "k": 10, "hidden": [],
                                        "budget": sizes.get("knn15_4m", 1900)}}, EV15, 4 * MiB)


SIZES_PATH = os.path.join(HERE, "runs", "calib_sizes.json")


def load_sizes() -> dict:
    if not os.path.exists(SIZES_PATH):
        return {}
    raw = json.load(open(SIZES_PATH))
    out = {}
    for k, v in raw.items():
        if "|" in k:
            a, b = k.split("|")
            out[(a, int(b))] = v
        else:
            out[k] = v
    return out


def compute_sizes() -> dict:
    from clr.baselines.sizing import size_vision_for_budget
    ps13 = {"in_dim": 3072, "out_dim": 100, "kind": "classification"}
    ps14 = {"in_dim": 784, "out_dim": 10, "kind": "classification"}
    out = {}
    for key in ("replay", "derpp", "gdumb"):
        for mib in (2, 4, 16):
            out[f"{key}|{mib}"] = size_vision_for_budget(ps13, key, mib * MiB, CNN_S)["budget"]
    out["prog|16"] = size_vision_for_budget(ps13, "prog", 16 * MiB, dict(CNN_S, col_widths=[16, 32, 64]))[
        "replay_budget"]
    out["widen_replay|16"] = size_vision_for_budget(ps13, "widen_replay", 16 * MiB,
                                                    dict(CNN_S, widths=[16, 32, 64]))["budget"]
    out["replay_L|10"] = 4500                      # 10% of the 45k stream (realistic condition; bytes measured)
    for mib in (1, 2, 8):
        out[f"replay14|{mib}"] = size_vision_for_budget(ps14, "replay", mib * MiB, MLP_S)["budget"]
    out["replay_cbp14|2"] = size_vision_for_budget(ps14, "replay_cbp", 2 * MiB, MLP_S)["budget"]
    os.makedirs(os.path.dirname(SIZES_PATH), exist_ok=True)
    json.dump(out, open(SIZES_PATH, "w"), indent=1)
    return out


def run(cell: str, seed: int) -> str:
    from clr.evalx.runner import run_cell
    assert 0 <= seed < 2 ** 20, "calibration uses dev seeds only"
    define(load_sizes())
    c = CELLS[cell]
    label = f"{cell}__s{seed}"
    d = os.path.join(OUT, label)
    if os.path.exists(os.path.join(d, "DONE.json")):
        return "skipped"
    m = {"exp_id": "R8-CALIB", "version": "dev", "seeds": {"dev": [seed]}}
    cc = {"config": cell, "episode": c["episode"], "learner": dict(c["learner"], seed_from_cell=True),
          "eval": c["eval"], "seed_kind": "dev", "seed": seed, "label": label}
    t0 = time.time()
    run_cell(m, cc, d, "unregistered-R8-calibration")
    wall = time.time() - t0
    _record(cell, seed, d, wall, c)
    return "done"


def cell_summary(d: str) -> dict:
    R = np.load(os.path.join(d, "R.npz"))
    from clr.evalx.metrics import compute
    from clr.evalx.runner import load_record
    met = compute(load_record(d))                         # current metrics code (evalx v1.5 segment-end fields)
    res = json.load(open(os.path.join(d, "resources.json")))
    done = json.load(open(os.path.join(d, "DONE.json")))
    chk = json.load(open(os.path.join(d, "checks.json")))
    A = R["R_sealed"]
    lr = R["learned_row"]
    fin = A[-1][lr >= 0]
    acq = np.array([A[lr[i], i] for i in range(A.shape[1]) if lr[i] >= 0])
    fresh = R["fresh_diag"] if R["fresh_diag"].size else None
    acc = res[-1].get("evalx_cell_accounting", {})
    out = {"final_acc_mean": float(np.nanmean(fin)), "acq_mean": float(np.nanmean(acq)),
           "forgetting_mean": met.get("C", {}).get("forgetting_mean"), "wall_s": done["wall_s"],
           "cpu_main_s": acc.get("cpu", {}).get("main", {}).get("total_stat_s"),
           "cpu_aux_s": (acc.get("cpu", {}).get("aux") or {}).get("total_stat_s"),
           "max_state_bytes": acc.get("bytes", {}).get("max_state_bytes"),
           "within_budget": acc.get("budget", {}).get("within_budget"),
           "n_params": res[-1].get("n_params_total"), "flags": done.get("flags"),
           "canary_detected": chk["canary"].get("detected"),
           "persist_bitwise": all(p.get("outputs", {}).get("bitwise_all") for p in chk["persistence"])}
    D = met.get("D", {})
    out["seg_end_thirds"] = [D.get(f"{n}_segment_end_acquisition") for n in ("early", "middle", "late")]
    out["seg_end_ratio_thirds"] = [D.get(f"{n}_segment_end_ratio_to_fresh") for n in ("early", "middle", "late")]
    if fresh is not None:
        T = len(fresh)
        thirds = np.array_split(np.arange(T), 3)
        out["fresh_mean"] = float(np.nanmean(fresh))
        out["acq_minus_fresh_thirds"] = [float(np.nanmean(acq[t] - fresh[t])) for t in thirds]
        out["acq_thirds"] = [float(np.nanmean(acq[t])) for t in thirds]
        out["fresh_thirds"] = [float(np.nanmean(fresh[t])) for t in thirds]
    return out


def task_il(d: str, family: str, seed: int, config: dict | None = None) -> float:
    """Task-incremental read-out of the final outputs: argmax restricted to each task's classes (diagnostic)."""
    from clr.bench import make
    epi = make(family, config or {}, seed)
    it = np.load(os.path.join(d, "items.npz"))
    fo, qs, qc, qi = it["final_out"], it["query_split"], it["query_cap"], it["query_item"]
    accs = []
    for i, c in enumerate(epi.capabilities):
        cls = np.array(c.private["classes"])
        m = (qs == 0) & (qc == i)
        y = c.splits["sealed"][1][qi[m]]
        pred = cls[fo[m][:, cls].argmax(1)]
        accs.append(float((pred == y).mean()))
    return float(np.mean(accs))


def _record(cell: str, seed: int, d: str, wall: float, c: dict) -> None:
    try:
        from dni.lab.record import record
        from dni.lab.scorecard import scorecard
        R = np.load(os.path.join(d, "R.npz"))
        fresh = R["fresh_diag"] if R["fresh_diag"].size else None
        s = cell_summary(d)
        card = scorecard(R["R_sealed"], R["learned_row"], fresh=fresh, state_bytes=s["max_state_bytes"],
                         total_params=s["n_params"])
        record(team="R8", hypothesis="R8-CALIB", name=f"{cell} s{seed}",
               config={"cell": cell, "episode": c["episode"], "learner": c["learner"], "eval": c["eval"]},
               card=card, decision="keep", reason=f"calibration cell; final {s['final_acc_mean']:.3f}, "
                                                    f"wall {wall:.0f}s", split="dev", seeds=[seed],
               cpu_s=s["cpu_main_s"], artifacts=[os.path.relpath(d, ROOT)])
    except Exception as e:  # noqa: BLE001 - the evalx files are the record of truth; LOG is a convenience
        print(f"[record failed] {e}", flush=True)


def report(path: str) -> None:
    """Markdown table of every finished cell (+ task-IL read-out for E-B13 / E-B15, CPU split train / query)."""
    define(load_sizes())
    lines = ["| cell | seed | final acc (sealed=val) | task-IL acc | acq (just learned) | forgetting mean | "
             "acq early/mid/late | segment-end acq early/mid/late | fresh early/mid/late | wall s | CPU main train / query / total s | CPU aux s | "
             "max state bytes | budget ok | params | restart bitwise | canary |",
             "|" + "---|" * 18]
    for name in sorted(os.listdir(OUT)) if os.path.exists(OUT) else []:
        d = os.path.join(OUT, name)
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "DONE.json")):
            continue
        cell, seed = name.rsplit("__s", 1)
        s = cell_summary(d)
        fam = CELLS.get(cell, {}).get("episode", {}).get("kwargs", {}).get("family", "")
        til = ""
        if fam in ("E-B13", "E-B15"):
            try:
                til = f"{task_il(d, fam, int(seed), CELLS[cell]['episode']['kwargs'].get('config')):.3f}"
            except Exception as e:  # noqa: BLE001
                til = f"err {type(e).__name__}"
        res = json.load(open(os.path.join(d, "resources.json")))
        cpu = res[-1].get("evalx_cell_accounting", {}).get("cpu", {}).get("main", {})
        aux = res[-1].get("evalx_cell_accounting", {}).get("cpu", {}).get("aux") or {}
        bc = {"train": cpu.get("train_s") or 0, "query": cpu.get("query_s") or 0}
        # sealed seeds query the official test split: E-B13/E-B15 100 instead of 40 images per class (+10 anchor:
        # 11,000 vs 5,000 queries per row, x2.2), E-B14 the same n_eval per task (x1.0)
        qf = 1.2 if fam in ("E-B13", "E-B15") else 0.0
        est = s["wall_s"] + qf * (bc["query"] + (aux.get("query_s") or 0))
        f3 = lambda v: "/".join(f"{x:.3f}" for x in v) if v else ""  # noqa: E731
        lines.append(
            f"| {cell} | {seed} | {s['final_acc_mean']:.3f} | {til} | {s['acq_mean']:.3f} | "
            f"{(s['forgetting_mean'] or 0):.3f} | {f3(s.get('acq_thirds'))} | "
            f"{f3([v for v in s.get('seg_end_thirds') or [] if v is not None])} | {f3(s.get('fresh_thirds'))} | "
            f"{s['wall_s']:.0f} | {est:.0f} | {bc.get('train', 0):.0f} / {bc.get('query', 0):.0f} / {(s['cpu_main_s'] or 0):.0f} | "
            f"{(s['cpu_aux_s'] or 0):.0f} | {s['max_state_bytes']} | {s['within_budget']} | {s['n_params']} | "
            f"{s['persist_bitwise']} | {s['canary_detected']} |")
    open(path, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def summarize() -> None:
    rows = []
    for name in sorted(os.listdir(OUT)) if os.path.exists(OUT) else []:
        d = os.path.join(OUT, name)
        if not os.path.exists(os.path.join(d, "DONE.json")):
            st = "FAILED" if os.path.exists(os.path.join(d, "FAILED.json")) else "running/missing"
            rows.append((name, st))
            continue
        rows.append((name, cell_summary(d)))
    for name, s in rows:
        if isinstance(s, str):
            print(f"{name:34s} {s}")
            continue
        extra = ""
        if "acq_minus_fresh_thirds" in s:
            extra = (f" acq3={[round(v, 3) for v in s['acq_thirds']]} fresh3={[round(v, 3) for v in s['fresh_thirds']]}")
        print(f"{name:34s} final={s['final_acc_mean']:.3f} acq={s['acq_mean']:.3f} forg={s['forgetting_mean']} "
              f"wall={s['wall_s']:.0f}s cpu_main={s['cpu_main_s']} bytes={s['max_state_bytes']} "
              f"ok_budget={s['within_budget']} params={s['n_params']} bitwise={s['persist_bitwise']} "
              f"canary={s['canary_detected']}{extra}")


def work(items: list, worker: str, stop_file: str = "STOP") -> None:
    """Run (cell, seed) items in order, skipping done ones and ones claimed by a live worker (O_EXCL claim files).
    Stop gracefully between cells: touch dni/teams/R8/runs/STOP."""
    os.makedirs(OUT, exist_ok=True)
    for it in items:
        if os.path.exists(os.path.join(HERE, "runs", stop_file)):
            print(json.dumps({"worker": worker, "exit": "STOP"}), flush=True)
            return
        cell, seed = it.split("@") if "@" in it else (it, "0")
        label = f"{cell}__s{int(seed)}"
        claim = os.path.join(OUT, label + ".claim")
        if os.path.exists(os.path.join(OUT, label, "DONE.json")):
            continue
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                pid = int(open(claim).read().strip() or -1)
                os.kill(pid, 0)
                continue                                  # a live worker owns it
            except (ValueError, ProcessLookupError, OSError):
                os.remove(claim)                          # stale claim of a dead worker
                fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        t0 = time.time()
        try:
            st = run(cell, int(seed))
        except Exception as e:  # noqa: BLE001 - recorded, the next item runs
            st = f"failed: {type(e).__name__}: {str(e)[:300]}"
        finally:
            os.remove(claim)
        print(json.dumps({"worker": worker, "cell": label, "status": st, "wall_s": round(time.time() - t0, 1),
                          "t": time.strftime("%H:%M:%S")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("cell")
    a.add_argument("--seed", type=int, default=0)
    w = sub.add_parser("work")
    w.add_argument("--worker", default="w")
    w.add_argument("--stop-file", default="STOP")
    w.add_argument("items", nargs="+", help="cell@seed ...")
    sub.add_parser("list")
    sub.add_parser("sizes")
    sub.add_parser("summarize")
    r = sub.add_parser("report")
    r.add_argument("--out", default=os.path.join(HERE, "runs", "calib_table.md"))
    args = ap.parse_args()
    if args.cmd == "run":
        print(run(args.cell, args.seed), flush=True)
    elif args.cmd == "work":
        work(args.items, args.worker, args.stop_file)
    elif args.cmd == "sizes":
        print(json.dumps(compute_sizes(), indent=1))
    elif args.cmd == "list":
        define(load_sizes())
        for k, v in CELLS.items():
            print(k, json.dumps(v["learner"]["kwargs"])[:150], v.get("note", ""))
    elif args.cmd == "report":
        report(args.out)
    else:
        summarize()
