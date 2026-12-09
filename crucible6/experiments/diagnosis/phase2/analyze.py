#!/usr/bin/env python
"""WS-DIAG: compact tables from the diagnostic evaluations and training curves (DEVELOPMENT DATA ONLY).

    analyze.py pilot      # WS-EXP pilot checkpoints re-evaluated with instrumentation (diag evalpilot outputs)
    analyze.py runs       # diagnostic runs: training-stream per-type rates and frozen evaluations
    analyze.py all        # both -> results/summary.json

Statistics: per-world values (mean over episodes and agents alive at t = 0), seeds kept apart; hierarchical
bootstrap (worlds resampled with one draw shared by the arms compared, seeds resampled per arm), 2,000 replicates,
percentile 95% intervals. Development data: no confirmatory reading.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag as D  # noqa: E402

ROOT = D.ROOT
RESULTS = HERE / "results"


def load_evals(d: Path) -> list:
    return sorted((json.loads(p.read_text()) for p in d.glob("eval-*.json")), key=lambda r: r["transitions"])


def world_vec(row, set_name, metric, mtype=None, mtypes=None):
    s = row["sets"][set_name]
    v = np.asarray(s["per_world"][metric], np.float64)
    if mtype is not None:
        v = np.where(np.asarray(mtypes) == mtype, v, np.nan)
    return v


def hboot(mats_a: list, mats_b: list | None = None, n: int = 2000, seed: int = 0) -> dict:
    """mats: list over seeds of per-world vectors [W] (NaN = world excluded). Mean of a (minus mean of b)."""
    rng = np.random.default_rng(seed)
    A = np.stack(mats_a)
    B = np.stack(mats_b) if mats_b is not None else None
    W = A.shape[1]
    keep = ~np.all(np.isnan(A), 0) if B is None else (~np.all(np.isnan(A), 0) & ~np.all(np.isnan(B), 0))
    idx_w = np.flatnonzero(keep)

    def stat(wi, sa, sb):
        a = np.nanmean(A[np.ix_(sa, wi)])
        return a if B is None else a - np.nanmean(B[np.ix_(sb, wi)])
    point = stat(idx_w, np.arange(A.shape[0]), np.arange(B.shape[0]) if B is not None else None)
    reps = []
    for _ in range(n):
        wi = rng.choice(idx_w, len(idx_w))
        sa = rng.integers(0, A.shape[0], A.shape[0])
        sb = rng.integers(0, B.shape[0], B.shape[0]) if B is not None else None
        reps.append(stat(wi, sa, sb))
    return {"mean": float(point), "ci95": [float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))],
            "n_worlds": int(len(idx_w)), "n_seeds": [int(A.shape[0])] + ([int(B.shape[0])] if B is not None else [])}


def mtypes_of(set_name):
    _, ws, recs = D.any_pool(set_name)
    return [r["mtype"] for r in recs]


def headline(row, set_name):
    s = row["sets"][set_name]
    o = s["overall"]
    keys = ("return", "caused", "ep_len", "survived", "entropy", "kl_ref", "fail_rate", "rep_fail_rate",
            "spent_per_tick", "react_tries", "react_empty", "react_ok", "rew_pos_events", "rew_neg_events",
            "grasp_ok", "heat_ok", "release_ok") + tuple(f"frac_{g}" for g in D.GROUPS)
    out = {k: o.get(k) for k in keys}
    out["by_mtype"] = {t: {k: s["by_mtype"][t].get(k) for k in ("return", "caused", "rew_pos_events",
                                                                "rew_neg_events", "react_tries", "ep_len")}
                       for t in D.MTYPES}
    return out


def cmd_pilot() -> dict:
    out = {"label": "WS-EXP pilot checkpoints (read-only), re-evaluated by diag.evaluate; development",
           "arms": {}, "comparisons": {}}
    rows = {}
    for d in sorted((ROOT / "evals" / "pilot").glob("*-s*")):
        arm, s = d.name.rsplit("-s", 1)
        rows.setdefault(arm, {})[int(s)] = load_evals(d)
    mt = {nm: mtypes_of(nm) for nm in ("exp:heldout", "exp:train")}
    for arm, seeds in rows.items():
        out["arms"][arm] = {}
        for s, rs in seeds.items():
            out["arms"][arm][s] = [{"transitions": r["transitions"],
                                    **{nm: headline(r, nm) for nm in r["sets"]}} for r in rs]
    # train-pool vs heldout return and caused at each common checkpoint (memorisation gap), PPO vs random
    if "ppo" in rows and "random" in rows:
        rnd = [rows["random"][s][-1] for s in sorted(rows["random"])]
        ppo_seeds = sorted(rows["ppo"])
        for k in range(len(rows["ppo"][ppo_seeds[0]])):
            rs = [rows["ppo"][s][k] for s in ppo_seeds if k < len(rows["ppo"][s])]
            n = int(np.median([r["transitions"] for r in rs]))
            comp = {}
            for nm in ("exp:train", "exp:heldout"):
                if nm not in rs[0]["sets"]:
                    continue
                for met in ("return", "caused"):
                    comp[f"{nm}|{met}|vs_random"] = hboot([world_vec(r, nm, met) for r in rs],
                                                         [world_vec(r, nm, met) for r in rnd])
                    for t in D.MTYPES:
                        comp[f"{nm}|{met}|{t}|vs_random"] = hboot(
                            [world_vec(r, nm, met, t, mt[nm]) for r in rs],
                            [world_vec(r, nm, met, t, mt[nm]) for r in rnd])
            out["comparisons"][str(n)] = comp
    return out


def curve_summary(run: str, buckets=(0, 1e5, 3e5, 1e6, 3e6, 1e7, 3e7)) -> dict:
    rows = [json.loads(line) for line in open(ROOT / "runs" / run / "curve.jsonl")]
    out = []
    edges = [b for b in buckets if b < rows[-1]["transitions"]] + [rows[-1]["transitions"] + 1]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [r for r in rows if lo < r["transitions"] <= hi]
        if not sel:
            continue
        b = {"from": lo, "to": min(hi, rows[-1]["transitions"]), "chunks": len(sel)}
        for k in ("entropy", "approx_kl", "clip_frac", "explained_var", "reward_mean", "ep_len", "ep_return",
                  "ep_chem_net", "v_loss"):
            vals = [r["train"].get(k) for r in sel if r["train"].get(k) is not None]
            b[k] = float(np.mean(vals)) if vals else None
        per = {}
        for t in D.MTYPES:
            n = sum(r["by_mtype"][t]["transitions"] for r in sel)
            if n == 0:
                continue
            ah = np.sum([r["by_mtype"][t]["act_hist"] for r in sel], 0)
            per[t] = {"transitions": n,
                      "rew_pos_per_1e5": 1e5 * sum(r["by_mtype"][t]["rew_pos"] for r in sel) / n,
                      "rew_neg_per_1e5": 1e5 * sum(r["by_mtype"][t]["rew_neg"] for r in sel) / n,
                      "credit_per_1e5": 1e5 * sum(r["by_mtype"][t]["cred_sum"] for r in sel) / n,
                      "caused_ticks_per_1e5": 1e5 * sum(r["by_mtype"][t]["caused_ticks"] for r in sel) / n,
                      "frac_REACT": float(ah[16] / max(ah.sum(), 1)), "frac_WAIT": float(ah[0] / max(ah.sum(), 1)),
                      "frac_HEAT": float(ah[17] / max(ah.sum(), 1)),
                      "frac_GRASP": float(ah[4:10].sum() / max(ah.sum(), 1))}
        b["by_mtype"] = per
        out.append(b)
    return {"run": run, "buckets": out, "last_transitions": rows[-1]["transitions"],
            "wall_s": rows[-1]["wall_s"], "cpu_s": rows[-1]["cpu_s"]}


def cmd_runs() -> dict:
    out = {"label": "diagnostic PPO runs (WS-DIAG); development", "runs": {}}
    for d in sorted((ROOT / "runs").glob("*")):
        st = json.loads((d / "state.json").read_text())
        r = {"pool": st["pool"], "seed": st["seed"], "hp": {k: st["hp"][k] for k in ("ent_coef", "lr", "anneal_lr",
                                                                                  "gamma", "gae_lambda", "hidden")},
             "status": st["status"], "curve": curve_summary(d.name) if (d / "curve.jsonl").exists() else None}
        ed = ROOT / "evals" / "runs" / d.name
        if ed.exists():
            r["evals"] = [{"transitions": e["transitions"], **{nm: headline(e, nm) for nm in e["sets"]}}
                          for e in load_evals(ed)]
        out["runs"][d.name] = r
    return out


def cmd_fixes() -> dict:
    """Each diagnostic run: final checkpoint minus its own initial weights (paired worlds, one seed), and minus the
    pilot's random arm (3 seeds, same worlds), on the sets the run was evaluated on; intake-world metrics separately."""
    out = {"label": "diagnostic runs, final vs initial / random; development; one learner seed per run", "runs": {}}
    rnd = {}
    for d in ("pilot", "pilot-d3"):
        for p in sorted((ROOT / "evals" / d).glob("random-s*")):
            ev = load_evals(p)
            if ev:
                for nm in ev[0]["sets"]:
                    rnd.setdefault(nm, {})[p.name] = ev[0]
    for rd in sorted((ROOT / "evals" / "runs").glob("*")):
        ev = load_evals(rd)
        if len(ev) < 2:
            continue
        r0, r1 = ev[0], ev[-1]
        row = {"final_transitions": r1["transitions"], "sets": {}}
        for nm in r1["sets"]:
            mt = mtypes_of(nm)
            res = {}
            for met, t in (("return", None), ("caused", None), ("return", "intake"), ("caused", "intake"),
                           ("caused", "thermal"), ("caused", "ignition")):
                if t is not None and t not in mt:
                    continue
                key = met if t is None else f"{met}|{t}"
                a = world_vec(r1, nm, met, t, mt)
                b = world_vec(r0, nm, met, t, mt)
                res[key] = {"final": float(np.nanmean(a)), "initial": float(np.nanmean(b)),
                            "final_minus_initial": hboot([a], [b])}
                if nm in rnd:
                    rr = [world_vec(x, nm, met, t, mt) for x in rnd[nm].values()]
                    res[key]["random"] = float(np.nanmean(np.stack(rr)))
                    res[key]["final_minus_random"] = hboot([a], rr)
            row["sets"][nm] = res
        out["runs"][rd.name] = row
    return out


def _compact(ev_sets: dict) -> dict:
    return {nm: {"overall": v["overall"], "by_mtype": v["by_mtype"], "n_worlds": v.get("n_worlds"),
                 "episodes": v.get("episodes")} for nm, v in ev_sets.items()}


def cmd_refs() -> dict:
    """Compact copies of the feasibility references, the BC check, the delays probe and the variant evaluations."""
    out = {"label": "feasibility references and diagnostics (development); per-world data stay in "
                    "/workspace/crucible6-runs/diag"}
    a = ROOT / "bc" / "attain.json"
    if a.exists():
        out["attain_type_blind_experimenter"] = json.loads(a.read_text())
    r = ROOT / "evals" / "reflex.json"
    if r.exists():
        d = json.loads(r.read_text())
        out["reflex"] = {"label": d["label"], "sets": _compact(d["sets"])}
    b = ROOT / "bc" / "runs" / "bc-mix-s0"
    if b.exists():
        out["bc_clone"] = {"train": json.loads((b / "train.json").read_text()),
                           "eval": {f.name: _compact(json.loads(f.read_text())["sets"]) for f in sorted(
                               b.glob("eval*.json"))}}
    dl = ROOT / "evals" / "delays.json"
    if dl.exists():
        out["delays_and_in_context_probe"] = json.loads(dl.read_text())
    var = ROOT / "evals" / "pilot-var"
    if var.exists():
        out["layout_variants"] = {p.name: [{"transitions": e["transitions"], "sets": {
            nm: {"return": v["overall"]["return"], "caused": v["overall"]["caused"],
                 "by_mtype_return": {t: v["by_mtype"][t]["return"] for t in MTYPES_}}
            for nm, v in e["sets"].items()}} for e in load_evals(p)] for p in sorted(var.glob("*"))}
    return out


MTYPES_ = ("intake", "thermal", "ignition", "mixing", "catalysis")


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = {}
    if what in ("pilot", "all"):
        res["pilot"] = cmd_pilot()
    if what in ("runs", "all"):
        res["runs"] = cmd_runs()
    if what in ("fixes", "all"):
        res["fixes"] = cmd_fixes()
    if what in ("refs", "all"):
        res["refs"] = cmd_refs()
    RESULTS.mkdir(exist_ok=True)
    D.atomic_json(RESULTS / f"summary-{what}.json", res)
    print(json.dumps(res, default=D._jd)[:2000])


if __name__ == "__main__":
    main()
