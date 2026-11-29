"""cam_live.eval.arms — matched arms A-E of amendment 2026-11-29c section 7 (2026-11-29b section 5) in one command
(workstream LL).

    A    frozen pretrained backbone (competence arm A)
    B    existing globally gated CAM (competence arm Bp: backbone_prior with the current residual gate)
    C    locally calibrated residual CAM with persistent neural learning (competence arm C, LA's flag)
    D    C with controlled uncertainty-driven exploration (competence arm D)
    E    CAM initialised from acquired neural weights only (``agent.init_from(CKPT, "weights")``) on objectives it has
         not seen, against ``Ef``: the same configuration (``--e-base``, default C) fresh, the same objectives / seeds
    Xnl  (``--control``) the ``--control-base`` arm (default C) with persistent neural learning disabled but the same
         tools, context and written memory: isolates neural learning from written memory

Every arm runs ``eval.competence run --paired`` with the same plan, seeds, ports, inference budgets (k, decisions,
token budgets of the configuration) and PYTHONHASHSEED, one after another (the paired computers are rebuilt blank for
each arm). Afterwards the decision-0 inputs of all CAM arms of a seed must be identical (``competence.pair_check``,
prompt hashes; candidates may differ: they are what the arms' weights and rules make of the same input). A run
whose decision-0 inputs differ is reported unpaired.

    python -m cam_live.eval.arms run --arms A,B,C,D,E --plan SW:rle,MECH:7 --seeds 0-2 --root R \\
        --init-from CKPT [--control] [--cpu] [--decisions 12] [--plan-decisions 20] [-- <competence run options>]
    python -m cam_live.eval.arms table R [--out R/arms.json] [--markdown R/arms.md]

Measured per arm (amendment section 7; evaluation-only, from the run's own records):
* prediction quality of consequences: mean NLL of resolved predictions registered before the outcome, by class
  (goal-relevant / other consequences / tool success), Brier of binary predictions against a running-frequency
  baseline of the same metric; any per-candidate ``cq_*`` / ``hz_*`` / ``sens_*`` field of the chosen candidate (EU's
  consequence, horizon and sensitivity read-outs) is averaged as it is;
* influence of acquired intelligence on selection: total-variation distance between the selection distribution and
  the backbone prior (``share_tv``), share of decisions whose most probable candidate is not the prior's, LA's alpha /
  KL / experiment share; on generation: share of chosen candidates the backbone wrote (competence)
* verified objective achievement and value (the independent verifier), decisions, executable rate, repeats, follow-up
  rate (competence's measures); sample efficiency: achievement by position in the plan
* transfer through weights alone: E - Ef, paired by seed and objective.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: arm -> (competence arm, extra KEY=VALUE overrides)
ARM_SPECS: Dict[str, Tuple[str, Tuple[str, ...]]] = {"A": ("A", ()), "B": ("Bp", ()), "C": ("C", ()), "D": ("D", ())}
NOLEARN = ("agent.learning=false",)
#: EU (predict.consequence): registered consequence predictions + the prospective history-cut baseline, every arm
EU_SETS = ("consequence.enabled=true", "consequence.exec_source=true", "consequence.record_cut=3")
#: comparisons reported (treatment, reference): what each arm adds
CONTRASTS = (("B", "A"), ("C", "B"), ("D", "C"), ("E", "Ef"), ("Cnl", "C"), ("Bnl", "B"), ("Dnl", "D"))
OBJ_FIELDS = ("achieved", "verified_value", "decisions", "executable_rate", "identical_repeats", "repeated_failures",
              "follow_up_rate", "distinct_operations", "chosen_backbone_fraction", "seconds_per_decision")
TOOL_SUCCESS = "action.succeeded"
EXTRA_PREFIXES = ("cq_", "hz_", "sens_")


def _seeds(s: str) -> List[int]:
    out: List[int] = []
    for part in str(s).split(","):
        if "-" in part:
            x, y = part.split("-")
            out += list(range(int(x), int(y) + 1))
        elif part:
            out.append(int(part))
    return out


def jobs(arms: Sequence[str], *, e_base: str = "C", control: bool = False, control_base: str = "C",
         init_from: str = "") -> List[Dict[str, Any]]:
    """The runs of one seed, in order: name, competence arm, overrides, warm start."""
    out: List[Dict[str, Any]] = []
    names = list(arms)
    if control and f"{control_base}nl" not in names:
        names.append(f"{control_base}nl")
    for n in names:
        if n in ARM_SPECS:
            base, sets = ARM_SPECS[n]
            out.append({"name": n, "arm": base, "sets": list(sets)})
        elif n.endswith("nl") and n[:-2] in ARM_SPECS:
            base, sets = ARM_SPECS[n[:-2]]
            out.append({"name": n, "arm": base, "sets": list(sets) + list(NOLEARN)})
        elif n == "E":
            if not init_from:
                raise SystemExit("arm E needs --init-from (an experienced checkpoint or weights-only export)")
            base, sets = ARM_SPECS[e_base]
            out.append({"name": "E", "arm": base, "sets": list(sets), "init_from": os.path.abspath(init_from),
                        "e_base": e_base})
            if "Ef" not in names:
                out.append({"name": "Ef", "arm": base, "sets": list(sets), "fresh_of": "E", "e_base": e_base})
        elif n == "Ef":
            base, sets = ARM_SPECS[e_base]
            out.append({"name": "Ef", "arm": base, "sets": list(sets), "fresh_of": "E", "e_base": e_base})
        else:
            raise SystemExit(f"unknown arm {n!r} (A, B, C, D, E, Ef, <arm>nl)")
    return out


def result_path(root: str, name: str, seed: int) -> str:
    return os.path.join(root, f"{name}_s{seed}.json")


def run_job(job: Dict[str, Any], seed: int, a: argparse.Namespace, extra: Sequence[str]) -> Dict[str, Any]:
    """One arm of one seed: ``eval.competence run --paired`` in its own process (a fresh interpreter per arm)."""
    out = result_path(a.root, job["name"], seed)
    cmd = [sys.executable, "-m", "cam_live.eval.competence", "run", "--arm", job["arm"], "--arm-name", job["name"],
           "--seed", str(seed), "--plan", a.plan, "--decisions", str(a.decisions), "--plan-decisions",
           str(a.plan_decisions), "--root", a.root, "--out", out, "--paired", "--port-base", str(a.port_base),
           "--k", str(a.k)]
    for s in list(job["sets"]) + (list(EU_SETS) if getattr(a, "eu_consequence", False) else []) + \
            (["agent.proposer_policy_order=true"] if getattr(a, "policy_order", False) else []):
        cmd += ["--set", s]
    if job.get("init_from"):                       # "{seed}" in the path: each seed's own experienced checkpoint
        cmd += ["--init-from", job["init_from"].replace("{seed}", str(seed)), "--init-mode", "weights"]
    if a.cpu:
        cmd.append("--cpu")
    cmd += list(extra)
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(a.hash_seed)
    t0 = time.time()
    log = os.path.join(a.root, f"{job['name']}_s{seed}.log")
    with open(log, "w") as fh:
        p = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    return {"name": job["name"], "seed": seed, "returncode": p.returncode, "out": out, "log": log,
            "wall_s": round(time.time() - t0, 1), "cmd": cmd}


# ------------------------------------------------------------------------------------------------ measures
def _jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    try:
        with open(path) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def _decisions(obj_dir: str) -> List[Dict[str, Any]]:
    return [r["data"]["decision"] for r in _jsonl(os.path.join(obj_dir, "decisions.jsonl"))
            if isinstance(r.get("data"), dict) and isinstance(r["data"].get("decision"), dict)]


def _argmax(xs: Sequence[float]) -> int:
    return max(range(len(xs)), key=lambda i: xs[i]) if xs else -1


def influence(decisions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """How much the acquired intelligence moved the selection away from the backbone prior, per decision."""
    tv, changed, alpha, kl, exp, n = [], 0, [], [], 0, 0
    orders = [((d.get("diagnostics") or {}).get("generation") or {}).get("prompt_order") for d in decisions]
    orders = [o for o in orders if o]
    extras: Dict[str, List[float]] = collections.defaultdict(list)
    for d in decisions:
        sel = (d.get("diagnostics") or {}).get("selection") or {}
        p = [float(x) for x in d.get("probabilities") or []]
        prior = None
        if isinstance(sel.get("la"), dict):
            la = sel["la"]
            prior = la.get("pi0")
            if la.get("share_tv") is not None:
                tv.append(float(la["share_tv"]))
            for k, dst in (("alpha", alpha), ("kl", kl)):
                if isinstance(la.get(k), (int, float)):
                    dst.append(float(la[k]))
            exp += bool(la.get("experiment"))
        elif isinstance(sel.get("prior_residual"), dict):
            pr = sel["prior_residual"]
            prior = pr.get("prior_only_probabilities")
            if pr.get("share_tv") is not None:
                tv.append(float(pr["share_tv"]))
        if prior and p and len(prior) == len(p):
            n += 1
            changed += _argmax(p) != _argmax([float(x) for x in prior])
        ci = d.get("chosen_index")
        cands = d.get("candidates") or []
        if isinstance(ci, int) and 0 <= ci < len(cands):
            for k, v in ((cands[ci] or {}).get("extras") or {}).items():
                if k.startswith(EXTRA_PREFIXES) and isinstance(v, (int, float)) and math.isfinite(float(v)):
                    extras[k].append(float(v))
    m = lambda xs: (sum(xs) / len(xs)) if xs else None
    return {"decisions": len(decisions), "with_prior": n, "share_tv": m(tv),
            "argmax_changed": (changed / n) if n else None, "alpha": m(alpha), "kl": m(kl),
            "experiment_share": (exp / len(decisions)) if decisions else None,
            # generation: share of prompts whose tool list the trainable policy re-ordered (agent.proposer_policy_order)
            "prompt_policy_order": (sum(o == "policy" for o in orders) / len(orders)) if orders else None,
            "chosen_extras": {k: m(v) for k, v in sorted(extras.items())}}


def _pclass(rec: Any) -> str:
    q = rec.query
    if q.metric == TOOL_SUCCESS:
        return "tool_success"
    return "goal" if q.goal_relevant else "consequence"


def prediction_quality(agent_dir: str, decision_ids: Optional[set] = None) -> Dict[str, Any]:
    """Resolved predictions of the arm's registry (registered before their outcome): mean NLL by class, and for
    binary predictions the Brier score against a running-frequency baseline of the same metric (Laplace)."""
    from ..predict.registry import PredictionRegistry
    path = os.path.join(agent_dir, "learner", "prediction_registry.jsonl")
    if not os.path.exists(path):
        return {}
    recs = [r for r in PredictionRegistry(path).records() if r.nll is not None and r.resolved_value is not None
            and (decision_ids is None or r.decision_id in decision_ids)]
    recs.sort(key=lambda r: (r.resolved_at or 0.0, r.prediction_id))
    nll: Dict[str, List[float]] = collections.defaultdict(list)
    by_metric: Dict[str, List[float]] = collections.defaultdict(list)
    pairs: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)       # binary: (p, y) per metric
    resolved: Dict[str, Dict[str, float]] = collections.defaultdict(dict)            # decision -> metric -> value
    seen: Dict[str, List[float]] = collections.defaultdict(lambda: [1.0, 2.0])     # Laplace: (hits + 1, n + 2)
    brier_m, brier_b = [], []
    for r in recs:
        if math.isfinite(float(r.nll)):
            nll[_pclass(r)].append(float(r.nll))
            by_metric[r.query.metric].append(float(r.nll))
        resolved[r.decision_id][r.query.metric] = float(r.resolved_value)
        if r.query.kind == "binary":
            y = 1.0 if float(r.resolved_value) > 0.5 else 0.0
            p = float((r.dist.params or {}).get("p", r.dist.mean)) if r.dist is not None else 0.5
            pairs[r.query.metric].append((p, y))
            h = seen[r.query.metric]
            brier_m.append((p - y) ** 2)
            brier_b.append((h[0] / h[1] - y) ** 2)
            h[0] += y
            h[1] += 1.0
    m = lambda xs: (sum(xs) / len(xs)) if xs else None
    return {"n": len(recs), **{f"nll_{k}": m(v) for k, v in sorted(nll.items())},
            **{f"n_{k}": len(v) for k, v in sorted(nll.items())},
            "brier_binary": m(brier_m), "brier_binary_running_frequency": m(brier_b), "n_binary": len(brier_m),
            "by_metric": {k: {"nll": m(v), "n": len(v),
                              **({"brier": m([(p - y) ** 2 for p, y in pairs[k]]), "auc": auc(pairs[k])}
                                 if pairs.get(k) else {})}
                          for k, v in sorted(by_metric.items(), key=lambda kv: -len(kv[1]))[:16]},
            "_resolved": {d: dict(v) for d, v in resolved.items()}}


def auc(pairs: Sequence[Tuple[float, float]]) -> Optional[float]:
    """Area under the ROC curve of binary predictions (Mann-Whitney, ties count 1/2); None without both classes."""
    pos = [p for p, y in pairs if y > 0.5]
    neg = [p for p, y in pairs if y <= 0.5]
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


#: EU's prospective history-cut baseline: (model extra, cut extra, registry metric it predicts)
HISTORY_CUT = (("cq_p_new", "cq_cut_p_new", "result.new"), ("cq_p_ok", "cq_cut_p_ok", "action.ok.consequence"))


def history_sensitivity(decisions: Sequence[Dict[str, Any]], resolved: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """Does the consequence read-out use history? Brier of the chosen candidate's prediction vs EU's history-cut
    baseline (``consequence.record_cut``) on the same resolved outcome; gain = Brier(cut) - Brier(model)."""
    out: Dict[str, Any] = {}
    for mk, ck, metric in HISTORY_CUT:
        bm, bc = [], []
        for d in decisions:
            ci, cands = d.get("chosen_index"), d.get("candidates") or []
            y = resolved.get(d.get("decision_id", ""), {}).get(metric)
            if not isinstance(ci, int) or not 0 <= ci < len(cands) or y is None:
                continue
            ex = (cands[ci] or {}).get("extras") or {}
            if isinstance(ex.get(mk), (int, float)) and isinstance(ex.get(ck), (int, float)):
                yy = 1.0 if y > 0.5 else 0.0
                bm.append((float(ex[mk]) - yy) ** 2)
                bc.append((float(ex[ck]) - yy) ** 2)
        if bm:
            out[metric] = {"n": len(bm), "brier_model": sum(bm) / len(bm), "brier_history_cut": sum(bc) / len(bc),
                           "history_gain": (sum(bc) - sum(bm)) / len(bm)}
    return out


def measure_arm(path: str) -> Dict[str, Any]:
    """Per-objective rows of one result file with the record-based measures added."""
    with open(path) as f:
        res = json.load(f)
    rows = []
    for i, o in enumerate(res.get("objectives", [])):
        row = {"index": i, "family": o.get("family"), "problem": o.get("problem"),
               "objective_id": o.get("objective_id"), "error": o.get("error") or o.get("skipped") or o.get("invalid")}
        row.update({k: o.get(k) for k in OBJ_FIELDS})
        if isinstance(row.get("achieved"), bool):
            row["achieved"] = 1.0 if row["achieved"] else 0.0
        decs = _decisions(o.get("run_dir") or os.path.join(res["run_dir"], f"obj{i:02d}"))
        row["influence"] = influence(decs)
        pq = prediction_quality(os.path.join(res["run_dir"], "agent"), {d.get("decision_id") for d in decs})
        row["history"] = history_sensitivity(decs, pq.pop("_resolved", {}))
        for metric, short in (("result.new", "new"), ("action.ok.consequence", "ok")):    # flat: metric names have dots
            row[f"history_gain_{short}"] = (row["history"].get(metric) or {}).get("history_gain")
        row["prediction"] = pq
        rows.append(row)
    return {"arm": res.get("arm_name") or res.get("arm"), "seed": res.get("seed"), "init_from": res.get("init_from"),
            "overrides": res.get("overrides"), "agent_settings": res.get("agent_settings"), "rows": rows,
            "path": path, "run_dir": res.get("run_dir")}


def _value(row: Dict[str, Any], key: str) -> Optional[float]:
    cur: Any = row
    for part in key.split("."):
        cur = cur.get(part) if isinstance(cur, dict) else None
    return float(cur) if isinstance(cur, (int, float)) and not isinstance(cur, bool) and math.isfinite(cur) else (
        float(cur) if isinstance(cur, bool) else None)


SUMMARY_KEYS = ("achieved", "verified_value", "executable_rate", "follow_up_rate", "identical_repeats",
                "distinct_operations", "chosen_backbone_fraction", "influence.share_tv", "influence.argmax_changed",
                "influence.kl", "influence.experiment_share", "influence.prompt_policy_order", "prediction.nll_goal", "prediction.nll_consequence",
                "prediction.nll_tool_success", "prediction.brier_binary", "prediction.brier_binary_running_frequency",
                "seconds_per_decision", "history_gain_new", "history_gain_ok")


def summarise(measured: Sequence[Dict[str, Any]], pairing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Means per arm and paired contrasts over (seed, objective position) units."""
    from .stats import diff_ci, mean_ci
    by: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = collections.defaultdict(dict)
    for m in measured:
        for r in m["rows"]:
            if not r.get("error"):
                by[m["arm"]][(int(m["seed"]), int(r["index"]))] = r
    out: Dict[str, Any] = {"arms": {}, "contrasts": {}, "unpaired_seeds": sorted((pairing or {}).get("unpaired", []))}
    keys = list(SUMMARY_KEYS)
    extra = sorted({k for rows in by.values() for r in rows.values() for k in (r["influence"].get("chosen_extras")
                                                                               or {})})
    keys += [f"influence.chosen_extras.{k}" for k in extra]
    for arm, rows in sorted(by.items()):
        out["arms"][arm] = {"units": len(rows), **{k: mean_ci([_value(r, k) for r in rows.values()])["mean"]
                                                   for k in keys}}
        # sample efficiency: achievement by position in the plan (learning over the objectives of one run)
        pos: Dict[int, List[float]] = collections.defaultdict(list)
        for (s, i), r in rows.items():
            if _value(r, "achieved") is not None:
                pos[i].append(_value(r, "achieved"))
        out["arms"][arm]["achieved_by_position"] = {i: sum(v) / len(v) for i, v in sorted(pos.items())}
    bad = set(out["unpaired_seeds"])
    for t, ref in CONTRASTS:
        if t not in by or ref not in by:
            continue
        units = sorted(u for u in set(by[t]) & set(by[ref]) if u[0] not in bad)
        out["contrasts"][f"{t}-{ref}"] = {
            "units": len(units),
            **{k: diff_ci([_value(by[t][u], k) for u in units], [_value(by[ref][u], k) for u in units], paired=True)
               for k in ("achieved", "verified_value", "prediction.nll_goal", "prediction.nll_consequence",
                         "influence.share_tv", "executable_rate")}}
    return out


def pairing(root: str, names: Sequence[str], seeds: Sequence[int]) -> Dict[str, Any]:
    """Decision-0 inputs of all CAM arms (not A: its prompt differs by design - the operator-request tool) per
    seed; prompt hashes must agree (candidates may differ)."""
    from .competence import pair_check
    rep: Dict[str, Any] = {"seeds": {}, "unpaired": []}
    cam = [n for n in names if n != "A"]
    for s in seeds:
        paths = [result_path(root, n, s) for n in cam if os.path.exists(result_path(root, n, s))]
        if len(paths) < 2:
            continue
        r = pair_check(paths, inputs_only=True)
        rep["seeds"][s] = {"ok": r["ok"], "problems": r["problems"], "arms": [os.path.basename(p) for p in paths]}
        if not r["ok"]:
            rep["unpaired"].append(s)
    return rep


def table_markdown(summary: Dict[str, Any], pair: Dict[str, Any]) -> str:
    cols = ("units", "achieved", "verified_value", "executable_rate", "influence.share_tv", "influence.argmax_changed",
            "prediction.nll_goal", "prediction.nll_consequence", "prediction.brier_binary",
            "prediction.brier_binary_running_frequency", "history_gain_new")
    f = lambda v: "-" if v is None else (f"{v:.3g}" if isinstance(v, float) else str(v))
    lines = ["| arm | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for arm, d in summary["arms"].items():
        lines.append(f"| {arm} | " + " | ".join(f(d.get(c)) for c in cols) + " |")
    lines += ["", "| contrast | units | achieved diff [95% CI] (p) | verified value diff | NLL goal diff |",
              "|---|---|---|---|---|"]
    for k, d in summary["contrasts"].items():
        g = lambda key: d.get(key) or {}
        ci = lambda x: f"{f(x.get('mean'))} [{f(x.get('lo'))}, {f(x.get('hi'))}] ({f(x.get('p'))})"
        lines.append(f"| {k} | {d['units']} | {ci(g('achieved'))} | {ci(g('verified_value'))} | "
                     f"{ci(g('prediction.nll_goal'))} |")
    lines += ["", "decision-0 pairing: " + ", ".join(f"seed {s}: {'ok' if v['ok'] else 'UNPAIRED ' + '; '.join(v['problems'][:2])}"
                                                   for s, v in pair.get("seeds", {}).items())]
    return "\n".join(lines)


def cmd_table(a: argparse.Namespace) -> int:
    with open(os.path.join(a.root, "arms_plan.json")) as f:
        plan = json.load(f)
    names, seeds = plan["names"], plan["seeds"]
    measured = [measure_arm(result_path(a.root, n, s)) for s in seeds for n in names
                if os.path.exists(result_path(a.root, n, s))]
    pair = pairing(a.root, names, seeds)
    summary = summarise(measured, pair)
    rep = {"plan": plan, "pairing": pair, "summary": summary, "measured": measured}
    out = a.out or os.path.join(a.root, "arms.json")
    with open(out, "w") as f:
        json.dump(rep, f, indent=1, default=str)
    md = table_markdown(summary, pair)
    if a.markdown:
        with open(a.markdown, "w") as f:
            f.write(md + "\n")
    print(md)
    return 0


def cmd_run(a: argparse.Namespace, extra: Sequence[str]) -> int:
    a.root = os.path.abspath(a.root)
    os.makedirs(a.root, exist_ok=True)
    seeds = _seeds(a.seeds)
    js = jobs([x for x in a.arms.split(",") if x], e_base=a.e_base, control=a.control, control_base=a.control_base,
              init_from=a.init_from)
    plan = {"arms": a.arms, "names": [j["name"] for j in js], "seeds": seeds, "plan": a.plan, "jobs": js,
            "decisions": a.decisions, "plan_decisions": a.plan_decisions, "k": a.k, "hash_seed": a.hash_seed,
            "port_base": a.port_base, "cpu": a.cpu, "extra": list(extra), "started": time.time(),
            "code": os.environ.get("CAM_LIVE_EVAL_COMMIT", "")}
    with open(os.path.join(a.root, "arms_plan.json"), "w") as f:
        json.dump(plan, f, indent=1)
    runs = []
    for s in seeds:
        for j in js:
            if a.skip_done and os.path.exists(result_path(a.root, j["name"], s)):
                continue
            r = run_job(j, s, a, extra)
            runs.append(r)
            print(json.dumps({k: r[k] for k in ("name", "seed", "returncode", "wall_s", "out")}), flush=True)
    plan["runs"] = runs
    with open(os.path.join(a.root, "arms_plan.json"), "w") as f:
        json.dump(plan, f, indent=1)
    cmd_table(argparse.Namespace(root=a.root, out="", markdown=os.path.join(a.root, "arms.md")))
    return 0 if all(r["returncode"] == 0 for r in runs) else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: List[str] = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(prog="python -m cam_live.eval.arms", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arms", default="A,B,C,D,E")
    r.add_argument("--plan", required=True)
    r.add_argument("--seeds", default="0")
    r.add_argument("--root", required=True)
    r.add_argument("--init-from", dest="init_from", default="", help="arm E: experienced checkpoint / export")
    r.add_argument("--e-base", dest="e_base", default="C", choices=tuple(ARM_SPECS))
    r.add_argument("--control", action="store_true", help="add <control-base>nl: neural learning disabled")
    r.add_argument("--control-base", dest="control_base", default="C", choices=tuple(ARM_SPECS))
    r.add_argument("--decisions", type=int, default=12)
    r.add_argument("--plan-decisions", dest="plan_decisions", type=int, default=20)
    r.add_argument("--k", type=int, default=16)
    r.add_argument("--port-base", dest="port_base", type=int, default=18480)
    r.add_argument("--hash-seed", dest="hash_seed", default="0")
    r.add_argument("--cpu", action="store_true")
    r.add_argument("--skip-done", dest="skip_done", action="store_true")
    r.add_argument("--policy-order", dest="policy_order", action="store_true",
                   help="experimental, every arm: the proposer's tool list in the trainable policy's order (ungated)")
    r.add_argument("--eu-consequence", dest="eu_consequence", action="store_true",
                   help="every arm: EU's consequence predictions with the history-cut baseline (%s)" % " ".join(EU_SETS))
    t = sub.add_parser("table")
    t.add_argument("root")
    t.add_argument("--out", default="")
    t.add_argument("--markdown", default="")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a, extra)
    return cmd_table(a)


if __name__ == "__main__":
    sys.exit(main())
