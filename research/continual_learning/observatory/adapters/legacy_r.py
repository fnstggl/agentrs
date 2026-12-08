"""Adapters for legacy Round-1 result files that contain retention matrices.

Each spec names the files (glob, relative to the research root), the parser that turns one file into Runs, and the
experiment metadata the page shows. Every inventoried field is documented in observatory/SOURCES.md.
"""
from __future__ import annotations

import glob
import os
import re
from typing import Callable

import numpy as np

from ..model import Check, Experiment, Run
from ..prov import ptr
from .families import family


def _arr(v) -> np.ndarray:
    return np.asarray([[np.nan if x is None else x for x in row] for row in v], float)


def _vec(v):
    if v is None:
        return None
    return np.asarray([np.nan if x is None else x for x in v], float)


def _mk(exp_id, learner, seed, R, row_time, src, p, **kw) -> Run:
    R = np.asarray(R, float)
    T = R.shape[1]
    learned_at = kw.pop("learned_at", None)
    if learned_at is None:
        learned_at = np.arange(T)
    return Run(exp_id=exp_id, learner=str(learner), seed=str(seed), family=kw.pop("family", None) or family(str(learner)),
               R=R, row_time=np.asarray(row_time, int), learned_at=np.asarray(learned_at, int), src=src, ptr=p, **kw)


def _runresult(exp_id, reg, rel, res_ptr, learner, seed, **kw) -> Run:
    """clr.core.RunResult serialised with to_json (R, eval_rows, curves, resources)."""
    d = reg.json(rel)
    from ..prov import resolve_pointer
    r = resolve_pointer(d, res_ptr)
    curves = r.get("curves")
    diag = _vec([c[-1] for c in curves]) if curves else None
    res = r.get("resources")
    return _mk(exp_id, learner, seed, _arr(r["R"]), r["eval_rows"], reg.src(rel), res_ptr + "/R", diag=diag,
               curves=curves, resources=res if isinstance(res, list) else None,
               resources_final=(res[-1] if isinstance(res, list) and res else res if isinstance(res, dict) else None),
               stream=r.get("stream", ""), **kw)


# ----------------------------------------------------------------------------------------------------------- parsers
def p_baselines(exp_id, reg, rel):
    d = reg.json(rel)
    lab = d["learner_label"]
    run = _runresult(exp_id, reg, rel, "/result", lab, d["seed"],
                     privileged="oracle task id at test" if "ORACLE" in lab else "")
    if isinstance(d.get("diagnostics_end"), dict):
        run.extras["diagnostics_end"] = ptr("diagnostics_end")
    return [run]


def p_h3_streams(exp_id, reg, rel):
    d = reg.json(rel)
    lab = d["learner"]
    run = _runresult(exp_id, reg, rel, "/result", lab, d["seed"],
                     privileged="oracle routing" if "oracle" in lab else "")
    for k in ("audit", "routing_acc", "heldout_scores"):
        if k in d:
            run.extras[k] = ptr(k)
    out = [run]
    return out


def p_h3_capacity(exp_id, reg, rel):
    d = reg.json(rel)
    run = _runresult(exp_id, reg, rel, "/result", d["config"], d["seed"])
    if "audit" in d:
        run.extras["audit"] = ptr("audit")
    return [run]


def p_h2_general(exp_id, reg, rel):
    d = reg.json(rel)
    seed = d["args"]["seed"] if isinstance(d.get("args"), dict) else d.get("seed", "?")
    lab = d["learner"]
    m = re.search(r"_(regiongate|maskgate)\.json$", rel)
    if m:
        lab = f"{lab}+{m.group(1)}"
    res = d.get("resources")
    run = _mk(exp_id, lab, seed, _arr(d["R"]), d["eval_rows"], reg.src(rel), "/R", diag=_vec(d.get("diag")),
              fresh_diag=_vec(d.get("fresh_diag")), resources=res if isinstance(res, list) else None,
              resources_final=res if isinstance(res, dict) else (res[-1] if res else None), stream=d.get("stream", ""))
    for k in ("probe_log", "heldout", "locked_frac_by_task", "psm"):
        if k in d:
            run.extras[k] = ptr(k)
    return [run]


def p_worlds_supervised(exp_id, reg, rel):
    d = reg.json(rel)
    lab = d["summary"]["learner"]
    res = d.get("resources")
    run = _mk(exp_id, lab, d["args"]["seed"], _arr(d["R"]), d["eval_rows"], reg.src(rel), "/R",
              diag=_vec(d.get("diag")), resources=res if isinstance(res, list) else None,
              resources_final=res[-1] if isinstance(res, list) and res else None, stream=d.get("stream", ""),
              privileged="context codes given to learner" if d["args"].get("context") == "codes" else "")
    for k in ("R_ood", "sequence", "ood_final_mean"):
        if k in d:
            run.extras[k] = ptr(k)
    return [run]


def p_worlds_stage9(exp_id, reg, rel):
    d = reg.json(rel)
    hist = os.path.basename(rel).split("_")[0]          # h0 / h1 file prefix = history input off / on
    lab = f"{d['summary']['learner']} [{hist}]"
    run = _mk(exp_id, lab, d["args"]["seed"], _arr(d["R"]), d["eval_rows"], reg.src(rel), "/R",
              stream=d.get("stream", ""))
    for k in ("R_ood", "ood_final_mean"):
        if k in d:
            run.extras[k] = ptr(k)
    return [run]


def p_worlds_control(exp_id, reg, rel):
    d = reg.json(rel)
    res = d.get("resources")
    run = _mk(exp_id, d["agent"], d["args"]["seed"], _arr(d["R"]), d["eval_rows"], reg.src(rel), "/R",
              diag=_vec(d.get("diag")), resources=res if isinstance(res, list) else None,
              resources_final=res[-1] if isinstance(res, list) and res else None, stream=d.get("stream", ""),
              privileged="context codes given to learner" if d["args"].get("context") == "codes" else "")
    for k in ("R_unseen", "R_raw", "train_return"):
        if k in d:
            run.extras[k] = ptr(k)
    return [run]


def p_x1(exp_id, reg, rel):
    """X1 stores MSE (lower is better). Observatory transform: score = 1 - MSE / yvar (yvar from the same file)."""
    d = reg.json(rel)
    if int(d["seed"]) >= 100:          # X1 used seeds >= 100 for development/tuning only
        return []
    yvar = float(d["yvar"])
    out = []
    for m, md in d["methods"].items():
        if "R" not in md:                 # some X1 baseline entries store summaries only
            continue
        mse = _arr(md["R"])
        R = 1.0 - mse / yvar
        run = _mk(exp_id, m, d["seed"], R, np.arange(R.shape[0]), reg.src(rel), ptr("methods", m, "R"),
                  privileged="oracle view" if "oracle" in m else "")
        run.extras["transform"] = "one minus MSE / yvar"
        run.extras["yvar"] = ptr("yvar")
        for k in ("memory", "growth", "checks"):
            if k in md:
                run.extras[k] = ptr("methods", m, k)
        out.append(run)
    return out


def p_x2(exp_id, reg, rel):
    d = reg.json(rel)
    ck = [int(c) for c in d["ckpts"]]
    T = max(ck)
    R = np.full((len(ck), T), np.nan)
    for k, row in enumerate(d["R"]):
        R[k, :len(row)] = [np.nan if x is None else x for x in row]
    run = _mk(exp_id, d["method"], d["seed"], R, [c - 1 for c in ck], reg.src(rel), "/R", diag=_vec(d.get("diag")))
    for k in ("heldout", "size", "active_params", "heldout_config_novelty", "structure_recovery"):
        if k in d:
            run.extras[k] = ptr(k)
    return [run]


def p_h1_e4(exp_id, reg, rel):
    rows = reg.json(rel)
    out = []
    for j, r in enumerate(rows):
        lab = r.get("config") or r["learner"]
        run = _mk(exp_id, lab, r["seed"], _arr(r["R"]), r["eval_rows"], reg.src(rel), ptr(j, "R"),
                  diag=_vec(r.get("diag")), resources_final=r.get("resources") if isinstance(r.get("resources"), dict)
                  else None, stream=r.get("stream", ""))
        for k in ("heldout_rows", "heldout_final"):
            if k in r:
                run.extras[k] = ptr(j, k)
        out.append(run)
    return out


# ------------------------------------------------------------------------------------------------------------- specs
FT_REPLAY_JOINT = [r"(?i)finetune-adam$|^ft$|mlp_seq|mlp-finetune|mlp-ft", r"(?i)^replay$|replay1k|replay1000|mlp-replay|"
                   r"mlp_replay$", r"(?i)joint"]

SPECS: list[dict] = [
    dict(id="R1-IMPLN-cls", team="IMPL-N", parser=p_baselines, glob="results/baselines_sanity/runs/cls/*.json",
         title="Neural baselines on the class-incremental Gaussian stream",
         question="How much do standard continual-learning baselines forget under class-incremental learning?",
         metric="accuracy", report="results/baselines_sanity/REPORT.md",
         highlight=FT_REPLAY_JOINT + [r"analytic"]),
    dict(id="R1-IMPLN-comp", team="IMPL-N", parser=p_baselines, glob="results/baselines_sanity/runs/comp/*.json",
         title="Neural baselines on the compositional regression stream",
         question="Forgetting of standard baselines on compositional regression tasks.",
         metric="R² (clipped below at minus one)", report="results/baselines_sanity/REPORT.md",
         highlight=FT_REPLAY_JOINT + [r"analytic"]),
    *[dict(id=f"R1-H3-{s}", team="ARCH-H3", parser=p_h3_streams, glob=f"proposals/H3/results/streams/{s}__*.json",
           title=f"H3 exact layer-wise projection: {name}",
           question="Does exact displacement projection preserve old tasks beyond the protected probes?",
           metric=met, report="proposals/H3/PROPOSAL.md",
           highlight=[r"^ft$", r"^replay$", r"^nsp-exact$", r"^analytic$"])
      for s, name, met in [("cig", "class-incremental Gaussian stream", "accuracy"),
                           ("comp", "compositional regression stream", "R² (clipped below at minus one)"),
                           ("facts", "fact-memorisation stream", "R² (clipped below at minus one)"),
                           ("perm", "permuted-digits stream", "accuracy")]],
    dict(id="R1-H3-capacity", team="ARCH-H3", parser=p_h3_capacity, glob="proposals/H3/results/capacity/*.json",
         title="H3 capacity sweep (width, depth, routing)", question="Does width or routing add durable capacity?",
         metric="score as recorded by the clr stream", report="proposals/H3/PROPOSAL.md",
         highlight=[r"^ft-", r"^analytic-D1040", r"^dense-w512-d2", r"^routed-16x64-d2"]),
    *[dict(id=f"R1-H2-general-{s}", team="ARCH-H2", parser=p_h2_general,
           glob=f"proposals/H2/proto/results/general_{s}_*.json",
           title=f"H2 Protected Slot Memory generalisation: {name}",
           question="Does bit-exact slot protection generalise to unseen samples of old tasks?",
           metric=met, report="proposals/H2/PROPOSAL.md",
           highlight=[r"MLP|mlp", r"^Analytic|analytic|ridge", r"PSM\[bitwise", r"PSM\[none"])
      for s, name, met in [("ci", "class-incremental Gaussian stream", "accuracy"),
                           ("comp", "compositional regression stream", "R² (clipped below at minus one)"),
                           ("mech", "mechanism stream", "R² (clipped below at minus one)")]],
    *[dict(id=f"R1-WORLDS-sup-{cfg}", team="IMPL-W", parser=p_worlds_supervised,
           glob=f"results/worlds/supervised/{cfg}_codes/*.json",
           title=f"Causal-world transition learning ({label})",
           question="Forgetting and growth of world-model learners over recurring dynamics variants.",
           metric="R² of next-state prediction", report="results/worlds/REPORT.md",
           highlight=[r"finetune", r"replay", r"AnalyticRFF", r"MechLib|OA-"])
      for cfg, label in [("T100_V20", "short stream"), ("T1000_V50", "long stream")]],
    dict(id="R1-WORLDS-stage9", team="IMPL-W", parser=p_worlds_stage9, glob="results/worlds/stage9/*.json",
         title="Causal-world stage nine (interventional, hidden state, history input)",
         question="Retention under interventional regimes with and without history input.",
         metric="R² of next-state prediction", report="results/worlds/REPORT.md",
         highlight=[r"MLP-finetune", r"replay", r"RFF.*h1", r"RFF.*h0"]),
    *[dict(id=f"R1-WORLDS-control-{cfg}", team="IMPL-W", parser=p_worlds_control,
           glob=f"results/worlds/control/{cfg}/*.json",
           title=f"Causal-world control ({label})",
           question="Do model-based learners keep planning performance on old objectives?",
           metric="normalised return (zero = random policy, one = oracle planner)", report="results/worlds/REPORT.md",
           highlight=[r"mlp-ft|MLP-finetune", r"replay", r"^rff|RFF", r"^OA|^oa"])
      for cfg, label in [("objective_T20_V4_none", "objectives, short"), ("variant_T20_V4_codes", "dynamics variants"),
                         ("objective_T100_V4_none", "objectives, long, one seed")]],
    dict(id="R1-X1-exp1", team="ARCH-X1", parser=p_x1, glob="proposals/X1/proto/results/exp1_seed*_*.json",
         title="X1 Additive Evidence Networks: fixed-basis stream",
         question="Does exact additive evidence on an immutable basis avoid forgetting?",
         metric="normalised score: one minus MSE / Var(y)",
         score_note="observatory transform of the recorded MSE: score = one minus MSE / yvar, yvar read from the same file",
         report="proposals/X1/PROPOSAL.md",
         highlight=[r"^MLP_seq$", r"^MLP_replay1k$", r"^MLP_joint$", r"^AEN0_L$"]),
    dict(id="R1-X1-exp2", team="ARCH-X1", parser=p_x1, glob="proposals/X1/proto/results/exp2_seed*_*.json",
         title="X1 Additive Evidence Networks: feature-growth stream",
         question="Does transactional feature growth with exact backfill keep old tasks?",
         metric="normalised score: one minus MSE / Var(y)",
         score_note="observatory transform of the recorded MSE: score = one minus MSE / yvar, yvar read from the same file",
         report="proposals/X1/PROPOSAL.md",
         highlight=[r"^MLP_seq$", r"^MLP_replay2k$", r"^MLP_joint$", r"^AEN1_res$"]),
    *[dict(id=f"R1-X2-{part}", team="ARCH-X2", parser=p_x2, glob=f"proposals/X2/proto/results/{part}/*_s*.json",
           title=f"X2 LACE compositional toy ({label})",
           question="Does LACE retain all seen configurations while generalising to novel ones?",
           metric="accuracy", report="proposals/X2/PROPOSAL.md",
           highlight=[r"^mlp_seq$", r"^mlp_replay$", r"^mlp_joint$", r"^lace$"])
      for part, label in [("a", "part a"), ("a2", "part a, harder variant")]],
    *[dict(id=f"R1-X2-growth-{d}", team="ARCH-X2", parser=p_x2, glob=f"proposals/X2/proto/results/growth/{d}/*_s*.json",
           title=f"X2 LACE growth sweep ({label})",
           question="How does LACE state grow with the number of input variables?",
           metric="accuracy", report="proposals/X2/PROPOSAL.md", highlight=[r"^lace$"])
      for d, label in [("d6", "fewer input variables"), ("d14", "more input variables")]],
    *[dict(id=f"R1-H1-E4-{s}", team="ARCH-H1", parser=p_h1_e4, glob=f"proposals/H1/results/E4_{s}_*.json",
           title=f"H1 HDAM generalisation ({name})",
           question="Do exact analytic associative memories generalise beyond stored samples?",
           metric=met, report="proposals/H1/PROPOSAL.md",
           highlight=[r"mlp", r"routed", r"hybrid", r"kernel"])
      for s, name, met in [("comp", "compositional regression stream", "R² (clipped below at minus one)"),
                           ("cigauss", "class-incremental Gaussian stream", "accuracy"),
                           ("digits", "digits stream", "accuracy")]],
]


def load(coll, reg) -> None:
    root = coll.root
    for spec in SPECS:
        files = sorted(os.path.relpath(p, root) for p in glob.glob(os.path.join(root, spec["glob"])))
        # keep only json files that hold results (skip *.log etc.)
        files = [f for f in files if f.endswith(".json") and not os.path.basename(f).startswith(("tune_", "dev_"))]
        if spec["parser"] is p_h1_e4:
            files = [f for f in files if "lam_sweep" not in f]
        exp = Experiment(id=spec["id"], title=spec["title"], team=spec["team"], kind="legacy",
                         question=spec.get("question", ""), metric=spec.get("metric", ""),
                         score_note=spec.get("score_note", ""), report=spec.get("report"),
                         manifest=spec.get("manifest"), highlight=spec.get("highlight", []))
        exp.notes.append("Legacy Round-1 artefact: no PROTOCOL v1 manifest was registered before the run; "
                         "the team report is linked instead. Single team, not yet independently rerun unless the "
                         "reproduction index says otherwise.")
        for rel in files:
            try:
                exp.runs.extend(spec["parser"](exp.id, reg, rel))
            except (KeyError, ValueError, TypeError, IndexError) as e:
                coll.warnings.append(f"{rel}: adapter {spec['parser'].__name__} skipped file ({type(e).__name__}: {e})")
        if exp.runs:
            exp.stream = exp.runs[0].stream
            exp.runs.sort(key=lambda r: (r.learner, r.seed))
            coll.add(exp)
        else:
            coll.warnings.append(f"spec {spec['id']}: no files matched {spec['glob']}")
