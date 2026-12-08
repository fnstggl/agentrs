"""Import of HISTORICAL evidence from the committed records (directive 26.8: populate the dashboard with existing
evidence where compatible, clearly labelled).

Every entry is labelled HISTORICAL and says what it is: intake-competence and transfer results under the earlier L-test
protocols, and failed or deferred discovery attempts. None of them is a discovery under the D0-D5 protocol of Part III
section 7; the Observatory's verified-discovery count stays at the WS-DX verified registry's count (currently 0).

Numbers are read from committed files (decision.json, eval/*.npz, gate.json, stage0.json, report.json, eval.jsonl,
EXPERIMENT_REGISTRY.json). Each file read is hashed and, when the directory's SHA256SUMS / MANIFEST.sha256 lists it,
checked against that listing (entry["evidence"]). Arm means are recomputed from the per-(seed, world) evaluation arrays
and compared with the scorer's decision.json (entry["recomputed_matches_decision"]). Narrative classifications are
quoted from the DECISION_LOG entry named with them; they are the lead's recorded rulings, not the Observatory's.
"""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

import numpy as np

from ..evalx.l1a2 import per_world_scores
from .stats import hierarchical_ci

C6_DIR = Path(__file__).resolve().parents[3]                       # crucible6/
RAW = "evidence/raw"
LABEL = "HISTORICAL"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _listed(p: Path, root: Path) -> str | None:
    """sha256 recorded for p in a SHA256SUMS / MANIFEST.sha256 of p's directory or an ancestor up to root."""
    d = p.parent
    while True:
        for name in ("SHA256SUMS", "MANIFEST.sha256"):
            f = d / name
            if f.is_file() and f != p:
                rel = p.relative_to(d).as_posix()
                for line in f.read_text().splitlines():
                    parts = line.split(None, 1)
                    if len(parts) == 2 and parts[1].strip().lstrip("*").removeprefix("./") == rel:
                        return parts[0]
        if d == root or root not in d.parents:
            return None
        d = d.parent


class _Reader:
    def __init__(self, c6_dir: Path):
        self.c6 = Path(c6_dir)
        self.read = {}

    def path(self, rel: str) -> Path:
        return self.c6 / rel

    def json(self, rel: str):
        p = self.path(rel)
        self._note(p, rel)
        return json.loads(p.read_text())

    def npz(self, rel: str) -> dict:
        p = self.path(rel)
        self._note(p, rel)
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def lines(self, rel: str) -> list:
        p = self.path(rel)
        self._note(p, rel)
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]

    def _note(self, p: Path, rel: str) -> None:
        sha = _sha(p)
        listed = _listed(p, self.c6 / RAW)
        self.read[rel] = {"sha256": sha, "listed_sha256": listed,
                          "verified": None if listed is None else listed == sha}

    def take(self) -> dict:
        out, self.read = self.read, {}
        return out


def _has_entry(r: _Reader, entry: str) -> bool:
    """True when docs/DECISION_LOG.md has the heading of this entry (e.g. D6-89)."""
    p = r.path("docs/DECISION_LOG.md")
    return p.is_file() and f"## {entry} " in p.read_text()


ACCEPTANCE_OF = {"L1-C": "L1", "L1-A2": "L1", "L1-V-phaseA": "L1", "L4-T": "L4", "L2-dev": "L2",
                 "L2v2-stage0": "L2", "L3": "L3"}


def acceptance_status(r: _Reader) -> dict:
    """L-test id -> {status, scope_note} from docs/ACCEPTANCE_MANIFEST.json (read at generation time)."""
    p = r.path("docs/ACCEPTANCE_MANIFEST.json")
    if not p.is_file():
        return {}
    d = json.loads(p.read_text())
    items = d if isinstance(d, list) else (d.get("requirements") or d.get("criteria") or [])
    out = {}
    for v in items if isinstance(items, list) else []:
        if isinstance(v, dict) and isinstance(v.get("id"), str):
            out[v["id"]] = {"status": v.get("status"), "scope_note": v.get("scope_note")}
    return out


def _registry(r: _Reader) -> dict:
    d = r.json("docs/EXPERIMENT_REGISTRY.json")
    return {e["id"]: e for e in d["experiments"]}


def _arm_scores(r: _Reader, score_dir: str, arm: str, metric: str):
    files = sorted(glob.glob(str(r.path(f"{score_dir}/eval/{arm}_seed*.npz"))),
                   key=lambda f: int(Path(f).stem.rsplit("seed", 1)[1]))
    seeds, rows = [], []
    for f in files:
        rel = str(Path(f).relative_to(r.c6))
        ev = r.npz(rel)
        rows.append(per_world_scores(ev, metric))
        seeds.append(int(Path(f).stem.rsplit("seed", 1)[1]))
    return seeds, (np.stack(rows) if rows else None)


def _arms(r: _Reader, exp_short: str, score_dir: str, arms: dict, decision: dict, metric="ep_net_chem") -> tuple:
    out, match = {}, True
    for arm, desc in arms.items():
        seeds, sc = _arm_scores(r, score_dir, arm, metric)
        if sc is None:
            continue
        ci = hierarchical_ci(sc, f"crucible6/observatory/historical/{exp_short}/{arm}/{metric}")
        dec_mean = decision["arm_means"].get(arm, {}).get(metric)
        if dec_mean is not None and abs(dec_mean - ci["mean"]) > 1e-6 * max(1.0, abs(dec_mean)):
            match = False
        surv = _arm_scores(r, score_dir, arm, "ep_len")[1]
        out[arm] = {"description": desc, "metric": metric, **ci, "learner_seeds": seeds,
                    "per_seed": [float(x) for x in sc.mean(axis=1)], "decision_mean": dec_mean,
                    "ep_len_mean": float(surv.mean()),
                    "action_frac": decision["arm_means"].get(arm, {}).get("action_frac")}
    return out, match


def _tests(decision: dict) -> list:
    out = []
    for name, t in decision["decision"]["tests"].items():
        out.append({"name": name, "control": t["control"], "delta": t["delta"], "ci95": t["ci95"],
                    "margin": t["margin"], "p_holm": t.get("p_holm"), "pass": t["pass"],
                    "n_seeds": t["n_seeds"], "n_worlds": t["n_worlds"]})
    return out


def l1c(r: _Reader, reg: dict) -> dict:
    sd = f"{RAW}/L1C-score-20261206T1405Z"
    dec = r.json(f"{sd}/decision.json")
    man = r.json(f"{sd}/manifest.json") if r.path(f"{sd}/manifest.json").exists() else {}
    e = reg["L1-C-L0-ppo_rnn-intake-v1"]
    arms, match = _arms(r, "L1-C", sd, {"trained": "PPO-RNN trained 50.1M agent-steps (intake signal, level 0)",
                                        "random": "uniform random actions", "frozen": "same network at its "
                                        "random initialisation, never updated", "wait_only": "scripted WAIT-only"},
                        dec)
    return {
        "id": "L1-C", "experiment_id": dec["experiment"], "label": LABEL, "category": "intake_competence",
        "title": "L1-C: elementary intake control on level-0 worlds",
        "original_phase": "confirmatory (registered in EXPERIMENT_REGISTRY)", "verdict": dec["verdict"],
        "registry_status": e["status"], "decision_log": ["D6-29", "D6-33"],
        "reading": "PASS under its registered rule; reported as elementary control of resource intake under a declared "
                   "resource signal on curriculum level 0, not as survival competence (survival worse than "
                   "WAIT-only) and not as observation-only learning (D6-29). L1 PASSED-SCOPED after independent "
                   "review (D6-33).",
        "not_a_discovery": "Not a discovery under D0-D5: a registered intake-competence test with a declared reward.",
        "architecture": "ppo_rnn (recurrent PPO, Track A)", "metric": "ep_net_chem (net chemical energy per "
        "agent-episode)", "evaluation_distribution": "128 sealed level-0 worlds (seed commitment recorded in the "
        "registry; seeds never shown)", "budget": "50,135,040 agent-steps per learner seed (3,060 updates)",
        "arms": arms, "tests": _tests(dec), "recomputed_matches_decision": match,
        "code_commit": man.get("code_commit"), "evidence": r.take(),
    }


def l4t(r: _Reader, reg: dict) -> dict:
    sd = f"{RAW}/L4-T-20261208/score"
    dec = r.json(f"{sd}/decision.json")
    man = r.json(f"{sd}/manifest.json")
    e = reg["L4-T-L0toL1-ppo_rnn-intake-v1"]
    arms_desc = {
        "ptft": "PT-FT: level-0 source (50.1M) fine-tuned 5.24M agent-steps on level 1",
        "scratch": "SCRATCH: source's initialisation, 5.24M agent-steps on level 1",
        "permft": "PERM-FT: source parameters permuted, 5.24M on level 1",
        "shufft": "SHUF-FT: feedback-shuffled source, 5.24M on level 1",
        "ptft_mid": "PT-FT at 2.62M target agent-steps", "scratch_mid": "SCRATCH at 2.62M",
        "permft_mid": "PERM-FT at 2.62M", "shufft_mid": "SHUF-FT at 2.62M",
        "zs_pt": "zero-shot: source final parameters on level 1", "zs_perm": "zero-shot: permuted source",
        "zs_shuf": "zero-shot: SHUF source", "frozen": "frozen random initialisation", "random": "uniform random",
        "wait_only": "scripted WAIT-only", "l1ref_5m": "L1REF: level-1 training from scratch, 5.24M (seeds 20, 21)",
        "l1ref_50m": "L1REF: level-1 training from scratch, 50.1M (seeds 20, 21)"}
    arms, match = _arms(r, "L4-T", sd, arms_desc, dec)
    rep = dec["decision"]["reported"]
    return {
        "id": "L4-T", "experiment_id": dec["experiment"], "label": LABEL, "category": "transfer",
        "title": "L4-T: transfer of intake control from level-0 to level-1 worlds",
        "original_phase": "confirmatory (registered in EXPERIMENT_REGISTRY)", "verdict": dec["verdict"],
        "registry_status": e["status"] + " | scored PASS 2026-12-08 (D6-88)",
        "decision_log": ["D6-73", "D6-86", "D6-88"] + (["D6-89"] if _has_entry(r, "D6-89") else []),
        "reading": "PASS on every gating condition (D6-88). SHUF-FT minus SCRATCH is about 0; zero-shot PT is positive "
                   "while every zero-shot control is about 0. " + (
                       "Independent review ACCEPT-SCOPED; L4 PASSED-SCOPED (D6-89) with the reviewer's qualifiers: a "
                       "jump-start at a 5.24M-step level-1 budget at which from-scratch training has not begun to "
                       "learn; no total-compute claim (PT-FT at 55.4M total steps is at parity with L1REF at 50.1M, "
                       "n = 2); about 40% of the effect is zero-shot; the SHUF-FT source learned nothing; intake, not "
                       "viability (about 152 ticks against 300 for WAIT-only)."
                       if _has_entry(r, "D6-89") else "Independent review pending (D6-88)."),
        "not_a_discovery": "Not a discovery under D0-D5: a registered transfer test of intake competence with a "
                           "declared reward.",
        "architecture": "ppo_rnn (recurrent PPO, Track A)", "metric": "ep_net_chem (net chemical energy per "
        "agent-episode)", "evaluation_distribution": "128 sealed level-1 worlds (commitment "
        + man["sealed"]["sha256_commitment"][:16] + "...; seeds never shown)",
        "budget": "source 50,135,040 agent-steps per seed; target 5,242,880 per arm and seed (320 updates)",
        "arms": arms, "tests": _tests(dec), "recomputed_matches_decision": match,
        "reported": {"shufft_vs_scratch": rep.get("shufft_vs_scratch"), "zero_shot": rep.get("zero_shot"),
                     "few_shot_steps_to_threshold": rep.get("few_shot_steps_to_threshold"),
                     "l1ref": rep.get("l1ref"), "auc_mean_over_budgets": rep.get("auc_mean_over_budgets"),
                     "negative_transfer": rep.get("negative_transfer")},
        "code_commit": man.get("code_commit"), "wall_s": man.get("wall_s"), "evidence": r.take(),
    }


def l1a2(r: _Reader, reg: dict) -> dict:
    e = reg["L1-A2-ppo_rnn-viability-rescore-v1"]
    res = e["results"][-1]
    out = {
        "id": "L1-A2", "experiment_id": e["id"], "label": LABEL, "category": "failed_attempt",
        "title": "L1-A2: viability-signal PPO does not acquire net chemical energy",
        "original_phase": "confirmatory (registered)", "verdict": res["verdict"], "registry_status": e["status"],
        "decision_log": ["D6-29"], "classification": "learner FAIL under its registered rule (registry results)",
        "reading": res.get("interpretation", "")[:600],
        "not_a_discovery": "A failed competence test; no discovery claim.",
        "architecture": "ppo_rnn (recurrent PPO, Track A)", "metric": "ep_net_chem, ep_len",
        "arm_means": res.get("arm_means"), "evidence": r.take(),
    }
    out["evidence"]["docs/EXPERIMENT_REGISTRY.json#L1-A2.results"] = {"sha256": None, "listed_sha256": None,
                                                                      "verified": None}
    return out


def l2_dev(r: _Reader) -> dict:
    g = r.json(f"{RAW}/L2-EL-dev-20261208/score/gate.json")
    seeds = []
    for arm, a in g["arms"].items():
        for s, v in a["seeds"].items():
            gp, gi = v["G-P"], v["G-I"]
            seeds.append({"arm": arm, "run": s, "P_e": gp["P_e"], "best_control": gp["C_star"],
                          "P_e_best_control": gp["P_e_C_star"], "delta_P": gp["delta_P"],
                          "worlds_positive": gp["worlds_positive"], "worlds": gp["worlds_with_entries"],
                          "I": gi["I"], "controls": gp["controls"]})
    return {
        "id": "L2-dev", "experiment_id": "L2 development pilots (EL_L2_proposal, M4-thermal-L2)", "label": LABEL,
        "category": "failed_attempt", "title": "L2 development gate: prediction and intervention on hidden mechanisms",
        "original_phase": "development (never evidence for L2)", "verdict": g["verdict"],
        "registry_status": "not registered (D6-83: no L2 registration on this design)",
        "decision_log": ["D6-83", "D6-84"],
        "classification": "insufficient learner capability, with a learner-configuration cost and a minor admission "
                          "gap (D6-84)",
        "reading": "Prediction heads learned generic dynamics but did not beat persistence on the mechanism-decided "
                   "entries; the intervention score I was exactly 0 in every agent-episode (D6-83).",
        "not_a_discovery": "A failed attempt at measured causal prediction and intervention (D1/D2-like); no discovery.",
        "architecture": "ppo_rnn with prediction heads (Track A)", "metric": "P_e (query log-likelihood) and I",
        "seeds": seeds, "reported_P_e": g.get("reported", {}).get("P_e"), "thresholds": g.get("thresholds"),
        "evidence": r.take(),
    }


def l2v2(r: _Reader) -> dict:
    s = r.json(f"{RAW}/L2v2-stage0-20261208/stage0.json")
    cfgs = {}
    for c in ("C1", "C2"):
        if c in s:
            v = s[c]
            cfgs[c] = {"rate_pos_last": v["last"]["rate_pos"], "n_agent_ep_last": v["last"]["n_agent_ep"],
                       "n_agent_ep_pos_last": v["last"]["n_agent_ep_pos"], "mean_ep_len_last": v["last"]["mean_ep_len"],
                       "mean_chem_last": v["last"]["mean_chem_per_agent_ep"], "pass": v["pass"]}
    return {
        "id": "L2v2-stage0", "experiment_id": "L2 v2 stage 0 (EL_L2v2_proposal)", "label": LABEL,
        "category": "failed_attempt", "title": "L2 v2 stage 0: no reward event in 6M agent-steps",
        "original_phase": "development", "verdict": "STOP", "registry_status": "not registered (D6-87: v2 closed)",
        "decision_log": ["D6-85", "D6-87"],
        "classification": "insufficient learner capability (D6-84 classification stands, D6-87): a sparse multi-step "
                          "chain with no intermediate signal",
        "reading": "Over 730 updates not one agent-episode ended with positive credited intake in either "
                   "configuration (D6-87).",
        "not_a_discovery": "A failed learnability screen; no discovery.",
        "architecture": "ppo_rnn (Track A); C2 with a declared episodic count bonus", "configs": cfgs,
        "thresholds": s.get("thresholds"), "evidence": r.take(),
    }


def l3(r: _Reader) -> dict:
    rep = r.json(f"{RAW}/M3-bc-diagnostic-20261207/report.json")
    rd = rep["reading"]
    return {
        "id": "L3", "experiment_id": "L3 (communication) feasibility record", "label": LABEL,
        "category": "failed_attempt", "title": "L3: DEFERRED with a documented negative feasibility result",
        "original_phase": "development and diagnostic", "verdict": "DEFERRED",
        "registry_status": "not registered (D6-39, D6-49, D6-63)", "decision_log": ["D6-39", "D6-49", "D6-53",
                                                                                    "D6-56", "D6-63"],
        "classification": "INFORMATION (D6-63): the fuel identity the expert uses is not readily obtainable from the "
                          "observation",
        "reading": "M3 pilots showed no generalising task learning, no listening and no channel benefit (D6-39); "
                   "the behaviour-cloning diagnostic reads " + rd["reading"] + " (" + rd["why"] + ").",
        "not_a_discovery": "A failed and deferred attempt; no discovery.",
        "architecture": "ppo_rnn PopLearner (Track A); behaviour-cloning clones (diagnostic, not Track A)",
        "bc_inputs": rd["inputs"], "bc_thresholds": rd["thresholds"], "evidence": r.take(),
    }


def l1v(r: _Reader) -> dict:
    base = f"{RAW}/L1V-phaseA-20261207"
    runs = []
    for d in sorted(glob.glob(str(r.path(base) / "A-*"))):
        name = Path(d).name
        meta = r.json(f"{base}/{name}/meta.json")
        rows = r.lines(f"{base}/{name}/eval.jsonl")
        blocks = int(meta["blocks"])
        steps = int(meta["agent_steps"])
        pts = []
        for i, row in enumerate(rows):
            pts.append({"agent_steps": 0 if i == 0 else (steps * i) // blocks, "tag": row.get("tag"),
                        "ep_len": row.get("ep_len"), "ep_chem_net": row.get("ep_chem_net"),
                        "beyond_wait_frac": row.get("beyond_wait_frac")})
        runs.append({"run": name, "seed": meta.get("seed"), "ent_coef": meta.get("hp_stage2", {}).get("ent_coef"),
                     "prior_agent_steps": 50135040, "points": pts})
    return {
        "id": "L1-V-phaseA", "experiment_id": "L1-V Phase A (EL_L1V_proposal)", "label": LABEL,
        "category": "failed_attempt", "title": "L1-V Phase A: priced intake collapses to WAIT",
        "original_phase": "development (pilot validation pool; never sealed)", "verdict": "FAIL (development gate)",
        "registry_status": "not registered; L1-V OPEN (D6-69)", "decision_log": ["D6-68", "D6-69"],
        "classification": "insufficient learner capability (optimisation under a cost-priced signal at these "
                          "budgets), not an environment defect and not missing information (D6-69)",
        "reading": "The price schedule delays but does not prevent the collapse to WAIT; the observation-only forager "
                   "reaches 457 ticks from the same observation (D6-69).",
        "not_a_discovery": "A failed development attempt; no discovery.",
        "architecture": "ppo_rnn (Track A), initialised from the L1-C checkpoints (prior 50.1M agent-steps)",
        "runs": runs, "evidence": r.take(),
    }


def load_historical(c6_dir=C6_DIR) -> list[dict]:
    """Every historical entry, in a fixed order. Missing evidence files are reported as an entry with an error,
    never silently dropped."""
    r = _Reader(c6_dir)
    out = []
    try:
        reg = _registry(r)
        r.take()
    except (OSError, ValueError, KeyError) as e:
        return [{"id": "registry", "label": LABEL, "error": f"{type(e).__name__}: {e}"}]
    acc = acceptance_status(r)
    for fn in (lambda: l1c(r, reg), lambda: l4t(r, reg), lambda: l1a2(r, reg), lambda: l2_dev(r),
               lambda: l2v2(r), lambda: l3(r), lambda: l1v(r)):
        try:
            h = fn()
            lt = ACCEPTANCE_OF.get(h["id"])
            if lt in acc:
                h["acceptance"] = {"requirement": lt, **acc[lt]}
            out.append(h)
        except (OSError, ValueError, KeyError, IndexError) as e:
            out.append({"id": getattr(fn, "__name__", "?"), "label": LABEL, "error": f"{type(e).__name__}: {e}",
                        "evidence": r.take()})
    return out
