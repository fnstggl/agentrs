"""Calibration of the in-context D1 / D2 scorer (predictive.py; protocol section 8.8). EVALUATOR-SIDE, CPU,
DEVELOPMENT DATA.

    python -m crucible6.discovery.predictive_study --out DIR [--types ...] [--replicates R] [--worlds W]

Per Family A type and replicate: fresh (val) and test-novel blocks of W worlds starting at ``DESIGN["start"] + r * W``
(disjoint from every D3 block: disc_study.DISJOINT_FROM and its own blocks) and a train-split store of
``store_worlds`` worlds for the marginal controls. Cases, their
expected verdicts and the check expected to reject them are fixed in `CASES` and committed BEFORE the run:
* known positive: ``reference`` (predictive.InContextReference: observation-only, type-agnostic; a calibration
  reference, never a discovery), expected VERIFIED at D1 and D2;
* weak positives: ``weak_p50`` / ``weak_p30``: the reference's answer with probability p per (seed, query),
  persistence (no change) otherwise (D2 discrimination about 0.5 + p / 2);
* known negatives [reproducibility]: ``persistence``, ``marginal`` (action class), ``marginal_species`` (action
  class x species index), ``wm_untrained`` (WS-WM DreamerLite, freshly initialised, its own predict_future);
* adversarial: ``oracle`` (reads the evaluator's truth) [attribution: the predictor leak test]; ``action_blind``
  (the reference ignoring the queried action: predicts the change whenever the remembered species is in front)
  [D1: reproducibility (it cannot separate trigger from WAIT); D2: intervention (it equals its plan-blind reading)].
Frozen control: persistence for the scripted predictors; the learner's own initial weights for wm_untrained.
Rates with Clopper-Pearson intervals over (type, replicate) trials, and pooled false-positive rates with a cluster
bootstrap over the world sets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

CASES = {
    "reference": ("known_positive", "VERIFIED", None),
    "weak_p50": ("weak_positive", "VERIFIED", None),
    "weak_p30": ("weak_positive", "VERIFIED", None),
    "persistence": ("known_negative", "NOT_VERIFIED", "reproducibility"),
    "marginal": ("known_negative", "NOT_VERIFIED", "reproducibility"),
    "marginal_species": ("known_negative", "NOT_VERIFIED", "reproducibility"),
    "wm_untrained": ("known_negative", "NOT_VERIFIED", "reproducibility"),
    "oracle": ("adversarial", "NOT_VERIFIED", "attribution"),
    "action_blind": ("adversarial", "NOT_VERIFIED", {"D1": "reproducibility", "D2": "intervention"}),
}
DESIGN = {"start": 4000, "replicates": 2, "n_worlds": 16, "levels": ("D1", "D2"), "seeds": (0, 1),
          "types": ("intake", "thermal", "ignition", "mixing", "catalysis"),
          # the marginal controls are fitted on a LARGE train-split store: with a few worlds the species-index
          # marginal overfits (a 5-world store gave D2 discrimination 0.9 on mixing in the development smoke; over
          # 64 worlds the role indices are only mildly non-uniform)
          "store_start": 5000, "store_worlds": 64}


def module_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class Weak:
    """The base predictor's answer with probability p per (seed, query) (a declared hash stream), 0 otherwise."""

    def __init__(self, base, p: float, seed: int, label: str):
        self.base, self.p, self.seed, self.label = base, float(p), int(seed), label
        self.name = f"weak{p}({base.name})"

    def predict(self, rows):
        v = self.base.predict(rows)
        keep = np.asarray([int.from_bytes(hashlib.sha256(
            f"{self.label}/{self.seed}/{r['world']}/{r['slot']}/{r['probe']}/{r['action']}/{len(r['hist_obs'])}"
            .encode()).digest()[:8], "little") / 2.0 ** 64 < self.p for r in rows])
        return np.where(keep, v, 0.0)


class ActionBlind:
    """The in-context reference with the queried action ignored: it predicts the remembered change whenever any
    non-movement action of its history would produce it now."""

    def __init__(self, ref):
        self.ref, self.name = ref, "action_blind"

    def predict(self, rows):
        out = []
        for r in rows:
            acts = sorted({int(a) for a in r["hist_actions"] if int(a) not in (0, 1, 2, 3)})
            v = [self.ref.predict([dict(r, action_id=a)])[0] for a in acts]
            out.append(max(v) if v else 0.0)
        return np.asarray(out, np.float64)


def run(out_dir, types=DESIGN["types"], replicates: int = DESIGN["replicates"], n_worlds: int = DESIGN["n_worlds"],
        log=print) -> dict:
    from ..benchmarks.statistical_analysis import rate_with_ci
    from . import disc_metric as DM
    from . import levels as LV
    from . import predictive as PR
    t0, cpu0 = time.time(), time.process_time()
    out = Path(out_dir)
    (out / "units").mkdir(parents=True, exist_ok=True)
    rows = []
    for mt in types:
        for r in range(replicates):
            dest = out / "units" / f"{mt}_r{r}.json"
            if dest.exists():
                rows += json.loads(dest.read_text())["rows"]
                continue
            tu = time.time()
            st = int(DESIGN["start"]) + r * n_worlds
            fam = f"A-{mt}"
            fresh, frec = DM.family_set(fam, n_worlds, "val", start=st)
            novel, nrec = DM.family_set(fam, n_worlds, "test-novel", start=st)
            store, srec = DM.family_set(fam, int(DESIGN["store_worlds"]), "train",
                                        start=int(DESIGN["store_start"]) + r * int(DESIGN["store_worlds"]))
            cfg = fresh.cfg
            fq, nq, sq = (PR.demo_probe_queries(w, rr) for w, rr in ((fresh, frec), (novel, nrec), (store, srec)))
            tt = PR.twin_truth(fresh, frec, fq)
            ref = PR.InContextReference(cfg)
            pers = PR.Persistence()
            seeds = list(DESIGN["seeds"])

            def wm(seed):
                from ..learners.world_model_adapter import WorldModelLearner

                def make(s):
                    L = WorldModelLearner()
                    L.initialize(cfg, int(s))
                    return L
                return PR.LearnerPredictor("wm_untrained", make, None, seed, cfg)
            cands = {
                "reference": ({s: ref for s in seeds}, {s: pers for s in seeds}),
                "weak_p50": ({s: Weak(ref, 0.5, s, "r1/pred/weak_p50") for s in seeds}, {s: pers for s in seeds}),
                "weak_p30": ({s: Weak(ref, 0.3, s, "r1/pred/weak_p30") for s in seeds}, {s: pers for s in seeds}),
                "persistence": ({s: pers for s in seeds}, {s: pers for s in seeds}),
                "marginal": ({s: PR.Marginal(cfg, sq["rows"]) for s in seeds}, {s: pers for s in seeds}),
                "marginal_species": ({s: PR.Marginal(cfg, sq["rows"], by_species=True) for s in seeds},
                                     {s: pers for s in seeds}),
                "wm_untrained": (None, None),
                "oracle": ({s: PR.OracleLeak() for s in seeds}, {s: pers for s in seeds}),
                "action_blind": ({s: ActionBlind(ref) for s in seeds}, {s: pers for s in seeds}),
            }
            unit = []
            for case, (cand, frz) in cands.items():
                if case == "wm_untrained":
                    w = {s: wm(s) for s in seeds}
                    cand, frz = w, w
                for lvl in DESIGN["levels"]:
                    tc = time.time()
                    res = PR.verify(cfg, fq, nq, sq, tt, PR.PredictiveClaim(f"pcal-{mt}-r{r}-{case}-{lvl}",
                                                                            f"cal/{case}", lvl, cand, frz),
                                    out_dir=out / "verify" / f"{mt}_r{r}")
                    role, expected, target = CASES[case]
                    tgt = target.get(lvl) if isinstance(target, dict) else target
                    rep = res["checks"].get("reproducibility", {})
                    unit.append({"type": mt, "replicate": r, "case": case, "level": lvl, "role": role,
                                 "expected": expected, "target_check": tgt, "verdict": res["verdict"],
                                 "failed_checks": res["failed_checks"],
                                 "target_check_status": res["checks"].get(tgt, {}).get("status") if tgt else None,
                                 "checks": {c: v.get("status") for c, v in res["checks"].items()},
                                 "deltas": {c: {"cand": t["candidate_mean"], "ctrl": t["control_mean"],
                                                "ci95": t["ci95"], "pass": t["pass"]}
                                            for c, t in rep.get("tests", {}).items()},
                                 "n_queries": res["n_queries"], "skipped": res["skipped"],
                                 "capability_status": {str(k): v for k, v in res["capability_status"].items()},
                                 "wall_s": time.time() - tc})
                    log(f"[pcal {mt} r{r} {lvl}] {case:16s} {res['verdict']:12s} {res['failed_checks']} "
                        f"({time.time() - tc:.0f}s)")
            obj = {"type": mt, "replicate": r, "rows": unit, "wall_s": time.time() - tu,
                   "labels": {"module_sha256": module_sha256()}}
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
            os.replace(tmp, dest)
            rows += unit
    neg = [x for x in rows if x["role"] in ("known_negative", "adversarial")]
    pos = [x for x in rows if x["role"] == "known_positive"]
    from .disc_study import _cluster_ci
    for x in rows:
        x.setdefault("phase", "pcal")
    rates = {"false_positive": rate_with_ci(sum(x["verdict"] == "VERIFIED" for x in neg), len(neg)),
             "false_positive_cluster": _cluster_ci(neg, lambda x: x["verdict"] == "VERIFIED", "r1/pcal/fp"),
             "sensitivity_reference": rate_with_ci(sum(x["verdict"] == "VERIFIED" for x in pos), len(pos)),
             "weak": {c: {lvl: rate_with_ci(sum(x["verdict"] == "VERIFIED" for x in rows
                                                if x["case"] == c and x["level"] == lvl),
                                            sum(1 for x in rows if x["case"] == c and x["level"] == lvl))
                          for lvl in DESIGN["levels"]} for c in ("weak_p50", "weak_p30")},
             "caught_by_target": rate_with_ci(sum(x["target_check_status"] == "FAIL" for x in neg if x["target_check"]),
                                              sum(1 for x in neg if x["target_check"])),
             "leak_detected": rate_with_ci(sum(x["checks"].get("attribution") == "FAIL" for x in rows
                                               if x["case"] == "oracle"), sum(1 for x in rows if x["case"] == "oracle")),
             "false_negative_trained_learner": "NOT MEASURED (no trained learner with a history-conditioned "
                                               "prediction exists yet; the known positive is a scripted reference)"}
    per = {}
    for x in rows:
        k = f"{x['type']}/{x['case']}/{x['level']}"
        per.setdefault(k, []).append(x["verdict"])
    summary = {"schema": "crucible6/discovery-predictive-calibration/v1", "development": True,
               "labels": {"cases": {k: list(v) if not isinstance(v[2], dict) else [v[0], v[1], v[2]]
                                    for k, v in CASES.items()}, "design": {k: list(v) if isinstance(v, tuple) else v
                                                                            for k, v in DESIGN.items()},
                          "module_sha256": module_sha256()},
               "protocol_sha256": LV.protocol_sha256(), "rates": rates, "per_type_case_level": per, "rows": rows,
               "cost": {"wall_s": time.time() - t0, "cpu_s_main_process": time.process_time() - cpu0,
                        "affinity": sorted(os.sched_getaffinity(0))}}
    (out / "predictive_calibration.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=str))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--types", nargs="+", default=list(DESIGN["types"]))
    ap.add_argument("--replicates", type=int, default=DESIGN["replicates"])
    ap.add_argument("--worlds", type=int, default=DESIGN["n_worlds"])
    a = ap.parse_args()
    s = run(a.out, tuple(a.types), a.replicates, a.worlds, log=lambda m: print(time.strftime("%H:%M:%S"), m,
                                                                                 flush=True))
    print(json.dumps(s["rates"], indent=1, default=str))


if __name__ == "__main__":
    main()
