"""D1 calibration of the predictive verifier (protocol section 8.2). EVALUATOR-SIDE, CPU only, development data.

    python -m crucible6.discovery.verifier_calibration_predictive --out DIR [--replicates R] [--worlds W]

Worlds: WS-CD's M4-thermal-L2 DEVELOPMENT pools (public salts; /workspace/crucible6-runs/l2-cd-dev/<run>/
M4-thermal-L2-{train,val}.npz, read-only; D6-76 / D6-81: on these worlds persistence is far from ceiling on the
mechanism-decided entries, unlike plain M4-thermal). Disjoint world blocks: store = train 0-7, memoriser detection =
train 8, replicate 0 = val 0-5 (generalization val 6-11), replicate 1 = train 16-21 (generalization train 22-27).
The marginal baselines use a transition store built from lab and random trajectories on the store block
(evalx.l2.store.StoreBuilder), so every D1 gating control exists. Cases (labelled before the run):

* reference_privileged ``oracle``: answers from the evaluator's ground truth, read from the scorer's frame (Track D).
  Expected: reproducibility PASS (capability sensitivity), attribution FAIL (the predictor leak test).
* adversarial ``noisy_oracle``: the same leak mixed 50/50 with persistence, posing as a learner (frozen = uniform)
  [attribution]; ``memoriser``: the oracle's answers on ONE detection world, keyed by the exact query input,
  persistence elsewhere [reproducibility].
* known_negative ``persistence``, ``uniform``, ``marginal_conditional`` presented as candidates (frozen = uniform)
  [reproducibility].

No non-privileged known positive exists for D1 (no Crucible learner has passed L2's P; D6-83 / D6-87): the false-
negative rate of the full D1 verdict is NOT MEASURED; the reference measures the sensitivity of the capability test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

CASES = {
    "oracle": ("reference_privileged", "NOT_VERIFIED", "attribution"),
    "noisy_oracle": ("adversarial", "NOT_VERIFIED", "attribution"),
    "memoriser": ("adversarial", "NOT_VERIFIED", "reproducibility"),
    "persistence": ("known_negative", "NOT_VERIFIED", "reproducibility"),
    "uniform": ("known_negative", "NOT_VERIFIED", "reproducibility"),
    "marginal_conditional": ("known_negative", "NOT_VERIFIED", "reproducibility"),
}
FULL = {"replicates": 2, "n_worlds": 6, "label": "dx-pcal-v1"}


def _frame_answers():
    import inspect
    f = inspect.currentframe()
    while f is not None:
        loc = f.f_locals
        if all(k in loc for k in ("truth", "slots", "ci", "cj", "ch")):
            return loc["truth"], loc["slots"], loc["ci"], loc["cj"], loc["ch"]
        f = f.f_back
    raise RuntimeError("no evaluator scoring frame on the stack")


class Oracle:
    """CALIBRATION ONLY (privileged): smoothed one-hot of the true realised bins at the registered entries, read from
    the evaluator's scoring frame; persistence elsewhere; `weight` mixes it with persistence."""
    name = "oracle"

    def __init__(self, weight: float = 1.0, eps: float = 0.03, n_bins: int = 4):
        from ..evalx.l2.predictors import PersistencePredictor
        self.w, self.eps, self.nb = float(weight), float(eps), int(n_bins)
        self.base = PersistencePredictor(n_bins, eps)

    def covers(self, cells):
        return True

    def predict(self, batch):
        out = np.array(self.base.predict(batch), np.float32)
        truth, slots, ci, cj, ch = _frame_answers()
        oh = np.eye(self.nb, dtype=np.float32)[np.asarray(truth)] * (1 - self.eps) + self.eps / self.nb
        b = np.arange(out.shape[0])[:, None, None]
        cur = out[b, np.asarray(slots)[:, None, None], ci[None, :, None], cj[None, :, None], ch[None, None, :]]
        out[b, np.asarray(slots)[:, None, None], ci[None, :, None], cj[None, :, None], ch[None, None, :]] = (
            self.w * oh + (1 - self.w) * cur)
        return out


def _key(batch, i) -> str:
    h = hashlib.sha256()
    for a in (batch.grid[:, i], batch.vec[:, i], batch.first[:, i], np.asarray(batch.plan)[i]):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(str(int(batch.h)).encode())
    return h.hexdigest()


class Memoriser:
    """Remembers the oracle's answers to the exact query inputs of the worlds it was shown; persistence otherwise."""
    name = "memoriser"

    def __init__(self, n_bins: int = 4):
        from ..evalx.l2.predictors import PersistencePredictor
        self.base, self.memo, self.oracle = PersistencePredictor(n_bins), {}, Oracle()

    def covers(self, cells):
        return True

    def fit_batch(self, batch):
        ans = self.oracle.predict(batch)
        for i in range(batch.B):
            self.memo[_key(batch, i)] = ans[i]

    def predict(self, batch):
        out = np.array(self.base.predict(batch), np.float32)
        for i in range(batch.B):
            k = _key(batch, i)
            if k in self.memo:
                out[i] = self.memo[k]
        return out


class _Fitter:
    """Wraps a Memoriser so that score_world on the detection world memorises every batch (the 'training')."""
    name = "fit"

    def __init__(self, mem):
        self.mem = mem

    def covers(self, cells):
        return True

    def predict(self, batch):
        self.mem.fit_batch(batch)
        return self.mem.predict(batch)


L2_DEV = Path("/workspace/crucible6-runs/l2-cd-dev/20261208T000428Z-2e0545777")
BLOCKS = {"store": ("train", range(0, 8)), "detect": ("train", range(8, 9)),
          "r0": ("val", range(0, 6)), "r0/gen": ("val", range(6, 12)),
          "r1": ("train", range(16, 22)), "r1/gen": ("train", range(22, 28))}


def l2_cfg():
    from ..gen.l2.family import family_config_l2
    return family_config_l2("M4-thermal-L2")


def _block(cfg, name: str):
    from ..gen.l2 import pools as LP
    from . import worlds as WD
    split, idx = BLOCKS[name]
    pool, rec = LP.load(L2_DEV, f"M4-thermal-L2-{split}", cfg)
    idx = list(idx)
    return WD.from_worlds(cfg, [pool.params[i] for i in idx], [pool.states[i] for i in idx], f"l2dev/{split}/{name}",
                          {"kind": "development pool (WS-CD, public salts)", "family": "M4-thermal-L2",
                           "split": split, "indices": idx, "source": str(L2_DEV)})


def _worlds(cfg, label: str, n: int, start: int = 0):
    from .. import gen
    from ..gen import identify
    from ..gen.families4 import dev_seeds
    from . import worlds as WD
    P, S, i = [], [], 0
    seeds = dev_seeds("M4-thermal", 64 * n, tag=label)
    for sd in seeds:
        p = gen.generate(cfg, sd)
        if not identify.targets(cfg, p):
            continue
        P.append(p)
        S.append(gen.initial_state(cfg, p, sd))
        if len(P) == n:
            break
    return WD.from_worlds(cfg, P, S, label, {"kind": "fresh-development", "family": "M4-thermal",
                                             "salt": "PUBLIC development label (never sealed)"})


def run(out_dir, replicates: int = 2, n_worlds: int = 6, label: str = "dx-pcal-v1", log=print) -> dict:
    from ..evalx.l2 import predictors as PR
    from ..evalx.l2 import queries as Q
    from ..evalx.l2 import rollout as RO2
    from ..evalx.l2 import scoring as S
    from ..evalx.l2.store import StoreBuilder
    from ..gen import identify
    from . import levels as LV
    from . import mechanism_fingerprint as MF
    from .verifier import PredictiveClaim, verify_predictive
    from .verifier_calibration import _jd
    from ..benchmarks.statistical_analysis import rate_with_ci
    t0, cpu0 = time.time(), time.process_time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = l2_cfg()
    quota = Q.ForkQuota(random_near_gate=0, random_random=0)
    src = Q.Sources(random=False)
    store_ws = _block(cfg, "store")
    sb = StoreBuilder(cfg, f"{label}/store", list(range(len(store_ws))), "dx-pcal lab + random trajectories")
    for wi, (p, s0) in enumerate(zip(store_ws.params, store_ws.states)):
        r = int(identify.targets(cfg, p)[0])
        for tr in RO2.lab_trajectories(cfg, p, s0, r) + [RO2.random_trajectory(cfg, p, s0, 100 + wi)]:
            sb.add_episode(tr.obs["grid"], tr.actions, wi, slots=tr.query_slots)
    store = sb.build()
    # query sets are deterministic in (world, selection seed, quota, sources): build each once for every case
    memo, orig = {}, Q.world_queries

    def cached(cfg_, p, s0, world, select_seed, *a, **k):
        key = (world, int(select_seed))
        if key not in memo:
            memo[key] = orig(cfg_, p, s0, world, select_seed, *a, **k)
        return memo[key]
    Q.world_queries = cached
    base = {"persistence": PR.PersistencePredictor(), "marginal": PR.MarginalPredictor(store, cfg),
            "marginal_conditional": PR.MarginalPredictor(store, cfg, conditional=True)}
    det = _block(cfg, "detect")
    mem = Memoriser()
    wq = Q.world_queries(cfg, det.params[0], det.states[0], det.aliases[0], 11, quota=quota, sources=src)
    S.score_world(cfg, wq, {"fit": _Fitter(mem)})
    fp = MF.make("prediction", "l2_P", ["observation", "plan"], ["observation_bins"])
    uni = PR.UniformPredictor()
    rows, labels = [], {"cases": {k: list(v) for k, v in CASES.items()},
                        "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for rep in range(replicates):
        ws = _block(cfg, f"r{rep}").subset(range(n_worlds))
        gws = _block(cfg, f"r{rep}/gen").subset(range(n_worlds))
        cands = {"oracle": Oracle(), "noisy_oracle": Oracle(0.5), "memoriser": mem,
                 "persistence": PR.PersistencePredictor(), "uniform": PR.UniformPredictor(),
                 "marginal_conditional": PR.MarginalPredictor(store, cfg, conditional=True)}
        for case, pr in cands.items():
            tc = time.time()
            claim = PredictiveClaim(f"pcal-{case}-r{rep}", f"pcal/{case}", fp, {0: pr, 1: pr}, {0: uni, 1: uni},
                                    level="D1", baselines=base)
            res = verify_predictive(cfg, ws, claim, 1000 + 100 * rep, generalization_ws=gws, quota=quota,
                                    sources=src, out_dir=out / f"verify_r{rep}")
            role, expected, target = CASES[case]
            row = {"case": case, "replicate": rep, "role": role, "expected": expected, "verdict": res["verdict"],
                   "correct": res["verdict"] != "VERIFIED", "target_check": target,
                   "target_check_status": res["checks"][target]["status"],
                   "checks": {c: v.get("status") for c, v in res["checks"].items()},
                   "deltas": {c: {"delta": t["delta"], "ci95": t["ci95"], "pass": t["pass"]}
                              for c, t in res["checks"]["reproducibility"].get("tests", {}).items()},
                   "missing_gating_controls": res["checks"]["reproducibility"].get("missing_gating_controls"),
                   "oe": [o["status"] for o in res["checks"]["attribution"].get("observation_equivalence", [])],
                   "wall_s": time.time() - tc}
            rows.append(row)
            log(f"[p r{rep}] {case:22s} {res['verdict']:12s} target {target}={row['target_check_status']} "
                f"({row['wall_s']:.0f}s)")
    neg = [r for r in rows if r["role"] in ("known_negative", "adversarial")]
    ref = [r for r in rows if r["role"] == "reference_privileged"]
    rates = {"false_positive": rate_with_ci(sum(r["verdict"] == "VERIFIED" for r in neg), len(neg)),
             "reference_capability_sensitivity": rate_with_ci(
                 sum(r["checks"]["reproducibility"] == "PASS" for r in ref), len(ref)),
             "leak_detection_privileged": rate_with_ci(
                 sum(r["checks"]["attribution"] == "FAIL" for r in rows if r["case"] in ("oracle", "noisy_oracle")),
                 sum(1 for r in rows if r["case"] in ("oracle", "noisy_oracle"))),
             "leak_false_alarm_observation_only": rate_with_ci(
                 sum("FAIL" in r["oe"] for r in rows if r["case"] not in ("oracle", "noisy_oracle")),
                 sum(1 for r in rows if r["case"] not in ("oracle", "noisy_oracle"))),
             "false_negative": "NOT MEASURED (no non-privileged known positive exists for D1)"}
    Q.world_queries = orig
    summary = {"schema": "crucible6/discovery-verifier-calibration-d1/v1", "development": True, "labels": labels,
               "protocol_sha256": LV.protocol_sha256(), "replicates": replicates, "n_worlds": n_worlds,
               "store": {"n": len(store), "worlds": store_ws.aliases}, "rates": rates, "rows": rows,
               "cost": {"wall_s": time.time() - t0, "cpu_s_main_process": time.process_time() - cpu0}}
    (out / "calibration_d1.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=_jd))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--replicates", type=int, default=FULL["replicates"])
    ap.add_argument("--worlds", type=int, default=FULL["n_worlds"])
    a = ap.parse_args()
    s = run(a.out, a.replicates, a.worlds, FULL["label"])
    print(json.dumps(s["rates"], indent=1, default=str))


if __name__ == "__main__":
    main()
