#!/usr/bin/env python
"""Proposed L3 scorer (EVALUATOR role; a separate process that never trains).

    python crucible6/scripts/m3_l3_score.py --runs <RUNS_ROOT> --entry docs/status/EL_L3_entry.json --out <dir>

Checks, then scores (refuses on any failed check -> INVALID):
* the registry entry's protocol_sha256 equals m3_l3_protocol.protocol_sha256() and its training_code_trees equal the
  trees recorded in every run's meta.json;
* the sealed set verifies (m3_l3_seal.load_verified with the entry's registered commitment when present);
* for every learner seed: a C0 run (arm channel) and a C5 run (arm nochannel) with updates_run equal to the registered
  budget, final.msgpack and init.msgpack listed in SHA256SUMS with matching digests, and modification times older
  than the seal's receipt;
* then evaluates on the sealed pool (m3_pilot.evaluate_run): Y per (seed, world) for C0, C1, C2, C3, init, random
  (C0 run) and C0 of the C5 run; CIC of the trained and the initial networks per (seed, episode); and applies the
  DECISION of the protocol: evalx.comm.decision.evaluate_l3 (a, c, d, population), (c': CIC of the C0-trained minus
  the C5-trained networks, C6-COMM-1(a)) and the per-seed rule.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
from pathlib import Path

import numpy as np

import m3_l3_protocol as L
import m3_l3_seal as SEAL
import m3_pilot as MP

from crucible6.evalx import stats
from crucible6.evalx.comm import decision


class Invalid(RuntimeError):
    pass


def sums_ok(run: Path) -> dict:
    lines = (run / "SHA256SUMS").read_text().split("\n")
    table = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in lines if "  " in ln}
    for f in ("final.msgpack", "init.msgpack", "meta.json"):
        if f not in table or MP.sha256_file(run / f) != table[f]:
            raise Invalid(f"{run.name}: {f} missing from SHA256SUMS or digest mismatch")
    return table


def find_runs(root: Path) -> dict:
    out = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "meta.json").exists()):
        m = json.loads((d / "meta.json").read_text())
        if m["family"] != L.FAMILY or m["level"] != L.LEVEL:
            continue
        out[(m["arm"], int(m["seed"]))] = (d, m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=L.RUNS_ROOT)
    ap.add_argument("--entry", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    entry = json.loads(Path(a.entry).read_text())
    if entry.get("protocol_sha256") != L.protocol_sha256():
        raise Invalid("the protocol differs from the registered entry")
    pool, seal = SEAL.load_verified(registered_commitment=entry.get("seeds", {}).get("sealed_eval_world_seeds", {})
                                    .get("sha256_commitment_value"))
    seal_time = _dt.datetime.fromisoformat(json.loads((Path(L.SEALED_DIR) / SEAL.RECEIPT_FILE).read_bytes())
                                           ["created_at"]).timestamp()
    runs = find_runs(Path(a.runs))
    budget_updates = L.BUDGET_AGENT_STEPS // (L.N_WORLDS_PARALLEL * 2 * L.HP["n_steps"])
    Y = {c: [] for c in ("C0", "C1", "C2", "C3", "C5", "init", "random")}
    cic_t, cic_i, per_seed = [], [], []
    for s in L.LEARNER_SEEDS:
        for arm in ("channel", "nochannel"):
            if (arm, s) not in runs:
                raise Invalid(f"missing run: arm {arm} seed {s}")
            d, m = runs[(arm, s)]
            if m.get("trees") != entry["training_code_trees"]:
                raise Invalid(f"{d.name}: code trees {m.get('trees')} differ from the registered training trees")
            import m3_resume
            upd = m3_resume.run_updates(d)                # R2: complete.json; legacy: meta.json
            if int(upd if upd is not None else -1) != budget_updates:
                raise Invalid(f"{d.name}: updates_run {upd} != registered {budget_updates}")
            sums_ok(d)
            for f in ("final.msgpack", "init.msgpack"):
                if (d / f).stat().st_mtime >= seal_time:
                    raise Invalid(f"{d.name}/{f} is not older than the seal")
        d0, _ = runs[("channel", s)]
        r0 = MP.evaluate_run(d0, "final", pool, L.EVAL_EPISODES, L.CIC_K, L.CIC_MAX_RECORDS)
        d5, _ = runs[("nochannel", s)]
        r5 = MP.evaluate_run(d5, "final", pool, L.EVAL_EPISODES, L.CIC_K, L.CIC_MAX_RECORDS)
        for c in ("C0", "C1", "C2", "C3", "init", "random"):
            Y[c].append(np.asarray(r0["conditions"][c]["team_chem"], np.float64).mean(0))
        Y["C5"].append(np.asarray(r5["conditions"]["C0"]["team_chem"], np.float64).mean(0))
        ct = r0["comm"].get("cic_by_episode") or {}
        ci = r5["comm"].get("cic_by_episode") or {}               # C6-COMM-1(a): compare with the C5 networks
        if len(ct) != L.EVAL_EPISODES or len(ci) != L.EVAL_EPISODES:
            raise Invalid(f"seed {s}: CIC records missing for some evaluation episode")
        cic_t.append([ct[k] for k in sorted(ct)])
        cic_i.append([ci[k] for k in sorted(ci)])
        per_seed.append(float(Y["C0"][-1].mean() - Y["C1"][-1].mean()))
        (Path(a.out) / f"seed{s}_C0.json").parent.mkdir(parents=True, exist_ok=True)
        (Path(a.out) / f"seed{s}_C0.json").write_text(json.dumps(r0, default=float))
        (Path(a.out) / f"seed{s}_C5.json").write_text(json.dumps(r5, default=float))
    Yn = {c: np.stack(v) for c, v in Y.items()}
    D = entry["statistics"]
    rule = decision.l3_template(L.EXPERIMENT_ID, D["outcome_Y"], float(D["delta_Y"]), n_seeds_min=len(L.LEARNER_SEEDS))
    res = decision.evaluate_l3(rule, {c: Yn[c] for c in ("C0", "C1", "C2", "C3", "C5")}, Yn["init"],
                               np.asarray(cic_t), {"mode": "independent", "n_learners": 2})
    cic_min = float(entry["statistics"]["cic_min_bits"])
    cp = stats.hierarchical_bootstrap(np.asarray(cic_t) - np.asarray(cic_i), 10_000, 77, delta=cic_min)
    cp["pass"] = bool(cp["ci"][0] > cic_min)
    seeds_pos = sum(1 for x in per_seed if x > 0)
    verdict = "PASS" if (res["pass"] and cp["pass"] and seeds_pos >= 4) else "FAIL"
    out = {"experiment": L.EXPERIMENT_ID, "protocol_sha256": L.protocol_sha256(), "seal": seal,
           "evaluate_l3": res, "c_prime_cic_vs_C5": cp, "per_seed_C0_minus_C1": per_seed,
           "positive_seeds": seeds_pos, "verdict": verdict,
           "Y_means": {c: float(v.mean()) for c, v in Yn.items()}}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "score.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"verdict": verdict, "Y_means": out["Y_means"]}, default=float))
    h = hashlib.sha256((Path(a.out) / "score.json").read_bytes()).hexdigest()
    (Path(a.out) / "SHA256SUMS").write_text(f"{h}  score.json\n")


if __name__ == "__main__":
    main()
