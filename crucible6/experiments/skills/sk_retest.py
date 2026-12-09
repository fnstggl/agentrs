"""WS-SK: prospective protocol-v1.2 re-test of the two options rejected only by (vi) under v1.1, on FRESH held-out
world draws (docs/SKILLS.md section 12, declared and pushed before this ran; lead ruling 2026-12-09). DEVELOPMENT.

    python experiments/skills/sk_retest.py pools     # fresh D2 / V2 per family + disjointness evidence
    python experiments/skills/sk_retest.py run       # control @0 then candidate, per family; results/retest_v12.json

Fresh sets (development seeds, public): D2 = split "val" from dev-seed index 5000 (24 worlds), V2 = split "test-same"
from index 5000 (32 worlds), per family; requested AND used seeds checked disjoint from every set used so far.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sk_sanity as SAN  # noqa: E402

ROOT = SAN.ROOT
RESULTS = Path(__file__).resolve().parent / "results"
START = 5000
FRESH = {"D2": ("val", 24), "V2": ("test-same", 32)}
CANDIDATES = [  # (run, family, candidate transitions, candidate sha256 prefix, option label)
    ("option_ppo-A-mixed-s0", "A-mixed", 102546, "6e3a84c5", 2),
    ("option_ppo_nodc-C-fuel-s0", "C-fuel", 302905, "3416c83a", 2),
]
EPISODES = 2


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _pool_json_seeds(pattern: str) -> dict:
    out = {}
    for f in sorted(glob.glob(pattern)):
        m = json.loads(Path(f).read_text())
        if "seeds_requested" not in m:
            continue
        out[f] = sorted({int(s) for s in m["seeds_requested"]} |
                        {int(x["seed_used"]) for x in m.get("summaries", []) if "seed_used" in x})
    return out


def previous_seed_sets() -> dict:
    """Every set used so far: WS-SK pools (both families), the calibration sets of the three replicates and the macro
    worlds (regenerated: requested and used seeds), WS-EXP's Phase 2 pools (read only)."""
    from crucible6.gen import disc
    sets = {}
    for f, s in _pool_json_seeds(str(ROOT / "pools" / "pool-*.json")).items():
        if "-D2" not in f and "-V2" not in f:
            sets[f"sk:{Path(f).stem}"] = s
    for f, s in _pool_json_seeds("/workspace/crucible6-runs/exp/phase2/pools/pool-*.json").items():
        sets[f"exp:{Path(f).stem}"] = s
    for rep in (0, 1, 2):
        for fam in ("C-fuel", "A-ignition"):
            for split, n in (("val", 12), ("test-same", 16), ("test-novel", 8)):
                pool, _ = disc.build_pool(fam, n, split, start=100 * rep)
                sets[f"cal:rep{rep}:{fam}:{split}"] = sorted({int(x) for x in pool.seeds} |
                                                             {int(x) for x in pool.seeds_used})
        pool, _ = disc.build_pool("C-fuel", 1, "train", start=100 * rep)
        sets[f"cal:rep{rep}:macro"] = sorted({int(x) for x in pool.seeds} | {int(x) for x in pool.seeds_used})
    return sets


def cmd_pools(a):
    from crucible6.env.pool import WorldPool
    from crucible6.gen import disc
    pd, ev = ROOT / "pools", SAN.private_dir(ROOT / "evaluator")
    prev = previous_seed_sets()
    allprev = set().union(*prev.values())
    evidence = {"previous_sets": {k: len(v) for k, v in prev.items()}, "fresh": {}}
    man_p = pd / "manifest.json"
    man = json.loads(man_p.read_text())
    for fam in ("A-mixed", "C-fuel"):
        for name, (split, n) in FRESH.items():
            key = f"{fam}-{name}"
            cfg = disc.family_config(fam)
            pool = WorldPool._load(cfg, pd, key)
            rp = ev / f"records-{key}.json"
            if pool is None or not rp.exists():
                pool, recs = disc.build_pool(fam, n, split, start=START, workers=2)
                pool._save(pd, key)
                disc.save_records(rp, recs)
                os.chmod(rp, 0o600)
            mine = {int(x) for x in pool.seeds} | {int(x) for x in pool.seeds_used}
            clash = sorted(mine & allprev)
            if clash:
                raise SystemExit(f"{key}: seeds overlap earlier sets: {clash[:5]}")
            ws = SAN.ws_of(pool, key, fam, split)
            man["pools"][key] = {"family": fam, "split": split, "n_worlds": len(pool), "dev_seed_start": START,
                                 "seeds_requested": [int(s) for s in pool.seeds], "content_sha256": ws.content_sha256(),
                                 "records_sha256": SAN.sha256_file(rp)}
            evidence["fresh"][key] = {"n_seeds_checked": len(mine), "overlap_with_previous": 0,
                                      "content_sha256": ws.content_sha256()}
        # D2 and V2 of a family are disjoint from each other too
        a_, b_ = (man["pools"][f"{fam}-{k}"]["seeds_requested"] for k in FRESH)
        if set(a_) & set(b_):
            raise SystemExit(f"{fam}: D2 and V2 overlap")
    man["updated_utc"] = utc()
    SAN.atomic_json(man_p, man)
    evidence["n_previous_seeds"] = len(allprev)
    SAN.atomic_json(ROOT / "retest_disjointness.json", evidence)
    print(json.dumps(evidence["fresh"], indent=1))


def _ckpt(run: str, t: int) -> dict:
    for line in open(ROOT / "runs" / run / "run_record.jsonl"):
        r = json.loads(line)
        if r["record_type"] == "checkpoint" and int(r["agent_environment_transitions"]) == t:
            return {"transitions": t, "path": r["path"], "sha256": r["checkpoint_sha256"]}
    raise KeyError((run, t))


def cmd_run(a):
    from crucible6.skills import rollout as RO
    from crucible6.skills import verifier as VF
    from crucible6.skills.protocol import SKILL_PROTOCOL, protocol_sha256
    from crucible6.skills.records import SkillRegistry, dumps
    if not SKILL_PROTOCOL["version"].startswith("sk-verify/v1.2"):
        raise SystemExit("the re-test runs under protocol v1.2")
    out_dir = SAN.private_dir(ROOT / "retest_v12")
    reg = SkillRegistry(ROOT / "skills" / "registry")
    evidence = json.loads((ROOT / "retest_disjointness.json").read_text())
    summary = {"schema": "crucible6/sk-retest-v12/v1", "development": True, "utc": utc(),
               "protocol_version": SKILL_PROTOCOL["version"], "protocol_sha256": protocol_sha256(),
               "declared_in": "docs/SKILLS.md section 12 (v1.2), pushed before this run",
               "fresh_sets_disjointness": evidence, "results": []}
    for run, fam, t, prefix, label in CANDIDATES:
        st = json.loads((ROOT / "runs" / run / "state.json").read_text())
        arm, seed = st["arm"], int(st["seed"])
        sets = {"D": SAN.load_pool(fam, "D2")[1], "V": SAN.load_pool(fam, "V2")[1]}
        cfg = sets["D"].cfg
        mk = lambda: SAN.make_learner(arm, cfg, seed)  # noqa: E731
        control = None
        row = {"run": run, "family": fam, "option": label, "sets": {}}
        for role, tt in (("control", 0), ("candidate", t)):
            c = _ckpt(run, tt)
            blob = Path(c["path"]).read_bytes()
            if hashlib.sha256(blob).hexdigest() != c["sha256"]:
                raise RuntimeError(f"{c['path']}: sha256 differs from the run record")
            if role == "candidate" and not c["sha256"].startswith(prefix):
                raise RuntimeError("candidate checkpoint is not the declared one")
            t0 = time.time()
            res = VF.verify_policy(lambda: RO.LearnerPolicy(mk, blob, run), cfg, sets, episodes=EPISODES,
                                   label=f"retest-v1.2/{run}@{tt}", implicit=False, control=control, learner=True)
            full = res.pop("_full")
            if role == "control":
                control = {"_full": full}
            ids = reg.add(res, c)
            f = out_dir / f"{run}-{tt:012d}.json"
            f.write_text(dumps(res))
            os.chmod(f, 0o600)
            row["sets"] = res["sets"]
            row[role] = {"checkpoint": c, "file": str(f), "file_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                         "wall_s": round(time.time() - t0, 1),
                         "evaluation_transitions": res["metrics"]["evaluation_transitions"],
                         "verdicts": {cid: x["verdict"] for cid, x in res["candidates"].items()},
                         "registry_ids": ids}
            if role == "candidate":
                x = res["candidates"][f"L0:{label}"]
                cr = x.get("criteria") or {}
                row["target"] = {"cid": f"L0:{label}", "verdict": x["verdict"], "reasons": x["verdict_reasons"],
                                 "predicate": x["predicate"],
                                 "criteria_status": {k: v.get("status") for k, v in cr.items() if isinstance(v, dict)},
                                 "i": {k: (cr.get("i_consequence") or {}).get(k) for k in
                                       ("mean", "lo", "hi", "rate_skill", "rate_placebo", "holm_rejected")},
                                 "use": {k: (x.get("V") or {}).get(k) for k in
                                         ("n_segments", "worlds_used", "median_extent", "time_share",
                                          "switch_end_fraction")},
                                 "iii": cr.get("iii_reuse"), "iv": cr.get("iv_necessity"),
                                 "vi": cr.get("vi_acquisition")}
            print(f"[{utc()}] {run}@{tt}: {row[role]['verdicts']}", flush=True)
        summary["results"].append(row)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "retest_v12.json").write_text(json.dumps(json.loads(dumps(summary)), indent=1, sort_keys=True))
    for r in summary["results"]:
        print(r["run"], json.dumps(r["target"], default=str)[:900])


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pools")
    sub.add_parser("run")
    a = ap.parse_args(argv)
    {"pools": cmd_pools, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    main()
