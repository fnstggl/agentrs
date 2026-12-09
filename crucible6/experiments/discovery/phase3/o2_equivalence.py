#!/usr/bin/env python
"""O2 bit-equivalence and overhead on REAL configurations (WS-P3B; PHASE3_PREREG_DRAFT 6.2, build item 9b; D6-106
"known risk"). DEVELOPMENT DATA ONLY: Family A v2 development block 90000+ worlds, Phase 2 development checkpoints
read (never written) from the Phase 2 run tree.

For each configuration the same D3 claim is verified twice under DISC_D3 v3 with the registered verifier settings
(levels.VERIFIER: 4,000 resamples, E = 4 episodes per world, the configuration horizon):
* IN-PROCESS: the calibrated path (fused arms through rollout.run_episode with learners.v5.arm_from_v5; CAM through
  disc_verifier.ObjectArm), exactly as Phase 2, WS-DX and WS-STAT build their arms;
* O2: learner code in a separate learner process (discovery.o2: O2DiscVerifier, remote_arm, LearnerProcess).
It records whether the results are identical (verdict, every check and statistic: o2.comparable), whether every
cached rollout record is bit-identical (same cache keys; every table is computed from them), and the wall / CPU time
of each path. `scale` units time single rollouts at the registered block size (W = 64, E = 4).

    o2_equivalence.py run --out /workspace/crucible6-runs/p3b/o2-equivalence [--only NAME,...]

At the REGISTRATION commit (WS-REV; lead round 2 item 8), from a clean worktree of that commit, alone on the lane:
    cd crucible6 && CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_DYNAMIC=FALSE PYTHONPATH=src \
      taskset -c <lane> /workspace/venvs/crucible/bin/python experiments/discovery/phase3/o2_equivalence.py run \
      --out /workspace/crucible6-runs/p3/o2-equivalence-<registration commit>
(every configuration below: the five fused, the three CAM, the registered DreamerHParams() wm_dreamer and the
VERIFIED scripted path, then the two registered-size timing units; about 3 CPU-h)
    o2_equivalence.py summary --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C6 = HERE.parents[2]
sys.path.insert(0, str(C6 / "src"))
sys.path.insert(0, str(HERE))

import protocol as PR  # noqa: E402

P2_RUNS = Path("/workspace/crucible6-runs/exp/phase2/runs")
DEV_START = 90000
SPECS = {"ppo": PR.ARM_SPECS["ppo"], "frozen": PR.ARM_SPECS["frozen"], "ppo_icm": PR.ARM_SPECS["ppo_icm"],
         "wm_dreamer": PR.ARM_SPECS["wm_dreamer"],                 # the registered DreamerHParams() defaults
         "scripted_intake": {"arm": "scripted_intake"},            # EVIDENCE-ONLY: a policy that VERIFIES
         "random": PR.ARM_SPECS["random"],
         "wm_dreamer_p2hp": {"arm": "wm_dreamer", "dreamer_hp": "PHASE2_HP", "frozen": False},
         "cam": PR.ARM_SPECS["cam"]}
# name: (spec key, phase-2 run prefix, target, phase-2 seeds, type, W, full)
CONFIGS = {
    "ppo-1e6-intake": ("ppo", "ppo", 1_000_000, (0, 1, 2), "intake", 16, True),
    "ppo-1e6-ignition": ("ppo", "ppo", 1_000_000, (0, 1, 2), "ignition", 16, True),
    "ppo_icm-1e6-thermal": ("ppo_icm", "ppo_icm", 1_000_000, (0, 1, 2), "thermal", 16, True),
    "wm_dreamer-1e6-mixing": ("wm_dreamer_p2hp", "wm_dreamer", 1_000_000, (0, 1, 2), "mixing", 16, True),
    "frozen-init-catalysis": ("frozen", "frozen", 0, (0, 1, 2), "catalysis", 16, True),
    "cam60-1e5-intake": ("cam", "cam60", 100_000, (0, 1), "intake", 8, True),
    "cam60-1e5-thermal": ("cam", "cam60", 100_000, (0, 1), "thermal", 8, True),
    "cam60-1e5-ignition-w4": ("cam", "cam60", 100_000, (0, 1), "ignition", 4, True),     # WS-REV's added case
    "wm_dreamer-defaults-init-intake": ("wm_dreamer", None, 0, (0, 1, 2), "intake", 16, True),   # registered hp
    # a VERIFIED verdict end to end through the learner process (WS-REV): the evidence-only scripted observation-only
    # intake policy against the random arm as its frozen control; development block 90200+
    "scripted-intake-verified": ("scripted_intake", None, 0, (0, 1, 2), "intake", 16, True),
}
FROZEN_SPEC = {"scripted-intake-verified": "random"}     # configuration -> the frozen control's spec key (else own)
DEV_START_OF = {"scripted-intake-verified": 90200}
SCALE = {"scale-ppo-1e6": ("ppo", "ppo", 1_000_000, (0, 1, 2), "intake"),
         "scale-cam60-1e5": ("cam", "cam60", 100_000, (0,), "intake")}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def blobs_of(prefix: str, target: int, seeds) -> tuple:
    out, sha = {}, {}
    for s in seeds:
        st = json.loads((P2_RUNS / f"{prefix}-s{s}" / "state.json").read_text())
        ck = next(c for c in st["checkpoints"] if target in c["targets"] and c.get("path"))
        b = Path(ck["path"]).read_bytes()
        if hashlib.sha256(b).hexdigest() != ck["checkpoint_sha256"]:
            raise RuntimeError(f"{prefix}-s{s}@{target}: bytes differ from the recorded sha256")
        out[int(s)], sha[int(s)] = b, ck["checkpoint_sha256"]
    return out, sha


def in_process_arm(spec, cfg, blobs, name):
    from crucible6.discovery.disc_verifier import ObjectArm
    from crucible6.discovery.v5 import arm_from_v5
    from crucible6.learners import arm_factory as AF
    if AF.path_of(spec) == "object":
        return ObjectArm(name, lambda s: AF.make(spec, cfg, s), blobs, tag=name)
    Ls = {}
    for s, b in blobs.items():
        L = AF.make(spec, cfg, s)
        L.load_checkpoint(b)
        Ls[s] = L
    return arm_from_v5(name, Ls, tag=name)


def init_blobs(spec, cfg, seeds):
    from crucible6.learners import arm_factory as AF
    return {int(s): AF.make(spec, cfg, s).save_checkpoint() for s in seeds}


def compare_eps(V1, V2) -> dict:
    keys1, keys2 = set(V1._ep), set(V2._ep)
    bad = []
    for k in sorted(keys1 & keys2, key=str):
        e1, e2 = V1._ep[k], V2._ep[k]
        if e1.checks != e2.checks:
            bad.append([str(k), "checks"])
        for f in e1.rec:
            if f not in e2.rec or e1.rec[f].dtype != e2.rec[f].dtype or not np.array_equal(e1.rec[f], e2.rec[f]):
                bad.append([str(k), f"rec.{f}"])
        for f in e1.world:
            if not np.array_equal(e1.world[f], e2.world[f]):
                bad.append([str(k), f"world.{f}"])
    return {"episodes": len(keys1), "same_keys": keys1 == keys2, "mismatches": bad[:50], "n_mismatches": len(bad)}


def run_config(name, out: Path) -> dict:
    from crucible6 import jaxb  # noqa: F401
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import levels as LV
    from crucible6.discovery import o2
    from crucible6.discovery.disc_study import release_jit_maps
    from crucible6.discovery.disc_verifier import DISC_D3_V3, DiscClaim, DiscVerifier, disc_protocol_sha256
    key, prefix, target, seeds, mtype, W, full = CONFIGS[name]
    spec = SPECS[key]
    start = DEV_START_OF.get(name, DEV_START)
    fresh, frec = DM.family_set(PR.TYPE_FAMILY[mtype], W, "val", start=start)
    novel, nrec = DM.family_set(PR.TYPE_FAMILY[mtype], W, "test-novel", start=start)
    cfg = fresh.cfg
    fkey = FROZEN_SPEC.get(name, key)
    fspec = SPECS[fkey]
    iblobs = init_blobs(spec, cfg, seeds)
    fblobs = init_blobs(fspec, cfg, seeds)
    if prefix is None:                         # no development checkpoint of this configuration: initial weights
        blobs, sha = dict(iblobs), {s: hashlib.sha256(b).hexdigest() for s, b in iblobs.items()}
    else:
        blobs, sha = blobs_of(prefix, target, seeds)
    tag_c, tag_i = f"{key}@{target}", f"{fkey}@init"
    fp = DM.fingerprint(frec[0])
    res = {"config": name, "spec": spec, "target": target, "phase2_runs": [f"{prefix}-s{s}" for s in seeds],
           "checkpoint_sha256": sha, "type": mtype, "W": W, "E": LV.VERIFIER["disc_episodes_per_world"],
           "T": cfg.horizon, "full": full, "dproto_sha256": disc_protocol_sha256(DISC_D3_V3),
           "levels_protocol_sha256": LV.protocol_sha256(), "worlds": {"fresh": fresh.content_sha256(),
                                                                       "novel": novel.content_sha256()},
           "dev_block_start": start, "frozen_spec": fspec}
    claim = f"o2eq-{name}"
    # in-process (calibrated) path
    t0, c0 = time.time(), time.process_time()
    from crucible6.discovery.registry import Registry
    regs = out / "registries" / name                  # a fresh, empty registry per path: novelty is a gating check
    V1 = DiscVerifier(cfg, fresh, frec, novel, nrec, dproto=DISC_D3_V3, registry=Registry(regs / "in_process"))
    r1 = V1.verify(DiscClaim(claim, "o2eq", fp, in_process_arm(spec, cfg, blobs, tag_c),
                             in_process_arm(fspec, cfg, fblobs, tag_i)), full=full)
    res["in_process"] = {"wall_s": time.time() - t0, "cpu_s": time.process_time() - c0, "verdict": r1["verdict"],
                         "rollouts": dict(V1.timing)}
    log(f"{name}: in-process {r1['verdict']} {res['in_process']['wall_s']:.0f}s")
    # separate learner process
    t0, c0 = time.time(), time.process_time()
    V2 = o2.O2DiscVerifier(cfg, fresh, frec, novel, nrec, dproto=DISC_D3_V3, registry=Registry(regs / "o2"))
    import contextlib
    with contextlib.ExitStack() as stack:
        proc = stack.enter_context(o2.LearnerProcess(cfg, spec))
        fproc = proc if fspec == spec else stack.enter_context(o2.LearnerProcess(cfg, fspec))
        r2 = V2.verify(DiscClaim(claim, "o2eq", fp, o2.remote_arm(tag_c, proc, blobs, tag=tag_c),
                                 o2.remote_arm(tag_i, fproc, fblobs, tag=tag_i)), full=full)
        st = proc.stats()
        tr = proc.transport()
    res["o2"] = {"wall_s": time.time() - t0, "cpu_s_evaluator": time.process_time() - c0,
                 "cpu_s_learner_process": st["cpu_s"], "learner_maxrss_kb": st["maxrss_kb"], "verdict": r2["verdict"],
                 "rollouts": dict(V2.timing), "transport": tr}
    log(f"{name}: O2 {r2['verdict']} {res['o2']['wall_s']:.0f}s")
    res["result_identical"] = o2.comparable(r1) == o2.comparable(r2)
    if not res["result_identical"]:
        a, b = o2.comparable(r1), o2.comparable(r2)
        res["result_diff_fields"] = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    res["episodes"] = compare_eps(V1, V2)
    res["bit_equivalent"] = bool(res["result_identical"] and res["episodes"]["same_keys"]
                                 and res["episodes"]["n_mismatches"] == 0)
    res["checks"] = {k: v.get("status") for k, v in r1["checks"].items()}
    res["maxrss_kb_evaluator"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (out / f"{name}.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    log(f"{name}: bit_equivalent={res['bit_equivalent']} episodes={res['episodes']['episodes']} "
        f"mismatches={res['episodes']['n_mismatches']}")
    release_jit_maps()
    return res


def run_scale(name, out: Path) -> dict:
    """Single rollouts at the registered block size (W = 64 worlds tiled E = 4, the horizon): per seed, the wall
    time of the in-process and the O2 rollout (each after a warm-up rollout of the same shapes), and bit identity."""
    from crucible6 import jaxb  # noqa: F401
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import o2
    from crucible6.discovery import rollout as RO
    from crucible6.discovery.disc_study import release_jit_maps
    from crucible6.learners import arm_factory as AF
    key, prefix, target, seeds, mtype = SCALE[name]
    spec = SPECS[key]
    ws, recs = DM.family_set(PR.TYPE_FAMILY[mtype], PR.W_BLOCK, "val", start=DEV_START)
    cfg = ws.cfg
    t = ws.tile(PR.EPISODES_D3)
    import jax.numpy as jnp
    det = DM.attributed_detector(cfg, heat_window=16)
    aux = {k: jnp.asarray(v) for k, v in DM.record_aux(recs * PR.EPISODES_D3, heat=True).items()}
    pad = t.padded()
    blobs, sha = blobs_of(prefix, target, seeds)
    rows = []
    path = AF.path_of(spec)
    with o2.LearnerProcess(cfg, spec) as proc:
        for s in seeds:
            lab = PR.d3_key_label(t.provenance["set_id"], f"{key}@{target}", s)
            row = {"seed": s}
            for which in (("warmup", "measure") if path == "fused" else ("measure",)):
                if path == "fused":
                    L = AF.make(spec, cfg, s)
                    L.load_checkpoint(blobs[s])
                    from crucible6.learners.interface import FrozenView
                    fv = FrozenView(L)
                    core = fv.fused_core()
                    t0 = time.time()
                    e1 = RO.run_episode(cfg, core, core.policy_params(fv.state), t, RO.policy_key(lab), padded=pad,
                                        detector=det, aux=aux)
                    w1 = time.time() - t0
                    pol = o2.RemoteFusedPolicy(proc, proc.load(s, blobs[s], "fused"), s)
                    t0 = time.time()
                    e2 = o2.run_split_episode(cfg, pol, t, RO.policy_key(lab), padded=pad, detector=det, aux=aux)
                    w2 = time.time() - t0
                else:
                    from crucible6.learners.interface import FrozenView
                    L = AF.make(spec, cfg, s)
                    L.load_checkpoint(blobs[s])
                    t0 = time.time()
                    e1 = RO.run_object_episode(cfg, FrozenView(L), t, padded=pad, detector=det, aux=aux, mode=PR.MODE)
                    w1 = time.time() - t0
                    del L
                    rl = o2.RemoteObjectLearner(proc, s, blobs[s])
                    t0 = time.time()
                    e2 = RO.run_object_episode(cfg, rl, t, padded=pad, detector=det, aux=aux, mode=PR.MODE)
                    w2 = time.time() - t0
                    rl.close()                  # CAM has nothing to compile: a single measured rollout per path
                same = all(np.array_equal(e1.rec[f], e2.rec[f]) for f in e1.rec) and \
                    all(np.array_equal(e1.world[f], e2.world[f]) for f in e1.world) and e1.checks == e2.checks
                row[which] = {"in_process_s": w1, "o2_s": w2, "identical": bool(same),
                              "decisions": int(t.__len__() * cfg.n_agents * cfg.horizon)}
                log(f"{name} seed {s} {which}: in-process {w1:.1f}s, O2 {w2:.1f}s, identical {same}")
                if path == "object":
                    break
            rows.append(row)
        tr = proc.transport()
        st = proc.stats()
    res = {"unit": name, "spec": spec, "target": target, "type": mtype, "W": PR.W_BLOCK, "E": PR.EPISODES_D3,
           "T": cfg.horizon, "actors": len(t) * cfg.n_agents, "checkpoint_sha256": sha, "rows": rows,
           "learner_process": {"cpu_s": st["cpu_s"], "maxrss_kb": st["maxrss_kb"], "wait_s": tr["wait_s"],
                               "bytes": tr["bytes"], "requests": tr["requests"]}}
    (out / f"{name}.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    release_jit_maps()
    return res


def summary(out: Path) -> dict:
    rows = {}
    for f in sorted(out.glob("*.json")):
        if f.name == "summary.json":
            continue
        d = json.loads(f.read_text())
        if "config" in d:
            rows[d["config"]] = {"bit_equivalent": d["bit_equivalent"], "verdict": d["in_process"]["verdict"],
                                 "episodes": d["episodes"]["episodes"], "mismatches": d["episodes"]["n_mismatches"],
                                 "wall_in_process_s": round(d["in_process"]["wall_s"], 1),
                                 "wall_o2_s": round(d["o2"]["wall_s"], 1),
                                 "rollouts": d["in_process"]["rollouts"]["rollouts"],
                                 "checks": d["checks"]}
        else:
            m = [r["measure"] for r in d["rows"] if "measure" in r]
            rows[d["unit"]] = {"identical": all(x["identical"] for x in m), "actors": d["actors"], "T": d["T"],
                               "in_process_s_per_rollout": float(np.mean([x["in_process_s"] for x in m])),
                               "o2_s_per_rollout": float(np.mean([x["o2_s"] for x in m]))}
    s = {"schema": "crucible6/p3b-o2-equivalence/v1", "development": True, "rows": rows,
         "all_bit_equivalent": all(r.get("bit_equivalent", r.get("identical")) for r in rows.values())}
    (out / "summary.json").write_text(json.dumps(s, indent=1, sort_keys=True))
    print(json.dumps(s, indent=1, sort_keys=True))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "summary"))
    ap.add_argument("--out", default="/workspace/crucible6-runs/p3b/o2-equivalence")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "summary":
        summary(out)
        return
    names = a.only.split(",") if a.only else list(CONFIGS) + list(SCALE)
    for n in names:
        if (out / f"{n}.json").exists():
            log(f"{n}: done already")
            continue
        (run_config if n in CONFIGS else run_scale)(n, out)
    summary(out)


if __name__ == "__main__":
    main()
