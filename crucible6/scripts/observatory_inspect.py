#!/usr/bin/env python
"""Record replays for the Observatory's discovery-replay viewer and world inspector (evaluator-side recorder).

    PYTHONPATH=src python scripts/observatory_inspect.py --out /workspace/crucible6-runs/obs/replays [--ticks 160]

Default set ("demo-level0"): ONE public level-0 development world (ladder.validation_seeds(0, ...)[index]; never a
sealed world), three policies on the SAME world (equivalent worlds for the side-by-side view):
  * the L1-C trained recurrent PPO checkpoint (learner seed 0; read-only, sha256 checked against its run's SHA256SUMS
    and the registry's L1-C results) - HISTORICAL learner, intake competence, not a discovery;
  * uniform random actions and WAIT-only - controls, not learners.
There are 0 verified discoveries, so no discovery replay exists; these are representative trajectories that
demonstrate the instrument. Run directories are only read, never written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

C6 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C6 / "src"))

L1C_RUN = Path("/workspace/crucible6-runs/l1c/run-A")
L1C_SEED = 0


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def l1c_checkpoint(log) -> tuple | None:
    """(cfg json, hp, ckpt bytes, provenance) of the L1-C seed-0 checkpoint, or None when it cannot be verified."""
    man_p = L1C_RUN / "manifest.json"
    ck = L1C_RUN / f"seed{L1C_SEED}" / "learner.msgpack"
    if not man_p.is_file() or not ck.is_file():
        log(f"L1-C checkpoint not found under {L1C_RUN}; skipping the learner trajectory")
        return None
    man = json.loads(man_p.read_text())
    sums = {}
    for line in (L1C_RUN / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            h, rel = line.split(None, 1)
            sums[rel.strip()] = h
    data = ck.read_bytes()
    h = hashlib.sha256(data).hexdigest()
    rel = f"seed{L1C_SEED}/learner.msgpack"
    reg = json.loads((C6 / "docs" / "EXPERIMENT_REGISTRY.json").read_text())
    l1c = next(e for e in reg["experiments"] if e["id"] == "L1-C-L0-ppo_rnn-intake-v1")
    reg_sha = {c["seed"]: c["sha256"] for c in l1c["results"][-1]["config"]["checkpoints"]}.get(L1C_SEED)
    if sums.get(rel) != h or reg_sha != h:
        log(f"L1-C checkpoint sha256 {h[:12]} does not match SHA256SUMS ({str(sums.get(rel))[:12]}) / registry "
            f"({str(reg_sha)[:12]}); skipping")
        return None
    prov = {"run_id": man.get("run_id"), "commit": man.get("commit"), "checkpoint_sha256": h,
            "verified_against": ["run SHA256SUMS", "EXPERIMENT_REGISTRY L1-C results"],
            "agent_steps": man.get("budget", {}).get("agent_steps_per_seed"), "signal_mode": man.get("signal_mode")}
    return json.dumps(man["config"]), man["ppo"], data, prov


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/workspace/crucible6-runs/obs/replays")
    ap.add_argument("--ticks", type=int, default=160)
    ap.add_argument("--world-index", type=int, default=0, help="index into ladder.validation_seeds(0, ...)")
    ap.add_argument("--no-learner", action="store_true")
    a = ap.parse_args(argv)
    from crucible6 import gen
    from crucible6.config import WorldConfig
    from crucible6.env import ladder
    from crucible6.visualization import trajectory_replay as TR
    log = lambda m: print(m, flush=True)  # noqa: E731
    ck = None if a.no_learner else l1c_checkpoint(log)
    cfg = WorldConfig.from_json(ck[0]) if ck else ladder.level_cfg(0)
    seed = ladder.validation_seeds(0, a.world_index + 1)[a.world_index]
    params, state0, rep, used = gen.generate_admitted(cfg, int(seed))
    world = {"description": f"level-0 configuration, public ladder validation world #{a.world_index} (development; "
                            f"never sealed); world id sha256:{hashlib.sha256(str(used).encode()).hexdigest()[:12]}",
             "family": "ladder level 0", "split": "validation", "config_sha256":
             hashlib.sha256(cfg.to_json().encode()).hexdigest()}
    policies = []
    if ck:
        policies.append(("l1c-ppo-s0", TR.PPOCheckpoint(cfg, L1C_SEED, ck[2], ck[1]),
                         {"description": "ppo_rnn, L1-C seed 0, 50.1M agent-steps (intake signal, level 0)",
                          "family": "ppo_rnn", **ck[3]},
                         "HISTORICAL learner (L1-C, intake competence; not a discovery)"))
    policies.append(("random-s0", TR.RandomActions(cfg, 0), {"description": "uniform random actions", "family":
                                                              "random"}, "control (not a learner)"))
    policies.append(("wait-only", TR.WaitOnly(cfg), {"description": "WAIT-only", "family": "wait_only"},
                     "control (not a learner)"))
    replays = []
    for rid, pol, learner, label in policies:
        rec = TR.TrajectoryRecorder(cfg, params, replay_id=rid, title=f"{rid} on level-0 validation world "
                                    f"#{a.world_index}", label=label, learner=learner, world=world)
        replays.append(TR.rollout(cfg, params, state0, pol, a.ticks, rec, signal_mode="intake"))
        log(f"{rid}: {replays[-1]['meta']['n_ticks']} ticks")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"demo-level0-w{a.world_index}.html"
    page = TR.viewer_html(replays, "Crucible replay and world inspector: level-0 demonstration (0 discoveries)")
    (out / name).write_text(page)
    idx_p = out / "index.json"
    idx = json.loads(idx_p.read_text()) if idx_p.is_file() else {"replays": []}
    idx["replays"] = [x for x in idx["replays"] if x.get("file") != name] + [{
        "file": name, "title": f"Level-0 world #{a.world_index}: L1-C PPO vs random vs WAIT-only (side by side)",
        "label": "representative trajectories; HISTORICAL learner and controls; no discovery",
        "sha256": hashlib.sha256(page.encode()).hexdigest(), "ticks": a.ticks}]
    idx_p.write_text(json.dumps(idx, indent=1, sort_keys=True) + "\n")
    log(f"wrote {out / name} ({len(page):,} bytes)")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.exit(main())
