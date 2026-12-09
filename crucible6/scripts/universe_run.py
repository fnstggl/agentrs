"""Mode B persistent Universe: command-line driver (docs/UNIVERSE_MODE_B.md).

    cd crucible6
    PYTHONPATH=src python scripts/universe_run.py create --dir D --preset demo --seed 7 --experiment-id X
    PYTHONPATH=src python scripts/universe_run.py run --dir D --until 524288 --wall-limit 10800 --disk-cap-gb 1.8
    PYTHONPATH=src python scripts/universe_run.py status --dir D
    PYTHONPATH=src python scripts/universe_run.py verify --dir D --from-checkpoint -2 [--backend ref]
    PYTHONPATH=src python scripts/universe_run.py branch --dir D --checkpoint -3 --artifact oldest --mode excise \\
        --horizon 512 --policy frozen --name cf1
    PYTHONPATH=src python scripts/universe_run.py summary --dir D

`run` is resumable: re-invoking the same command after a kill continues bit-identically from the last joint
checkpoint. Run it under `taskset -c <lane>` with bounded threads, `nice`, and an outer `timeout`.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path


def _env_threads():
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")


def preset_spec(name: str, seed: int, experiment_id: str, backend: str | None):
    from crucible6.universe import UniverseSpec, default_world_config, generated_world
    if name == "demo":
        return UniverseSpec(world=generated_world(default_world_config(), seed),
                            slots=("ppo",) * 4 + ("random",) * 2, newborn="inherit", signal="viability",
                            learner_seed=seed, rollout=64, epoch_ticks=1024, checkpoint_every=16384,
                            chunk_ticks=1024, ppo={"hidden": 64, "conv_channels": 16, "vec_hidden": 64},
                            backend=backend or "jaxb", trace_level=1, experiment_id=experiment_id,
                            keep_last=2, keep_every_ticks=131072)
    if name == "smoke":
        from crucible6.config import M3Config
        cfg = default_world_config(height=12, width=12, n_agents=3, m3=M3Config(respawn=True, respawn_delay=8))
        return UniverseSpec(world=generated_world(cfg, seed), slots=("ppo", "ppo", "random"), learner_seed=seed,
                            rollout=16, epoch_ticks=64, checkpoint_every=256, chunk_ticks=64,
                            ppo={"hidden": 16, "conv_channels": 4, "vec_hidden": 16}, backend=backend or "ref",
                            experiment_id=experiment_id, keep_last=2, keep_every_ticks=1024)
    raise SystemExit(f"unknown preset {name!r} (demo, smoke)")


def cmd_create(a):
    from crucible6.universe import Universe
    spec = preset_spec(a.preset, a.seed, a.experiment_id, a.backend)
    u = Universe.create(a.dir, spec)
    print(json.dumps({"created": str(a.dir), "universe": u.run_id, "spec_sha256": u.spec_sha,
                      "world": u.world_info}, indent=1))
    u.close()


def _ranges(cpus) -> str:
    cpus, out = sorted(cpus), []
    for c in cpus:
        if out and c == out[-1][1] + 1:
            out[-1][1] = c
        else:
            out.append([c, c])
    return ",".join(f"{a}-{b}" if a != b else f"{a}" for a, b in out)


def resume_command() -> str:
    """The exact command that resumes this run: working directory, bounded-thread environment, CPU lane, nice,
    interpreter and arguments (detached with nohup setsid; add an outer `timeout` as the original launch had)."""
    import os
    env = " ".join(f"{k}={shlex.quote(os.environ.get(k, ''))}" for k in
                   ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "XLA_FLAGS", "CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS",
                    "PYTHONPATH"))
    lane = _ranges(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    pre = f"taskset -c {lane} " if lane else ""
    return ("cd " + shlex.quote(str(Path(__file__).resolve().parents[1])) + f" && {env} nohup setsid {pre}nice -n 10 "
            + " ".join(shlex.quote(x) for x in [sys.executable, *sys.argv]) + " &")


def cmd_run(a):
    from crucible6.universe import Universe
    u = Universe.open(a.dir)
    u.resume_command = resume_command()
    t0 = time.monotonic()
    try:
        status = u.run(a.until, wall_limit_s=a.wall_limit,
                       disk_cap_bytes=None if a.disk_cap_gb is None else int(a.disk_cap_gb * 2 ** 30),
                       min_free_bytes=None if a.min_free_gb is None else int(a.min_free_gb * 2 ** 30))
        if status == "paused" and a.finish:
            u.finish(reason=f"tick target {a.until} reached")
            status = "completed"
    finally:
        u.close()
    print(json.dumps({"status": status, "tick": u.tick, "wall_s": round(time.monotonic() - t0, 1)}))


def cmd_status(a):
    print((Path(a.dir) / "universe_state.json").read_text())


def cmd_verify(a):
    from crucible6.kernel.store import RunStore
    from crucible6.universe import MAIN, make_step
    with RunStore(Path(a.dir) / "store", MAIN) as st:
        ck = st.checkpoints()
        c = ck[a.from_checkpoint]
        t = time.monotonic()
        st.replay(c["state_sha"], st.head_tick, step_fn=make_step(st.cfg, a.backend))
        print(json.dumps({"from_tick": c["tick"], "to_tick": st.head_tick, "backend": a.backend,
                          "verified": st.last_replay, "wall_s": round(time.monotonic() - t, 1)}))


def cmd_branch(a):
    from crucible6.universe.branch import Evaluator
    ev = Evaluator(a.dir)
    c = ev.checkpoints()[a.checkpoint]
    if a.artifact == "oldest":
        ts = ev.tracker_state(c["state_sha"])
        live = ts.live_ids()
        if not live:
            raise SystemExit("no live artifact at that checkpoint")
        aid = min(live, key=lambda i: (ts.info[i].created, i))
    else:
        aid = int(a.artifact)
    iv = {"kind": "removal", "mode": a.mode, "artifact_id": aid}
    rep = ev.compare(c["state_sha"], iv, horizon=a.horizon, policy=a.policy, name=a.name)
    keep = {k: rep[k] for k in ("policy", "horizon", "t0", "intervention", "first_divergence_tick",
                                "effects_factual_minus_counterfactual", "evaluation_transitions")}
    keep["probe_sink"] = rep["counterfactual"]["probe_sink"]
    keep["branch_runs"] = [rep["factual"]["run_id"], rep["counterfactual"]["run_id"]]
    keep["frozen_knowledge_unchanged"] = [rep["factual"]["frozen_knowledge_unchanged"],
                                          rep["counterfactual"]["frozen_knowledge_unchanged"]]
    out = Path(a.dir) / "branches" / f"{a.name}.report.json"
    out.write_text(json.dumps(keep, indent=1, sort_keys=True, default=str))
    print(json.dumps(keep, indent=1, sort_keys=True, default=str))


def cmd_summary(a):
    root = Path(a.dir)
    lines = [json.loads(x) for x in (root / "telemetry" / "universe_epochs.jsonl").read_text().splitlines() if x]
    if not lines:
        raise SystemExit("no epoch lines yet")
    first, last = lines[0], lines[-1]
    out = {"label": "ENGINEERING EVIDENCE (mechanics only; not learning evidence)",
           "epochs": len(lines), "ticks": last["end_tick"],
           "cumulative": last["experience"]["cumulative"],
           "births": sum(x["population"]["births"] for x in lines),
           "deaths": sum(x["population"]["deaths"] for x in lines),
           "alive_mean_first_last": [first["population"]["alive_mean"], last["population"]["alive_mean"]],
           "artifacts_live_first_last": [(first.get("artifacts") or {}).get("live"),
                                         (last.get("artifacts") or {}).get("live")],
           "artifacts_oldest_age_last": ((last.get("artifacts") or {}).get("age_ticks") or {}).get("max"),
           "record_cells_last": last["inscriptions"].get("record_cells"),
           "marked_cells_last": last["inscriptions"].get("marked_cells"),
           "matter_displaced_l1_last": last["modification"]["matter_displaced_l1"],
           "reactions_total": [sum(x["reactions"]["spontaneous"] for x in lines),
                               sum(x["reactions"]["agent_catalysed"] for x in lines)],
           "symbols_sent_total": sum(x["communication"]["symbols_sent"] for x in lines),
           "transmission_total": {k: sum(x["transmission"][k] for x in lines) for k in last["transmission"]},
           "learner_updates_total": sum(x["learners"]["updates"] for x in lines),
           "reward_mean_first_last": [first["learners"]["metrics_mean"].get("declared_reward_mean"),
                                      last["learners"]["metrics_mean"].get("declared_reward_mean")]}
    print(json.dumps(out, indent=1, sort_keys=True, default=str))


def main(argv=None):
    _env_threads()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--dir", type=Path, required=True)
    c.add_argument("--preset", default="demo")
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--experiment-id", default="")
    c.add_argument("--backend", choices=("ref", "jaxb"), default=None)
    r = sub.add_parser("run")
    r.add_argument("--dir", type=Path, required=True)
    r.add_argument("--until", type=int, required=True)
    r.add_argument("--wall-limit", type=float, default=None)
    r.add_argument("--disk-cap-gb", type=float, default=None)
    r.add_argument("--min-free-gb", type=float, default=15.0)
    r.add_argument("--finish", action="store_true")
    s = sub.add_parser("status")
    s.add_argument("--dir", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--dir", type=Path, required=True)
    v.add_argument("--from-checkpoint", type=int, default=-2)
    v.add_argument("--backend", choices=("ref", "jaxb"), default="ref")
    b = sub.add_parser("branch")
    b.add_argument("--dir", type=Path, required=True)
    b.add_argument("--checkpoint", type=int, default=-2)
    b.add_argument("--artifact", default="oldest")
    b.add_argument("--mode", default="excise")
    b.add_argument("--horizon", type=int, default=512)
    b.add_argument("--policy", choices=("recorded", "frozen", "wait"), default="frozen")
    b.add_argument("--name", required=True)
    m = sub.add_parser("summary")
    m.add_argument("--dir", type=Path, required=True)
    a = p.parse_args(argv)
    {"create": cmd_create, "run": cmd_run, "status": cmd_status, "verify": cmd_verify, "branch": cmd_branch,
     "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
