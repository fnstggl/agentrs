"""Synthetic run records for Observatory tests ONLY (tests/test_obs_*.py). These numbers are test fixtures: they are
never written under crucible6/reports/ and never shown on a production dashboard."""
from __future__ import annotations

from crucible6.telemetry import RunRecordWriter, experience_block, not_measured_block

FIXTURE_COMMIT = "0" * 40
FIXTURE_SHA = "a" * 64


def run_start(experiment_id="FIXTURE-exp", condition="ppo", learner="ppo_rnn", seed=0, phase="test",
              world_family="FIXTURE-A", version=1, budget=4000):
    """run_start fields: the v1 set (as WS-LI's harness writes them) plus, for version 2, the optional v2 fields."""
    f = {"path": "fused", "architecture": {"learner": learner, "contract_version": "v5", "declared_priors": {},
                                           "parameter_count": 1000, "external_memory": None,
                                           "training_mechanisms": [], "compute_counters": {}, "capabilities": [],
                                           "trains": True},
         "learner": learner, "learner_seed": seed, "configuration": {"fixture": True},
         "run_config": {"run_id": "x", "max_transitions": budget, "world_id": world_family,
                        "world_distribution": {"family": world_family, "split": "train", "n_worlds": 8},
                        "development": True, "experiment_id": experiment_id, "extra": {}},
         "environment": {"n_worlds": 8}, "budget_targets": [1000, 3000], "experience_prior": None,
         "pretraining": None, "not_measured": not_measured_block(), "not_measured_status": "NOT_MEASURED",
         "source_commit": FIXTURE_COMMIT, "worktree_dirty": False, "versions": {}, "hardware": {}}
    if version >= 2:
        f.update(phase=phase, condition=condition, track="A", discovery_protocol=True)
    return f


def snapshot(n: int, i: int, seed: int = 0, world_family="FIXTURE-A") -> dict:
    exp = experience_block(run={"environment_ticks": n // 4, "agent_environment_transitions": n,
                                "gradient_updates": i * 10}, world_id=world_family)
    comp = {"cpu_seconds": float(i * 30 + seed), "cpu_seconds_children": 0.0, "gpu_seconds": 0.0,
            "wall_clock_seconds": float(i * 10), "peak_rss_bytes": 10_000_000, "training_flops": None,
            "inference_flops": None, "planning_flops": None, "flops_method": None}
    return {"experience": exp, "compute": comp}


def write_fixture_run(path, run_id="fx-ppo-s0", seed=0, learner="ppo_rnn", condition="ppo", end=True, n_ckpt=4,
                      discover_at=None, experiment_id="FIXTURE-exp", world_ids=("w0", "w1", "w2"), version=2):
    """A small complete (or, with end=False, in-progress) run: progress, checkpoint and evaluation records."""
    w = RunRecordWriter(path, run_id, durable=False, schema_version=version)
    w.write("run_start", **run_start(experiment_id, condition, learner, seed, version=version))
    for i in range(1, n_ckpt + 1):
        n = 1000 * i
        snap = snapshot(n, i, seed)
        w.write("progress", training_metrics={"loss": 1.0 / i, "entropy": 2.0}, **snap)
        w.write("checkpoint", targets=[n], agent_environment_transitions=n, lifetime_transitions=n,
                learner_updates=i, checkpoint_sha256=FIXTURE_SHA, bytes=10, path=None, **snap)
        score = float(i * (seed + 1))
        ev = {"checkpoint_sha256": FIXTURE_SHA, "eval_set_id": "FIXTURE-A/validation", "evaluation_transitions": 300,
              "evaluation_environment_ticks": 75, "n_steps": 75, "n_episodes": 1, "metrics": {"score": score},
              "frozen": True, "at_agent_environment_transitions": n, "targets": [n]}
        if version >= 2:
            ev.update(kind="competence", evaluation_distribution={"family": "FIXTURE-A", "split": "validation",
                                                                  "n_worlds": len(world_ids)},
                      per_world=[{"world_id": wid, "n_episodes": 2, "metrics": {"score": score + j}}
                                 for j, wid in enumerate(world_ids)])
        w.write("evaluation", **ev, **snap)
        if discover_at is not None and i == discover_at:
            w.write("discovery_ref", discovery_id=f"{run_id}-d1", store="verified", level="D2",
                    verification_status="verified", mechanism_fingerprint="fp-fixture", registry_path=None,
                    verification_interval=[n - 1000, n])
    if end:
        w.write("run_end", termination_reason="budget", steady_active_transitions_per_s=100.0, chunks=n_ckpt,
                censored_targets=[], budget_targets=[1000, 3000], unreached_targets=[], **snap)
    w.close()
    return path
