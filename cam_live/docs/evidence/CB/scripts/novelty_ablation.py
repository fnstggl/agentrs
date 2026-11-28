"""CPU diagnostic (tiny backbone, LabWorld): does the outcome-novelty factor change behaviour? Paired arms (same seed,
same id salt), rule backbone_prior, novelty on vs off; identical re-executions whose earlier execution returned the
same result. Debug scale: implementation / causal-influence check only, not evidence of competence."""
import json, sys, tempfile
sys.path.insert(0, "/workspace/camlive/cam_live/tests/integration")
from cam_live.agent import CamLiveAgent
from cam_live.contracts import SimClock
from cam_live.diagnostics.world import LabVerifier, LabWorld, lab_task
from cam_live.predict.candidates import content_key
from int_helpers import DriverState, agent_config, drive, lab_config

def arm(seed, novelty, n=20):
    clock = SimClock()
    a = CamLiveAgent(agent_config(seed=seed, selection_rule="backbone_prior", novelty=novelty, id_salt=f"nov-{seed}",
                                  experiment_rate=0.0), tempfile.mkdtemp(), clock=clock)
    try:
        world = LabWorld(lab_config(300 + seed, target=30), clock)
        ver = LabVerifier(world)
        a.attach_verifier(ver)
        task = lab_task(world, f"nov_{seed}")
        a.set_objective(task)
        drive(a, world, clock, ver, DriverState(), n)
        recs = [r for r in a.store.trajectory(task.objective_id) if r.decision is not None]
        seen, same, ident = {}, 0, 0
        for r in recs:
            k = content_key(r.decision.chosen)
            sig = a.result_signature(r.result)
            if k in seen:
                ident += 1
                same += int(sig in seen[k])
            seen.setdefault(k, set()).add(sig)
        ops = {}
        for r in recs:
            ops[r.decision.chosen.operation] = ops.get(r.decision.chosen.operation, 0) + 1
        return {"identical_repeats": ident, "repeats_with_nothing_new": same, "distinct_actions": len(seen),
                "ops": ops, "verified": float(ver.verify(task).value), "pool": list(a.novelty_pool)}
    finally:
        a.close()

out = {}
seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2]
for seed in seeds:
    out[seed] = {"on": arm(seed, True), "off": arm(seed, False)}
    print(seed, json.dumps(out[seed]), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
