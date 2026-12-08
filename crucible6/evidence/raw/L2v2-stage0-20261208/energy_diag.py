"""L2 v2 stage-0 diagnostic (reported, never gating; DEVELOPMENT DATA ONLY): energy spent per agent-tick by category
and ticks alive per agent-episode, on the 59 filtered training worlds (v2-feasibility/1), for random (evalx.l2
RandomActor), the C1 / C2 stage-0 learners at their final snapshots and C1 at initialisation. One 512-tick episode
per world on the reference backend. The accounting is WS-CD's l2_diag Q2 loop (scripts/l2_diag.py q2_world),
reproduced here with the actor as a parameter (q2_world hard-codes v1's A1 learner).

    python energy_diag.py OUT.json   (PYTHONPATH=<worktree>/crucible6/src:<worktree>/crucible6/scripts; taskset)
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

R = Path("/workspace/crucible6-runs/l2v2-stage0")
W = Path("/workspace/agentrs-wt-c6-l2v2/crucible6")
REC = W / "evidence/raw/L2-CD-filter-20261208/filter_record.json"
ACTORS = ("random", "C1_final", "C2_final", "C1_init")


def actor_of(which, cfg):
    from crucible6.evalx.l2 import rollout as RO
    if which == "random":
        return RO.RandomActor(cfg, 0)
    import l2_train as T
    run, f = {"C1_final": ("C1", "final.msgpack"), "C2_final": ("C2", "final.msgpack"),
              "C1_init": ("C1", "init.msgpack")}[which]
    m = json.loads((R / run / "meta.json").read_text())
    PL = T.make_learner(cfg, m["arm"], m["seed"], m["planned_updates"], m["population"], m.get("hp_overrides", {}),
                        (m.get("prediction") or {}).get("window_stride", 1), m.get("sym_silence_bias", 0.0),
                        bool(m.get("count_bonus")))
    return RO.LearnerActor(PL, PL.load((R / run / f).read_bytes()), 0)


def world(args):
    which, i = args
    from crucible6 import schema
    from crucible6.env.signals import intake_energy
    from crucible6.evalx.l2 import rollout as RO
    from crucible6.gen.l2 import family_config_l2
    import l2_diag as D
    cfg = family_config_l2("M4-thermal-L2")
    params, state0, _ = D.load_world(cfg, "train", i)
    actor = actor_of(which, cfg)
    table = np.asarray(schema.action_cost_table(cfg))
    heat = schema.a_heat(cfg)
    s = {k: np.array(v, copy=True) for k, v in state0.items()}
    o = RO.learner_obs(cfg, params, s)
    A = cfg.n_agents
    acc = {k: np.zeros(A) for k in ("ticks", "basal", "action_cost", "heat_moved", "utter", "credited", "other")}
    for t in range(512):
        if not np.any(np.asarray(s["agent_alive"]) > 0):
            break
        a, u = actor.act(t, o, t == 0)
        s2, ev = RO.step(cfg, params, s, a, u)
        for j in range(A):
            if int(s["agent_alive"][j]) == 0:
                continue
            e_prev = int(s["agent_energy"][j])
            basal = min(cfg.basal_cost, e_prev)
            c = int(table[int(a[j])])
            cost = c if e_prev - basal >= c else 0
            hm = min(cfg.heat_units, e_prev - basal - cfg.heat_cost) if (int(a[j]) == heat and
                                                                        int(s2["agent_last_ok"][j])) else 0
            ut = int((np.asarray(s2["agent_utter"][j]) > 0).sum()) * cfg.m3.utter_cost
            cred = int(intake_energy(np, cfg, s, s2)[j])
            de = int(s2["agent_energy"][j]) - e_prev
            acc["ticks"][j] += 1
            acc["basal"][j] += basal
            acc["action_cost"][j] += cost
            acc["heat_moved"][j] += hm
            acc["utter"][j] += ut
            acc["credited"][j] += cred
            acc["other"][j] += de - (cred - basal - cost - hm - ut)
        s = s2
        o = RO.learner_obs(cfg, params, s)
    return which, i, {k: v.tolist() for k, v in acc.items()}


def main():
    rec = json.loads(REC.read_text())
    kept = [int(r["index"]) for r in rec["worlds"] if r["split"] == "train" and r.get("kept")]
    jobs = [(w, i) for w in ACTORS for i in kept]
    with mp.get_context("spawn").Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p:
        rows = p.map(world, jobs, chunksize=1)
    out = {"note": "DEVELOPMENT DATA ONLY; reported, never gating (EL_L2v2_proposal section 5)",
           "worlds": "the 59 v2-feasibility/1 training worlds", "episode_ticks": 512, "actors": {}}
    for w in ACTORS:
        acc = {}
        for which, i, a in rows:
            if which != w:
                continue
            for k, v in a.items():
                acc.setdefault(k, []).extend(v)
        ticks = np.asarray(acc["ticks"])
        tot = ticks.sum()
        per_tick = {k: float(np.sum(acc[k]) / tot) for k in acc if k != "ticks"}
        spent = per_tick["basal"] + per_tick["action_cost"] + per_tick["heat_moved"] + per_tick["utter"]
        out["actors"][w] = {"agent_episodes": int(ticks.size), "ticks_alive_mean": float(ticks.mean()),
                            "per_agent_tick": per_tick, "spent_per_tick": spent,
                            "utter_share_of_spending": per_tick["utter"] / spent if spent else 0.0,
                            "agent_episodes_with_positive_credit": int(np.sum(np.asarray(acc["credited"]) > 0))}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print(json.dumps({w: {"ticks": round(v["ticks_alive_mean"], 1), "utter": round(v["per_agent_tick"]["utter"], 4),
                          "spent": round(v["spent_per_tick"], 3)} for w, v in out["actors"].items()}))


if __name__ == "__main__":
    main()
