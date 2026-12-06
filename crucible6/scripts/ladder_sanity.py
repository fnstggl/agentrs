#!/usr/bin/env python
"""Pipeline sanity checks for the learnability ladder (DIAGNOSTICS ONLY: designer rewards, never used in experiments).

Through the real path (generated worlds -> jaxb VecEnv -> env.observe -> PPO-RNN with the L1-A hyperparameters):
  A. reward = 1 for a fixed action (EMIT symbol 0): must be learned within a few hundred thousand steps;
  B. reward = 1 for a successful GRASP (needs perception of matter in the front cell and the right species);
  C. reward = 1 for a successful REACT (needs GRASP of reactants first: a two-step sequence);
  D. advantage scaling of rare large viability rewards: with the initial policy on level-0 worlds, normalised GAE
     advantages of steps whose REACT released energy vs all other steps; and the value-clip effect (critic error).

    python crucible6/scripts/ladder_sanity.py [--updates 30] [--devices 4] [--out file.json]
"""
from __future__ import annotations

import os
import sys

_ND = int(sys.argv[sys.argv.index("--devices") + 1]) if "--devices" in sys.argv else 4
if _ND > 1:
    os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={_ND} " + os.environ.get("XLA_FLAGS", "")

import argparse  # noqa: E402
import json  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

if _ND > 1:
    try:
        jax.config.update("jax_num_cpu_devices", _ND)
    except Exception:
        pass

import l1_common as C  # noqa: E402
import ladder_pools  # noqa: E402

from crucible6 import schema  # noqa: E402
from crucible6.env import VecEnv  # noqa: E402
from crucible6.learn import PPOHParams, PPORNN, RandomPolicy  # noqa: E402
from crucible6.learn.ppo_rnn import compute_gae  # noqa: E402
from crucible6.learn.train import FusedTrainer, make_rollout, rollout_metrics  # noqa: E402


def with_reward(fe, fn):
    """Replace the environment signal by a designer reward fn(actions, next_obs, info) (diagnostic only)."""
    def step(es, actions):
        es2, obs, r, done, info = fe.step(es, actions)
        return es2, obs, fn(actions, obs, info) * info["valid"].astype(jnp.float32), done, info
    return fe._replace(step=step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=30)
    ap.add_argument("--devices", type=int, default=4)
    ap.add_argument("--out", default="/workspace/crucible6-runs/ladder/sanity.json")
    ap.add_argument("--only-E", action="store_true", help="run only check E (chemical-energy designer reward)")
    ap.add_argument("--e-updates", type=int, default=190)
    a = ap.parse_args()
    if a.only_E:
        return check_e(a)
    cfg = C.CFG
    vf = {n: i for i, n in enumerate(schema.obs_vec_fields(cfg))}
    la0, ok_i = vf["last_action_0"], vf["last_ok"]
    K = cfg.chemistry.n_species
    grasp_ids = [schema.a_grasp(cfg, k) for k in range(K)]
    emit0, react = schema.a_emit(cfg, 0), schema.a_react(cfg)
    rewards = {
        "A_fixed_action_EMIT0": lambda act, obs, info: (act == emit0).astype(jnp.float32),
        "B_successful_GRASP": lambda act, obs, info: obs["vec"][..., [la0 + g for g in grasp_ids]].sum(-1) * obs["vec"][..., ok_i],
        "C_successful_REACT": lambda act, obs, info: obs["vec"][..., la0 + react] * obs["vec"][..., ok_i],
    }
    train_pool, _ = ladder_pools.pools(3)
    hp = PPOHParams(**C.PPO, anneal_updates=0)
    out = {"note": "designer rewards through the real VecEnv/observe/PPO path (diagnostic only)", "updates": a.updates,
           "agent_steps_per_update": hp.n_steps * 64 * cfg.n_agents}
    for name, fn in rewards.items():
        E = VecEnv(cfg, "jax", n_worlds=64 // a.devices, mode=C.MODE, pool=train_pool, horizon=C.HORIZON)
        fe = with_reward(E.functional(), fn)
        R = RandomPolicy(cfg, 0)
        rnd = rollout_metrics(fe, R, R.init(), 4, hp.n_steps, jax.random.PRNGKey(3), jax.random.PRNGKey(4))
        L = PPORNN(cfg, 0, hp=hp)
        _, _, curve = FusedTrainer(fe, L, chunk=10, n_devices=a.devices).run(L.init(), a.updates, jax.random.PRNGKey(1),
                                                                             jax.random.PRNGKey(2))
        out[name] = {"random_reward_per_step": float(np.mean([m["reward_mean"] for m in rnd])),
                     "trained_reward_per_step_by_update": [round(c["reward_mean"], 4) for c in curve],
                     "final_entropy": curve[-1]["entropy"]}
        print(name, out[name]["random_reward_per_step"], out[name]["trained_reward_per_step_by_update"][::5],
              out[name]["trained_reward_per_step_by_update"][-1], flush=True)

    # D: advantage scaling of rare large viability rewards (initial policy, level-0 worlds, 1 device)
    tr0, _ = ladder_pools.pools(0)
    cfg0 = tr0.cfg
    E0 = VecEnv(cfg0, "jax", n_worlds=64, mode=C.MODE, pool=tr0, horizon=C.HORIZON)
    fe0 = E0.functional()
    L = PPORNN(cfg0, 0, hp=hp)
    ls = L.init()
    N = 64 * cfg0.n_agents
    es, obs = fe0.reset(jax.random.PRNGKey(0))
    carry = (es, obs, jnp.ones((N,), bool), L.initial_hidden(N), jax.random.PRNGKey(1))
    ro = jax.jit(make_rollout(fe0, L, 512, keep_obs=False))
    (_, obs2, first, hidden, _), tr = ro(ls["params"], carry)
    fo = {k: v.reshape((N,) + v.shape[2:]) for k, v in obs2.items()}
    lastv = L.policy_value(ls["params"], hidden, fo, first)
    adv, tgt = compute_gae(tr["reward"], tr["value"], tr["done"], lastv, hp.gamma, hp.gae_lambda)
    valid = np.asarray(tr["valid"])
    a_np, r_np = np.asarray(adv), np.asarray(tr["reward"])
    advn = (a_np - a_np[valid].mean()) / (a_np[valid].std() + 1e-8)
    react_gain = (np.asarray(tr["action"]) == react) & (r_np > 0) & valid
    other = valid & ~react_gain
    out["D_advantage_scaling"] = {
        "steps": int(valid.sum()), "exothermic_react_steps": int(react_gain.sum()),
        "reward_at_react_gain_mean": float(r_np[react_gain].mean()) if react_gain.any() else None,
        "reward_other_mean": float(r_np[other].mean()), "reward_other_std": float(r_np[other].std()),
        "normalised_adv_at_react_gain_mean": float(advn[react_gain].mean()) if react_gain.any() else None,
        "normalised_adv_other_mean": float(advn[other].mean()), "normalised_adv_other_std": float(advn[other].std()),
        "frac_react_gain_with_adv_above_2sd": float((advn[react_gain] > 2).mean()) if react_gain.any() else None,
        "value_init_mean": float(np.asarray(tr["value"])[valid].mean()),
        "return_target_mean": float(np.asarray(tgt)[valid].mean()),
        "note": "value clipping (clip_eps 0.2 around the stored values) bounds how far the critic can move per update "
                "on returns of order -18 (E0/16); the critic therefore starts with large errors that dominate "
                "early advantages (see explained variance in the curves)"}
    print("D", json.dumps(out["D_advantage_scaling"]), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


def check_e(a):
    """E: level-0 worlds, reward = this tick's NET chemical energy / 16 (designer reward without upkeep or action
    costs). If PPO learns targeted grasp -> REACT here but not under the viability signal, the viability failure is
    the cost structure (WAIT attractor), not credit assignment or perception."""
    tr0, va0 = ladder_pools.pools(0)
    cfg0 = tr0.cfg
    hp = PPOHParams(**C.PPO, anneal_updates=a.e_updates)
    E = VecEnv(cfg0, "jax", n_worlds=64 // a.devices, mode=C.MODE, pool=tr0, horizon=C.HORIZON)
    fe = with_reward(E.functional(), lambda act, obs, info: info["chem_step"] / 16.0)
    L = PPORNN(cfg0, 0, hp=hp)
    ls, _, curve = FusedTrainer(fe, L, chunk=10, n_devices=a.devices).run(
        L.init(), a.e_updates, jax.random.PRNGKey(1), jax.random.PRNGKey(2),
        log=lambda r: print(f"E update {r['update']} chem {r.get('ep_chem_net')} len {r.get('ep_len')} "
                            f"react {r.get('ep_react_ok')} ent {r['entropy']:.3f}", flush=True))
    from crucible6.learn.train import make_evaluator
    from l1_run import WaitOnly, evaluate_policy, summarize
    fev = VecEnv(cfg0, "jax", n_worlds=len(va0), mode=C.MODE, pool=va0, horizon=C.HORIZON,
                 order="sequential").functional()
    res = {"trained_chem_reward": summarize(evaluate_policy(make_evaluator(fev, L, C.HORIZON), ls["params"], 2, 1000)),
           "wait_only": summarize(evaluate_policy(make_evaluator(fev, WaitOnly(cfg0, 0), C.HORIZON), {}, 1, 0))}
    rows = [{k: r.get(k) for k in ("update", "agent_steps", "ep_chem_net", "ep_len", "ep_react_ok", "entropy")}
            for r in curve]
    out = {"check": "E: level-0 worlds, reward = net chemical energy per tick / 16 (diagnostic)", "eval_validation": res,
           "curve": rows}
    print("E eval", json.dumps({k: {m: round(v[m], 2) for m in ("ep_chem_net", "ep_len", "ep_react_ok")}
                                for k, v in res.items()}), flush=True)
    json.dump(out, open("/workspace/crucible6-runs/ladder/sanity_E.json", "w"), indent=1)


if __name__ == "__main__":
    main()
