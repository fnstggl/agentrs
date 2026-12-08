"""Reviewer spot reproduction: retrain one target arm x seed to its first milestone (u = 160) from the committed
source, with the registered code (read-only import from the evidence worktree), WITHOUT writing anything outside this
process (no checkpoint dir, fresh pool build with cache_dir=None), and compare the params sha256 with the run's
manifest. Usage: repro_target.py <arm> <seed>"""
import os
import sys
import time

ND = 4
os.environ["XLA_FLAGS"] = (f"--xla_force_host_platform_device_count={ND} " + os.environ.get("XLA_FLAGS", "")).strip()
import jax  # noqa: E402

try:
    jax.config.update("jax_num_cpu_devices", ND)
except Exception:
    pass

WT = "/workspace/agentrs-wt-c6-l4ev/crucible6"
sys.path.insert(0, WT + "/scripts")
sys.path.insert(0, WT + "/src")
import json  # noqa: E402

import jax.numpy as jnp  # noqa: E402

import l4_protocol as L  # noqa: E402
import l4_target as TG  # noqa: E402
from crucible6.env import VecEnv  # noqa: E402
from crucible6.env.pool import WorldPool  # noqa: E402
from crucible6.env import ladder  # noqa: E402
from crucible6.evalx import l1a2_sealed as S  # noqa: E402
from crucible6.learn import PPOHParams, PPORNN  # noqa: E402
from crucible6.learn.train import FusedTrainer  # noqa: E402

def main():
    arm, s = sys.argv[1], int(sys.argv[2])
    R = "/workspace/crucible6-runs/l4"
    run = {"ptft": "t-ptft", "scratch": "t-scratch", "permft": "t-permft", "shufft": "t-shufft"}[arm]
    srcs = ([f"{R}/shuf-A", f"{R}/shuf-B", f"{R}/shuf-C"] if arm == "shufft" else [f"{R}/src-A", f"{R}/src-B"])
    man = json.load(open(f"{R}/{run}/manifest.json"))
    spec = TG.protocol_spec()
    t0 = time.time()
    cfg = spec["cfg"]
    pool = WorldPool.build_selected(cfg, ladder.train_seeds(1, 20 * L.N_TRAIN_WORLDS), L.N_TRAIN_WORLDS, 1, 8, None,
                                    lambda m: print(m, flush=True))
    pool_sha = S.sha256_bytes(S.pool_bytes(pool))
    print("pool", pool_sha, pool_sha == L.TARGET_POOL_SHA256, f"{time.time() - t0:.0f}s", flush=True)
    params, prov = TG.start_params(arm, s, srcs, spec)
    print("start", prov["start_params_sha256"] == man["seeds"][str(s)]["start"]["start_params_sha256"], flush=True)
    m1 = L.MILESTONES[arm][0]
    hp = PPOHParams(**spec["ppo"], anneal_updates=L.MILESTONES[arm][-1])
    fe = VecEnv(cfg, "jax", n_worlds=spec["n_worlds"] // ND, mode=L.MODE, pool=pool, horizon=cfg.horizon,
                order="shuffle").functional()
    T = PPORNN(cfg, s, hp=hp)
    ls = T.init()
    ls["params"] = jax.tree_util.tree_map(jnp.asarray, params)
    ls["opt_state"] = T.tx.init(ls["params"])
    tr = FusedTrainer(fe, T, chunk=spec["chunk"], n_devices=ND)
    t1 = time.time()
    ls, _, curve = tr.run(ls, m1, jax.random.PRNGKey(10_000 + s), jax.random.PRNGKey(20_000 + s), log=None)
    got = L.params_sha256(ls["params"])
    want = man["seeds"][str(s)]["milestones"][str(m1)]["params_sha256"]
    orig_curve = json.load(open(f"{R}/{run}/seed{s}/curve.json"))
    same_rows = sum(1 for a, b in zip(curve, orig_curve[:m1])
                    if all(a.get(k) == b.get(k) for k in ("ep_chem_net", "loss", "entropy", "ep_len")))
    print(json.dumps({"arm": arm, "seed": s, "milestone": m1, "params_sha256": got, "recorded": want,
                      "bit_identical": got == want, "curve_rows_identical": same_rows, "train_s": time.time() - t1}),
          flush=True)


if __name__ == "__main__":
    main()
