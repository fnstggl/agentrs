import json, sys, time
import numpy as np
sys.path.insert(0, "/workspace/agentrs-wt-c6-el6/crucible6/scripts")
def main():
    import jax
    import ladder_pools
    from crucible6.env import VecEnv, ladder
    from crucible6.learn.train import make_evaluator
    from l1v_forager import Forager
    cfg = ladder.level_cfg(0)
    _, va = ladder_pools.pools(0, n_train=1024, n_val=64, workers=4)
    fe = VecEnv(cfg, "jax", n_worlds=len(va), mode="intake", pool=va, horizon=cfg.horizon, order="sequential").functional()
    F = Forager(cfg)
    ev = make_evaluator(fe, F)
    r = jax.device_get(ev(None, jax.random.PRNGKey(0), jax.random.PRNGKey(5000)))
    ln, chem = np.asarray(r["ep_len"]), np.asarray(r["ep_chem_net"])
    h = np.asarray(r["action_hist"]); 
    wl = ln.mean(1)
    print(json.dumps({"ep_len": float(ln.mean()), "median": float(np.median(ln)), "beyond300": float((ln > 300).mean()),
                      "horizon": float((ln >= 512).mean()), "chem": float(chem.mean()), "worlds_beyond": float((wl > 300).mean()),
                      "wait_share": float(h[0] / h.sum()), "react_share": float(h[16] / h.sum()), "recorded": float(np.asarray(r["recorded"]).mean())}))
if __name__ == "__main__":
    main()
