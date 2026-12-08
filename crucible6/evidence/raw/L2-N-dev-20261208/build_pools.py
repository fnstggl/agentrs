"""WS-N L2 evaluator development pools (DEVELOPMENT DATA ONLY; never sealed): M4-thermal admitted worlds from
development seeds (top bit clear) under two disjoint tags: "l2-n-dev/train" (stand-in training pool: marginal and k-NN
baselines are fitted here only) and "l2-n-dev/eval" (stand-in for sealed evaluation worlds)."""
import json, sys, time


def main():
    from crucible6.env.pool import WorldPool
    from crucible6.gen import families4 as F4
    n_train, n_eval = int(sys.argv[1]), int(sys.argv[2])
    cfg = F4.family_config("M4-thermal")
    out = {}
    for tag, n in (("l2-n-dev/train", n_train), ("l2-n-dev/eval", n_eval)):
        t0 = time.time()
        seeds = F4.dev_seeds("M4-thermal", n, tag=tag)
        pool = WorldPool.build(cfg, seeds, workers=8, cache_dir="/workspace/crucible6-runs/l2-n-dev/pools")
        out[tag] = {"seeds_requested": seeds, "seeds_used": pool.seeds_used, "wall_s": round(time.time() - t0, 1)}
        print(tag, out[tag], flush=True)
    json.dump(out, open("/workspace/crucible6-runs/l2-n-dev/pools/pools_built.json", "w"), indent=1)


if __name__ == "__main__":
    main()
