"""Transfer of the unchanged categorical rule to a separately designed panel."""

import time, json
import numpy as np
from transfer import transfer, factor_baseline
from continual import complete, explore, grade


def study(seed, b):
    old, goals, a, c = transfer(seed + 9575, b)
    arch = complete(old)
    res = {}
    for name, ids in [("shared", a), ("changed", c)]:
        res[name] = {}
        for method in ["diagnose", "active", "fixed"]:
            log = explore(
                arch,
                goals,
                goals[ids],
                seed,
                policy=method if method != "fixed" else "active",
                mode="fixed" if method == "fixed" else "revise",
            )
            res[name][method] = {k: v["novel"] for k, v in grade(log, ids).items()}
        res[name]["coverage"] = {
            k: float(factor_baseline(old, goals, ids, k, seed).mean()) for k in log
        }
    return res


if __name__ == "__main__":
    t = time.process_time()
    d = {s: study(s, 64) for s in range(31, 43)}
    print("seconds", time.process_time() - t)
    for name, row in d[31].items():
        for method in row:
            print(name, method, np.mean([list(ep[name][method].values()) for ep in d.values()], 0))
    with open("/tmp/external.json", "w") as f:
        json.dump(d, f, separators=(",", ":"))
