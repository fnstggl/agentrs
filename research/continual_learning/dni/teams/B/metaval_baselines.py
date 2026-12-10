"""In-family reference: the meta-train-tuned hand rules on the ES meta-validation streams (perm5 seeds 9000-9003,
hidden 50, same seeds 90+i as run_meta.meta_val), so LCO's meta-validation score can be compared like for like."""
import json, sys
import numpy as np
import blab
tune = json.load(open("runs/tune_metatrain_perm5_h50.json"))["best"]
meta = json.load(open(f"runs/meta_{sys.argv[1]}.json"))
KIND = sys.argv[2] if len(sys.argv) > 2 else "perm"
streams = [blab._mnist_tasks(9000 + i, 5, KIND) for i in range(4)]
out = {}
arms = [(k, k if not k.startswith("er") else "er", v["hp"], v["hp"].get("buf", 0), None) for k, v in tune.items()]
arms += [("lco_best", "lco", {}, 0, np.array(meta["best_phi"])), ("lco_init", "lco", {}, 0, np.array(meta["hist"][0]["phi"]))]
if sys.argv[1] != "es2":
    arms.append(("lco_es2_permtrained", "lco", {}, 0, np.array(json.load(open("runs/meta_es2.json"))["best_phi"])))
for name, m, hp, buf, phi in arms:
    v = [blab.anytime_acc(blab.run_stream(s, 784, 10, m, hp, phi=phi, seed=90 + i, hidden=50, buf_items=buf)["A"])
         for i, s in enumerate(streams)]
    out[name] = {"mean": float(np.mean(v)), "per_stream": v}
    print(name, round(float(np.mean(v)), 4), np.round(v, 3))
json.dump(out, open(f"runs/metaval_baselines_{sys.argv[1]}.json", "w"), indent=1)
# note: hand rules keep their perm-tuned hyperparameters (the transfer condition); usage: metaval_baselines.py TAG [perm|rot]
