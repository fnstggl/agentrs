"""Reviewer's extra L1-C diagnostics: survival tails per arm, final energy (trained - WAIT-only) with a hierarchical
bootstrap, and training-curve end vs sealed per seed. Reads eval/*.npz and the run curves only (no seeds, no salt).
Usage: python l1c_extra.py <score_dir> <runs_root> <out.json>"""
import glob
import json
import os
import sys

import numpy as np


def main(score_dir, runs_root, out_path):
    ev = {}
    for f in glob.glob(os.path.join(score_dir, "eval", "*.npz")):
        a, s = os.path.basename(f)[:-4].rsplit("_seed", 1)
        ev.setdefault(a, {})[int(s)] = dict(np.load(f))
    out = {}
    for a in ev:
        L = np.concatenate([ev[a][s]["ep_len"].ravel() for s in sorted(ev[a])])
        E = np.concatenate([ev[a][s]["ep_energy_net"].ravel() for s in sorted(ev[a])])
        out[a] = {"frac_reach_512": float(np.mean(L >= 512)), "frac_gt_300": float(np.mean(L > 300)),
                  "median_len": float(np.median(L)), "mean_energy_net": float(E.mean()),
                  "frac_end_energy_pos": float(np.mean(E > -300))}

    def pw(e, k):
        return e[k].astype(float).mean(axis=(0, 2))
    T = np.stack([pw(ev["trained"][s], "ep_energy_net") for s in sorted(ev["trained"])])
    Wt = pw(ev["wait_only"][0], "ep_energy_net")
    rng = np.random.default_rng(7)
    W, reps = T.shape[1], []
    for _ in range(10000):
        wi, si = rng.integers(0, W, W), rng.integers(0, T.shape[0], T.shape[0])
        reps.append(T[si][:, wi].mean() - Wt[wi].mean())
    out["energy_net_trained_minus_wait"] = {"delta": float(T.mean() - Wt.mean()),
                                            "ci95": [float(x) for x in np.percentile(reps, [2.5, 97.5])]}
    runs = {0: "run-A", 2: "run-A", 4: "run-A", 1: "run-B", 3: "run-B"}
    tc = {}
    for s, r in runs.items():
        c = json.load(open(os.path.join(runs_root, r, f"seed{s}", "curve.json")))[-20:]
        tc[s] = {"train_last20_ep_chem_net": float(np.mean([x["ep_chem_net"] for x in c])),
                 "train_last20_ep_len": float(np.mean([x["ep_len"] for x in c])),
                 "train_last20_entropy": float(np.mean([x["entropy"] for x in c])),
                 "sealed_net_chem": float(ev["trained"][s]["ep_net_chem"].mean()),
                 "sealed_len": float(ev["trained"][s]["ep_len"].mean())}
    out["train_vs_sealed"] = tc
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
