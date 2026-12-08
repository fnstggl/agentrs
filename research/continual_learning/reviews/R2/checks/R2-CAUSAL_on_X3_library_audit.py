"""R2-CAUSAL check on X3: does 'learned module count = true mechanism count' mean the mechanisms were recovered?

X3 reports for its final rule v2, seed 0: 'exactly the number of true mechanisms (18 / 18), flat for the last 50 shifts'
(PROPOSAL §6.6) and uses the count as the evidence for P1.  This audit reads X3's OWN saved artifacts for that run
(proposals/X3/proto/results/fml_s0_v2_prov.json: transition ids committed to each final version; read-only) and the
deterministic stream (mechworld.make_stream), and reports for every final version the true mechanisms of the
transitions it holds.  For any version that mixes mechanisms, it measures how different those mechanisms are on the
states the agent actually visited (NMSE between the two true conditional means on the training transitions' inputs)
to decide whether the merge is a Bayes-justified merge of locally indistinguishable versions (X3 F5) or an error.
Output: R2-CAUSAL_on_X3_library_audit.json/.out.  Cost: seconds.
"""
import sys
sys.dont_write_bytecode = True
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
X3 = os.path.join(ROOT, "proposals", "X3", "proto")
sys.path.insert(0, X3)
from mechworld import MechWorld, make_stream   # noqa: E402

SEED, SEGLEN = 0, 100


def main():
    world = MechWorld(SEED)
    stream = make_stream(SEED, 100)
    prov = json.load(open(os.path.join(X3, "results", f"fml_s{SEED}_v2_prov.json")))
    raw = np.load(os.path.join(X3, "results", f"fml_s{SEED}_v2_raw.npy"))      # rows: [s (6), a (2), s2 (6)]
    S, A = raw[:, :6], raw[:, 6:8]
    out = dict(seed=SEED, versions=[], per_variable={})
    for key, tids in prov.items():
        gi, k = map(int, key.split(":"))
        labs = np.array([stream[t // SEGLEN][gi] for t in tids])
        cnt = np.bincount(labs, minlength=3)
        out["versions"].append(dict(var=gi, version=k, n=len(tids), true_mech_counts=cnt.tolist(),
                                    purity=float(cnt.max() / cnt.sum())))
    for j in range(6):
        vs = [v for v in out["versions"] if v["var"] == j]
        majors = [int(np.argmax(v["true_mech_counts"])) for v in vs]
        covered = sorted(set(majors))
        rec = dict(n_versions=len(vs), true_mechanisms_visited=sorted(set(c[j] for c in stream)),
                   majority_mechanisms=majors, mechanisms_without_own_version=[m for m in range(3) if m not in covered],
                   duplicate_versions=len(majors) - len(covered))
        # distinguishability of the true mechanisms of variable j on the visited inputs
        mus = []
        for v in range(3):
            ctx = [0] * 6; ctx[j] = v
            mus.append(world.mean_next(S, A, tuple(ctx))[:, j])
        dd = {}
        for a in range(3):
            for b in range(a + 1, 3):
                dd[f"{a}-{b}"] = float(((mus[a] - mus[b]) ** 2).mean() / np.var(np.concatenate(mus)))
        rec["pairwise_nmse_between_true_mechanisms_on_visited_inputs"] = dd
        rec["true_parents"] = {v: list(world.true_parents(j, v)) for v in range(3)}
        rec["action_gain_g"] = {v: float(world.mech[j][v]["g"]) for v in range(3)}
        out["per_variable"][j] = rec
    tot = sum(v["n_versions"] for v in out["per_variable"].values())
    rec_ok = sum(3 - len(v["mechanisms_without_own_version"]) for v in out["per_variable"].values())
    out["summary"] = dict(total_versions=tot, true_mechanisms=18, mechanisms_with_own_majority_version=rec_ok,
                          mixed_versions=[(v["var"], v["version"], v["true_mech_counts"]) for v in out["versions"]
                                          if v["purity"] < 0.9])
    print(json.dumps(out["summary"], indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    for j, r in out["per_variable"].items():
        print(j, {k: r[k] for k in ("n_versions", "majority_mechanisms", "mechanisms_without_own_version",
                                    "duplicate_versions", "pairwise_nmse_between_true_mechanisms_on_visited_inputs")})
    p = os.path.join(HERE, "R2-CAUSAL_on_X3_library_audit.json")
    json.dump(out, open(p + ".tmp", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main()
